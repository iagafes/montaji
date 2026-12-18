"""Live timeline: watch the edit happen on a timeline, and edit it yourself when the assistant is not working.

`montaji live WORK` serves a page on 127.0.0.1 (random key in the URL, like the review page):
  * tracks: video pieces and removed cuts, speech, titles/tags/numbers, shapes and images, B-roll, camera moves
  * it follows the files in the work folder: when the assistant cuts, adds or changes an element, the bar
    appears on the timeline (and flashes) within a second, and a feed says what changed
  * while the assistant is working the page is VIEW ONLY. When it is idle the creator can move or resize a
    bar, delete one, put back a removed pause, undo, and refresh the preview video.
Moving or resizing an element pins it to seconds (`at`/`for`) instead of a spoken word.
"""
from __future__ import annotations

import json
import math
import mimetypes
import hashlib
import secrets
import shutil
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler

from . import edit, layers as L
from .review import Session, Stale, _Server

ROOT = Path(__file__).resolve().parent.parent
BUSY_FILE = ".assistant_busy"
FEED = "activity.log"
PLAN_HIST = "plan_history"
LANES = {"title": "text", "tag": "text", "note": "text", "number": "text", "shape": "art", "image": "art",
         "html": "art", "remotion": "art", "broll": "clip", "screen": "clip", "device": "clip", "person": "cam", **{k: "cam" for k in L.CAM_KINDS}}
LANE_NAMES = {"text": "نصوص", "art": "أشكال وصور", "clip": "لقطات", "cam": "كاميرا"}
GRACE = 6.0       # the plan changed this recently: the assistant is probably still writing
LOCK_MAX = 180.0  # a stale lock (a crashed command) stops counting after this


# ---------- one writer at a time (the CLI and the page share this lock) ----------
try:
    import fcntl
except ImportError:  # Windows: only the busy file below protects the work folder
    fcntl = None


def _lock_path(work: Path) -> Path:
    return Path(work) / ".work.lock"


class _Lock:
    """An exclusive lock on the work folder. blocking=False raises Busy when someone else holds it."""
    def __init__(self, work, blocking=True, filename=".work.lock"):
        self.path, self.blocking, self.f = Path(work) / filename, blocking, None

    def __enter__(self):
        if fcntl is None:
            return self
        self.f = open(self.path, "a+")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | (0 if self.blocking else fcntl.LOCK_NB))
        except OSError:
            self.f.close()
            self.f = None
            raise Busy()
        return self

    def __exit__(self, *a):
        if self.f:
            try:
                fcntl.flock(self.f, fcntl.LOCK_UN)
            finally:
                self.f.close()


# ---------- shared with the CLI: who is working ----------
class working:
    """with live.working(work, "remove ..."): marks the assistant as busy and writes a feed line."""
    def __init__(self, work, text):
        self.work, self.text = Path(work), text

    def __enter__(self):
        self.lock = _Lock(self.work).__enter__()  # waits if the creator is saving an edit right now
        try:
            (self.work / BUSY_FILE).write_text(str(time.time()))
        except OSError:
            pass
        return self

    def __exit__(self, *a):
        try:
            (self.work / BUSY_FILE).unlink(missing_ok=True)
            if a[0] is None:
                note(self.work, self.text)
        except OSError:
            pass
        self.lock.__exit__(*a)


def note(work, text):
    try:
        with open(Path(work) / FEED, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {text}\n")
    except OSError:
        pass


def assistant_busy(work: Path, own_mtime=None) -> bool:
    now = time.time()
    b = work / BUSY_FILE
    if fcntl is not None:  # the real answer: is a command holding the lock?
        try:
            with _Lock(work, blocking=False):
                pass
        except Busy:
            return True
    try:
        if b.exists() and now - float(b.read_text() or 0) < LOCK_MAX:
            return True
        m = (work / "plan.json").stat().st_mtime_ns
        if own_mtime is not None and m == own_mtime:
            return False  # the change was the creator's own
        return now - m / 1e9 < GRACE
    except (OSError, ValueError):
        return False


# ---------- data ----------
def _label(it):
    k = it.get("kind", "?")
    t = it.get("text") or it.get("shape") or it.get("src") or it.get("comp") or it.get("effect") or ""
    if k == "number":
        t = f"{it.get('from', 0)}→{it.get('to', '')}{it.get('suffix', '')}"
    return (str(t)[:28] or k)


def timeline(work: Path) -> dict:
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8")) if (work / "plan.json").exists() else {}
    words = json.loads((work / "words.json").read_text(encoding="utf-8")) if (work / "words.json").exists() else []
    items = []
    for i, it in enumerate(plan.get("items", [])):
        try:
            k = it.get("kind")  # the same defaults the renderer uses (layers.build)
            from .person import LEN as PLEN
            dl = (L.CAM_LEN.get(k, 1.2) if k in L.CAM_KINDS else 6 if k in ("broll", "screen", "device") else 3.0 if k in ("html", "remotion")
                  else PLEN.get(it.get("effect", ""), 3.0) if k == "person" else 2.6)
            t0, t1 = L.span(it, words, default_len=dl)
            err = ""
        except Exception as e:  # a word that is not in the transcript any more
            t0, t1, err = 0.0, 0.0, str(e).splitlines()[-1][:80]
        items.append({"i": i, "kind": it.get("kind", "?"), "lane": LANES.get(it.get("kind"), "text"), "label": _label(it),
                      "t0": round(t0, 2), "t1": round(t1, 2), "err": err, "anchored": "on" in it, "sig": json.dumps(it, sort_keys=True, ensure_ascii=False)})
    return {"items": items, "captions": L.caption_cfg(plan)["show"], "theme": plan.get("theme", "")}


class LiveSession(Session):
    def __init__(self, work: Path):
        super().__init__(work)
        self.srv = None
        self.own = None  # mtime of plan.json right after the creator's own save

    def live_state(self) -> dict:
        for _ in range(3):  # read everything from one moment: retry if the files changed meanwhile
            st = edit.stamp(self.work)
            out = self._live_state(st)
            if edit.stamp(self.work) == st:
                return out
        raise RuntimeError("الملفات تتغيّر الحين، جرّب بعد لحظة")

    def _live_state(self, st) -> dict:
        w = self.W()
        feed = (self.work / FEED)
        tl = timeline(self.work)
        hist = self.work / PLAN_HIST
        vid = self.video()
        mt = (self.work / vid["name"]).stat().st_mtime_ns if (self.work / vid["name"]).exists() else 0
        return {"rev": st, "dur": w.proj["duration"], "vver": mt, "items": tl["items"], "lanes": LANE_NAMES,
                "words": [[x["w"], round(x["s"], 2), round(x["e"], 2)] for x in w.cut_words()],
                "cuts": w.cuts(), "video": vid, "busy": self.busy,
                "assistant": assistant_busy(self.work, self.own), "error": self.error,
                "feed": feed.read_text(encoding="utf-8").splitlines()[-14:] if feed.exists() else [],
                "undo_plan": hist.exists() and any(hist.glob("0*.json")),
                "undo_cut": (self.work / edit.HISTORY).exists() and any((self.work / edit.HISTORY).glob("*.json"))}

    # ---------- the creator's edits (only while the assistant is idle) ----------
    def _plan(self):
        return json.loads((self.work / "plan.json").read_text(encoding="utf-8"))

    def _save_plan(self, plan):
        hist = self.work / PLAN_HIST
        hist.mkdir(exist_ok=True)
        n = max((int(q.stem) for q in hist.glob("*.json")), default=-1) + 1
        old_txt = (self.work / "plan.json").read_text(encoding="utf-8")
        new_txt = json.dumps(plan, ensure_ascii=False, indent=1)
        (hist / f"{n:06d}.json").write_text(json.dumps({"before": old_txt, "after_sha": hashlib.sha256(new_txt.encode()).hexdigest()}), encoding="utf-8")
        for old in sorted(hist.glob("*.json"), key=lambda q: int(q.stem))[:-40]:
            old.unlink()
        tmp = self.work / "plan.json.tmp"
        tmp.write_text(new_txt, encoding="utf-8")
        tmp.replace(self.work / "plan.json")
        self.own = (self.work / "plan.json").stat().st_mtime_ns

    def edit(self, path: str, d: dict) -> dict:
        with self.lock, _Lock(self.work, blocking=False):  # nobody else may write while this edit is saved
            if self.busy or (fcntl is None and assistant_busy(self.work, self.own)):
                raise Busy()
            if d.get("rev") != edit.stamp(self.work):
                raise Stale()
            if path == "item_move":
                plan = self._plan()
                i = int(d["i"])
                it = plan["items"][i]
                t0, t1 = float(d["t0"]), float(d["t1"])
                dur = float(self.W().proj["duration"])
                if not (math.isfinite(t0) and math.isfinite(t1)):
                    raise ValueError("وقت غير صالح")
                c0, c1 = max(0, math.floor(t0 * 100 + 0.5)), min(math.floor(t1 * 100 + 0.5), math.floor(dur * 100))
                if c1 - c0 < 15:
                    raise ValueError("العنصر لازم يبقى داخل الفيديو ومدته 0.15ث أو أكثر")
                t0, t1 = c0 / 100, c1 / 100
                for k in ("on", "until", "lead"):
                    it.pop(k, None)
                it["at"], it["for"] = t0, round(t1 - t0, 2)
                self._save_plan(plan)
                note(self.work, f"أنت حرّكت «{_label(it)}» إلى {t0:.1f}–{t1:.1f}ث")
            elif path == "item_delete":
                plan = self._plan()
                it = plan["items"].pop(int(d["i"]))
                self._save_plan(plan)
                note(self.work, f"أنت حذفت «{_label(it)}»")
            elif path == "plan_undo":
                hd = self.work / PLAN_HIST
                hist = sorted(hd.glob("0*.json"), key=lambda q: int(q.stem))
                if not hist:
                    raise ValueError("ما فيه شي تتراجع عنه")
                snap = json.loads(hist[-1].read_text(encoding="utf-8"))
                cur = hashlib.sha256((self.work / "plan.json").read_bytes()).hexdigest()
                if cur != snap["after_sha"]:  # the assistant changed the plan after the creator's last edit
                    raise ValueError("الخطة تغيّرت بعد آخر تعديل منك، ما أقدر أتراجع بدون ما أضيّع تعديل مونتاجي")
                tmp = self.work / "plan.json.tmp"
                tmp.write_text(snap["before"], encoding="utf-8")
                tmp.replace(self.work / "plan.json")
                hist[-1].unlink()
                self.own = (self.work / "plan.json").stat().st_mtime_ns
                note(self.work, "أنت تراجعت عن تعديل في العناصر")
            elif path == "restore":
                c = self.W().restore(int(d["j"]))
                note(self.work, f"أنت رجّعت {c['len']:.1f}ث عند {c['at']:.1f}ث")
            elif path == "cut_undo":
                lab = self.W().undo()
                note(self.work, f"أنت تراجعت: {lab}" if lab else "ما فيه شي تتراجع عنه")
            elif path == "render":
                self._render("full")
            else:
                raise ValueError("unknown action")
        return self.safe_state()


    def safe_state(self) -> dict:
        """The saved edit must be reported as saved even if the files are changing again right now."""
        try:
            return self.live_state()
        except Exception:
            return {"ok": True}


class Busy(Exception):
    pass


def handler(sess: LiveSession, key: str):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _ok(self, q):
            return q.get("k", [""])[0] == key or self.headers.get("X-Montaji") == key

        def _send(self, code, body: bytes, ctype="application/json; charset=utf-8", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_HEAD(self):
            self.do_GET()

        def _file(self, p: Path):
            size = p.stat().st_size
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                a = int(a or 0)
                b = min(int(b) if b else size - 1, size - 1, a + (4 << 20) - 1)
                with open(p, "rb") as f:
                    f.seek(a)
                    body = f.read(b - a + 1)
                return self._send(206, body, ctype, {"Content-Range": f"bytes {a}-{b}/{size}", "Accept-Ranges": "bytes"})
            self._send(200, p.read_bytes(), ctype, {"Accept-Ranges": "bytes"})

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._ok(q):
                return self._send(403, b"forbidden", "text/plain")
            if u.path == "/":
                import html
                page = PAGE.replace("__KEY__", key).replace("__NAME__", html.escape(sess.work.name))
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                try:
                    return self._send(200, json.dumps(sess.live_state(), ensure_ascii=False).encode())
                except Exception as e:
                    return self._send(500, json.dumps({"error": str(e)}).encode())
            if u.path.startswith("/media/"):
                name = u.path[7:]
                if name not in ("review.mp4", "cut_proxy.mp4", "preview.mp4") or not (sess.work / name).exists():
                    return self._send(404, b"", "text/plain")
                return self._file(sess.work / name)
            if u.path == "/font.ttf":
                return self._file(ROOT / "assets" / "fonts" / "Tajawal-Bold.ttf")
            self._send(404, b"", "text/plain")

        def do_POST(self):
            u = urlparse(self.path)
            if not self._ok(parse_qs(u.query)) or not u.path.startswith("/api/"):
                return self._send(403, b"forbidden", "text/plain")
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                d = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/quit":
                    self._send(200, b"{}")
                    threading.Thread(target=sess.srv.shutdown, daemon=True).start()
                    return
                self._send(200, json.dumps(sess.edit(u.path[5:], d), ensure_ascii=False).encode())
            except Busy:
                self._send(423, json.dumps(dict(sess.safe_state(), error="مونتاجي يشتغل الحين. الصفحة للمشاهدة بس، جرّب بعد ثواني"), ensure_ascii=False).encode())
            except Stale:
                self._send(409, json.dumps(dict(sess.safe_state(), error="الشغل تغيّر قبل لحظة. شوف التحديث وأعد المحاولة"), ensure_ascii=False).encode())
            except Exception as e:
                self._send(400, json.dumps({"error": str(e).splitlines()[-1][:300]}, ensure_ascii=False).encode())
    return H


def launch(work: Path, timeout=40.0):
    """Start the page in the background (it keeps running after this command ends) and return its address."""
    import subprocess
    import urllib.request
    old = Path(work) / ".live.url"
    try:  # already running for this folder: give its address instead of starting a second one
        u = old.read_text(encoding="utf-8").strip()
        urllib.request.urlopen(u, timeout=1.5).close()
        return u
    except Exception:
        pass
    out = Path(work) / ".live.log"
    f = open(out, "w", encoding="utf-8")
    kw = {"start_new_session": True} if sys.platform != "win32" else {"creationflags": 0x00000200}
    subprocess.Popen([sys.executable, str(ROOT / "montaji.py"), "live", str(work), "--open"], stdout=f, stderr=subprocess.STDOUT, **kw)
    end = time.time() + timeout
    while time.time() < end:
        try:
            for line in out.read_text(encoding="utf-8").splitlines():
                if line.startswith("LIVE "):
                    return line[5:].strip()
        except OSError:
            pass
        time.sleep(0.4)
    return None


def serve(work: Path, port=0, open_browser=False):
    sess = LiveSession(work)
    print("preparing the video...", file=sys.stderr, flush=True)
    sess.video()
    key = secrets.token_urlsafe(9)
    srv = _Server(("127.0.0.1", port), handler(sess, key))
    sess.srv = srv
    url = f"http://127.0.0.1:{srv.server_address[1]}/?k={key}"
    print(f"LIVE {url}", flush=True)
    try:
        (Path(work) / ".live.url").write_text(url, encoding="utf-8")
    except OSError:
        pass
    print("(keep this running: the page follows the work folder. close it from the page or Ctrl-C)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            (Path(work) / ".live.url").unlink(missing_ok=True)
        except OSError:
            pass


PAGE = r"""<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>تايم لاين حي — __NAME__</title>
<style>
@font-face{font-family:T;src:url('/font.ttf?k=__KEY__')}
:root{--bg:#0B1220;--card:#131c2e;--line:#22304a;--ink:#E8EEF8;--dim:#8a9bb8;--acc:#FF6B4A;--acc2:#5CE1E6;--ok:#38d27a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.7 T,system-ui,sans-serif}
header{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:10px 16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:#0B1220f2;z-index:10}
header h1{font-size:17px;margin:0 0 0 auto}
button{font:inherit;font-size:14px;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:9px;padding:3px 11px;cursor:pointer}
button:hover:not(:disabled){border-color:var(--acc2)}button:disabled{opacity:.4;cursor:default}button.p{background:var(--acc);border-color:var(--acc);color:#fff}
#pill{padding:2px 12px;border-radius:99px;font-size:14px;border:1px solid var(--line)}
#pill.work{background:#ff6b4a22;color:var(--acc);border-color:var(--acc)}#pill.idle{background:#38d27a1f;color:var(--ok);border-color:var(--ok)}
#top{display:grid;grid-template-columns:auto 1fr;gap:16px;padding:14px 16px;align-items:start}
video{height:46vh;max-width:30vw;border-radius:12px;background:#000}
#feed{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px;height:46vh;overflow:auto;font-size:14px}
#feed div{padding:2px 0;border-bottom:1px solid #ffffff0a}#feed div.new{color:var(--acc2)}#feed .t{color:var(--dim);margin-left:8px;direction:ltr;display:inline-block}
#tl{margin:0 16px 20px;background:var(--card);border:1px solid var(--line);border-radius:12px;overflow-x:auto;position:relative}
#inner{position:relative;min-width:100%}
.row{position:relative;height:34px;border-bottom:1px solid #ffffff0d}.row .nm{position:sticky;right:0;float:right;width:84px;height:100%;background:#131c2eef;z-index:3;font-size:13px;color:var(--dim);padding:5px 8px;border-left:1px solid var(--line)}
.bar{position:absolute;top:4px;height:26px;border-radius:7px;font-size:13px;line-height:26px;padding:0 8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;cursor:grab;user-select:none;border:1px solid #ffffff30}
.bar.text{background:#2a6df4cc}.bar.art{background:#a855f7cc}.bar.clip{background:#14b8a6cc}.bar.cam{background:#f59e0bcc;color:#000}
.bar.err{background:#555;border-style:dashed}.bar.flash{animation:fl 2.4s}
@keyframes fl{0%,60%{box-shadow:0 0 0 3px var(--acc2),0 0 18px var(--acc2)}100%{box-shadow:none}}
.bar .h{position:absolute;top:0;width:8px;height:100%;cursor:ew-resize}.bar .h.l{left:0}.bar .h.r{right:0}
.bar .x{position:absolute;top:-1px;left:2px;font-size:11px;display:none;background:#000a;border-radius:4px;line-height:14px;padding:0 3px}.bar:hover .x{display:block}
.seg{position:absolute;top:8px;height:18px;background:#3b4a66;border-radius:3px}.cutm{position:absolute;top:2px;height:30px;width:14px;margin-left:-7px;color:var(--acc);font-size:13px;text-align:center;cursor:pointer;z-index:2}
.wd{position:absolute;top:10px;height:14px;background:#5CE1E655;border-radius:3px}
#ruler{height:24px;position:relative;border-bottom:1px solid var(--line);cursor:pointer}#ruler i{position:absolute;top:0;font-style:normal;font-size:11px;color:var(--dim);border-right:1px solid #ffffff22;height:100%;padding-right:3px}
#ph{position:absolute;top:0;bottom:0;width:2px;background:var(--acc);z-index:4;pointer-events:none}
.lock .bar{cursor:default}.lock .h,.lock .x{display:none!important}
#msg{color:var(--dim);font-size:13px}#old{display:none;color:var(--acc);font-size:13px}
</style></head><body>
<header><h1>تايم لاين حي: __NAME__</h1><span id="pill">…</span><span id="msg"></span>
<button id="undo">↶ تراجع عن عنصر</button><button id="cutundo">↶ تراجع عن قص</button><button id="rend" class="p">حدّث الفيديو</button>
<label style="font-size:13px">تكبير <input id="zoom" type="range" min="1" max="8" step="0.5" value="1"></label><button id="quit">إغلاق</button></header>
<div id="top"><div><video id="v" controls playsinline></video><div id="old">الفيديو أقدم من التعديلات الأخيرة. اضغط «حدّث الفيديو»</div></div><div id="feed"></div></div>
<div id="tl"><div id="inner"><div id="ruler"></div><div id="rows"></div><div id="ph"></div></div></div>
<script>
const K="__KEY__",$=id=>document.getElementById(id),V=$("v");let S=null,PX=60,prev={},feedN=0,drag=null;
const fmt=t=>Math.floor(t/60)+":"+(t%60).toFixed(1).padStart(4,"0");
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
async function api(p,d){const r=await fetch("/api/"+p+"?k="+K,{method:d?"POST":"GET",headers:{"Content-Type":"application/json"},body:d?JSON.stringify(Object.assign({rev:S&&S.rev},d)):undefined});
 const j=await r.json();if(j.rev){S=j;draw()}else if(j.ok){const r2=await fetch('/api/state?k='+K);const j2=await r2.json();if(j2.rev){S=j2;draw()}}if(!r.ok&&j.error)$("msg").textContent="⚠ "+j.error;else if(r.ok)$("msg").textContent="";return j}
function locked(){return !S||S.assistant||S.busy}
function draw(){
 const dur=S.dur,W=Math.max(dur*PX,300)+90;$("inner").style.width=W+"px";document.body.classList.toggle("lock",locked());
 $("tl").className=locked()?"lock":"";
 const p=$("pill");p.className=locked()?"work":"idle";p.title=S.error?("⚠ "+S.error):"";p.textContent=S.error&&!S.busy?"⚠ "+S.error:S.busy?"يرندر...":S.assistant?"مونتاجي يشتغل: مشاهدة بس":"فاضي: تقدر تعدّل";
 $("undo").disabled=locked()||!S.undo_plan;$("cutundo").disabled=locked()||!S.undo_cut;$("rend").disabled=locked();
 $("old").style.display=S.video.fresh?"none":"block";
 const nm=S.video.name+"|"+S.vver;if(V.dataset.s!==nm){const t=V.currentTime||0;V.src="/media/"+S.video.name+"?k="+K+"&v="+Date.now();V.dataset.s=nm;V.onloadedmetadata=()=>{V.currentTime=t}}
 const x=t=>(t*PX)+"px";let h="";
 const rul=[];for(let t=0;t<=dur;t+=PX>=40?1:5)rul.push('<i style="right:'+(t*PX+84)+'px">'+t+'</i>');$("ruler").innerHTML=rul.join("");
 // rows: video, speech, then lanes
 let rows='<div class="row"><div class="nm">الفيديو</div>';
 const segs=[];let a=0;const cuts=S.cuts.slice().sort((p,q)=>p.at-q.at);
 rows+='<div class="seg" style="right:84px;width:'+(dur*PX)+'px"></div>';
 cuts.forEach(c=>{rows+='<div class="cutm" data-j="'+c.j+'" title="مقصوص '+c.len.toFixed(1)+'ث. اضغط ترجّعه" style="right:'+(c.at*PX+84)+'px">✂</div>'});
 rows+='</div><div class="row"><div class="nm">الكلام</div>';
 let line=[];S.words.forEach(w=>{rows+='<div class="wd" title="'+esc(w[0])+'" style="right:'+(w[1]*PX+84)+'px;width:'+Math.max((w[2]-w[1])*PX,2)+'px"></div>'});rows+='</div>';
 const by={};S.items.forEach(it=>{(by[it.lane]=by[it.lane]||[]).push(it)});
 Object.keys(S.lanes).forEach(l=>{const its=by[l]||[];if(!its.length)return;
  // stack overlapping bars into sub rows
  const ends=[];const place=its.slice().sort((a,b)=>a.t0-b.t0).map(it=>{let r=0;while(ends[r]>it.t0+0.01)r++;ends[r]=it.t1;return [it,r]});
  const nrow=ends.length;rows+='<div class="row" style="height:'+(nrow*32+4)+'px"><div class="nm">'+S.lanes[l]+'</div>';
  place.forEach(([it,r])=>{const key=it.i+":"+it.sig;const fl=(prev[it.i]!==undefined&&prev[it.i]!==it.sig)||(prev.__n!==undefined&&prev[it.i]===undefined&&Object.keys(prev).length)?" flash":"";
   rows+='<div class="bar '+l+(it.err?" err":"")+fl+'" data-i="'+it.i+'" title="'+esc(it.label)+" · "+it.t0.toFixed(1)+"–"+it.t1.toFixed(1)+"ث"+(it.anchored?" · مربوط بكلمة":"")+(it.err?" · "+esc(it.err):"")+'" style="top:'+(r*32+4)+'px;right:'+(it.t0*PX+84)+'px;width:'+Math.max((it.t1-it.t0)*PX,10)+'px"><span class="h l"></span><span class="h r"></span><span class="x" data-del="'+it.i+'">✕</span>'+esc(it.label)+'</div>'});
  rows+='</div>'});
 $("rows").innerHTML=rows;
 const np={__n:1};S.items.forEach(it=>np[it.i]=it.sig);prev=np;
 const fd=$("feed");fd.innerHTML=S.feed.map((l,i)=>'<div class="'+(i>=S.feed.length-(S.feed.length-feedN>0?S.feed.length-feedN:0)?"new":"")+'"><span class="t">'+esc(l.slice(0,8))+'</span>'+esc(l.slice(9))+'</div>').join("")||'<div style="color:var(--dim)">هنا يطلع كل شي يتغيّر في الفيديو...</div>';feedN=S.feed.length;fd.scrollTop=fd.scrollHeight;
}
$("zoom").oninput=e=>{PX=60*+e.target.value;if(S)draw()};
$("ruler").addEventListener("click",e=>{const r=$("inner").getBoundingClientRect();V.currentTime=Math.max(0,(r.right-e.clientX-84)/PX)});
$("rows").addEventListener("click",e=>{const d=e.target.closest("[data-del]");if(d){if(locked())return;{const rv=S.rev;if(confirm("تحذف هذا العنصر؟ (تقدر تتراجع)"))api("item_delete",{i:+d.dataset.del,rev:rv})}return}
 const c=e.target.closest(".cutm");if(c&&!locked()){{const rv=S.rev;if(confirm("ترجّع المقطع المقصوص؟"))api("restore",{j:+c.dataset.j,rev:rv})}return}
 const b=e.target.closest(".bar");if(b&&!drag){const it=S.items.find(x=>x.i==b.dataset.i);if(it)V.currentTime=it.t0}});
$("rows").addEventListener("mousedown",e=>{const b=e.target.closest(".bar");if(!b||locked()||e.target.closest("[data-del]"))return;
 const it=S.items.find(x=>x.i==b.dataset.i);const mode=e.target.classList.contains("l")?"l":e.target.classList.contains("r")?"r":"m";
 drag={it,mode,rev:S.rev,x0:e.clientX,t0:it.t0,t1:it.t1,moved:false,b};e.preventDefault()});
addEventListener("mousemove",e=>{if(!drag)return;const dt=-(e.clientX-drag.x0)/PX;let{t0,t1}=drag;
 if(Math.abs(e.clientX-drag.x0)>3)drag.moved=true;
 if(drag.mode=="m"){t0+=dt;t1+=dt}else if(drag.mode=="r")t0+=dt;else t1+=dt;  // RTL: the right edge is the start
 if(drag.mode=="m"){const len=drag.t1-drag.t0,mx=Math.floor(S.dur*100)/100-len;drag.n0=Math.max(0,Math.min(drag.t0+dt,mx));drag.n1=drag.n0+len}
 else{drag.n0=Math.max(0,Math.min(t0,t1-0.15));drag.n1=Math.min(Math.max(t1,drag.n0+0.15),S.dur)}
 drag.b.style.right=(drag.n0*PX+84)+"px";drag.b.style.width=Math.max((drag.n1-drag.n0)*PX,10)+"px"});
addEventListener("mouseup",async()=>{if(!drag)return;const d=drag;drag=null;if(d.moved&&d.n0!==undefined)await api("item_move",{i:d.it.i,t0:d.n0,t1:d.n1,rev:d.rev});else if(S)draw()});
$("undo").onclick=()=>api("plan_undo",{});$("cutundo").onclick=()=>api("cut_undo",{});$("rend").onclick=()=>api("render",{});
$("quit").onclick=async()=>{if(confirm("تقفل التايم لاين؟ (تقدر تفتحه مرة ثانية)")){await fetch("/api/quit?k="+K,{method:"POST",body:"{}"});document.body.innerHTML="<p style='padding:40px'>انقفل. قول لي «افتح التايم لاين» وقت ما تبيه.</p>"}};
function tick(){if(S){$("ph").style.right=(V.currentTime*PX+84)+"px"}requestAnimationFrame(tick)}
async function poll(){try{const r=await fetch("/api/state?k="+K);const j=await r.json();if(j.rev&&(!S||JSON.stringify([j.rev,j.assistant,j.busy,j.feed.length,j.feed[j.feed.length-1],j.video,j.vver,j.error])!==JSON.stringify([S.rev,S.assistant,S.busy,S.feed.length,S.feed[S.feed.length-1],S.video,S.vver,S.error]))){S=j;draw()}}catch(e){}setTimeout(poll,900)}
poll();tick();
</script></body></html>
"""
