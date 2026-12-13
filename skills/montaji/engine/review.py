"""Local review page: the transcript next to the video.

Click a word to play from it, select words to fix or cut them, listen to any
removed pause and put it back, undo, and re-render only the changed seconds.
Runs on 127.0.0.1 only; every request needs the random key in the page URL.
"""
from __future__ import annotations

import html
import json
import mimetypes
import re
import secrets
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import edit, fillers, media, notes

ROOT = Path(__file__).resolve().parent.parent
MEDIA = {"review.mp4", "preview.mp4", "cut_proxy.mp4", "audio16k.wav"}


class Session:
    def __init__(self, work: Path):
        self.work = work
        self.lock = threading.Lock()
        self.busy = ""
        self.last_t = None
        self.preview_ready = False
        self.error = ""
        self._sug = (None, [])
        self.nlock = threading.Lock()
        self.done = None  # number of notes sent; set once, the page is then closing

    def suggestions(self, w, rev=None):
        st = rev or edit.stamp(self.work)  # the stamp taken BEFORE w was loaded, so the cache key matches what w holds
        if self._sug[0] != st:
            found = fillers.find(w)
            if edit.stamp(self.work) == st:  # don't cache a result read during another change
                self._sug = (st, found)
            return found
        return self._sug[1]

    def W(self):
        return edit.Work(self.work)

    # ---------- video to show ----------
    def video(self) -> dict:
        rv, st = self.work / "review.mp4", self.work / "review.stamp"
        if rv.exists() and st.exists() and st.read_text() == edit.stamp(self.work):
            return {"name": "review.mp4", "fresh": True, "vver": rv.stat().st_mtime_ns}
        px = self.work / "cut_proxy.mp4"
        if not self._proxy_fresh():
            self._proxy()
        return {"name": "cut_proxy.mp4", "fresh": False, "vver": px.stat().st_mtime_ns}

    def _cut_id(self) -> str:
        q = (self.work / "cut.mov").stat()  # who the proxy was built from, not just a newer date
        return f"{q.st_dev}:{q.st_ino}:{q.st_size}:{q.st_mtime_ns}"

    def _proxy_fresh(self) -> bool:
        st = self.work / "cut_proxy.stamp"
        return (self.work / "cut_proxy.mp4").exists() and st.exists() and st.read_text() == self._cut_id()

    def _proxy(self):
        from .render import fast_encoder
        from . import live
        px, tmp, st = self.work / "cut_proxy.mp4", self.work / "cut_proxy.tmp.mp4", self.work / "cut_proxy.stamp"
        with live._Lock(self.work, filename=".proxy.lock"):  # one ffmpeg at a time, across the review and live pages
            for _ in range(3):
                if self._proxy_fresh():
                    return
                before = self._cut_id()
                media.run(["ffmpeg", "-y", "-v", "error", "-i", str(self.work / "cut.mov"),
                           "-vf", "scale=-2:'min(ih,960)'", *fast_encoder(), "-pix_fmt", "yuv420p",
                           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(tmp)])
                if self._cut_id() != before:  # the cut changed while ffmpeg was reading it: build again
                    tmp.unlink(missing_ok=True)
                    continue
                tmp.replace(px)
                st.write_text(before)
                return
            raise RuntimeError("الملفات تتغيّر الحين، جرّب بعد لحظة")

    def state(self) -> dict:
        for _ in range(3):  # one consistent moment: retry if the project changed while it was read
            rev = edit.stamp(self.work)
            out = self._state(rev)
            if edit.stamp(self.work) == rev:
                return out
        raise RuntimeError("الملفات تتغيّر الحين، جرّب بعد لحظة")

    def _state(self, rev) -> dict:
        w = self.W()
        log = (self.work / "review_log.txt")
        return {"rev": rev, "words": w.cut_words(), "cuts": w.cuts(), "sug": self.suggestions(w, rev), "glossary": edit.load_glossary()["fix"],
                "video": self.video(), "busy": self.busy, "error": self.error, "last_t": self.last_t,
                "preview": self.preview_ready == rev, "dur": w.proj["duration"],
                "pstart": max(0.0, (self.last_t or 0.0) - 2.5), "segs": w.segs, "notes": notes.load(self.work),
                "log": log.read_text().splitlines()[-6:] if log.exists() else [],
                "undo": (self.work / edit.HISTORY).exists() and any((self.work / edit.HISTORY).glob("*.json"))}

    # ---------- notes (they change nothing in the project, so no rev check and no work lock) ----------
    def note(self, path: str, d: dict) -> dict:
        with self.nlock:
            if self.done is not None:
                raise ValueError("جلسة المراجعة انتهت. افتحها من جديد")
            if path == "note":
                n = notes.add(self.work, d.get("t", 0), d.get("text"), d.get("audio"), d.get("image"),
                              d.get("near"), d.get("src"))
                _say(f"note at {n['t']:.1f}s")
                return {"saved": n["id"]}  # the page reads the new state on its own: a save is never repeated
            notes.delete(self.work, str(d.get("id", "")))
        return self.state()

    def finish(self) -> tuple[int, bool]:
        """(notes sent, first time). A repeated «خلصت» gets the same answer and writes nothing."""
        with self.nlock:
            if self.done is not None:
                return self.done, False
            if self.busy:
                raise ValueError("لحظة، الفيديو يترندر")
            if any(n.get("pending") for n in notes.load(self.work)):
                raise Pending()
            self.done = notes.finish(self.work)
            return self.done, True

    # ---------- actions ----------
    def act(self, path: str, d: dict) -> dict:
        from . import live  # same folder lock as the CLI and the live page
        try:
            with self.lock, live._Lock(self.work, blocking=False):
                return self._act(path, d)
        except live.Busy:
            raise ValueError("مونتاجي يشتغل الحين، جرّب بعد ثواني")

    def _act(self, path: str, d: dict) -> dict:
        if True:
            if path not in ("render", "undo", "glossary_remove") and d.get("rev") != edit.stamp(self.work):
                raise Stale()
            w = self.W()
            cw = w.cut_words()
            at = {x["k"]: x["s"] for x in cw}
            if path == "fix":
                k0, k1 = int(d["k0"]), int(d["k1"])
                wrong, right = d["wrong"].strip(), d["text"].strip()
                if not right:
                    raise ValueError("empty text")
                here = d.get("scope") != "all"
                if here and not w.visible(k0, k1):
                    raise ValueError("التحديد فيه كلام مقصوص. صحّح كل جزء لحاله")
                n = w.fix(wrong, right, (k0, k1) if here else None)
                if n and d.get("save"):
                    edit.glossary_add(wrong, right)
                self.last_t = at.get(k0)
                _say(f"fixed «{wrong}» → «{right}» ×{n}" + (" (+glossary)" if d.get("save") else ""))
            elif path == "remove":
                k0, k1 = int(d["k0"]), int(d["k1"])
                self.last_t = max(0.0, at.get(k0, 0) - 0.01)
                txt = " ".join(x["w"] for x in w.words[k0:k1 + 1])
                w.remove_words(k0, k1)
                _say(f"removed «{txt}»")
            elif path == "restore":
                c = w.restore(int(d["j"]))
                self.last_t = c["at"]
                _say(f"restored {c['len']:.1f}s at {c['at']:.1f}s")
            elif path == "fillers":
                ids = {int(i) for i in d.get("ids", [])}
                picks = [x for x in self.suggestions(w) if x["id"] in ids]
                if not picks:
                    raise ValueError("ما اخترت شي")
                self.last_t = picks[0]["at"]
                _say(fillers.apply(w, picks))
            elif path == "undo":
                lab = w.undo()
                _say(f"undone: {lab}" if lab else "nothing to undo")
            elif path == "glossary_remove":
                edit.glossary_remove(d["wrong"])
                _say(f"glossary: removed «{d['wrong']}»")
            elif path == "render":
                self._render(d.get("mode", "part"))
            else:
                raise ValueError("unknown action")
            self.preview_ready = False if path != "render" else self.preview_ready
        try:
            return self.state()
        except RuntimeError:  # the change is saved; only the fresh picture could not be read this moment
            return {"ok": True}

    def _render(self, mode):
        if self.busy:
            return
        self.busy = "full" if mode == "full" else "part"
        self.error = ""
        self.preview_ready = False

        def job():
            from . import live
            try:
                with live._Lock(self.work):  # held for the whole render, so no second render writes the same files
                    from .render import render
                    if mode == "full":
                        render(self.work)
                        _say("review.mp4 updated")
                    else:
                        t = self.last_t or 0.0
                        render(self.work, start=max(0.0, t - 2.5), end=t + 4.0)
                        self.preview_ready = edit.stamp(self.work)  # the preview belongs to this exact version of the project
                        _say(f"preview of {t:.1f}s ready")
            except Exception as e:  # show it in the page instead of killing the server
                self.error = (str(e).splitlines() or ["تعذّر حجز قفل مجلد العمل، جرّب مرة ثانية"])[-1][:300]
                _say(f"render failed: {self.error}")
            finally:
                self.busy = ""
        threading.Thread(target=job, daemon=True).start()


class Pending(Exception):
    """«خلصت» while a recording is still being turned into text: the page asks again."""


class Stale(Exception):
    pass


def _say(line: str):
    print(f"review: {line}", flush=True)


def handler(sess: Session, key: str):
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

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._ok(q):
                return self._send(403, b"forbidden", "text/plain")
            if u.path == "/":
                page = PAGE.replace("__KEY__", key).replace("__NAME__", html.escape(sess.work.name))
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                try:
                    return self._send(200, json.dumps(sess.state(), ensure_ascii=False).encode())
                except Exception as e:
                    return self._send(500, json.dumps({"error": str(e)}).encode())
            if u.path.startswith("/media/"):
                name = u.path[7:]
                if name not in MEDIA or not (sess.work / name).exists():
                    return self._send(404, b"", "text/plain")
                return self._file(sess.work / name)
            if u.path.startswith("/note/"):
                name = u.path[6:]
                if not re.fullmatch(r"[0-9a-f]{8}\.(png|webm|m4a|ogg|wav)", name) or not (sess.work / "notes" / name).exists():
                    return self._send(404, b"", "text/plain")
                return self._file(sess.work / "notes" / name)
            if u.path == "/font.ttf":
                return self._file(ROOT / "assets" / "fonts" / "Tajawal-Bold.ttf")
            self._send(404, b"", "text/plain")

        def _file(self, p: Path):
            size = p.stat().st_size
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                a = int(a or 0)
                b = min(int(b) if b else size - 1, size - 1, a + (4 << 20) - 1)  # 4 MB per answer
                with open(p, "rb") as f:
                    f.seek(a)
                    body = f.read(b - a + 1)
                return self._send(206, body, ctype, {"Content-Range": f"bytes {a}-{b}/{size}", "Accept-Ranges": "bytes"})
            self._send(200, p.read_bytes(), ctype, {"Accept-Ranges": "bytes"})

        def do_POST(self):
            u = urlparse(self.path)
            if not self._ok(parse_qs(u.query)) or not u.path.startswith("/api/"):
                return self._send(403, b"forbidden", "text/plain")
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                if n > 48 << 20:
                    raise ValueError("الملف كبير، قصّر التسجيل")
                d = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/done":
                    count, first = sess.finish()
                    try:
                        self._send(200, json.dumps({"done": count}).encode())
                    finally:
                        if first:
                            _say(f"DONE — {count} notes" + (f" → {sess.work / 'notes.md'} (read it, then change the video)" if count else ""))
                            threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                if u.path in ("/api/note", "/api/note_delete"):
                    st = sess.note(u.path[5:], d)
                else:
                    st = sess.act(u.path[5:], d)
                self._send(200, json.dumps(st, ensure_ascii=False).encode())
            except Pending:
                self._send(409, json.dumps({"pending": True}).encode())
            except Stale:
                st = dict(sess.state(), error="الصفحة كانت قديمة وتحدّثت الحين. أعد آخر خطوة")
                self._send(409, json.dumps(st, ensure_ascii=False).encode())
            except Exception as e:
                self._send(400, json.dumps({"error": str(e).splitlines()[-1][:300]}, ensure_ascii=False).encode())
    return H


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return  # the browser stopped loading a video chunk; normal
        super().handle_error(request, client_address)


def serve(work: Path, port=0, open_browser=False):
    sess = Session(work)
    print("preparing the review video...", file=sys.stderr, flush=True)
    sess.video()
    notes.resume(work)
    key = secrets.token_urlsafe(9)
    srv = _Server(("127.0.0.1", port), handler(sess, key))
    url = f"http://127.0.0.1:{srv.server_address[1]}/?k={key}"
    print(f"REVIEW {url}", flush=True)
    print("(keep this running while the user reviews; every change prints a `review:` line)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>مراجعة — __NAME__</title>
<style>
@font-face{font-family:T;src:url('/font.ttf?k=__KEY__')}
:root{--bg:#0B1220;--card:#131c2e;--line:#22304a;--ink:#E8EEF8;--dim:#8a9bb8;--acc:#FF6B4A;--acc2:#5CE1E6;--sel:#5CE1E633}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.9 T,system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:10px 18px;background:#0B1220ee;backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
header h1{font-size:18px;margin:0 0 0 auto}
button{font:inherit;font-size:15px;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:10px;padding:4px 12px;cursor:pointer}
button:hover{border-color:var(--acc2)}button.p{background:var(--acc);border-color:var(--acc);color:#fff}button:disabled{opacity:.4;cursor:default}
#status{color:var(--dim);font-size:14px}
main{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:22px;padding:18px;align-items:start}
#vid{position:sticky;top:70px;display:flex;flex-direction:column;gap:8px;align-items:center;max-height:calc(100vh - 80px);overflow-y:auto}#vid>*{flex-shrink:0}
#vid.noting video{max-height:52vh}
video{max-height:76vh;max-width:min(44vw,900px);border-radius:14px;background:#000}
#vlabel{font-size:13px;color:var(--dim)}
#tx{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px 20px;user-select:none}
.ln{display:flex;gap:10px;align-items:baseline}.ln .t{color:var(--dim);font-size:12px;min-width:38px;direction:ltr;text-align:left}
.ln .ws{flex:1}
.w{padding:1px 3px;border-radius:6px;cursor:pointer}.w:hover{background:#ffffff14}
.w.now{color:var(--acc2)}.w.sel{background:var(--sel);outline:1px solid var(--acc2)}
.cut{display:inline-block;font-size:12px;line-height:1;padding:4px 6px;margin:0 3px;border-radius:8px;border:1px dashed var(--acc);color:var(--acc);background:transparent;vertical-align:middle}
#bar{position:fixed;inset:auto 0 18px 0;margin:auto;width:max-content;max-width:94vw;display:none;gap:8px;align-items:center;padding:8px 10px;background:#18233a;border:1px solid var(--acc2);border-radius:14px;box-shadow:0 10px 30px #0008;z-index:9}
#bar .q{color:var(--dim);font-size:14px;max-width:40vw;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
dialog{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:16px;padding:18px 20px;min-width:340px}
dialog::backdrop{background:#0009}
dialog input[type=text]{width:100%;font:inherit;font-size:20px;padding:6px 10px;border-radius:10px;border:1px solid var(--line);background:var(--bg);color:var(--ink)}
dialog label{display:block;margin-top:8px;font-size:15px}
.row{display:flex;gap:8px;justify-content:flex-start;margin-top:14px}
#gl{margin-top:16px;font-size:14px;color:var(--dim)}#gl span{display:inline-block;margin:3px;padding:2px 8px;border:1px solid var(--line);border-radius:8px}
#gl b{color:var(--ink);font-weight:normal}#gl i{cursor:pointer;color:var(--acc);font-style:normal;margin-right:6px}
.hint{font-size:13px;color:var(--dim);margin:0 0 10px}
.w.sg{text-decoration:underline wavy var(--acc);text-underline-offset:7px;text-decoration-thickness:1px}
#sug{margin:0 0 14px;border:1px solid var(--line);border-radius:12px;padding:8px 12px;background:#0f1828}
#sug summary{cursor:pointer;font-size:15px}#sug .it{display:flex;gap:8px;align-items:center;font-size:14px;padding:3px 0;border-top:1px solid #ffffff0d}
#sug .pill{font-size:12px;padding:0 8px;border-radius:8px;background:#FF6B4A22;color:var(--acc);white-space:nowrap}
#sug .c{flex:1;color:var(--ink);cursor:pointer}#sug .c b{color:var(--acc);font-weight:normal}#sug .y{color:var(--dim);font-size:12px}
#sug button{font-size:13px;padding:1px 8px}
#stage{position:relative;line-height:0}#pen{position:absolute;touch-action:none;cursor:crosshair;border-radius:14px}
#npanel{display:none;flex-direction:column;gap:8px;width:min(100%,420px);border:1px solid var(--acc2);border-radius:14px;padding:10px 12px;background:#0f1828}
#npanel textarea{width:100%;font:inherit;font-size:15px;min-height:54px;border-radius:10px;border:1px solid var(--line);background:var(--bg);color:var(--ink);padding:6px 10px}
#npanel .row{margin-top:0;flex-wrap:wrap}#rec.on{background:#e5484d;border-color:#e5484d;color:#fff}
#notes{width:min(100%,420px);font-size:14px}.nt{display:flex;gap:8px;align-items:center;border-top:1px solid var(--line);padding:6px 0}
.nt img{width:44px;border-radius:6px}.nt .x{flex:1;line-height:1.6}.nt button{font-size:13px;padding:1px 8px}
@media (max-width:900px){main{grid-template-columns:1fr}#vid{position:static;max-height:none}video{max-width:100%}}
</style></head><body>
<header>
 <h1>مراجعة: __NAME__</h1>
 <span id="status"></span>
 <button id="undo" title="Cmd/Ctrl+Z">↶ تراجع</button>
 <button id="part" title="يرندر الثواني اللي تعدّلت بس">شوف التعديل</button>
 <button id="full" class="p">حدّث الفيديو كامل</button>
 <button id="done" title="يرسل ملاحظاتك للمساعد وينهي جلسة المراجعة">خلصت ✓</button>
</header>
<main>
 <section id="tx"><details id="sug" open hidden><summary>اقتراحات القص: <span id="sn"></span></summary><div id="sl"></div><div class="row"><button id="sapply" class="p">قص المحدد</button><span class="y">كل قصّة تقدر ترجعها من ✂ أو بالتراجع</span></div></details>
<p class="hint">اضغط كلمة يشتغل الفيديو منها · اسحب على كلمات أو Shift+ضغطة تحددها، وبعدين صحّحها أو احذفها · ✂ مكان سكتة انقصّت: اضغطها تسمعها أو ترجّعها</p><div id="lines"></div><div id="gl"></div></section>
 <section id="vid"><div id="stage"><video id="v" controls playsinline></video><canvas id="pen" hidden></canvas></div><span id="vlabel"></span><button id="back" hidden>رجوع للفيديو كامل</button>
 <button id="nadd" class="p">🎙️ ملاحظة على هاللحظة</button>
 <div id="npanel"><div class="hint" id="nhint"></div>
  <div class="row"><button id="rec" type="button">● سجّل بصوتك</button><button id="pclear" type="button">امسح الرسم</button></div>
  <audio id="nplay" controls hidden></audio>
  <textarea id="ntext" placeholder="أو اكتب هنا"></textarea>
  <div class="row"><button id="nsave" class="p" type="button">احفظ الملاحظة</button><button id="ncancel" type="button">إلغاء</button></div></div>
 <div id="notes"></div></section>
</main>
<div id="bar"><span class="q" id="bq"></span><button id="bplay">▶ شغّل</button><button id="bfix" class="p">صحّح</button><button id="bdel">احذف من الفيديو</button><button id="bx">✕</button></div>
<dialog id="dfix"><form method="dialog">
 <div class="hint">الكلام المسموع: <b id="fwrong"></b></div>
 <input type="text" id="ftext" autocomplete="off">
 <label><input type="radio" name="sc" value="all" checked> صحّحها في كل مكان بالفيديو</label>
 <label><input type="radio" name="sc" value="here"> هنا بس</label>
 <label><input type="checkbox" id="fsave" checked> احفظها في قاموس القناة (تتصحح لحالها في الفيديوهات الجاية)</label>
 <div class="row"><button value="ok" class="p">تمام</button><button value="no">إلغاء</button></div>
</form></dialog>
<dialog id="dcut"><form method="dialog">
 <div id="cinfo" class="hint"></div>
 <div class="row"><button value="listen" type="button" id="clisten">▶ اسمع اللي انقص</button><button value="restore" class="p">رجّعها</button><button value="no">إغلاق</button></div>
</form></dialog>
<audio id="a" src="/media/audio16k.wav?k=__KEY__" preload="auto"></audio>
<script>
const K="__KEY__";let S=null,fixT=null,cutT=null,sel=null,drag=null,cutNow=null,skipPrev=false,stopAt=null;const pick={};
const sig=x=>x.kind+":"+x.k0+":"+x.k1+":"+x.a;
const $=id=>document.getElementById(id),V=$("v"),A=$("a");
const BUSY={restore:"يرجّع السكتة ويقص الفيديو من جديد...",remove:"يحذف الكلام ويقص الفيديو من جديد...",undo:"يتراجع..."};
function applyState(next){if(S&&S.rev!==next.rev){sel=null;drag=null;if($("dfix").open)$("dfix").close("no");if($("dcut").open)$("dcut").close("no")}S=next;draw()}
async function api(p,d){$("status").textContent=BUSY[p]||"لحظة...";const r=await fetch("/api/"+p+"?k="+K,{method:d?"POST":"GET",headers:{"Content-Type":"application/json","X-Montaji":K},body:d?JSON.stringify(Object.assign({rev:S&&S.rev},d)):undefined});const j=await r.json();if(r.ok&&j.ok&&!j.rev){$("status").textContent="تم التعديل، جارٍ تحديث الصفحة";const r2=await fetch("/api/state?k="+K);if(r2.ok){applyState(await r2.json())}return j}if(r.status==409){applyState(j);sel=null;$("status").textContent="⚠ "+j.error;return null}if(!r.ok){$("status").textContent="⚠ "+(j.error||"خطأ");return null}applyState(j);return j}
function fmt(t){const m=Math.floor(t/60),s=(t%60).toFixed(1).padStart(4,"0");return m+":"+s}
function draw(){
 const L=$("lines");L.innerHTML="";let line=null,last=null,ci=0;const cuts=S.cuts.slice().sort((a,b)=>a.at-b.at);
 S.words.forEach((w,i)=>{
  if(!line||w.s-last.e>0.5||line.n>=12){line={n:0,el:document.createElement("div")};line.el.className="ln";line.el.innerHTML='<span class="t">'+fmt(w.s)+'</span><span class="ws"></span>';L.appendChild(line.el)}
  const ws=line.el.lastChild;
  while(ci<cuts.length&&cuts[ci].at<=w.s+0.02){ws.appendChild(cutEl(cuts[ci]));ci++}
  const s=document.createElement("span");s.className="w";s.textContent=w.w;s.dataset.i=i;ws.appendChild(s);ws.appendChild(document.createTextNode(" "));line.n++;last=w});
 while(ci<cuts.length&&line){line.el.lastChild.appendChild(cutEl(cuts[ci]));ci++}
 const g=Object.entries(S.glossary);$("gl").innerHTML=g.length?"قاموس القناة: "+g.map(([a,b])=>'<span>'+esc(a)+' ← <b>'+esc(b)+'</b><i data-w="'+esc(a)+'" title="شيلها">✕</i></span>').join(""):"";
 const vname=S.video.name;if(!S.preview&&V.dataset.prev)backToMain();const sk=vname+"|"+S.video.vver+"|"+S.dur;if(!V.dataset.src||V.dataset.src!==sk){const t=V.currentTime||0;V.src="/media/"+vname+"?k="+K+"&v="+Date.now();V.dataset.src=sk;V.currentTime=t}
 $("vlabel").textContent=S.video.fresh?"الفيديو مع الرسومات":"الفيديو بدون رسومات (فيه تعديلات ما انرندرت للحين)";
 $("undo").disabled=!S.undo;$("part").disabled=!!S.busy||S.last_t==null;$("full").disabled=!!S.busy;
 $("status").textContent=S.busy?(S.busy=="full"?"يرندر الفيديو كامل...":"يرندر المقطع..."):(S.error?"⚠ "+S.error:(S.log.length?"آخر تعديل: "+S.log[S.log.length-1]:""));
 if(S.preview&&!S.busy&&!V.dataset.prev&&!skipPrev){V.dataset.prev=1;V.src="/media/preview.mp4?k="+K+"&v="+Date.now();V.play();$("vlabel").textContent="معاينة المقطع المعدّل";$("back").hidden=false}
 const sug=S.sug||[];$("sug").hidden=!sug.length;$("sn").textContent=sug.length+" (حشو، تأتأة، إعادات، أصوات بدون كلام)";
 $("sl").innerHTML=sug.map(x=>'<div class="it"><input type="checkbox" data-id="'+x.id+'" data-sig="'+sig(x)+'"'+((sig(x) in pick?pick[sig(x)]:x.on)?" checked":"")+'><span class="pill">'+x.label+'</span><span class="c" data-at="'+x.at+'">'+esc(x.ctx).replace("«","<b>«").replace("»","»</b>")+(x.why?' <span class="y">'+esc(x.why)+'</span>':'')+'</span><button data-play="'+x.id+'">▶</button></div>').join("");
 sug.forEach(x=>{for(let i=x.i0;i<=x.i1;i++){const e=document.querySelector('.w[data-i="'+i+'"]');if(e)e.classList.add("sg")}});
 drawNotes();paintSel();if(window.sugCount)sugCount();
}
function sugCount(){const n=document.querySelectorAll('#sl input:checked').length;$("sapply").textContent="قص المحدد ("+n+")";$("sapply").disabled=!n}
function esc(s){return s.replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function cutEl(c){const b=document.createElement("button");b.className="cut";b.textContent="✂ "+c.len.toFixed(1)+"ث";b.onclick=e=>{e.stopPropagation();openCut(c)};return b}
function paintSel(){document.querySelectorAll(".w").forEach(e=>{const i=+e.dataset.i;e.classList.toggle("sel",!!sel&&i>=sel[0]&&i<=sel[1])});
 if(sel){$("bar").style.display="flex";$("bq").textContent=S.words.slice(sel[0],sel[1]+1).map(w=>w.w).join(" ")}else $("bar").style.display="none"}
$("lines").addEventListener("mousedown",e=>{const t=e.target.closest(".w");if(!t)return;const i=+t.dataset.i;
 if(e.shiftKey&&sel){sel=[Math.min(sel[0],i),Math.max(sel[1],i)];paintSel();return}drag=i;sel=[i,i];paintSel()});
$("lines").addEventListener("mouseover",e=>{if(drag==null)return;const t=e.target.closest(".w");if(!t)return;const i=+t.dataset.i;sel=[Math.min(drag,i),Math.max(drag,i)];paintSel()});
addEventListener("mouseup",e=>{if(drag!=null&&sel&&sel[0]==sel[1]&&e.target.closest(".w")){play(sel[0])}drag=null});
function play(i){stopAt=null;backToMain();V.currentTime=Math.max(0,S.words[i].s-0.15);V.play()}
function backToMain(){if(V.dataset.prev){delete V.dataset.prev;V.src="/media/"+S.video.name+"?k="+K+"&v="+Date.now();$("back").hidden=true}}
$("back").onclick=()=>{skipPrev=true;backToMain();draw()};
$("bx").onclick=()=>{sel=null;paintSel()};$("bplay").onclick=()=>play(sel[0]);
document.querySelectorAll('input[name=sc]').forEach(r=>r.onchange=()=>{$("fsave").disabled=r.value=="here"&&r.checked;if($("fsave").disabled)$("fsave").checked=false});
$("bfix").onclick=()=>{document.querySelector('input[name=sc][value=all]').checked=true;$("fsave").disabled=false;$("fsave").checked=true;const t=$("bq").textContent;$("fwrong").textContent=t;$("ftext").value=t;fixT={rev:S.rev,k0:S.words[sel[0]].k,k1:S.words[sel[1]].k};($("dfix").returnValue="no",$("dfix").showModal());$("ftext").select()};
$("dfix").addEventListener("close",async()=>{const T=fixT;fixT=null;if($("dfix").returnValue!=="ok"||!T||T.rev!==S.rev)return;const sc=document.querySelector('input[name=sc]:checked').value;
 await api("fix",{rev:T.rev,k0:T.k0,k1:T.k1,wrong:$("fwrong").textContent,text:$("ftext").value,scope:sc,save:$("fsave").checked&&sc=="all"});sel=null;paintSel()});
$("bdel").onclick=async()=>{const t=$("bq").textContent;if(!confirm("تحذف «"+t+"» من الفيديو؟ (تقدر تتراجع)"))return;const a=S.words[sel[0]],b=S.words[sel[1]];if(await api("remove",{k0:a.k,k1:b.k})){sel=null;paintSel()}};
function openCut(c){cutNow=c;cutT={rev:S.rev,j:c.j};$("cinfo").textContent="انقصّت هنا "+c.len.toFixed(2)+" ثانية عند "+fmt(c.at)+". اسمعها مع ثانية قبلها وبعدها.";($("dcut").returnValue="no",$("dcut").showModal())}
$("clisten").onclick=()=>{const c=cutNow;V.pause();A.currentTime=Math.max(0,c.a-1.2);A.play();const stop=c.b+1.2;A.ontimeupdate=()=>{if(A.currentTime>=stop){A.pause();A.ontimeupdate=null}}};
$("dcut").addEventListener("close",async()=>{A.pause();const T=cutT;cutT=null;if($("dcut").returnValue==="restore"&&T&&T.rev===S.rev)await api("restore",{rev:T.rev,j:T.j})});
$("sl").addEventListener("change",e=>{if(e.target.dataset.sig)pick[e.target.dataset.sig]=e.target.checked;sugCount()});
V.addEventListener("timeupdate",()=>{if(stopAt!=null&&V.currentTime>=stopAt){V.pause();stopAt=null}});
V.addEventListener("seeking",()=>{if(stopAt!=null&&V.currentTime<stopAt-30)stopAt=null});
$("sl").addEventListener("click",e=>{const b=e.target.closest("button[data-play]"),c=e.target.closest(".c");
 if(b){const x=S.sug.find(s=>s.id==b.dataset.play);backToMain();V.currentTime=Math.max(0,x.at-1.2);stopAt=x.at+x.len+1.2;V.play()}
 if(c){backToMain();V.currentTime=Math.max(0,+c.dataset.at-0.3)}});
$("sapply").onclick=()=>{const ids=[...document.querySelectorAll('#sl input:checked')].map(i=>+i.dataset.id);if(ids.length)api("fillers",{ids})};
$("undo").onclick=()=>api("undo",{});$("part").onclick=()=>{skipPrev=false;api("render",{mode:"part"})};$("full").onclick=()=>api("render",{mode:"full"});
$("gl").addEventListener("click",e=>{const i=e.target.closest("i[data-w]");if(i&&confirm("تشيل «"+i.dataset.w+"» من القاموس؟"))api("glossary_remove",{wrong:i.dataset.w})});
function tick(){if(S&&!V.dataset.prev){const t=V.currentTime;document.querySelectorAll(".w.now").forEach(e=>e.classList.remove("now"));
 let lo=0,hi=S.words.length-1,f=-1;while(lo<=hi){const m=(lo+hi)>>1;if(S.words[m].s<=t){f=m;lo=m+1}else hi=m-1}
 if(f>=0&&t<=S.words[f].e+0.25){const e=document.querySelector('.w[data-i="'+f+'"]');if(e)e.classList.add("now")}}requestAnimationFrame(tick)}
setInterval(()=>{if(S&&S.busy)api("state")},1500);
addEventListener("keydown",e=>{if(e.target.tagName==="INPUT"||e.target.tagName==="TEXTAREA"||e.target.closest("dialog[open]"))return;if(e.key===" "&&!e.target.closest("button,dialog,summary,video,a")){e.preventDefault();V.paused?V.play():V.pause()}if(e.key==="Escape"){sel=null;paintSel()}if((e.metaKey||e.ctrlKey)&&e.key==="z"){e.preventDefault();api("undo",{})}});
const BUSY2={fillers:"يقص المحدد ويقص الفيديو من جديد..."};Object.assign(BUSY,BUSY2);
const P=$("pen"),G=P.getContext("2d");let saving=false,finishing=false;let N=null,MR=null,drawn=false,stroke=null;
function placePen(){P.style.left=V.offsetLeft+"px";P.style.top=V.offsetTop+"px";P.style.width=V.clientWidth+"px";P.style.height=V.clientHeight+"px"}
function frame(){if(N&&N.frame)G.drawImage(N.frame,0,0);drawn=false;stroke=null}
function toSrc(t){let acc=0;for(const[a,b]of S.segs){if(t<acc+b-a)return a+t-acc;acc+=b-a}return S.segs.length?S.segs[S.segs.length-1][1]:t}
function toCut(x){let acc=0;const G2=S.segs;for(let i=0;i<G2.length;i++){const[a,b]=G2[i];if((x>=a-0.0005&&x<b)||(i==G2.length-1&&x>=a&&x<=b+0.02))return acc+Math.max(0,x-a);acc+=b-a}return null}
function openNote(){if(saving||finishing)return;if(!V.videoWidth){$("status").textContent="الفيديو ما تحمّل للحين";return}V.pause();
 const nt=V.currentTime+(V.dataset.prev?S.pstart:0),W=S.words;
 N={t:nt,audio:null,src:toSrc(nt),near:W.filter(w=>w.e>=nt-1.5&&w.s<=nt+1.5).map(w=>w.w).join(" ")};P.width=V.videoWidth;P.height=V.videoHeight;N.frame=document.createElement("canvas");N.frame.width=P.width;N.frame.height=P.height;N.frame.getContext("2d").drawImage(V,0,0,P.width,P.height);frame();P.hidden=false;placePen();V.controls=false;
 $("nhint").textContent="ملاحظة عند "+fmt(N.t)+" · ارسم على الصورة، وسجّل بصوتك أو اكتب";$("ntext").value="";$("nplay").hidden=true;$("npanel").style.display="flex";$("nadd").hidden=true;$("vid").classList.add("noting");placePen();$("nsave").scrollIntoView({block:"nearest"})}
function closeNote(){$("vid").classList.remove("noting");if(MR){const r=MR;MR=null;r.onstop=null;try{if(r.state!=="inactive")r.stop()}finally{r.stream.getTracks().forEach(x=>x.stop())}}$("rec").disabled=false;N=null;P.hidden=true;V.controls=true;$("npanel").style.display="none";$("nadd").hidden=false;$("rec").classList.remove("on");$("rec").textContent="● سجّل بصوتك";$("nsave").disabled=false}
const at=e=>{const r=P.getBoundingClientRect();return[(e.clientX-r.left)*P.width/r.width,(e.clientY-r.top)*P.height/r.height]};
P.onpointerdown=e=>{P.setPointerCapture(e.pointerId);stroke=at(e)};P.onpointerup=P.onpointercancel=()=>{stroke=null};
P.onpointermove=e=>{if(!stroke)return;const q=at(e);G.strokeStyle="#ff2d2d";G.lineWidth=Math.max(4,P.width/110);G.lineCap="round";G.beginPath();G.moveTo(...stroke);G.lineTo(...q);G.stroke();stroke=q;drawn=true};
const dataURL=b=>new Promise(ok=>{const f=new FileReader();f.onload=()=>ok(f.result);f.readAsDataURL(b)});
$("rec").onclick=async()=>{if(MR){$("rec").disabled=true;if(MR.state!=="inactive")MR.stop();return}
 const note=N;if(!note)return;$("rec").disabled=true;
 const fail=()=>{$("status").textContent="⚠ المايك ما اشتغل. اسمح له من المتصفح، أو افتح الصفحة في متصفحك، أو اكتب الملاحظة"};
 let st,rec;try{st=await navigator.mediaDevices.getUserMedia({audio:true})}catch(e){$("rec").disabled=false;fail();return}
 $("rec").disabled=false;const off=()=>st.getTracks().forEach(x=>x.stop());if(N!==note){off();return}
 const parts=[];try{rec=new MediaRecorder(st)}catch(e){off();fail();return}MR=rec;rec.ondataavailable=e=>parts.push(e.data);
 rec.onstop=async()=>{const type=(rec.mimeType||"audio/webm").split(";")[0];off();if(MR===rec)MR=null;if(N!==note)return;const b=new Blob(parts,{type});const data=await dataURL(b);if(N!==note)return;note.audio=data;$("rec").disabled=false;$("nplay").src=URL.createObjectURL(b);$("nplay").hidden=false;$("rec").classList.remove("on");$("rec").textContent="● سجّل من جديد";$("nsave").disabled=false};
 try{rec.start()}catch(e){off();MR=null;fail();return}$("rec").classList.add("on");$("rec").textContent="■ وقّف التسجيل";$("nsave").disabled=true};
$("nadd").onclick=openNote;$("ncancel").onclick=closeNote;$("pclear").onclick=frame;
$("nsave").onclick=async()=>{if(saving||finishing)return;const text=$("ntext").value.trim();if(!N.audio&&!drawn&&!text){$("status").textContent="⚠ سجّل صوتك أو ارسم أو اكتب";return}
 $("nsave").disabled=true;let ok=false;saving=true;$("done").disabled=true;$("ncancel").disabled=true;$("status").textContent="جاري حفظ الملاحظة...";try{const r=await fetch("/api/note?k="+K,{method:"POST",body:JSON.stringify({t:N.t,src:N.src,near:N.near,text,audio:N.audio,image:drawn?P.toDataURL("image/png"):null})});const j=await r.json();ok=r.ok;if(!ok)$("status").textContent="⚠ "+j.error}catch(e){$("status").textContent="⚠ ما وصلت الملاحظة، جرّب مرة ثانية"}
 saving=false;$("done").disabled=false;$("ncancel").disabled=false;if(!ok){$("nsave").disabled=false;return}$("status").textContent="انحفظت الملاحظة";closeNote();$("nsave").disabled=false;try{const r=await fetch("/api/state?k="+K);if(!r.ok)throw 0;applyState(await r.json())}catch(e){$("status").textContent="انحفظت الملاحظة. تعذّر تحديث القائمة، حدّث الصفحة"}};
function drawNotes(){const L=S.notes||[];$("notes").innerHTML=L.length?"<b>ملاحظاتك ("+L.length+")</b>"+L.slice().sort((a,b)=>a.t-b.t).map(n=>'<div class="nt">'+(n.image?'<a href="/note/'+n.image+'?k='+K+'" target="_blank"><img src="/note/'+n.image+'?k='+K+'"></a>':'')+'<span class="x"><button data-t="'+n.t+'" data-src="'+n.src+'">'+(n.src==null?fmt(n.t):toCut(n.src)==null?"انقصّت":fmt(toCut(n.src)))+'</button> '+esc(n.pending?"يفرّغ تسجيلك...":[n.heard,n.text].filter(Boolean).join(" · ")||(n.failed?"التسجيل محفوظ بس ما انقرا":"رسم"))+'</span><button data-del="'+n.id+'">✕</button></div>').join(""):"";}
$("notes").onclick=async e=>{if(saving)return;const t=e.target.closest("[data-t]"),d=e.target.closest("[data-del]");if(t){const at=t.dataset.src==="null"?+t.dataset.t:toCut(+t.dataset.src);if(at==null){$("status").textContent="⚠ هاللحظة انقصّت من النسخة الحالية"}else{if(N&&!confirm("فيه ملاحظة ما حفظتها. تبي تتركها وتروح لهالوقت؟"))return;closeNote();backToMain();V.currentTime=at}}if(d)await api("note_delete",{id:d.dataset.del})};
$("done").onclick=async()=>{if(saving||finishing)return;if(N&&!confirm("فيه ملاحظة ما حفظتها. تخلص بدونها؟"))return;finishing=true;$("done").disabled=true;$("nadd").disabled=true;let r,j;
 const back=()=>{finishing=false;$("done").disabled=false;$("nadd").disabled=false};
 for(;;){try{r=await fetch("/api/done?k="+K,{method:"POST",body:"{}"});j=await r.json()}catch(e){back();$("status").textContent="⚠ ما وصل الطلب، جرّب مرة ثانية";return}
  if(r.status!==409||!j.pending)break;$("status").textContent="أفرّغ تسجيلك، وأرسل ملاحظاتك أول ما يخلص...";await new Promise(ok=>setTimeout(ok,1000))}
 if(!r.ok){back();$("status").textContent="⚠ "+j.error;return}
 closeNote();document.body.innerHTML='<main style="display:block;text-align:center;padding:60px 20px"><h2>تمام ✓</h2><p>'+(j.done?"وصلت ملاحظاتك ("+j.done+") للمساعد.":"ما فيه ملاحظات.")+' تقدر تقفل الصفحة.</p></main>';S=null};
setInterval(async()=>{if(S&&!S.busy&&(S.notes||[]).some(n=>n.pending))api("state")},1500);addEventListener("resize",()=>{if(N)placePen()});
api("state").then(()=>{sugCount();tick()});
</script></body></html>
"""
