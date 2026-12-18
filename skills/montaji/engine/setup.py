"""Setup page («إعداد مونتاجي»): the creator's choices, saved once in ~/.montaji/profile.json.

  الأساس      default format, captions, sound level, B-roll question
  الستايل     colours: typed, from a logo, or from a link/video (style analysis); motion pack
  التأثيرات   every move, shape, camera move, transition and sound with ⭐ favourite / 🚫 never

Runs on 127.0.0.1 only; every request needs the random key in the page URL.
Every change is saved straight away; «خلصت» marks the setup as done.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import re
import secrets
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse, unquote

from . import gallery, layers as L, profile
from .media import CACHE

ROOT = Path(__file__).resolve().parent.parent
CAMERA = set(L.CAM_KINDS)
SAFE = re.compile(r"^[\w\-.]+$")


HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def _colors(c: dict) -> dict:
    """Only real colour codes reach the page (a theme file can not inject markup)."""
    return {k: v for k, v in c.items() if isinstance(v, str) and HEX.match(v)}


def _say(line: str):
    print(f"setup: {line}", flush=True)


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.job = {"busy": "", "progress": 0, "error": "", "result": None, "kind": ""}
        self.found = None          # last style analysis
        self.ready = ""            # theme revision whose previews are built
        self.cards = []
        self.packs = {}
        self.cards_theme = ""
        self.caps = {}
        self.want = False          # previews asked for while another job ran

    # ---------- background work ----------
    def run(self, kind, msg, fn):
        with self.lock:
            if self.job["busy"]:
                raise ValueError("لحظة، فيه شغل ما خلص: " + self.job["busy"])
            self.job = {"busy": msg, "progress": 0, "error": "", "result": None, "kind": kind}

        def work():
            failed = False
            try:
                res = fn()
                with self.lock:
                    self.job.update(busy="", result=res)
            except Exception as e:  # shown on the page
                failed = True
                traceback.print_exc(file=sys.stderr)
                with self.lock:
                    self.job.update(busy="", error=str(e).splitlines()[-1][:300] if str(e) else e.__class__.__name__)
            with self.lock:
                again, self.want = self.want, False
            # a failed preview build is not retried on its own (the error stays on the page); a new request still runs
            if again or (not (failed and kind == "previews") and self.ready != self.revision(profile.load()["theme"])):
                try:
                    self.previews()
                except ValueError:
                    pass
        threading.Thread(target=work, daemon=True).start()

    def progress(self, i, n):
        with self.lock:
            self.job["progress"] = int(i * 100 / max(n, 1))

    @staticmethod
    def revision(theme: str) -> str:
        """Theme name + file time: re-making «my-colors» with new colours counts as new."""
        for d in (profile.THEMES, ROOT / "themes"):
            f = d / f"{theme}.json"
            if f.is_file():
                return f"{theme}@{f.stat().st_mtime_ns}"
        return theme

    def previews(self):
        theme = profile.load()["theme"]
        rev = self.revision(theme)
        if self.ready == rev:
            return
        with self.lock:
            if self.job["busy"]:  # built when the running job ends (see run)
                self.want = True
                return

        def build():
            caps = gallery.caption_previews(theme)
            packs = gallery.pack_clips(theme)
            _, cards = gallery.clips(theme, progress=self.progress)
            gallery.sound_files()
            with self.lock:  # publish together
                self.packs, self.cards, self.caps, self.ready, self.cards_theme = packs, cards, caps, rev, theme
            return "previews"
        self.run("previews", "أجهّز المعاينات بألوانك", build)

    # ---------- what the page shows ----------
    def state(self):
        from .render import load_theme
        d = profile.load()
        themes = []
        for p in sorted((ROOT / "themes").glob("*.json")) + sorted(profile.THEMES.glob("*.json")):
            try:
                t = json.loads(p.read_text(encoding="utf-8"))
                themes.append({"name": p.stem, "label": t.get("label", p.stem), "about": t.get("about", ""),
                               "colors": _colors(t.get("colors", {})), "mine": p.parent == profile.THEMES})
            except ValueError:
                pass
        cur = load_theme(d["theme"])
        cards = []
        ready = self.ready == self.revision(d["theme"])
        if ready:
            for sec, name, desc, clip in self.cards:
                group = {"enter": "enter", "fx": "fx", "exit": "exit", "shape": "shape", "transition": "transition", "person": "person"}.get(sec)
                if sec == "kind" and (name in CAMERA or name in ("behind", "follow-palm", "follow-face")):
                    group = "camera"
                if group:
                    cards.append({"group": group, "name": name, "desc": desc, "clip": f"{d['theme']}/clips/{clip}"})
        with self.lock:
            job = dict(self.job)
        from . import sfx
        return {"profile": d, "themes": themes, "theme": {"name": d["theme"], "colors": _colors(cur.get("colors", {})),
                                                        "label": cur.get("label", d["theme"])},
                "packs": {k: {"label": v["label"], "about": v["about"], "guide": v["guide"],
                              "clip": f"{d['theme']}/packs/{self.packs[k].name}" if ready and k in self.packs else ""}
                          for k, v in profile.PACKS.items()},
                "caption_styles": {k: {"label": v["label"], "about": v["about"],
                                       "img": f"{d['theme']}/captions/{self.caps[k].name}" if ready and k in self.caps else ""}
                                   for k, v in profile.CAPTION_STYLES.items()},
                "cards": cards, "sounds": [{"name": k, "desc": (f.__doc__ or "").strip()} for k, f in sfx.SOUNDS.items()],
                "job": job, "found": self.found, "ready": ready, "rev": self.ready}

    # ---------- actions ----------
    def act(self, name, a):
        d = profile.load()
        if name == "set":
            for k in ("format", "captions", "caption_style", "motion", "broll", "live", "review_page", "safe_zone", "renderer",
                      "cut_moves", "voice_clean"):
                if k in a:
                    profile.set_value(k, a[k], done=False)
                    _say(f"{k} = {a[k]}")
            if "sfx" in a:
                d = profile.load()
                d["sfx"] = None if a["sfx"] is None else max(0.0, min(1.0, float(a["sfx"])))
                profile.save(d)
                _say(f"sfx = {d['sfx']}")
        elif name == "mark":
            profile.mark(a["group"], a["name"], a["how"])
            _say(f"{a['how']} {a['group']} {a['name']}")
        elif name == "theme":
            names = {p.stem for p in list((ROOT / "themes").glob("*.json")) + list(profile.THEMES.glob("*.json"))}
            if a.get("name") not in names or not SAFE.match(a["name"]):
                raise ValueError("ثيم غير معروف")
            profile.set_value("theme", a["name"], done=False)
            _say(f"theme = {a['name']}")
            self.previews()
        elif name == "colors":
            from . import brand
            cols = [c for c in a.get("colors", []) if re.match(r"^#[0-9a-fA-F]{6}$", c or "")]
            if not cols:
                raise ValueError("اختر لون واحد على الأقل")
            brand.make_from_colors(cols, "my-colors", bool(a.get("light")))
            profile.set_value("theme", "my-colors", done=False)
            _say(f"theme = my-colors {cols}")
            self.previews()
        elif name == "logo":
            from . import brand
            m = re.match(r"^data:image/(png|jpe?g|webp);base64,(.+)$", a.get("data", ""), re.S)
            if not m:
                raise ValueError("ارفع صورة PNG أو JPG")
            raw = base64.b64decode(m.group(2))
            if len(raw) > 15 << 20:
                raise ValueError("الصورة كبيرة، أقصى حد 15MB")
            profile.HOME.mkdir(parents=True, exist_ok=True)
            f = profile.HOME / f"logo.{m.group(1).replace('jpeg', 'jpg')}"
            f.write_bytes(raw)
            brand.make(str(f), "my-logo", bool(a.get("light")))
            profile.set_value("theme", "my-logo", done=False)
            _say("theme = my-logo (from the uploaded logo)")
            self.previews()
        elif name == "analyze":
            src = (a.get("src") or "").strip()
            if not src:
                raise ValueError("حط رابط أو مسار فيديو")
            from . import style
            self.found = None

            def go():
                self.found = style.analyze_source(src, log=lambda m: print(f"  {m}", file=sys.stderr))
                _say("analysed " + self.found["notes"])
                return "analyzed"
            self.run("analyze", "أحلل الستايل (أنزّل أول 45 ثانية وأحللها)", go)
        elif name == "adopt":
            if not self.found:
                raise ValueError("حلّل رابط أول")
            from . import style
            cols = [c for c in a.get("colors", self.found.get("colors", [])) if isinstance(c, str) and HEX.match(c)]
            style.adopt(self.found, "my-style", cols, done=False)
            _say(f"style adopted: {self.found['notes']}")
            self.previews()
        elif name == "done":
            d = profile.load()
            d["done"] = True
            profile.save(d)
            _say("DONE\n" + profile.summary())
        elif name == "prepare":
            self.previews()
        else:
            raise ValueError(f"unknown action {name}")
        return self.state()


def handler(sess: Session, key: str):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _ok(self, q):
            return q.get("k", [""])[0] == key or self.headers.get("X-Montaji") == key

        def _send(self, code, body: bytes, ctype="application/json; charset=utf-8", extra=None, cache=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            # preview files have the content hash in their name, so the browser may keep them
            self.send_header("Cache-Control", "private, max-age=86400" if cache else "no-store")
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
                return self._send(200, PAGE.replace("__KEY__", key).encode(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self._send(200, json.dumps(sess.state(), ensure_ascii=False).encode())
            if u.path == "/font.ttf":
                return self._file(ROOT / "assets" / "fonts" / "Tajawal-Bold.ttf")
            parts = [unquote(x) for x in u.path.strip("/").split("/")]
            # /m/<theme>/<clips|packs|captions>/<file>: the theme is in the link, so a switch mid-load can't mix them
            if (len(parts) == 4 and parts[0] == "m" and parts[2] in ("clips", "packs", "captions")
                    and SAFE.match(parts[1]) and SAFE.match(parts[3]) and ".." not in parts[1] + parts[3]):
                return self._file(CACHE / "gallery" / parts[1] / parts[2] / parts[3])
            if len(parts) == 2 and parts[0] == "sound" and SAFE.match(parts[1]):
                return self._file(CACHE / "sounds" / parts[1])
            self._send(404, b"", "text/plain")

        def _file(self, p: Path):
            if not p.is_file():
                return self._send(404, b"", "text/plain")
            size = p.stat().st_size
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                try:
                    a, _, b = rng[6:].split(",")[0].strip().partition("-")
                    if a == "":  # «the last N bytes»
                        a, b = max(0, size - int(b)), size - 1
                    a, b = int(a), (int(b) if b else size - 1)
                    if a >= size or b < a:
                        raise ValueError
                except ValueError:
                    return self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
                b = min(b, size - 1, a + (4 << 20) - 1)
                with open(p, "rb") as f:
                    f.seek(a)
                    body = f.read(b - a + 1)
                return self._send(206, body, ctype, {"Content-Range": f"bytes {a}-{b}/{size}", "Accept-Ranges": "bytes"}, cache=True)
            self._send(200, p.read_bytes(), ctype, {"Accept-Ranges": "bytes"}, cache=True)

        def do_POST(self):
            u = urlparse(self.path)
            if not self._ok(parse_qs(u.query)) or not u.path.startswith("/api/"):
                return self._send(403, b"forbidden", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0) or 0)
            except ValueError:
                n = -1
            if n < 0 or n > 24 << 20:
                return self._send(413, b'{"error":"too big"}')
            try:
                d = json.loads(self.rfile.read(n) or b"{}")
                self._send(200, json.dumps(sess.act(u.path[5:], d), ensure_ascii=False).encode())
            except Exception as e:
                self._send(400, json.dumps({"error": str(e).splitlines()[-1][:300] if str(e) else "خطأ"},
                                           ensure_ascii=False).encode())
    return H


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128   # the effects page asks for ~70 clips at once

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def serve(port=0, open_browser=False):
    from . import media
    if not media._writable(CACHE):
        raise SystemExit("No writable Montaji cache directory. Set MONTAJI_CACHE to a writable directory.")
    sess = Session()
    sess.previews()
    key = secrets.token_urlsafe(9)
    srv = _Server(("127.0.0.1", port), handler(sess, key))
    url = f"http://127.0.0.1:{srv.server_address[1]}/?k={key}"
    print(f"SETUP {url}", flush=True)
    print("(keep this running while the user sets up; each choice prints a `setup:` line, «خلصت» prints `setup: DONE`)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>إعداد مونتاجي</title>
<style>
@font-face{font-family:T;src:url('/font.ttf?k=__KEY__')}
:root{--bg:#0B1220;--card:#131c2e;--card2:#18233a;--line:#22304a;--ink:#E8EEF8;--dim:#8a9bb8;--acc:#FF6B4A;--acc2:#5CE1E6}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 T,system-ui,-apple-system,"Segoe UI",Tahoma,sans-serif;padding-bottom:120px}
header{padding:22px 22px 0;max-width:1100px;margin:auto}
h1{margin:0;font-size:26px}h1 small{font-size:14px;color:var(--dim);font-weight:400;margin-right:8px}
.tabs{display:flex;gap:6px;margin:16px 0 0;border-bottom:1px solid var(--line)}
.tab{all:unset;cursor:pointer;padding:10px 18px;border-radius:12px 12px 0 0;color:var(--dim);font-weight:700}
.tab.on{background:var(--card);color:var(--ink);box-shadow:inset 0 -3px 0 var(--acc)}
main{max-width:1100px;margin:auto;padding:0 22px}
section{display:none}section.on{display:block}
h2{font-size:19px;margin:26px 0 4px}.sub{color:var(--dim);margin:0 0 12px;font-size:14px}
.row{display:flex;gap:12px;flex-wrap:wrap}
.opt{all:unset;cursor:pointer;background:var(--card);border:1.5px solid var(--line);border-radius:16px;padding:14px;min-width:150px;flex:1;display:flex;flex-direction:column;gap:8px;align-items:center;text-align:center;transition:.15s}
.opt:hover{border-color:var(--dim)}.opt.on{border-color:var(--acc);box-shadow:0 0 0 3px #FF6B4A33}
.opt b{font-size:16px}.opt span{color:var(--dim);font-size:13px}
.frame{background:#0d1526;border:2px solid #2d3d5c;border-radius:10px;position:relative;overflow:hidden}
.frame i{position:absolute;left:50%;transform:translateX(-50%);border-radius:4px;display:block}
.note{background:var(--card2);border:1px dashed var(--line);border-radius:12px;padding:10px 14px;color:var(--dim);font-size:14px;margin-top:12px}
.note b{color:var(--ink)}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px;margin-top:12px}
input[type=text]{all:unset;flex:1;min-width:220px;background:#0d1526;border:1px solid var(--line);border-radius:10px;padding:9px 12px;direction:ltr;text-align:left}
input[type=color]{width:52px;height:40px;border:none;background:none;padding:0;cursor:pointer}
.btn{all:unset;cursor:pointer;background:var(--acc);color:#fff;border-radius:10px;padding:8px 16px;font-weight:700}
.btn.ghost{background:transparent;border:1px solid var(--line);color:var(--ink)}
.btn:disabled{opacity:.45;cursor:default}
.sw{display:inline-flex;gap:4px;vertical-align:middle}.sw i{width:22px;height:22px;border-radius:6px;display:inline-block;border:1px solid #ffffff22}
.themes{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px}
.packs{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}
.packs .opt video{width:100%;aspect-ratio:1;border-radius:10px;background:#000}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px}
.fx{background:var(--card);border:1.5px solid var(--line);border-radius:14px;overflow:hidden;display:flex;flex-direction:column}
.fx.fav{border-color:#f5c542}.fx.ban{opacity:.45;border-style:dashed}
.fx video{width:100%;aspect-ratio:1;background:#000;display:block;cursor:pointer}
.fx .nm{font:600 13px ui-monospace,Menlo,monospace;padding:6px 10px 0;direction:ltr;text-align:right}
.fx .ds{color:var(--dim);font-size:12.5px;padding:0 10px}
.fx .bt{display:flex;gap:6px;padding:8px 10px}
.fx .bt button{all:unset;cursor:pointer;flex:1;text-align:center;border:1px solid var(--line);border-radius:8px;padding:3px 0;font-size:13px}
.fx.fav .bt .f{background:#f5c54233;border-color:#f5c542}.fx.ban .bt .x{background:#ff4a4a33;border-color:#ff4a4a}
.snd{display:flex;align-items:center;gap:10px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:8px 12px}
.snd.fav{border-color:#f5c542}.snd.ban{opacity:.45}
.snd .nm{font:600 13px ui-monospace,Menlo,monospace;direction:ltr;min-width:70px}.snd .ds{color:var(--dim);font-size:13px;flex:1}
.snd button{all:unset;cursor:pointer;border:1px solid var(--line);border-radius:8px;padding:3px 9px}
.dock{position:fixed;inset:auto 0 0 0;background:#0B1220ee;backdrop-filter:blur(12px);border-top:1px solid var(--line);padding:12px 22px}
.dock .in{max-width:1100px;margin:auto;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
#status{color:var(--acc2);flex:1;font-size:14px}
.bar{height:6px;background:var(--line);border-radius:6px;overflow:hidden;width:160px}.bar i{display:block;height:100%;background:var(--acc2);width:0}
.found{white-space:pre-wrap}
.chip{all:unset;cursor:pointer;display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);border-radius:999px;padding:3px 10px 3px 4px;margin:4px}
.chip i{width:20px;height:20px;border-radius:50%}.chip.off{opacity:.35;text-decoration:line-through}
label.tg{display:flex;gap:8px;align-items:center;cursor:pointer}
input[type=range]{width:260px;accent-color:var(--acc)}
</style></head><body>
<header><h1>إعداد مونتاجي <small>تختاره مرة وحدة، وترجع تعدّله وقت ما تبي</small></h1>
<p class="sub" style="margin:4px 0 0">ترجع لهالصفحة وقت ما تبي: قول للمساعد «افتح إعدادات مونتاجي»، أو اضغط مرتين على اختصار «إعداد مونتاجي» على سطح المكتب.</p>
<div class="tabs"><button class="tab on" data-t="base">الأساس</button><button class="tab" data-t="style">الستايل والحركات</button><button class="tab" data-t="fx">صفحة التأثيرات</button></div></header>
<main>
<section id="base" class="on">
 <h2>خذ ستايلك جاهز</h2><p class="sub">أسرع طريقة: مونتاجي ياخذ ألوانك وستايلك من فيديو لك أو من شعارك. هذي اختيارية، وإذا تركتها تقدر تختار بعدين، أو تختار من الألوان والثيمات في تبويب «الستايل والحركات».</p>
 <div class="card"><b>من فيديو سابق أو رابط قناتك</b><p class="sub">رابط قناتك في يوتيوب أو تيك توك، أو فيديو عاجبك ستايله، أو فيديو قديم لك (مسار ملف على جهازك).
  يحلل الألوان وسرعة القص وكمية النص ومكانه، ويقترح عليك ستايل. ما ينسخ تصميم أحد. إنستقرام أحياناً يطلب تسجيل دخول.</p>
  <div class="row"><input type="text" id="src" placeholder="https://www.youtube.com/@channel   أو   /Users/me/video.mp4"><button class="btn" id="analyze">حلّل</button></div>
  <div id="found"></div></div>
 <div class="card"><b>أو ارفع شعارك من جهازك</b><p class="sub">ارفع الشعار ويطلع الألوان منه.</p>
  <div class="row" style="align-items:center"><input type="file" id="logo" accept="image/png,image/jpeg,image/webp"><button class="btn" id="uselogo">اعتمد الشعار</button></div></div>
 <h2>الشكل الأساسي</h2><p class="sub">مونتاجي يمشي عليه كل مرة بدون ما يسألك. وإذا تبي غيره لفيديو معيّن، قوله بالكلام: «سوّه يوتيوب».</p>
 <div class="row" id="formats"></div>
 <div class="note">مونتاجي يسوي بعد:
  <b>شورتات من فيديو طويل</b> ·
  <b>تسجيل شاشة مع زوم تلقائي</b> ·
  <b>حلقة بودكاست بكاميرا وحدة</b> (فيديو يوتيوب كامل وشورتات منها).
  <br>بودكاست بأكثر من كاميرا ما يدعمه للحين.</div>
 <h2>الكابشن</h2><p class="sub">النص اللي يطلع تحت مع الكلام: متى يطلع؟</p>
 <div class="row" id="captions"></div>
 <h2>شكل الكابشن</h2><p class="sub">بألوانك. والكلمة اللي تنقال تتلوّن.</p>
 <div class="packs" id="capstyles"></div>
 <h2>المؤثرات الصوتية</h2><p class="sub">مستوى أصوات الحركات (هبّة، نقرة، ضربة…). صوتك أنت ما يتأثر.</p>
 <div class="card"><label class="tg"><input type="checkbox" id="sfxauto"> حسب باقة الحركات</label>
 <div class="row" style="align-items:center;margin-top:8px"><input type="range" id="sfx" min="0" max="100" step="5"><b id="sfxv"></b></div></div>
 <h2>التايم لاين الحي وصفحة المراجعة</h2><p class="sub">التايم لاين: تشوف المونتاج وهو يتغيّر على خط زمني. وقت ما مونتاجي يشتغل تشوف بس، ولما يخلص تقدر تحرّك العناصر وتحذفها وترجّع المقصوص.</p>
 <div class="card"><div class="row" style="align-items:center;gap:10px"><b>التايم لاين الحي</b><select id="live"><option value="ask">اسألني قبل ما تفتحه</option><option value="auto">افتحه لحاله مع كل فيديو</option><option value="never">لا تعرضه</option></select></div>
 <div class="row" style="align-items:center;gap:10px;margin-top:10px"><b>رسم العناوين والأشكال والكابشن</b><select id="renderer"><option value="auto">بالمتصفح لو موجود (أنعم وأوضح)</option><option value="web">بالمتصفح دائماً</option><option value="classic">الطريقة الكلاسيكية (أسرع)</option></select></div>
 <div class="row" style="align-items:center;gap:10px;margin-top:10px"><b>صفحة المراجعة بعد نسخة المراجعة</b><select id="review_page"><option value="ask">اسألني</option><option value="auto">افتحها لحالها</option><option value="never">لا تعرضها</option></select></div>
 <label class="tg" style="margin-top:10px"><input type="checkbox" id="safezone"> المنطقة الآمنة: أبعد العناوين والكابشن عن أزرار انستقرام وتيك توك (للريل الطولي)</label></div>
 <h2>القصّات والصوت</h2>
 <div class="card"><div class="row" style="align-items:center;gap:10px"><b>حركة على القصّات</b><select id="cut_moves"><option value="auto">تقريب بالتناوب وانتقالات حسب باقة الحركات</option><option value="off">قص عادي بدون حركة</option></select></div>
 <div class="row" style="align-items:center;gap:10px;margin-top:10px"><b>تنظيف صوتك</b><select id="voice_clean"><option value="light">خفيف (يحافظ على طبيعة الصوت)</option><option value="strong">قوي (مكان فيه زحمة أو مكيف)</option><option value="off">بدون تنظيف</option></select></div></div>
 <h2>لقطات B-roll</h2>
 <div class="card"><label class="tg"><input type="checkbox" id="broll"> بعد ما يقص السكتات، يسألني إذا عندي لقطات B-roll ويحطها على الكلام المناسب</label></div>
</section>

<section id="style">
 <h2>ألوانك الحالية</h2><div class="card" id="cur"></div>
 <h2>اختر ستايلك</h2><p class="sub">ما أخذت ستايلك من فيديو أو شعار في أول صفحة «الأساس»؟ اختر ألوانك هنا أو ثيم جاهز. بعد أي اختيار، كل المعاينات تتحدّث بألوانك.</p>
 <div class="card"><b>1. اختر ألوانك بنفسك</b><p class="sub">اللون الأول الأساسي، والثاني للكلمة اللي تنقال في الكابشن.</p>
  <div class="row" style="align-items:center"><input type="color" id="c1" value="#FF6B4A"><input type="color" id="c2" value="#5CE1E6">
  <label class="tg"><input type="checkbox" id="light"> خلفيات فاتحة</label><button class="btn" id="usecolors">اعتمد الألوان</button></div></div>
 <div class="card"><b>2. ثيم جاهز</b><div class="themes" id="themes" style="margin-top:10px"></div></div>
 <h2>طريقة الحركات</h2><p class="sub">كيف تدخل العناوين وتطلع، وقوة الأصوات. تقدر بعدها تختار حركات معيّنة من صفحة التأثيرات.</p>
 <div class="packs" id="packs"></div>
</section>

<section id="fx">
 <p class="sub" style="margin-top:18px">⭐ يعني «أحبها»: المونتاج يستخدمها أكثر. 🚫 يعني «لا تستخدمها أبداً». اضغط على أي معاينة عشان تسمع صوتها.</p>
 <div id="fxbody"></div>
</section>
</main>
<div class="dock"><div class="in"><span id="status"></span><div class="bar" id="bar" hidden><i></i></div><button class="btn" id="done">خلصت ✓</button></div></div>
<script>
const K="__KEY__";let S=null,poll=null;const OFF=new Set();const $=id=>document.getElementById(id);
const FORMATS=[["reel","ريل عمودي","انستقرام، تيك توك، شورتس",[54,96]],["youtube","يوتيوب عريض","فيديو يوتيوب كامل",[120,68]]];
const CAPS=[["auto","يختفي إذا طلع عنوان","الأساسي، والأنظف",1,1],["always","مع العناوين طول الوقت","للي يتابعون بدون صوت",1,0],["off","بدون كابشن","عناوين ورسومات بس",0,1]];
const GROUPS=[["enter","دخول النص"],["fx","تأثير وهو ظاهر"],["exit","خروج النص"],["shape","الأشكال"],["camera","حركات الكاميرا"],["transition","انتقالات لقطات B-roll"],["person","تأثيرات على الشخص (تحتاج قص الخلفية)"]];
async function api(p,d){
  const r=await fetch("/api/"+p+"?k="+K,{method:d?"POST":"GET",headers:{"Content-Type":"application/json","X-Montaji":K},body:d?JSON.stringify(d):undefined});
  const j=await r.json();if(!r.ok){$("status").textContent="⚠ "+(j.error||"خطأ");return null}
  const was=S?S.ready+"|"+S.rev:null;S=j;draw(was!==S.ready+"|"+S.rev||!document.querySelector("#packs .opt"));return j}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function sw(c){return `<span class="sw">${["accent","accent2","ink","text"].map(k=>c[k]?`<i style="background:${c[k]}"></i>`:"").join("")}</span>`}
function draw(full){
  const P=S.profile;
  $("formats").innerHTML=FORMATS.map(([k,t,s,[w,h]])=>`<button class="opt ${P.format===k?"on":""}" data-f="${k}"><div class="frame" style="width:${w}px;height:${h}px"></div><b>${t}</b><span>${s}</span></button>`).join("");
  $("captions").innerHTML=CAPS.map(([k,t,s,cap,hide])=>`<button class="opt ${P.captions===k?"on":""}" data-c="${k}"><div class="frame" style="width:64px;height:112px"><i style="top:18px;width:44px;height:12px;background:${S.theme.colors.accent||"#f64"}"></i>${cap?`<i style="bottom:22px;width:40px;height:8px;background:#fff;${hide&&k==="auto"?"opacity:.25":""}"></i>`:""}</div><b>${t}</b><span>${s}</span></button>`).join("");
  $("capstyles").innerHTML=Object.entries(S.caption_styles).map(([k,c])=>`<button class="opt ${P.caption_style===k?"on":""}" data-cs="${k}">${c.img?`<img src="/m/${c.img}?k=${K}" style="width:100%;aspect-ratio:1;border-radius:10px;object-fit:cover">`:`<div class="frame" style="width:100%;aspect-ratio:1"></div>`}<b>${c.label}</b><span>${esc(c.about)}</span></button>`).join("");
  $("sfxauto").checked=P.sfx===null;$("sfx").disabled=P.sfx===null;
  const v=P.sfx===null?(({calm:.25,lively:.45,bold:.6,minimal:0})[P.motion]):P.sfx;$("sfx").value=Math.round(v*100);$("sfxv").textContent=v?Math.round(v*100)+"%":"بدون";
  $("broll").checked=P.broll!=="never";$("live").value=P.live||"ask";$("review_page").value=P.review_page||"ask";$("renderer").value=P.renderer||"auto";$("safezone").checked=(P.safe_zone||"on")!=="off";$("cut_moves").value=P.cut_moves||"auto";$("voice_clean").value=P.voice_clean||"light";
  $("cur").innerHTML=`${sw(S.theme.colors)} <b style="margin-right:8px">${esc(S.theme.label)}</b>`+(P.style&&P.style.notes?`<p class="sub" style="margin:8px 0 0">${esc(P.style.notes)}</p>`:"");
  $("themes").innerHTML=S.themes.map(t=>`<button class="opt ${P.theme===t.name?"on":""}" data-th="${esc(t.name)}">${sw(t.colors)}<b>${esc(t.label)}</b><span>${esc(t.about||"")}${t.mine?" · من صنعك":""}</span></button>`).join("");
  if(full){
    $("packs").innerHTML=Object.entries(S.packs).map(([k,p])=>`<button class="opt ${P.motion===k?"on":""}" data-p="${k}">${p.clip?`<video src="/m/${p.clip}?k=${K}" muted loop playsinline autoplay></video>`:`<div class="frame" style="width:100%;aspect-ratio:1"></div>`}<b>${p.label}</b><span>${esc(p.about)}</span></button>`).join("");
    drawFx();
  }else{document.querySelectorAll("[data-p]").forEach(b=>b.classList.toggle("on",b.dataset.p===P.motion));markFx()}
  const F=S.found;
  $("found").innerHTML=F?`<div class="card" style="background:var(--card2)"><b>اللي لقيته</b><p class="found">${esc(F.notes)}</p>
    <div>${(F.colors||[]).filter(c=>/^#[0-9a-fA-F]{6}$/.test(c)).map(c=>`<button class="chip ${OFF.has(c)?"off":""}" data-chip="${c}"><i style="background:${c}"></i>${c}</button>`).join("")}</div>
    <div class="row" style="margin-top:10px"><button class="btn" id="adopt">اعتمد هذا الستايل</button><span class="sub">اضغط لون عشان تشيله قبل ما تعتمد</span></div></div>`:"";
  if(F){const a=$("adopt");a.onclick=()=>api("adopt",{colors:[...document.querySelectorAll("[data-chip]:not(.off)")].map(x=>x.dataset.chip)});
    document.querySelectorAll("[data-chip]").forEach(c=>c.onclick=()=>{OFF.has(c.dataset.chip)?OFF.delete(c.dataset.chip):OFF.add(c.dataset.chip);c.classList.toggle("off")});}
  const J=S.job;$("bar").hidden=!J.busy;$("bar").firstElementChild.style.width=J.progress+"%";
  $("status").textContent=J.busy?J.busy+"…":J.error?"⚠ "+J.error:(P.done?"محفوظ ✓ كل تغيير ينحفظ لحاله":"كل تغيير ينحفظ لحاله. إذا خلصت اضغط «خلصت»");
  document.querySelectorAll("#analyze,#usecolors,#uselogo,#adopt").forEach(b=>b.disabled=!!J.busy);
  if(J.busy&&!poll)poll=setInterval(()=>api("state"),900);
  if(!J.busy&&poll){clearInterval(poll);poll=null;api("state").then(()=>draw(true))}
}
function state(g,n){const P=S.profile;return P.banned[g]&&P.banned[g].includes(n)?"ban":P.favorite[g]&&P.favorite[g].includes(n)?"fav":""}
function drawFx(){
  if(!S.ready){$("fxbody").innerHTML=`<p class="sub">أجهّز المعاينات بألوانك…</p>`;return}
  let h="";for(const [g,t] of GROUPS){const cs=S.cards.filter(c=>c.group===g);if(!cs.length)continue;
    h+=`<h2>${t}</h2><div class="grid">`+cs.map(c=>`<div class="fx ${state(g,c.name)}" data-g="${g}" data-n="${esc(c.name)}"><video src="/m/${c.clip}?k=${K}" muted loop playsinline preload="none"></video><span class="nm">${esc(c.name)}</span><span class="ds">${esc(c.desc)}</span><div class="bt"><button class="f">⭐</button><button class="x">🚫</button></div></div>`).join("")+`</div>`}
  h+=`<h2>الأصوات</h2><div class="grid" style="grid-template-columns:repeat(auto-fill,minmax(300px,1fr))">`+S.sounds.map(s=>`<div class="snd ${state("sound",s.name)}" data-g="sound" data-n="${s.name}"><button class="pl">▶</button><span class="nm">${s.name}</span><span class="ds">${esc(s.desc)}</span><button class="f">⭐</button><button class="x">🚫</button></div>`).join("")+`</div>`;
  $("fxbody").innerHTML=h;
  const io=new IntersectionObserver(es=>es.forEach(e=>e.isIntersecting?e.target.play().catch(()=>{}):e.target.pause()),{rootMargin:"100px"});
  document.querySelectorAll("#fxbody video").forEach(v=>{io.observe(v);v.onclick=()=>{document.querySelectorAll("#fxbody video").forEach(x=>x.muted=true);v.muted=false;v.currentTime=0;v.play()}});
  document.querySelectorAll("#fxbody [data-g]").forEach(el=>{const g=el.dataset.g,n=el.dataset.n;
    el.querySelector(".f").onclick=()=>api("mark",{group:g,name:n,how:state(g,n)==="fav"?"clear":"favorite"});
    el.querySelector(".x").onclick=()=>api("mark",{group:g,name:n,how:state(g,n)==="ban"?"clear":"banned"});
    const pl=el.querySelector(".pl");if(pl)pl.onclick=()=>new Audio(`/sound/${n}.wav?k=${K}`).play()});
}
function markFx(){document.querySelectorAll("#fxbody [data-g]").forEach(el=>{const s=state(el.dataset.g,el.dataset.n);el.classList.toggle("fav",s==="fav");el.classList.toggle("ban",s==="ban")})}
document.addEventListener("click",e=>{const b=e.target.closest("button");if(!b)return;
  if(b.dataset.cs)api("set",{caption_style:b.dataset.cs});else if(b.dataset.f)api("set",{format:b.dataset.f});else if(b.dataset.c)api("set",{captions:b.dataset.c});
  else if(b.dataset.p)api("set",{motion:b.dataset.p});else if(b.dataset.th)api("theme",{name:b.dataset.th});
  else if(b.dataset.t){document.querySelectorAll(".tab").forEach(x=>x.classList.toggle("on",x===b));document.querySelectorAll("section").forEach(s=>s.classList.toggle("on",s.id===b.dataset.t))}});
{const h=location.hash.slice(1);const t=document.querySelector(`.tab[data-t="${h}"]`);if(t)t.click()}  // /#fx opens a tab directly
$("sfxauto").onchange=e=>api("set",{sfx:e.target.checked?null:Number($("sfx").value)/100});
$("sfx").onchange=e=>api("set",{sfx:Number(e.target.value)/100});
$("broll").onchange=e=>api("set",{broll:e.target.checked?"ask":"never"});
$("live").onchange=e=>api("set",{live:e.target.value});$("review_page").onchange=e=>api("set",{review_page:e.target.value});$("renderer").onchange=e=>api("set",{renderer:e.target.value});$("safezone").onchange=e=>api("set",{safe_zone:e.target.checked?"on":"off"});$("cut_moves").onchange=e=>api("set",{cut_moves:e.target.value});$("voice_clean").onchange=e=>api("set",{voice_clean:e.target.value});
$("usecolors").onclick=()=>api("colors",{colors:[$("c1").value,$("c2").value],light:$("light").checked});
$("uselogo").onclick=()=>{const f=$("logo").files[0];if(!f){$("status").textContent="⚠ اختر صورة أول";return}
  const r=new FileReader();r.onload=()=>api("logo",{data:r.result,light:$("light").checked});r.readAsDataURL(f)};
$("analyze").onclick=()=>{OFF.clear();api("analyze",{src:$("src").value})};
$("done").onclick=async()=>{if(await api("done",{}))$("status").textContent="تمام ✓ انحفظ. ارجع للمحادثة وقول «خلصت». تقدر ترجع هنا وقت ما تبي: montaji setup"};
api("state");
</script></body></html>"""
