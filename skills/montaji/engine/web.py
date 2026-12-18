"""The browser engine: any HTML/CSS/JS animation (or a Remotion scene) as a layer over the video.

Chrome (or Edge/Chromium/Brave) already on the machine draws the page frame by frame; nothing to install.
We talk to it over the DevTools protocol with a tiny websocket client from the standard library.

A page item in plan.json:
  {"kind": "html", "src": "glass-card", "text": "...", "on": "word", "for": 3}
  src: a name from the skill's web/ folder, or a path to your own .html file
  The page gets: the theme colours and fonts as CSS variables (--accent, --font-title, ...), every font
  of the skill under its file name, and window.MONTAJI = {text, vars, dur, fps, W, H, theme}.
  Time: if the page defines window.seek(t) (t = seconds since the item appeared) we call it for every
  frame; otherwise every CSS animation / transition / Web Animation is paused and set to t.
  data-glass on an element: the video behind it is really blurred (frosted glass).

Safety: the page is served from a private 127.0.0.1 server that only hands out the page's own folder,
the skill's fonts and the skill's web/ folder; every other host is unreachable from the page.

A Remotion item:
  {"kind": "remotion", "project": "~/my-remotion", "comp": "Intro", "props": {...}, "on": "word", "for": 3}
  needs Node and the project's own installed Remotion (montaji never downloads it).
"""
from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "web"
FONTS = ROOT / "assets" / "fonts"
CACHE_VER = "5"

_cfg = {"work": None, "fps": 30}


def configure(work=None, fps=30):
    _cfg["work"], _cfg["fps"] = (Path(work) if work else None), float(fps or 30)


def cache_dir() -> Path:
    if _cfg["work"]:
        return _cfg["work"] / ".web_cache"
    from . import media
    return media.CACHE / "web"


class Missing(Exception):
    """Chrome / Node is not on this machine: the item is skipped with a note, the rest renders."""


# ---------- find a browser ----------
def find_chrome() -> str | None:
    env = os.environ.get("CHROME_PATH")
    if env and Path(env).exists():
        return env
    la, pf, p86 = os.environ.get("LOCALAPPDATA", ""), os.environ.get("ProgramFiles", "C:/Program Files"), os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")
    cands = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
             "/Applications/Chromium.app/Contents/MacOS/Chromium",
             "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
             "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
             f"{pf}/Google/Chrome/Application/chrome.exe", f"{p86}/Google/Chrome/Application/chrome.exe",
             f"{la}/Google/Chrome/Application/chrome.exe",
             f"{pf}/Microsoft/Edge/Application/msedge.exe", f"{p86}/Microsoft/Edge/Application/msedge.exe"]
    for c in cands:
        if c and Path(c).exists():
            return c
    for n in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"):
        p = shutil.which(n)
        if p:
            return p
    return None


class _WS:
    def __init__(self, url: str):
        assert url.startswith("ws://")
        hostport, path = url[5:].split("/", 1)
        host, port = hostport.split(":")
        self.s = socket.create_connection((host, int(port)), timeout=60)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            c = self.s.recv(1024)
            if not c:
                raise ConnectionError("the browser closed the connection")
            head += c
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError("the browser refused the connection")
        self.buf = head.split(b"\r\n\r\n", 1)[1]

    def send(self, text: str):
        data = text.encode()
        n = len(data)
        hdr = bytes([0x81])
        if n < 126:
            hdr += bytes([0x80 | n])
        elif n < 65536:
            hdr += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            hdr += bytes([0x80 | 127]) + struct.pack(">Q", n)
        mask = os.urandom(4)
        body = bytes(b ^ mask[i % 4] for i, b in enumerate(data)) if n < 4096 else \
            (np.frombuffer(data, np.uint8) ^ np.resize(np.frombuffer(mask, np.uint8), n)).tobytes()
        self.s.sendall(hdr + mask + body)

    def _read(self, n):
        while len(self.buf) < n:
            c = self.s.recv(max(65536, n - len(self.buf)))
            if not c:
                raise ConnectionError("the browser closed the connection")
            self.buf += c
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self) -> str:
        parts = []
        while True:
            b0, b1 = self._read(2)
            op, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            if b1 & 0x80:
                mask = self._read(4)
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(self._read(n)))
            else:
                data = self._read(n)
            if op == 0x8:
                raise ConnectionError("the browser closed the connection")
            if op == 0x9:  # ping
                continue
            parts.append(data)
            if b0 & 0x80:
                return b"".join(parts).decode("utf-8", "replace")

    def close(self):
        try:
            self.s.close()
        except OSError:
            pass


# ---------- a private file server: the page sees only what it may see ----------
class _Files:
    """127.0.0.1, random port and a random path prefix; serves only files inside the allowed folders."""
    def __init__(self, roots: dict[str, Path]):
        self.roots = {k: v.resolve() for k, v in roots.items()}
        self.key = secrets.token_hex(8)
        me = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                p = urllib.parse.unquote(urllib.parse.urlparse(self.path).path).lstrip("/").split("/")
                f = None
                if len(p) >= 3 and p[0] == me.key and p[1] in me.roots:
                    root = me.roots[p[1]]
                    c = (root / "/".join(p[2:])).resolve()
                    if (c == root or root in c.parents) and c.is_file():
                        f = c
                if f is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                import mimetypes
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}/{self.key}"

    def url(self, root: str, rel: str = "") -> str:
        return f"{self.base}/{root}/{urllib.parse.quote(rel)}"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


# ---------- the browser ----------
class Browser:
    def __init__(self, W: int, H: int, online=False):
        """online: a normal browser that can open websites (capture.py only; drawing pages never is)."""
        exe = find_chrome()
        if not exe:
            raise Missing("Chrome / Edge / Chromium not found (set CHROME_PATH)")
        self.W, self.H, self.proc, self.ws, self.n = W, H, None, None, 0
        self.allow = None  # the only URL prefix the page may load (set per page)
        self.dir = tempfile.mkdtemp(prefix="montaji-web-")
        try:
            # every host except our own 127.0.0.1 file server is unreachable from the page
            rules = "MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"
            kw = {"start_new_session": True} if os.name != "nt" else {"creationflags": 0x00000200}
            self.proc = subprocess.Popen([exe, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self.dir}",
                                          "--no-first-run", "--no-default-browser-check", "--hide-scrollbars", "--mute-audio",
                                          *([] if online else ["--force-device-scale-factor=1", f"--host-resolver-rules={rules}"]),
                                          "--disable-background-networking", "--disable-sync", "--disable-extensions",
                                          "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                                          f"--window-size={W},{H}", "about:blank"],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
            port_file = Path(self.dir) / "DevToolsActivePort"
            end = time.time() + 30
            while not port_file.exists() or not port_file.read_text().strip():
                if time.time() > end or self.proc.poll() is not None:
                    raise Missing("the browser did not start")
                time.sleep(0.1)
            port = int(port_file.read_text().split()[0])
            url = None
            while url is None and time.time() < end:
                try:
                    for t in json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=3).read()):
                        if t.get("type") == "page":
                            url = t["webSocketDebuggerUrl"]
                            break
                except OSError:
                    pass
                if url is None:
                    time.sleep(0.1)
            if url is None:
                raise Missing("the browser did not open a page")
            self.ws = _WS(url)
            self.call("Page.enable")
            self.call("Runtime.enable")
            self.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)
            self.call("Emulation.setDefaultBackgroundColorOverride", color={"r": 0, "g": 0, "b": 0, "a": 0})
            if not online:
                self.call("Fetch.enable", patterns=[{"urlPattern": "*"}])  # every request waits for our yes / no
        except BaseException:
            self.close()
            raise

    def call(self, method, **params):
        self.n += 1
        my = self.n
        self.ws.send(json.dumps({"id": my, "method": method, "params": params}))
        while True:
            m = json.loads(self.ws.recv())
            if m.get("method") == "Fetch.requestPaused":
                self._gate(m["params"])
                continue
            if m.get("id") == my:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error'].get('message')}")
                return m.get("result", {})

    def _gate(self, p):
        """Let a request through only when it goes to this page's own private file server."""
        url = p.get("request", {}).get("url", "")
        self.n += 1
        if self.allow and url.startswith(self.allow):
            msg = {"id": self.n, "method": "Fetch.continueRequest", "params": {"requestId": p["requestId"]}}
        else:
            msg = {"id": self.n, "method": "Fetch.failRequest", "params": {"requestId": p["requestId"], "errorReason": "BlockedByClient"}}
        self.ws.send(json.dumps(msg))  # its answer is skipped by call(): nobody waits for that id

    def js(self, expr, wait=True):
        r = self.call("Runtime.evaluate", expression=expr, awaitPromise=wait, returnByValue=True)
        if r.get("exceptionDetails"):
            d = r["exceptionDetails"]
            raise RuntimeError("page error: " + str(d.get("exception", {}).get("description") or d.get("text"))[:300])
        return r.get("result", {}).get("value")

    def open(self, url: str):
        nav = self.call("Page.navigate", url=url)
        if nav.get("errorText"):
            raise RuntimeError(f"could not open the page: {nav['errorText']}")
        end = time.time() + 20
        while time.time() < end:
            try:
                if self.js("document.readyState") == "complete":
                    break
            except RuntimeError:
                pass
            time.sleep(0.05)
        else:
            raise TimeoutError("the page did not finish loading in 20 s")
        self.js("document.fonts.ready.then(()=>true)")

    def shot_png(self, clip=None) -> bytes:
        kw = {"clip": dict(clip, scale=1)} if clip else {}
        return base64.b64decode(self.call("Page.captureScreenshot", format="png", fromSurface=True, **kw)["data"])

    def close(self):
        if self.ws is not None:
            self.ws.close()
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                if os.name != "nt":
                    os.killpg(p.pid, signal.SIGTERM)  # the whole tree (renderer, gpu helpers)
                else:
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                p.wait(5)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    if os.name != "nt":
                        os.killpg(p.pid, signal.SIGKILL)
                    else:
                        p.kill()
                    p.wait(5)
                except Exception:
                    pass
        shutil.rmtree(self.dir, ignore_errors=True)


GLASS_CSS = ("html.mtj-glass *{visibility:hidden!important}"
             "html.mtj-glass [data-glass]{visibility:visible!important;background:#fff!important;border-color:transparent!important;"
             "box-shadow:none!important;color:transparent!important;text-shadow:none!important;backdrop-filter:none!important}"
             "html.mtj-glass [data-glass] *{visibility:hidden!important}")

FONT_JS = """(async (name) => {
  await document.fonts.ready;
  const fam = s => String(s).replace(/["']/g, '').trim();
  return [...document.fonts].some(f => fam(f.family) === name && f.status === 'loaded');
})(%s)"""

SEEK_JS = """(async (t) => {
  if (typeof window.seek === 'function') { await window.seek(t); }
  else { for (const a of document.getAnimations()) { a.pause(); a.currentTime = t * 1000; } }
  return !!document.querySelector('[data-glass]');  // the screenshot itself paints a fresh frame
})(%s)"""


# one browser for the whole render (starting Chrome for every title costs a second or two each)
_shared: dict = {}


def _browser(W, H) -> "Browser":
    key = (W, H, threading.get_ident())  # one per worker thread: titles are drawn side by side
    b = _shared.get(key)
    if b is not None and b.proc is not None and b.proc.poll() is None:
        return b
    b = Browser(W, H)
    _shared[key] = b
    return b


def close_all():
    for k, b in list(_shared.items()):
        b.close()
        _shared.pop(k, None)


import atexit  # noqa: E402
atexit.register(close_all)

# what the page draws at time t, without taking a picture: lets us photograph only that part
BOUNDS_JS = """(async (ts) => {
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  const seek = async (t) => {
    if (typeof window.seek === 'function') { await window.seek(t); }
    else { for (const a of document.getAnimations()) { a.pause(); a.currentTime = t * 1000; } }
  };
  for (const t of ts) {
    await seek(t);
    for (const el of document.body.querySelectorAll('*')) {
      const r = el.getBoundingClientRect();
      if (r.width < 1 || r.height < 1) continue;
      const cs = getComputedStyle(el);
      if (cs.visibility === 'hidden' || cs.display === 'none') continue;
      x0 = Math.min(x0, r.left); y0 = Math.min(y0, r.top); x1 = Math.max(x1, r.right); y1 = Math.max(y1, r.bottom);
    }
  }
  return [x0, y0, x1, y1];
})(%s)"""


# ---------- pages ----------
def resolve_src(src: str, work: Path | None = None) -> Path:
    p = Path(str(src)).expanduser()
    for c in ([p] if p.is_absolute() else []) + ([work / p] if work else []) + [LIB / p, LIB / f"{src}.html", LIB / src / "index.html"]:
        if c.exists() and c.is_file():
            return c
    raise FileNotFoundError(f"web page not found: {src}  (montaji web lists the built-in ones)")


def library() -> list[dict]:
    out = []
    for f in sorted(LIB.glob("*.html")):
        if f.name.startswith("_"):
            continue  # pages the engine itself uses
        txt = f.read_text(encoding="utf-8")
        about = ""
        if "<!--" in txt:
            about = txt.split("<!--", 1)[1].split("-->", 1)[0].strip().splitlines()[0]
            if about.startswith(f.stem + ":"):
                about = about[len(f.stem) + 1:].strip()
        out.append({"name": f.stem, "about": about})
    return out


def _js_json(x) -> str:
    """JSON that is safe inside <script>: no '</script>' or '<!--' can close it early."""
    return json.dumps(x, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _css_val(v) -> str:
    return str(v).replace("<", "").replace(";", "").replace("}", "").replace("{", "")


def _head(theme: dict, data: dict, files: _Files) -> str:
    faces = "".join(f"@font-face{{font-family:'{f.stem}';src:url('{files.url('fonts', f.name)}')}}" for f in sorted(FONTS.glob("*.ttf")))
    c, fo = theme.get("colors", {}), theme.get("fonts", {})
    vars_ = {f"--{k}": _css_val(v) for k, v in c.items()}
    vars_.update({f"--font-{k}": f"'{_css_val(v)}'" for k, v in fo.items()})
    vars_.update({f"--{k}": _css_val(v) for k, v in (data.get("vars") or {}).items() if isinstance(v, (str, int, float)) and str(k).replace("-", "").replace("_", "").isalnum()})
    cw, ch = data.get("canvas") or (data["W"], data["H"])
    vars_.update({"--W": f"{data['W']}px", "--H": f"{data['H']}px", "--CW": f"{cw}px", "--CH": f"{ch}px",
                  "--u": f"{min(data['W'], data['H']) / 1080:.4f}"})
    css = ":root{" + ";".join(f"{k}:{v}" for k, v in vars_.items()) + "}"
    base = "html,body{margin:0;background:transparent!important;width:var(--CW);height:var(--CH);overflow:hidden}"
    # the page may load and connect only to its own private server (no other site, no other local port)
    csp = ("default-src 'self' data: blob:; script-src 'self' 'unsafe-inline' 'unsafe-eval' data: blob:; "
           "style-src 'self' 'unsafe-inline' data:; connect-src 'self'; form-action 'none'")
    return (f"<meta http-equiv='Content-Security-Policy' content=\"{csp}\">"
            f"<meta charset='utf-8'><base href='{files.url('page')}'><style>{faces}{css}{base}</style>"
            f"<script>window.MONTAJI={_js_json(data)};</script>")


def _inject(html: str, head: str) -> str:
    """Put our setup right inside the real <head ...> (any attributes; comments and scripts skipped),
    or right after <html ...>/<!doctype> when the page has no head: never before the doctype."""
    from html.parser import HTMLParser
    starts = [0] + [i + 1 for i, ch in enumerate(html) if ch == "\n"]  # HTMLParser counts lines by \n only
    found = {}

    class P(HTMLParser):
        text_tag = None  # inside <title>/<textarea> a "<head>" is only text

        def handle_endtag(self, tag):
            if tag == self.text_tag:
                self.text_tag = None

        def _end(self):
            line, col = self.getpos()
            return starts[line - 1] + col + len(self.get_starttag_text() or "")

        def handle_starttag(self, tag, attrs):
            if self.text_tag is not None:
                return
            if tag in ("title", "textarea"):
                self.text_tag = tag
                return
            if tag in ("head", "html") and tag not in found:
                found[tag] = self._end()

        def handle_decl(self, decl):
            if "doctype" not in found and decl.lower().startswith("doctype"):
                line, col = self.getpos()
                found["doctype"] = html.index(">", starts[line - 1] + col) + 1

    try:
        P(convert_charrefs=True).feed(html)
    except Exception:
        pass
    if "head" in found:
        k = found["head"]
        return html[:k] + head + html[k:]
    for t in ("html", "doctype"):
        if t in found:
            k = found[t]
            return html[:k] + "<head>" + head + "</head>" + html[k:]
    return "<!doctype html><html><head>" + head + "</head><body>" + html + "</body></html>"


def _sha_tree(folder: Path, limit=200) -> list:
    """(relative path, sha256) of the files a page can load, so an edited picture or CSS draws again."""
    out = []
    for p in sorted(folder.rglob("*"))[:limit * 4]:
        if p.is_file() and ".web_cache" not in p.parts and "node_modules" not in p.parts and p.stat().st_size < 64 << 20:
            out.append((str(p.relative_to(folder)), hashlib.sha256(p.read_bytes()).hexdigest()[:16]))
            if len(out) >= limit:
                break
    return out


_FONT_SIG = None


def _fonts_sig():
    global _FONT_SIG
    if _FONT_SIG is None:
        _FONT_SIG = _sha_tree(FONTS)
    return _FONT_SIG


def _key(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, ensure_ascii=False, default=str).encode())
    return h.hexdigest()[:20]


# ---------- the frame store: one folder per page + timing, published in one rename ----------
def _bbox(a: np.ndarray):
    ys, xs = np.nonzero(a > 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(ys) else None


def _grow(b, c):
    if c is None:
        return b
    if b is None:
        return c
    return (min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3]))


_thread_locks: dict = {}
_thread_locks_guard = threading.Lock()


class _key_lock:
    """Lock one cache key across threads and processes (a lock file next to it)."""
    def __init__(self, final: Path):
        self.path = final.with_name(f".{final.name}.lock")
        with _thread_locks_guard:
            self.tl = _thread_locks.setdefault(str(self.path), threading.Lock())

    def __enter__(self):
        self.tl.acquire()
        self.f = None
        try:
            import fcntl
            self.f = open(self.path, "a+")
            fcntl.flock(self.f, fcntl.LOCK_EX)
        except ImportError:  # Windows: threads are still kept apart
            pass
        except OSError:
            pass
        return self

    def __exit__(self, *a):
        if self.f is not None:
            try:
                import fcntl
                fcntl.flock(self.f, fcntl.LOCK_UN)
            except (ImportError, OSError):
                pass
            self.f.close()
        self.tl.release()


class _Writer:
    """Frames arrive one by one (as PNG bytes or raw BGRA); only small PNGs stay in memory.
    finish() crops them to what was drawn and writes frames.npy (+ glass.npy) straight to disk."""
    def __init__(self, final: Path):
        self.final = final
        final.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix=".part-", dir=str(final.parent)))
        self.pngs, self.masks, self.boxes, self.size = [], [], [], None
        self.off = (0, 0)  # where the pictures sit in the full frame (a clipped capture)

    def add(self, png: bytes | None = None, bgra: np.ndarray | None = None, mask_png: bytes | None = None):
        if bgra is None:
            bgra = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        else:
            png = cv2.imencode(".png", bgra)[1].tobytes()
        if bgra.ndim == 3 and bgra.shape[2] == 3:
            bgra = cv2.cvtColor(bgra, cv2.COLOR_BGR2BGRA)
            png = cv2.imencode(".png", bgra)[1].tobytes()
        self.size = bgra.shape[:2]
        b = _bbox(bgra[..., 3])
        if mask_png is not None:
            m = cv2.imdecode(np.frombuffer(mask_png, np.uint8), cv2.IMREAD_UNCHANGED)
            m = m[..., 3] if m.ndim == 3 and m.shape[2] == 4 else np.zeros(self.size, np.uint8)
            b = _grow(b, _bbox(m))
            self.masks.append(cv2.imencode(".png", m)[1].tobytes())
        self.pngs.append(png)
        self.boxes.append(b)

    def finish(self):
        n = len(self.pngs)
        if n == 0:
            shutil.rmtree(self.tmp, ignore_errors=True)
            raise RuntimeError("the page drew no frames")
        box = None
        for b in self.boxes:
            box = _grow(box, b)
        box = box or (0, 0, 1, 1)
        x0, y0, x1, y1 = box
        arr = np.lib.format.open_memmap(self.tmp / "frames.npy", "w+", np.uint8, (n, y1 - y0, x1 - x0, 4))
        for i, p in enumerate(self.pngs):
            arr[i] = cv2.imdecode(np.frombuffer(p, np.uint8), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
        arr.flush()
        del arr
        ox, oy = self.off
        info = {"crop": (x0 + ox, y0 + oy, x1 + ox, y1 + oy), "boxes": [None if b is None else (b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy) for b in self.boxes], "n": n}
        if self.masks:
            g = np.lib.format.open_memmap(self.tmp / "glass.npy", "w+", np.uint8, (n, y1 - y0, x1 - x0))
            for i, p in enumerate(self.masks):
                g[i] = cv2.imdecode(np.frombuffer(p, np.uint8), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
            g.flush()
            del g
            info["glass"] = True
        (self.tmp / "box.json").write_text(json.dumps(info))
        with _key_lock(self.final):  # one publisher per key at a time: a sound folder is never taken for broken
            existing = _load(self.final)
            if existing is not None:  # another render published the same key first: use that one
                shutil.rmtree(self.tmp, ignore_errors=True)
                return existing
            if self.final.exists():  # a broken leftover: move it aside (and delete it)
                junk = self.final.with_name(f".broken-{self.final.name}-{secrets.token_hex(4)}")
                try:
                    os.replace(self.final, junk)
                    shutil.rmtree(junk, ignore_errors=True)
                except OSError:
                    pass
            try:
                os.replace(self.tmp, self.final)  # published whole, or not at all
            except OSError:
                pass
            got = _load(self.final)
        if got is None:
            shutil.rmtree(self.tmp, ignore_errors=True)
            raise RuntimeError(f"could not save the drawn frames in {self.final.parent}")
        return got

    def abort(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def _load(d: Path):
    try:
        b = json.loads((d / "box.json").read_text())
        frames = np.load(d / "frames.npy", mmap_mode="r")
        if b.get("glass"):
            b["glass"] = np.load(d / "glass.npy", mmap_mode="r")
        return frames, b
    except (OSError, ValueError, KeyError):
        return None


def html_frames(src, theme: dict, data: dict, n: int, fps: float, W: int, H: int, log=None, times=None):
    """Frames 0..n-1 of the page (BGRA uint8, cropped) and {"crop", "boxes", "glass"}.
    times: the page time of each frame (default k / fps). data["canvas"] = (CW, CH): a page bigger than the
    video, so a title that grows past the edge (slam) is not cut before it is moved to its place."""
    times = [round(float(x), 6) for x in times] if times is not None else [k / fps for k in range(n)]
    n = len(times)
    CW, CH = data.get("canvas") or (W, H)
    f = Path(src) if isinstance(src, Path) else resolve_src(src, _cfg["work"])
    d = cache_dir() / _key("html", CACHE_VER, str(f.resolve()), hashlib.sha256(f.read_bytes()).hexdigest(), _sha_tree(f.parent),
                           _fonts_sig(), theme.get("colors"), theme.get("fonts"), data, times, fps, W, H, CW, CH)
    got = _load(d)
    if got:
        return got
    t_start = time.time()
    tmp_page = Path(tempfile.mkdtemp(prefix="montaji-page-"))
    files = _Files({"page": f.parent, "fonts": FONTS, "lib": LIB, "gen": tmp_page})
    w = _Writer(d)
    b = None
    try:
        html = f.read_text(encoding="utf-8")
        html = _inject(html, _head(theme, data, files))
        (tmp_page / "index.html").write_text(html, encoding="utf-8")
        b = _browser(CW, CH)
        b.allow = files.base + "/"
        b.open(files.url("gen", "index.html"))
        if data.get("font") and not b.js(FONT_JS % json.dumps(data["font"])):
            raise RuntimeError(f"font did not load in the browser: {data['font']}")
        clip = None
        if data.get("clip"):  # engine pages: photograph only where the page draws (plus room for blur and glow)
            r = b.js(BOUNDS_JS % json.dumps(times))
            if r and r[2] > r[0]:
                m = 140 * min(W, H) / 1080
                if r[0] - m < 0 or r[1] - m < 0 or r[2] + m > CW or r[3] + m > CH:  # part would be cut before it is moved
                    raise RuntimeError("title capture exceeds canvas")
                x0, y0 = max(0, int(r[0] - m)), max(0, int(r[1] - m))
                x1, y1 = min(CW, int(r[2] + m) + 1), min(CH, int(r[3] + m) + 1)
                if (x1 - x0) * (y1 - y0) < CW * CH * 0.8:
                    clip = {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}
                    w.off = (x0, y0)
        b.js(f"(()=>{{const s=document.createElement('style');s.textContent={json.dumps(GLASS_CSS)};document.head.appendChild(s);return true}})()")
        any_glass = False
        for k in range(n):
            glass = b.js(SEEK_JS % json.dumps(times[k]))
            png = b.shot_png(clip)
            mask = None
            if glass or any_glass:  # a second picture with only the glass panels, painted white: where the video behind gets blurred
                any_glass = True
                b.js("document.documentElement.classList.add('mtj-glass');true")
                mask = b.shot_png(clip)
                b.js("document.documentElement.classList.remove('mtj-glass');true")
            w.add(png=png, mask_png=mask if any_glass else None)
            if any_glass and len(w.masks) < len(w.pngs):  # glass appeared late: earlier frames get an empty mask
                empty = cv2.imencode(".png", np.zeros((clip["height"], clip["width"]) if clip else (CH, CW), np.uint8))[1].tobytes()
                w.masks[:0] = [empty] * (len(w.pngs) - len(w.masks))
        out = w.finish()
    except BaseException:
        w.abort()
        raise
    finally:
        if b is not None:
            try:
                b.call("Page.navigate", url="about:blank")
            except Exception:
                b.close()
                _shared.pop((CW, CH, threading.get_ident()), None)
        files.close()
        shutil.rmtree(tmp_page, ignore_errors=True)
    if log:
        log(f"web: drew «{src}» {n} frames{' + glass' if out[1].get('glass') is not None else ''} in {time.time() - t_start:.1f}s")
    return out


def _remotion_cli(proj: Path) -> list[str]:
    """The project's own Remotion CLI (never an npx download)."""
    for c in ("remotion.cmd", "remotion") if os.name == "nt" else ("remotion",):
        p = proj / "node_modules" / ".bin" / c
        if p.exists():
            return [str(p)]
    js = proj / "node_modules" / "@remotion" / "cli" / "remotion-cli.js"
    node = shutil.which("node")
    if js.exists() and node:
        return [node, str(js)]
    raise Missing(f"Remotion is not installed in {proj} (run npm install there first)")


def remotion_frames(project: str, comp: str, props: dict, n: int, fps: float, W: int, H: int, log=None):
    """Render a Remotion composition with transparency and fit it in the frame."""
    proj = Path(project).expanduser().resolve()
    if not (proj / "package.json").exists():
        raise FileNotFoundError(f"not a Remotion project (no package.json): {proj}")
    cli = _remotion_cli(proj)
    sig = _sha_tree(proj, limit=400) + [("lock", hashlib.sha256((proj / n_).read_bytes()).hexdigest()[:16])
                                        for n_ in ("package-lock.json", "pnpm-lock.yaml", "yarn.lock", "bun.lockb") if (proj / n_).exists()]
    d = cache_dir() / _key("remotion", CACHE_VER, str(proj), sig, comp, props, n, fps, W, H)
    got = _load(d)
    if got:
        return got
    t_start = time.time()
    work = Path(tempfile.mkdtemp(prefix="montaji-remotion-"))
    w = _Writer(d)
    try:
        mov = work / "out.mov"
        r = subprocess.run(cli + ["render", comp, str(mov), "--codec=prores", "--prores-profile=4444",
                                  "--pixel-format=yuva444p10le", "--image-format=png", f"--props={json.dumps(props or {}, ensure_ascii=False)}"],
                           cwd=str(proj), capture_output=True, text=True)
        if r.returncode != 0 or not mov.exists():
            msg = (r.stderr or r.stdout or "").strip().splitlines()
            raise RuntimeError("remotion render failed" + (": " + msg[-1][:300] if msg else ""))
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(mov), "-vf",
                              f"fps={fps},scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0x00000000,format=bgra",
                              "-frames:v", str(n), "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        size = W * H * 4
        while True:
            buf = p.stdout.read(size)
            if not buf or len(buf) < size:
                break
            w.add(bgra=np.frombuffer(buf, np.uint8).reshape(H, W, 4))
        err = p.stderr.read().decode("utf-8", "replace").strip()
        if p.wait() != 0 or not w.pngs:
            raise RuntimeError("could not read the Remotion video" + (": " + err.splitlines()[-1][:200] if err else ""))
        out = w.finish()
    except BaseException:
        w.abort()
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if log:
        log(f"web: rendered Remotion «{comp}» {len(out[0])} frames in {time.time() - t_start:.1f}s")
    return out
