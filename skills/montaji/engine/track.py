"""Follow a hand or a face: an element (or a camera move) that sticks to it.

Plan: {"follow": "palm" | "face", "hand": "high|left|right", "anchor": ..., "offset": [x, y], "lost": "fade|hold", "smooth": 0..1}

The detector runs only over the seconds that need it, on the same frames the render uses (before the camera), and the
raw result is cached in <work>/.track. Gaps are filled by interpolation, the path is smoothed in both directions (no
shake, no lag), and the camera's own move is applied on top so the element stays on the hand when the picture zooms.
"""
from __future__ import annotations
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import matte

ROOT = Path(__file__).resolve().parent
CACHE_VER = "1"
DET_W = 720          # frames are looked at this wide: fast, and plenty for a hand or a face
GAP = 0.4            # seconds: a shorter hole in the detection is bridged by interpolation
FADE = 0.25          # seconds: how long an element takes to disappear / appear when the target is lost
ANCHORS = {"palm": ("center", "above"), "face": ("above", "cheek", "center", "below")}
HANDS = ("high", "left", "right")


# ---------- the helper ----------
def _bin() -> Path | None:
    if sys.platform != "darwin":
        return None
    src = ROOT / "track.swift"
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    dirs = [matte.BIN, Path(tempfile.gettempdir()) / "montaji-bin"]
    for d in dirs:
        if (d / f"montaji-track-{tag}").exists():
            return d / f"montaji-track-{tag}"
    import shutil
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None
    for d in dirs:
        exe = _build(src, d / f"montaji-track-{tag}", swiftc)
        if exe is not None:
            return exe
    return None


def _build(src: Path, exe: Path, swiftc: str) -> Path | None:
    import os
    try:
        exe.parent.mkdir(parents=True, exist_ok=True)
        tmp = exe.with_name(exe.name + f".tmp{os.getpid()}")
        mc = Path(tempfile.gettempdir()) / "montaji-swift-cache"
        r = subprocess.run([swiftc, "-O", "-module-cache-path", str(mc), str(src), "-o", str(tmp)], capture_output=True, text=True,
                           timeout=300, env={**os.environ, "CLANG_MODULE_CACHE_PATH": str(mc)})
        if r.returncode != 0 or not tmp.exists():
            print(f"track: could not build the macOS tracking helper ({(r.stderr or '').strip().splitlines()[-1:]})", file=sys.stderr)
            tmp.unlink(missing_ok=True)
            return None
        os.replace(tmp, exe)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"track: could not build the macOS tracking helper in {exe.parent} ({e})", file=sys.stderr)
        return None
    for old in exe.parent.glob("montaji-track-*"):
        if old != exe and ".tmp" not in old.name:
            try:
                old.unlink()
            except OSError:
                pass
    return exe


def _engine(kind: str) -> str:
    if kind == "hand" or _bin() is not None:
        return "vision-" + hashlib.sha256((ROOT / "track.swift").read_bytes()).hexdigest()[:10]
    return "yunet"


def available(kind: str) -> bool:
    if kind == "hand":
        return _bin() is not None
    return _bin() is not None or (ROOT.parent / "assets" / "models" / "face_yunet.onnx").exists()


# ---------- detection ----------
def _detect(frames, kind: str, W: int, H: int, n: int, dec_stdout):
    """Yield one list of detections per frame (each a tuple of floats), from the helper or from YuNet."""
    exe = _bin()
    if exe is not None:
        p = subprocess.Popen([str(exe), str(W), str(H), kind], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            for _ in range(n):
                buf = dec_stdout.read(W * H * 3)
                if len(buf) < W * H * 3:
                    return
                p.stdin.write(buf)
                p.stdin.flush()
                ln = p.stdout.readline().decode().split()
                if not ln:
                    raise RuntimeError("the tracking helper stopped")
                if ln[0] == "E":
                    yield None
                    continue
                c, v = int(ln[0]), [float(x) for x in ln[1:]]
                k = 6
                yield [tuple(v[i * k:(i + 1) * k]) for i in range(c)]
        finally:
            try:
                p.stdin.close()
                p.wait(5)
            except Exception:
                p.kill()
        return
    model = ROOT.parent / "assets" / "models" / "face_yunet.onnx"  # no Mac helper: faces only, with the face finder the guard uses
    det = cv2.FaceDetectorYN.create(str(model), "", (W, H), 0.7)
    for _ in range(n):
        buf = dec_stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            return
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)[..., ::-1].copy()
        _, faces = det.detect(img)
        out = []
        for f in (faces if faces is not None else []):
            x, y, w, h = f[:4]
            out.append((float(f[14]), (x + w / 2) / W, (y + h / 2) / H, w / W, h / H, 0.0))
        yield out


def raw(work: Path, src: str, vf: str, kind: str, a: float, b: float, fps: float, size: tuple[int, int]) -> list:
    """Detections for every frame of [a, b): a list (per frame) of tuples, or None for an unreadable frame. Cached."""
    W, H = size
    dw = DET_W // 2 * 2
    dh = max(2, int(round(dw * H / W / 2)) * 2)
    st = Path(src).stat()
    key = hashlib.sha256(json.dumps([CACHE_VER, kind, _engine(kind), str(Path(src).resolve()), st.st_size, st.st_mtime_ns, vf,
                                     round(a, 4), round(b, 4), fps, dw, dh]).encode()).hexdigest()[:20]
    d = work / ".track"
    f = d / f"{kind}-{key}.json"
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        pass
    n = max(1, int(round((b - a) * fps)) + 1)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{a:.4f}", "-i", src, "-t", f"{b - a + 1 / fps:.4f}", "-vf",
                            f"{vf},scale={dw}:{dh}", "-r", f"{fps:g}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    out = []
    try:
        for r in _detect(None, kind, dw, dh, n, dec.stdout):
            out.append(r)
    finally:
        dec.stdout.close()
        dec.wait()
    out += [None] * (n - len(out))
    if any(r is None for r in out) and sum(r is None for r in out) > n * 0.5:
        raise RuntimeError("the tracking helper could not read the video")
    try:
        d.mkdir(exist_ok=True)
        tmp = f.with_suffix(f".tmp{__import__('os').getpid()}")
        tmp.write_text(json.dumps(out))
        tmp.replace(f)
    except OSError:
        pass  # a folder we cannot write into (a sandbox): tracking still works, only without the cache
    return out


# ---------- choosing and smoothing ----------
def _pick(dets, kind: str, hand: str, prev):
    """One detection (x, y, size, angle, w, h) from the frame's list, or None."""
    if not dets:
        return None
    cand = []
    for d in dets:
        if kind == "hand":
            chir, conf, x, y, size, ang = d
            if conf < 0.35:
                continue
            cand.append((x, y, size, ang, 0.0, 0.0))
        else:
            conf, x, y, w, h, roll = d
            if conf < 0.5:
                continue
            cand.append((x, y, w, roll, w, h))
    if not cand:
        return None
    if prev is not None:
        near = min(cand, key=lambda c: (c[0] - prev[0]) ** 2 + (c[1] - prev[1]) ** 2)
        if (near[0] - prev[0]) ** 2 + (near[1] - prev[1]) ** 2 < 0.25 ** 2:
            return near  # keep following the same one
    if kind == "face":
        return max(cand, key=lambda c: c[4] * c[5])
    if hand == "left":
        return min(cand, key=lambda c: c[0])
    if hand == "right":
        return max(cand, key=lambda c: c[0])
    return min(cand, key=lambda c: c[1])  # high: the one highest in the frame


def _one_euro(v: np.ndarray, fps: float, fcmin: float, beta: float) -> np.ndarray:
    out = v.copy()
    xh, dxh = v[0].copy(), np.zeros(v.shape[1])
    a = lambda fc: 1 / (1 + 1 / (2 * np.pi * fc / fps))
    for i in range(1, len(v)):
        dx = (v[i] - xh) * fps
        dxh = dxh + a(1.0) * (dx - dxh)
        fc = fcmin + beta * np.abs(dxh)
        k = 1 / (1 + 1 / (2 * np.pi * fc / fps))
        xh = xh + k * (v[i] - xh)
        out[i] = xh
    return out


def smooth_path(v: np.ndarray, fps: float, amount: float) -> np.ndarray:
    """v: (n, k) values in pixels-ish units. Forward and backward One-Euro passes averaged: no lag, no jitter."""
    if len(v) < 3 or amount <= 0:
        return v
    fcmin = 4.0 - 3.4 * min(1.0, amount)   # Hz: lower = smoother
    beta = 0.012
    f = _one_euro(v, fps, fcmin, beta)
    b = _one_euro(f[::-1], fps, fcmin, beta)[::-1]
    return (f + b) / 2


class Track:
    """The followed point over the seconds [t0, t1]: at(t) -> (x, y, size, angle, w, h, alpha) or None before it starts."""

    def __init__(self, t0, fps, arr, alpha):
        self.t0, self.fps, self.arr, self.alpha = t0, fps, arr, alpha

    def at(self, t: float):
        k = int(round((t - self.t0) * self.fps))
        if not (0 <= k < len(self.arr)):
            return None
        a = float(self.alpha[k])
        if a <= 0:
            return None
        x, y, s, ang, w, h = self.arr[k]
        return float(x), float(y), float(s), float(ang), float(w), float(h), a


def build(dets: list, kind: str, hand: str, t0: float, fps: float, W: int, H: int, lost="fade", smooth=0.5) -> Track | None:
    n = len(dets)
    pts, prev = [], None
    for d in dets:
        p = _pick(d, kind, hand, prev)
        pts.append(p)
        if p is not None:
            prev = p
    ok = np.array([p is not None for p in pts])
    if not ok.any():
        return None
    arr = np.zeros((n, 6))
    idx = np.flatnonzero(ok)
    for j in range(6):
        vals = np.array([pts[i][j] for i in idx], float)
        if j == 3:  # angles wrap at 180: unwrap before filling holes
            vals = np.degrees(np.unwrap(np.radians(vals)))
        arr[:, j] = np.interp(np.arange(n), idx, vals)
    arr[:, 0] *= W
    arr[:, 1] *= H
    # which frames count as "followed": the detected ones plus short holes between them
    gap = max(1, int(round(GAP * fps)))
    follow = ok.copy()
    i = 0
    while i < n:
        if ok[i]:
            i += 1
            continue
        j = i
        while j < n and not ok[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= gap:
            follow[i:j] = True
        i = j
    # smooth each followed run on its own
    sm = arr.copy()
    i = 0
    while i < n:
        if not follow[i]:
            i += 1
            continue
        j = i
        while j < n and follow[j]:
            j += 1
        sm[i:j, :2] = smooth_path(arr[i:j, :2], fps, smooth)
        sm[i:j, 2:] = smooth_path(arr[i:j, 2:], fps, min(1.0, smooth + 0.2))
        i = j
    sm[:, 0] /= W
    sm[:, 1] /= H
    alpha = np.zeros(n)
    fr = max(1, int(round(FADE * fps)))
    last = None
    for k in range(n):
        if follow[k]:
            last = k
            alpha[k] = 1.0
            sm_k = sm[k]
        elif last is not None and lost == "hold":
            sm[k] = sm[last]
            alpha[k] = 1.0
        elif last is not None:
            sm[k] = sm[last]
            alpha[k] = max(0.0, 1 - (k - last) / fr)
    if lost != "hold":  # fade in before the target appears
        nxt = None
        for k in range(n - 1, -1, -1):
            if follow[k]:
                nxt = k
            elif nxt is not None and not (alpha[k] > 0):
                sm[k] = sm[nxt]
                alpha[k] = max(0.0, 1 - (nxt - k) / fr)
    return Track(t0, fps, sm, alpha)


# ---------- the camera in between ----------
def through_camera(camera_m, cam: list, t: float, x: float, y: float, aspect: float):
    """Where the point (x, y) (fractions, before the camera moves) ends up after the camera at time t."""
    cam = [c for c in cam if c.get("kind") not in ("flash", "glitch", "dip", "slices", "leak", "burst")]  # looks, not movement
    if not any(c["t0"] <= t <= c["t1"] for c in cam):
        return x, y
    w = 240
    h = max(2, int(round(w / aspect)))
    g = np.zeros((h, w, 3), np.uint8)
    g[..., 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    g[..., 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    out, _ = camera_m(g, t, cam, None)
    d = (out[..., 0] / 255.0 - x) ** 2 + (out[..., 1] / 255.0 - y) ** 2
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    return (j + 0.5) / w, (i + 0.5) / h


def anchor_point(tr, kind: str, anchor: str, offset, W: int, H: int, side=1.0):
    """Where the element's centre goes, from the followed (x, y, size, angle, w, h)."""
    x, y, s, ang, fw, fh = tr
    ox, oy = (offset or [0, 0])[:2]
    if kind == "hand":
        if anchor == "above":
            r = np.radians(ang)  # the direction the fingers point on screen
            return x + np.cos(r) * s * 1.0 + ox, y + np.sin(r) * s * 1.0 * W / H + oy
        return x + ox, y + oy
    if anchor == "above":
        return x + ox, y - fh * 0.95 + oy
    if anchor == "below":
        return x + ox, y + fh * 1.0 + oy
    if anchor == "cheek":
        return x + side * fw * 0.95 + ox, y + fh * 0.1 + oy
    return x + ox, y + oy


# ---------- used by the render ----------
def item_follow(item: dict) -> dict | None:
    """The follow settings of a plan item, checked; None when the item does not follow."""
    f = item.get("follow")
    if f in (None, False):
        return None
    if f not in ("palm", "face"):
        raise ValueError("follow: palm | face")
    hand = item.get("hand", "high")
    if hand not in HANDS:
        raise ValueError(f"hand: {' | '.join(HANDS)}")
    anchor = item.get("anchor", ANCHORS[f][0])
    if anchor not in ANCHORS[f]:
        raise ValueError(f"anchor for follow {f}: {' | '.join(ANCHORS[f])}")
    lost = item.get("lost", "fade")
    if lost not in ("fade", "hold"):
        raise ValueError("lost: fade | hold")
    off = item.get("offset", [0, 0])
    if not (isinstance(off, (list, tuple)) and len(off) == 2 and all(isinstance(v, (int, float)) and abs(v) <= 2 for v in off)):
        raise ValueError("offset: [x, y] as fractions of the frame, like [0, -0.05]")
    sm = item.get("smooth", 0.5)
    if isinstance(sm, bool) or not isinstance(sm, (int, float)) or not 0 <= sm <= 1:
        raise ValueError("smooth: a number from 0 to 1")
    return {"kind": "hand" if f == "palm" else "face", "hand": hand, "anchor": anchor, "lost": lost, "offset": list(off), "smooth": float(sm)}


def prepare(targets: list, work: Path, src: str, vf: str, fps: float, W: int, H: int, t_lo: float, t_hi: float, log=print) -> None:
    """targets: layers and camera dicts that have .follow / ["follow"]. Sets .trk on each (None = stay where it is)."""
    for tg in targets:
        fo = tg["follow"] if isinstance(tg, dict) else tg.follow
        t0, t1 = (tg["t0"], tg["t1"]) if isinstance(tg, dict) else (tg.t0, tg.t1)
        a, b = max(t0 - 0.1, t_lo), min(t1 + 0.1, t_hi)
        trk, hide = None, False
        if b > a:
            if not available(fo["kind"]):
                why = ("hand tracking needs a Mac with the Xcode command line tools (xcode-select --install)" if fo["kind"] == "hand"
                       else "no face finder found")
                log(f"track: «{_name(tg)}» stays where it is: {why}")
            else:
                try:
                    dets = raw(work, src, vf, fo["kind"], a, b, fps, (W, H))
                    trk = build(dets, fo["kind"], fo["hand"], a, fps, W, H, fo["lost"], fo["smooth"])
                    hide = trk is None and fo["lost"] == "fade"
                    if trk is None:
                        log(f"track: no {'hand' if fo['kind'] == 'hand' else 'face'} found for «{_name(tg)}» between {a:.1f}s and {b:.1f}s: it stays hidden"
                            if fo["lost"] == "fade" else f"track: no {fo['kind']} found for «{_name(tg)}»: it stays where it is")
                except Exception as e:
                    log(f"track: «{_name(tg)}» stays where it is ({e})")
        if isinstance(tg, dict):
            tg["_trk"] = trk
        else:
            tg.trk = trk
            tg._fa = 0.0 if (trk is not None or hide) else 1.0


def _name(tg) -> str:
    if isinstance(tg, dict):
        return str(tg.get("kind"))
    return str(getattr(tg, "text", None) or getattr(tg, "name", None) or tg.kind)[:30]


def update(layers: list, cam: list, camera_m, t: float, W: int, H: int) -> None:
    """Move every following element to where its target is at time t (called once per frame, before drawing)."""
    for c in cam:  # a camera move that follows the face: zoom around it
        trk = c.get("_trk")
        if trk is not None and c["t0"] <= t <= c["t1"]:
            r = trk.at(t)
            if r is not None:
                x, y = anchor_point(r[:6], "face", "center", c["follow"]["offset"], W, H)
                c["cx"], c["cy"] = min(max(x, 0.05), 0.95), min(max(y, 0.05), 0.95)
    for lay in layers:
        trk = getattr(lay, "trk", None)
        if trk is None:
            continue
        r = trk.at(t)
        if r is None:
            lay._fa = 0.0
            continue
        fo = lay.follow
        if not hasattr(lay, "_side"):
            lay._side = 1.0 if r[0] < 0.5 else -1.0  # the cheek side is picked once, never flips
        x, y = anchor_point(r[:6], fo["kind"], fo["anchor"], fo["offset"], W, H, lay._side)
        x, y = through_camera(camera_m, cam, t, min(max(x, -0.5), 1.5), min(max(y, -0.5), 1.5), W / H)
        sp = getattr(lay, "sp", None)  # keep the whole element inside the picture (its settled size, with room for a scale-up)
        ew, eh = getattr(sp, "w", 0), getattr(sp, "h", 0)
        if not ew:  # shapes have no sprite: their size is in the item
            ew = float(getattr(lay, "size", 0) or 0)
            eh = ew * float(getattr(lay, "aspect", 1) or 1)
        mx = min(0.5, (ew * 0.6 + 4) / W)
        my = min(0.5, (eh * 0.6 + 4) / H)
        lay.x, lay.y = min(max(x, mx), 1 - mx), min(max(y, my), 1 - my)
        lay._fa = r[6]
