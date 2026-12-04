"""Screen recordings that read on a phone: the view zooms toward where things
happen (the cursor, a click, typing) and zooms back out for big changes.

No cursor data is needed: activity is found from what changes between frames.
Used two ways:
  - a plan item {"kind": "screen", "src": "rec.mov", ...} over the talking head
  - plan "autozoom": true when the main video itself is a screen recording
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import media

VERSION = 1      # bump when the tracking changes, so old cached paths are not reused
SAMPLE_FPS = 10
SW = 480  # analysis width


def track(path: str, zmax=2.2, lead=0.3, hold=2.2) -> dict:
    """Smoothed camera path {t, cx, cy, z} (cx, cy in 0..1 of the recording). Cached."""
    key = f"screen-v{VERSION}-{media.file_hash(path)}-{zmax}-{lead}-{hold}-{SAMPLE_FPS}-{SW}.json"
    cf = media.CACHE / key
    if cf.exists():
        try:
            return _np(json.loads(cf.read_text(encoding="utf-8")))
        except (ValueError, KeyError):
            cf.unlink(missing_ok=True)
    info = media.probe(path)
    sh = int(round(SW * info["h"] / info["w"] / 2) * 2)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={SAMPLE_FPS},scale={SW}:{sh},format=gray",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    n = SW * sh
    prev, targets, i = None, [], 0
    cur = (0.5, 0.5, 1.0)
    last_act = -99.0
    kern = np.ones((3, 3), np.uint8)
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        f = np.frombuffer(buf, np.uint8).reshape(sh, SW)
        t = i / SAMPLE_FPS
        i += 1
        if prev is None:
            prev = f
            targets.append((t, *cur))
            continue
        m = (cv2.absdiff(f, prev) > 14).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kern)
        prev = f
        frac = m.mean()
        if frac > 0.20:                       # page change / scroll: show everything
            cur, last_act = (0.5, 0.5, 1.0), t
        elif m.sum() > 6:
            ys, xs = np.nonzero(m)
            x0, x1 = np.percentile(xs, [3, 97]) / SW
            y0, y1 = np.percentile(ys, [3, 97]) / sh
            bw, bh = max(x1 - x0, 0.16), max(y1 - y0, 0.16)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            z = float(np.clip(0.5 / max(bw, bh), 1.0, zmax))
            ocx, ocy, oz = cur
            half = 0.5 / oz * 0.6                # inner 60% of the current view
            inside = abs(cx - ocx) < half and abs(cy - ocy) < half and oz > 1.05
            cur = (ocx, ocy, min(oz, z)) if inside else (cx, cy, z)  # dead zone: no jitter
            last_act = t
        elif t - last_act > hold:            # nothing happening for a while: ease back out
            cur = (0.5, 0.5, 1.0)
        targets.append((t, *cur))
    p.stdout.close()
    if p.wait() != 0:
        raise RuntimeError(f"could not read the screen recording: {path}")
    if not targets:
        return _np({"t": [0.0], "cx": [0.5], "cy": [0.5], "z": [1.0]})
    # step targets (moved earlier by `lead` so the zoom arrives before the action) -> smooth path
    tt = np.array([x[0] for x in targets]) - lead
    grid = np.arange(0, tt[-1] + lead + 0.02, 0.02)
    idx = np.clip(np.searchsorted(tt, grid, side="right") - 1, 0, len(targets) - 1)
    tg = np.array([targets[k][1:] for k in idx])
    out = np.zeros_like(tg)
    s = tg[0].copy()
    a_c, a_z = 1 - np.exp(-0.02 / 0.32), 1 - np.exp(-0.02 / 0.45)
    for k in range(len(grid)):
        s[:2] += (tg[k, :2] - s[:2]) * a_c
        s[2] += (tg[k, 2] - s[2]) * a_z
        out[k] = s
    res = {"t": grid.round(3).tolist(), "cx": out[:, 0].round(4).tolist(),
           "cy": out[:, 1].round(4).tolist(), "z": out[:, 2].round(4).tolist()}
    tmp = cf.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res), encoding="utf-8")
    os.replace(tmp, cf)  # never a half-written cache
    return _np(res)


def _np(tr: dict) -> dict:
    return {k: np.asarray(tr[k], np.float64) for k in ("t", "cx", "cy", "z")}


def at(tr: dict, t: float) -> tuple[float, float, float]:
    """Camera at time t: the path is on a fixed 0.02 s grid, so look it up directly."""
    n = len(tr["t"])
    u = min(max(t / 0.02, 0.0), n - 1.0)
    i = min(int(u), n - 2) if n > 1 else 0
    f = u - i if n > 1 else 0.0
    return tuple(float(tr[k][i] + (tr[k][min(i + 1, n - 1)] - tr[k][i]) * f) for k in ("cx", "cy", "z"))


def view(img: np.ndarray, cx: float, cy: float, z: float, ow: int, oh: int) -> np.ndarray:
    """Crop the recording around (cx, cy) at zoom z and size it to fill ow x oh."""
    h, w = img.shape[:2]
    A = ow / oh
    if w / h > A:
        bh, bw = h, h * A
    else:
        bw, bh = w, w / A
    vw, vh = min(bw / max(z, 1.0), w), min(bh / max(z, 1.0), h)
    x0 = float(np.clip(cx * w - vw / 2, 0, w - vw))
    y0 = float(np.clip(cy * h - vh / 2, 0, h - vh))
    sx, sy = ow / vw, oh / vh
    if sx < 1:  # shrinking: a real area resize keeps small text readable (warpAffine aliases)
        xi, yi = int(x0), int(y0)
        crop = img[yi:yi + max(1, int(round(vh))), xi:xi + max(1, int(round(vw)))]
        return cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_AREA)
    M = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]], np.float32)
    return cv2.warpAffine(img, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Reader:
    """Sequential frame reader with a time -> frame lookup (one seek, then forward reads)."""

    IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".tif", ".tiff"}

    def __init__(self, path: str):
        self.still = None
        if Path(path).suffix.lower() in self.IMAGES:  # a photo: one frame forever
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"cannot read image: {path}")
            self.still = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.size, self.count, self.fps = (img.shape[1], img.shape[0]), 1, 30
            self.cap = None
            return
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.pos = None
        self.img = None
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if not self.size[0]:
            raise ValueError(f"cannot read video: {path}")
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def get(self, t: float):
        if self.still is not None:
            return self.still
        k = max(0, int(t * self.fps))
        if self.count:
            k = min(k, self.count - 1)  # past the end: hold the last frame
        if self.pos is None or k < self.pos or k > self.pos + int(self.fps * 2):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            self.pos = k - 1
            self.img = None
        while self.pos < k:
            ok, img = self.cap.read()
            if not ok:
                break
            self.pos += 1
            self.img = img
        return None if self.img is None else cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)

    def close(self):
        if self.cap is not None:
            self.cap.release()


def compose(img: np.ndarray, cx: float, cy: float, z: float, W: int, H: int, fit="auto") -> np.ndarray:
    """The zoomed recording as a full W x H frame. When the shapes differ a lot (a wide
    screen in a reel), the whole width stays visible over a blurred copy instead of a
    crop that loses both sides."""
    h, w = img.shape[:2]
    a_src, a_out = w / h, W / H
    if fit == "auto":
        fit = "blur" if max(a_src, a_out) / min(a_src, a_out) > 1.6 else "cover"
    if fit == "cover":
        return view(img, cx, cy, z, W, H)
    k = min(W / w, H / h)
    fw, fh = int(w * k) // 2 * 2, int(h * k) // 2 * 2
    small = view(img, cx, cy, max(z, 1.0), max(W // 8, 2), max(H // 8, 2))
    small = (cv2.GaussianBlur(small, (0, 0), 1.2).astype(np.float32) * 0.72).astype(np.uint8)
    bg = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    fg = view(img, cx, cy, z, fw, fh)
    y0, x0 = (H - fh) // 2, (W - fw) // 2
    bg[y0:y0 + fh, x0:x0 + fw] = fg
    return bg
