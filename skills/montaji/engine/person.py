"""Effects on the person, made possible by the cut-out (matte.py). One plan item each:

  {"kind": "person", "effect": "<name>", "on": "<word>", "for": 3, ...options}

  outline   a coloured line around the person            color, width, glow (true/false)
  glow      a soft halo of light behind the person       color, size
  pop       colour pop: the background goes black and white, the person stays in colour
  spot      spotlight: the background goes dark          amount (0..1)
  bg        a new background                             bg: "#hex" | "blur" | "<image or video file>"
  sticker   the moment freezes and the person becomes a sticker with a white border that pops up
  clones    copies of the person on both sides           count (1 or 2 per side), spread
  echo      a trail of the person's last moves            length (frames), color
  frame     frame break: the video shrinks into a card and the person steps out over its edge

Every effect fades in and out over "fade" seconds (0.25). Without a cut-out on this computer the effects are
left out (a line says so), the rest of the video renders as usual.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from . import moves

EFFECTS = ("outline", "glow", "pop", "spot", "bg", "sticker", "clones", "echo", "frame")
LEN = {"sticker": 1.6, "echo": 2.5, "frame": 3.5}


def _rgb(c, theme, dflt):
    if c is None:
        c = (theme or {}).get("colors", {}).get(dflt) or "#ffffff"
    if isinstance(c, str) and (theme or {}).get("colors", {}).get(c):
        c = theme["colors"][c]
    if isinstance(c, str):
        c = c.lstrip("#")
        if len(c) == 3:
            c = "".join(ch * 2 for ch in c)
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
    return np.array(c[:3], np.float32)


def _blend(a, b, w):
    """a*(1-w) + b*w, w is a float or an HxW(x1) array."""
    if not isinstance(w, np.ndarray):
        if w <= 0.001:
            return a
        if w >= 0.999:
            return b
    elif w.ndim == 2:
        w = w[..., None]
    return np.clip(a.astype(np.float32) * (1 - w) + b.astype(np.float32) * w, 0, 255).astype(np.uint8)


def _hard(mask):
    return (mask > 0.5).astype(np.uint8)


class Fx:
    def __init__(self, item: dict, t0: float, t1: float, theme: dict, W: int, H: int, work: Path | None, fps: float):
        self.it, self.t0, self.t1, self.W, self.H, self.fps = item, t0, t1, W, H, fps
        self.kind = item.get("effect", "outline")
        if self.kind not in EFFECTS:
            raise ValueError(f"person effect «{self.kind}» unknown ({' | '.join(EFFECTS)})")
        self.fade = float(item.get("fade", 0.25))
        self.theme = theme
        self.u = W / 1080
        self.frozen = None
        self.trail = deque(maxlen=int(item.get("length", 8)))
        self.bgsrc = None
        if self.kind == "bg":
            b = str(item.get("bg", "blur"))
            if b not in ("blur",) and not b.startswith("#"):
                p = Path(b).expanduser()
                if not p.is_absolute() and work is not None:
                    p = Path(work) / p
                if not p.exists():
                    raise FileNotFoundError(f"person bg: file not found: {b}")
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".heic"):
                    img = cv2.imread(str(p))
                    if img is None:
                        raise ValueError(f"person bg: could not read the picture: {b}")
                    self.bgimg = cv2.cvtColor(self._cover(img), cv2.COLOR_BGR2RGB)
                else:
                    self.bgsrc = cv2.VideoCapture(str(p))
                    self.bgimg = None
                    if not self.bgsrc.isOpened() or not self.bgsrc.read()[0]:
                        raise ValueError(f"person bg: could not read the video: {b}")

    def _cover(self, img):
        h, w = img.shape[:2]
        s = max(self.W / w, self.H / h)
        img = cv2.resize(img, (int(w * s + 0.5), int(h * s + 0.5)), interpolation=cv2.INTER_AREA)
        y0, x0 = (img.shape[0] - self.H) // 2, (img.shape[1] - self.W) // 2
        return img[y0:y0 + self.H, x0:x0 + self.W]

    def active(self, t):
        return self.t0 - 0.02 <= t <= self.t1 + 0.02

    def amount(self, t):
        f = max(self.fade, 1e-3)
        return min(moves.clamp((t - self.t0) / f), moves.clamp((self.t1 - t) / f))

    # ---------------------------------------------------------------------------------------------
    def apply(self, frame, mask, t):
        g = self.amount(t)
        k = self.kind
        if k == "echo":  # the trail keeps filling even when faint, so it is ready when the effect starts
            self.trail.append((frame.copy(), mask.copy()))
        if g <= 0.001:
            return frame
        return getattr(self, "_" + k)(frame, mask, g, t)

    def _outline(self, frame, mask, g, t):
        col = _rgb(self.it.get("color"), self.theme, "accent")
        w = max(2, int(float(self.it.get("width", 7)) * self.u))
        m = _hard(mask)
        ring = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w + 1, 2 * w + 1))) - m
        ring = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 1.2)
        out = frame
        if self.it.get("glow", True):
            halo = cv2.GaussianBlur(ring, (0, 0), w * 2.5) * 1.6
            halo = np.clip(halo - mask, 0, 1)
            out = _blend(out, np.broadcast_to(col, out.shape), halo * 0.8 * g)
        return _blend(out, np.broadcast_to(col, out.shape), ring * g)

    def _glow(self, frame, mask, g, t):
        col = _rgb(self.it.get("color"), self.theme, "accent")
        size = float(self.it.get("size", 40)) * self.u
        halo = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), size) * 1.3
        halo = np.clip(halo - mask, 0, 1) * (0.85 + 0.15 * np.sin(t * 4))
        f = frame.astype(np.float32)
        lit = 255 - (255 - f) * (1 - (halo * g * 0.7)[..., None] * col / 255)  # screen: light, not paint
        return np.clip(lit, 0, 255).astype(np.uint8)

    def _pop(self, frame, mask, g, t):
        grey = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        grey = cv2.convertScaleAbs(grey, alpha=1.08, beta=-6)
        return _blend(frame, grey, (1 - mask) * g)

    def _spot(self, frame, mask, g, t):
        a = float(self.it.get("amount", 0.65))
        soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 25 * self.u)
        dark = (frame.astype(np.float32) * 0.18).astype(np.uint8)
        return _blend(frame, dark, (1 - np.maximum(soft, mask)) * a * g)

    def _bg(self, frame, mask, g, t):
        b = str(self.it.get("bg", "blur"))
        if b == "blur":
            new = cv2.GaussianBlur(cv2.resize(frame, (self.W // 4, self.H // 4)), (0, 0), 6)
            new = cv2.resize(new, (self.W, self.H))
        elif b.startswith("#"):
            new = np.broadcast_to(_rgb(b, None, ""), frame.shape).astype(np.uint8)
        elif self.bgsrc is not None:
            self.bgsrc.set(cv2.CAP_PROP_POS_MSEC, max(t - self.t0, 0) * 1000)
            ok, img = self.bgsrc.read()
            if not ok:
                self.bgsrc.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, img = self.bgsrc.read()
            new = cv2.cvtColor(self._cover(img), cv2.COLOR_BGR2RGB) if ok else frame
        else:
            new = self.bgimg
        edge = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)
        return _blend(frame, _blend(new, frame, edge), g)

    def _sticker(self, frame, mask, g, t):
        if self.frozen is None or t < self.t0:
            self.frozen = (frame.copy(), mask.copy())
        f0, m0 = self.frozen
        w = max(4, int(14 * self.u))
        m = _hard(m0)
        border = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w + 1, 2 * w + 1)))
        p = moves.clamp((t - self.t0) / 0.3)
        sc = 1 + 0.08 * moves.out_cubic(p)
        cx, cy = self._centre(m0)
        M = cv2.getRotationMatrix2D((cx, cy), -3 * moves.out_cubic(p), sc)
        warp = lambda a, inter=cv2.INTER_LINEAR: cv2.warpAffine(a, M, (self.W, self.H), flags=inter, borderValue=0)
        bd = cv2.GaussianBlur(warp(border.astype(np.float32)), (0, 0), 1.0)
        pm = cv2.GaussianBlur(warp(m.astype(np.float32)), (0, 0), 0.8)
        pf = warp(f0)
        back = cv2.convertScaleAbs(f0, alpha=0.55, beta=0)  # the frozen moment, dimmed
        shadow = cv2.GaussianBlur(np.roll(np.roll(bd, int(10 * self.u), 0), int(6 * self.u), 1), (0, 0), 10 * self.u)
        out = _blend(back, np.zeros_like(back), shadow * 0.5)
        out = _blend(out, np.full_like(out, 255), bd)
        out = _blend(out, pf, pm)
        return _blend(frame, out, g)

    def _centre(self, m):
        mo = cv2.moments(_hard(m), True)
        if mo["m00"] < 10:
            return self.W / 2, self.H / 2
        return mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]

    def _clones(self, frame, mask, g, t):
        n = int(self.it.get("count", 1))
        spread = float(self.it.get("spread", 0.3)) * self.W
        out = frame.copy()
        base = out.copy()
        cx, cy = self._centre(mask)
        p = moves.out_cubic(moves.clamp((t - self.t0) / 0.45))
        for i in range(n, 0, -1):
            for sgn in (-1, 1):
                sc = 1 - 0.12 * i
                dx = sgn * spread * i * p
                M = np.array([[sc, 0, cx - sc * cx + dx], [0, sc, cy - sc * cy + (1 - sc) * self.H * 0.35]], np.float32)
                cf = cv2.warpAffine(frame, M, (self.W, self.H), borderMode=cv2.BORDER_REFLECT)
                cm = cv2.warpAffine(mask, M, (self.W, self.H), borderValue=0)
                cf = cv2.convertScaleAbs(cf, alpha=1 - 0.12 * i, beta=0)
                out = _blend(out, cf, cm * (1 - 0.15 * i))
        out = _blend(out, base, mask)  # the real person stays in front
        return _blend(frame, out, g)

    def _echo(self, frame, mask, g, t):
        col = self.it.get("color")
        tint = _rgb(col, self.theme, "accent") if col else None
        out = frame.copy()
        tr = list(self.trail)[:-1]
        step = max(1, len(tr) // 5)
        for j, (f, m) in enumerate(tr[::step]):
            a = 0.12 + 0.3 * j / max(len(tr[::step]), 1)
            src = f if tint is None else np.broadcast_to(tint, f.shape).astype(np.uint8)
            out = _blend(out, src, np.clip(m - mask, 0, 1) * a * g)
        return out

    def _frame(self, frame, mask, g, t):
        p = moves.out_cubic(moves.clamp((t - self.t0) / 0.4)) * min(1.0, moves.clamp((self.t1 - t) / 0.4))
        s = 1 - 0.2 * p
        W, H = self.W, self.H
        top = (H - H * s) / 2 + H * 0.05 * p  # where the shrunk video starts
        x0, cw = (W - W * s) / 2, W * s
        y0 = top + H * s * float(self.it.get("cut", 0.22))  # the card starts below the head: the head breaks out
        ch = top + H * s - y0
        from .matte import fill_background
        back = cv2.GaussianBlur(cv2.resize(fill_background(frame, mask), (W // 6, H // 6)), (0, 0), 4)  # no ghost of the person
        back = cv2.convertScaleAbs(cv2.resize(back, (W, H)), alpha=0.45, beta=0)
        M = np.array([[s, 0, x0], [0, s, top]], np.float32)
        sf = cv2.warpAffine(frame, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        sm = cv2.warpAffine(mask, M, (W, H), borderValue=0)
        card = np.zeros((H, W), np.float32)
        r = int(36 * self.u)
        cv2.rectangle(card, (int(x0) + r, int(y0)), (int(x0 + cw) - r, int(y0 + ch)), 1, -1)
        cv2.rectangle(card, (int(x0), int(y0) + r), (int(x0 + cw), int(y0 + ch) - r), 1, -1)
        for cx_, cy_ in ((x0 + r, y0 + r), (x0 + cw - r, y0 + r), (x0 + r, y0 + ch - r), (x0 + cw - r, y0 + ch - r)):
            cv2.circle(card, (int(cx_), int(cy_)), r, 1, -1)
        card = cv2.GaussianBlur(card, (0, 0), 1.0)
        bw = max(3, int(6 * self.u))
        rim = cv2.dilate(card, np.ones((2 * bw + 1, 2 * bw + 1), np.uint8)) - card
        col = _rgb(self.it.get("color"), self.theme, "accent")
        out = _blend(back, sf, card)
        out = _blend(out, np.broadcast_to(col, out.shape), np.clip(rim, 0, 1))
        rows = (np.arange(H, dtype=np.float32) < y0 + bw + 2)[:, None]  # everything of the person above the card's top edge
        above = np.maximum(sm * (1 - card), sm * rows)  # the head over the top edge, over the rim too
        out = _blend(out, sf, np.clip(above * 1.0, 0, 1))
        return _blend(frame, out, g if p > 0.01 else 0.0)


def build(plan: dict, words, theme, W, H, work, fps, log=print) -> list[Fx]:
    from . import layers as L
    out = []
    for it in plan.get("items", []):
        if it.get("kind") != "person":
            continue
        try:
            t0, t1 = L.span(it, words, default_len=LEN.get(it.get("effect", ""), 3.0))
            out.append(Fx(it, t0, t1, theme, W, H, work, fps))
        except (ValueError, FileNotFoundError) as e:
            log(f"person: {e}")
    return out


def apply_all(fxs, frame, mask, t):
    for fx in fxs:
        if fx.kind == "echo" and mask is not None and fx.t0 - 0.5 <= t <= fx.t1:
            frame = fx.apply(frame, mask, t)
        elif mask is not None and fx.active(t):
            frame = fx.apply(frame, mask, t)
    return frame
