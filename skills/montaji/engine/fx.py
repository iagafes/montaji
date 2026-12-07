"""Pixel helpers: colours, sprite building, compositing onto video frames."""
from __future__ import annotations

import cv2
import numpy as np


def rgb(hex_or_list):
    if isinstance(hex_or_list, (list, tuple)):
        return np.array(hex_or_list[:3], np.float32)
    h = hex_or_list.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def soft(alpha: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0.3:
        return alpha
    k = int(radius * 3) | 1
    return cv2.GaussianBlur(alpha, (k, k), radius)


def grow(alpha: np.ndarray, px: int, pad: int | None = None) -> np.ndarray:
    """Pad then dilate an alpha mask (for outlines)."""
    pad = px + 2 if pad is None else pad
    a = np.pad(alpha, pad)
    if px <= 0:
        return a
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(a, k)


def rounded_rect(h: int, w: int, r: int) -> np.ndarray:
    """Anti-aliased rounded rectangle alpha (supersampled)."""
    s = 3
    m = np.zeros((h * s, w * s), np.uint8)
    r = max(0, min(r, h // 2, w // 2)) * s
    cv2.rectangle(m, (r, 0), (w * s - r - 1, h * s - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w * s - 1, h * s - r - 1), 255, -1)
    for cx, cy in ((r, r), (w * s - r - 1, r), (r, h * s - r - 1), (w * s - r - 1, h * s - r - 1)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


class Sprite:
    """Premultiplied RGBA float32 image plus optional 'glass' mask (blur what is behind)."""

    def __init__(self, rgb_: np.ndarray, a: np.ndarray, glass: np.ndarray | None = None, glass_blur=18):
        self.rgb = rgb_          # HxWx3 premultiplied 0..255
        self.a = a               # HxW 0..1
        self.glass = glass       # HxW 0..1 or None
        self.glass_blur = glass_blur

    @property
    def h(self):
        return self.a.shape[0]

    @property
    def w(self):
        return self.a.shape[1]

    @staticmethod
    def solid(alpha: np.ndarray, color) -> "Sprite":
        c = rgb(color)
        return Sprite(alpha[..., None] * c, alpha.copy())

    def over(self, top: "Sprite", x=0, y=0) -> "Sprite":
        """Composite `top` over self (same canvas, offset). Returns self."""
        # clip `top` to this canvas
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + top.w, self.w), min(y + top.h, self.h)
        if x1 <= x0 or y1 <= y0:
            return self
        sy, sx = slice(y0 - y, y1 - y), slice(x0 - x, x1 - x)
        ta = top.a[sy, sx]
        dst = (slice(y0, y1), slice(x0, x1))
        self.rgb[dst] = top.rgb[sy, sx] + self.rgb[dst] * (1 - ta[..., None])
        self.a[dst] = ta + self.a[dst] * (1 - ta)
        if top.glass is not None:
            if self.glass is None:
                self.glass = np.zeros_like(self.a)
            np.maximum(self.glass[dst], top.glass[sy, sx], out=self.glass[dst])
            self.glass_blur = top.glass_blur
        return self

    @staticmethod
    def blank(h, w) -> "Sprite":
        return Sprite(np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32))

    def transformed(self, scale=1.0, blur=0.0, alpha=1.0, mask=None) -> "Sprite":
        rgb_, a, g = self.rgb, self.a, self.glass
        if mask is not None:
            rgb_ = rgb_ * mask[..., None]
            a = a * mask
            g = None if g is None else g * mask
        if abs(scale - 1) > 1e-3:
            w, h = max(1, int(self.w * scale)), max(1, int(self.h * scale))
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            rgb_ = cv2.resize(rgb_, (w, h), interpolation=interp)
            a = cv2.resize(a, (w, h), interpolation=interp)
            g = None if g is None else cv2.resize(g, (w, h), interpolation=interp)
        if blur > 0.5:
            rgb_ = soft(rgb_, blur)
            a = soft(a, blur)
        if alpha < 0.999:
            rgb_ = rgb_ * alpha
            a = a * alpha
            g = None if g is None else g * alpha
        return Sprite(rgb_, a, g, self.glass_blur)


def place(frame: np.ndarray, sp: Sprite, cx: float, cy: float):
    """Draw sprite centred at (cx, cy) onto uint8 RGB frame in place."""
    H, W = frame.shape[:2]
    x, y = int(round(cx - sp.w / 2)), int(round(cy - sp.h / 2))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + sp.w, W), min(y + sp.h, H)
    if x1 <= x0 or y1 <= y0:
        return
    sx, sy = x0 - x, y0 - y
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    if sp.glass is not None:
        g = sp.glass[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
        if g.max() > 0.01:
            # blur a slightly larger area so edges stay clean
            m = int(sp.glass_blur * 2)
            gx0, gy0, gx1, gy1 = max(x0 - m, 0), max(y0 - m, 0), min(x1 + m, W), min(y1 + m, H)
            big = frame[gy0:gy1, gx0:gx1]
            small = cv2.resize(big, (max(1, (gx1 - gx0) // 4), max(1, (gy1 - gy0) // 4)), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), sp.glass_blur / 4)
            blurred = cv2.resize(small, (gx1 - gx0, gy1 - gy0), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            blurred = blurred[y0 - gy0:y1 - gy0, x0 - gx0:x1 - gx0]
            roi = roi * (1 - g[..., None]) + blurred * g[..., None]
    a = sp.a[sy:sy + (y1 - y0), sx:sx + (x1 - x0), None]
    c = sp.rgb[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
    roi = c + roi * (1 - a)
    frame[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def text_sprite(ts, color, *, stroke=0, stroke_color="#000000", shadow=0.0,
                glow=0.0, glow_color=None, box=None, shadow_strength=0.55) -> Sprite:
    """Build a styled sprite from a text.TextSprite alpha.

    box: None | dict(kind='solid'|'glass'|'outline', color, opacity, pad, radius)
    """
    m = max(stroke, int(glow * 2.2), int(shadow * 2.5)) + 6
    if box and box.get("shadow", box.get("kind", "solid") != "outline"):
        m = max(m, 48)  # room for the soft box shadow, or it ends in a hard rectangle (looked like a 2nd box)
    bpad = (box or {}).get("pad", 0)
    pad = m + bpad
    A = np.pad(ts.alpha, pad)
    H, W = A.shape
    out = Sprite.blank(H, W)
    if box:
        bh, bw = ts.h + 2 * bpad, ts.w + 2 * bpad
        r = box.get("radius", int(min(bh, 90) * 0.35))
        rr = rounded_rect(bh, bw, r)
        kind = box.get("kind", "solid")
        op = box.get("opacity", 0.85)
        if kind == "glass":
            tint = Sprite.solid(rr * op, box.get("color", "#FFFFFF"))
            tint.glass = rr.copy()
            tint.glass_blur = box.get("blur", 22)
            edge = rr - cv2.erode(rr, np.ones((3, 3), np.uint8), iterations=2)
            tint.over(Sprite.solid(np.clip(edge, 0, 1) * 0.55, "#FFFFFF"))
        elif kind == "outline":
            edge = rr - cv2.erode(rr, np.ones((3, 3), np.uint8), iterations=box.get("width", 4))
            tint = Sprite.solid(np.clip(edge, 0, 1) * op, box.get("color", color))
        else:
            tint = Sprite.solid(rr * op, box.get("color", "#000000"))
        if box.get("shadow", kind != "outline"):
            # the shadow only around the box: under a see-through box it showed as a second, darker box
            sh = np.zeros((H, W), np.float32)
            sh[m + 10:m + 10 + bh, m:m + bw] = rr[:max(0, min(bh, H - m - 10)), :]
            sh = soft(sh, 18) * 0.35
            inside = np.zeros((H, W), np.float32)
            inside[m:m + bh, m:m + bw] = rr
            out.over(Sprite.solid(sh * (1 - inside), "#000000"))
        out.over(tint, m, m)
    if shadow > 0:
        out.over(Sprite.solid(np.clip(soft(A, shadow) * shadow_strength, 0, 1), "#000000"), 0, 0)
    if glow > 0:
        out.over(Sprite.solid(np.clip(soft(A, glow) * 1.6, 0, 1), glow_color or color))
    if stroke > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * stroke + 1, 2 * stroke + 1))
        out.over(Sprite.solid(cv2.dilate(A, k), stroke_color))
    out.over(Sprite.solid(A, color))
    out.text_offset = pad  # where the raw text alpha starts inside this sprite
    return out
