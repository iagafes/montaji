"""An app or a website inside a phone or a laptop, drawn in code (no pictures of real products).

{"kind": "device", "src": "shot.png" | "rec.mov" | ["a.png", "b.png"], "on": "...", "for": 4}

The screen content can be a screen recording (it plays), one screenshot (a tall one scrolls),
or a list of screenshots that slide from one to the next with a tap before each.
"""
from __future__ import annotations
from pathlib import Path

import math

import cv2
import numpy as np

from . import fx, moves, screen
from .layers import POS_Y, ScreenLayer, span

KINDS = ("auto", "phone", "laptop")
PHONE_ASPECT = 9 / 19.5
LAPTOP_ASPECT = 16 / 10


def _points(v) -> list:
    """[x, y] or [[x, y], ...] with 0..1 numbers (0,0 = top left of the screen)."""
    if not v:
        return []
    pts = v if isinstance(v[0], (list, tuple)) else [v]
    out = []
    for p in pts:
        if p is None:
            out.append(None)
            continue
        if len(p) != 2 or not all(0 <= float(c) <= 1 for c in p):
            raise ValueError("device tap / focus: [x, y] with numbers from 0 to 1")
        out.append((float(p[0]), float(p[1])))
    return out


def _ease(p: float) -> float:
    p = moves.clamp(p)
    return p * p * (3 - 2 * p)


class DeviceLayer(ScreenLayer):
    kind = "device"
    z = 4  # under captions and titles

    def __init__(self, item, theme, words, W, H):
        srcs = item.get("src")
        srcs = [srcs] if isinstance(srcs, str) else list(srcs or [])
        if not srcs:
            raise ValueError("device: src is a screenshot, a screen recording, or a list of screenshots")
        paths = [str(Path(s).expanduser()) for s in srcs]
        for p, s in zip(paths, srcs):
            if not Path(p).is_file():
                raise FileNotFoundError(s)
        t0, t1 = span(item, words, default_len=max(4.0, 2.2 * len(paths)))
        base = {"src": paths[0], "mode": "full", "zoom": False, "face": item.get("face", False),
                "from": item.get("from", 0), "speed": item.get("speed", 1), "at": t0, "for": t1 - t0,
                "enter": item.get("enter", "rise"), "exit": item.get("exit", "fade"), "ring": item.get("ring", "accent"),
                "in": item.get("in", 0.3), "out": item.get("out", 0.3), "fx": item.get("fx", [])}
        super().__init__(base, theme, words, W, H)
        self.t0, self.t1 = t0, t1
        self.readers = [self.reader] + [screen.Reader(p) for p in paths[1:]]
        if len(paths) > 1 and any(r.still is None for r in self.readers):
            raise ValueError("device: a list of src takes screenshots only")
        kind = item.get("device", "auto")
        if kind not in KINDS:
            raise ValueError(f"device: {' | '.join(KINDS)}")
        sw, sh = self.reader.size
        # a desktop page captured whole is tall too, but far wider than any phone screen
        self.what = kind if kind != "auto" else ("phone" if sh > sw and sw <= 1600 else "laptop")
        self.full = item.get("mode", "full") != "window"
        self.pos = item.get("pos")
        self.scroll = item.get("scroll", True)
        self.taps = _points(item.get("tap"))
        focus = _points(item.get("focus"))
        self.focus = focus[0] if focus else None
        self.zoom = float(item.get("zoom", 1.7 if self.focus else 1.0))
        self.tilt = float(item.get("tilt", 14 if self.what == "phone" else 8))
        self.size = float(item.get("size", 1.0))
        self.accent = fx.rgb(self.ring)
        if not (math.isfinite(self.size) and 0.2 <= self.size <= 2):
            raise ValueError("device size: a number from 0.2 to 2")
        self._build()
        home = 0.43 if H > W else 0.47  # the captions keep the bottom
        self.x, self.y = (self.pos if isinstance(self.pos, list) else (0.5, POS_Y.get(self.pos, home)))

    # ---------- the body of the device (built once) ----------
    def _build(self):
        W, H = self.W, self.H
        if self.what == "phone":
            bh = min(H * (0.66 if H > W else 0.86), W * 0.74 / (PHONE_ASPECT + 0.05)) * self.size
            sh = int(bh / 1.045) // 2 * 2
            sw = int(sh * PHONE_ASPECT) // 2 * 2
            if min(sw, sh) < 2:
                raise ValueError("device: size is too small for the output frame")
            b = max(4, int(sw * 0.034))
            bw, bh = sw + b * 2, sh + b * 2
            side = max(3, b // 3)  # the buttons stick out of the frame
            body_w, body_h = bw + side * 2, bh
            rgb = np.zeros((body_h, body_w, 3), np.float32)
            a = np.zeros((body_h, body_w), np.float32)

            def put(x, y, w, h, r, color):
                m = fx.rounded_rect(h, w, r)
                rgb[y:y + h, x:x + w] = rgb[y:y + h, x:x + w] * (1 - m[..., None]) + np.array(color, np.float32) * m[..., None]
                a[y:y + h, x:x + w] = np.maximum(a[y:y + h, x:x + w], m)

            for x, y, h in ((0, 0.17, 0.055), (0, 0.25, 0.10), (body_w - side * 2, 0.22, 0.13)):
                put(x, int(bh * y), side * 2, max(1, int(bh * h)), side, (92, 96, 104))
            r = int(bw * 0.15)
            put(side, 0, bw, bh, r, (150, 155, 165))          # thin metal edge
            e = max(2, b // 4)
            put(side + e, e, bw - e * 2, bh - e * 2, r - e, (14, 15, 18))
            self.sx, self.sy, self.sw, self.sh = side + b, b, sw, sh
            self.smask = fx.rounded_rect(sh, sw, r - b)
        else:
            sw = int(min(W * (0.82 if H > W else 0.64), H * 0.62 * LAPTOP_ASPECT) * self.size) // 2 * 2
            sh = int(sw / LAPTOP_ASPECT) // 2 * 2
            if min(sw, sh) < 2:
                raise ValueError("device: size is too small for the output frame")
            b = max(4, int(sw * 0.018))
            lw, lh = sw + b * 2, sh + b * 3
            base_w, base_h = int(lw * 1.14) // 2 * 2, max(10, int(sw * 0.034))
            body_w, body_h = base_w, lh + base_h
            rgb = np.zeros((body_h, body_w, 3), np.float32)
            a = np.zeros((body_h, body_w), np.float32)

            def put(x, y, w, h, r, color):
                m = fx.rounded_rect(h, w, r)
                rgb[y:y + h, x:x + w] = rgb[y:y + h, x:x + w] * (1 - m[..., None]) + np.array(color, np.float32) * m[..., None]
                a[y:y + h, x:x + w] = np.maximum(a[y:y + h, x:x + w], m)

            x0, r = (body_w - lw) // 2, int(sw * 0.028)
            put(x0, 0, lw, lh + r, r, (130, 135, 145))
            e = max(2, b // 4)
            put(x0 + e, e, lw - e * 2, lh + r - e * 2, r - e, (14, 15, 18))
            put(0, lh, body_w, base_h, base_h // 2, (176, 181, 190))
            put(0, lh + base_h // 2, body_w, base_h - base_h // 2, base_h // 2, (112, 117, 128))
            put((body_w - max(1, int(sw * 0.16))) // 2, lh, max(1, int(sw * 0.16)), max(3, base_h // 3), base_h // 4, (104, 108, 118))
            self.sx, self.sy, self.sw, self.sh = x0 + b, b, sw, sh
            self.smask = fx.rounded_rect(sh, sw, max(2, r - b))
        self.body_rgb, self.body_a = rgb, a

    # ---------- what is on the screen ----------
    def _page(self, img, p):
        """One screenshot / video frame fitted to the screen: full width, a taller one scrolls with p (0..1)."""
        ih, iw = img.shape[:2]
        if iw / ih > self.sw / self.sh * 1.25:  # much wider than the screen: show all of it, centred
            h = max(2, int(self.sw * ih / iw))
            out = np.zeros((self.sh, self.sw, 3), np.uint8)
            h = min(h, self.sh)
            y = (self.sh - h) // 2
            out[y:y + h] = cv2.resize(img, (self.sw, h), interpolation=cv2.INTER_AREA)
            return out
        k = max(self.sw / iw, self.sh / ih) if ih / iw < self.sh / self.sw else self.sw / iw
        w, h = max(self.sw, int(round(iw * k))), max(self.sh, int(round(ih * k)))
        room = h - self.sh
        if self.scroll is True:  # a very long page: go as far as the eye can follow, not to the end
            room = min(room, self.sh * 0.55 * max(self.t1 - self.t0, 1.0))
        y = int(round(room * p))
        x = (w - self.sw) // 2
        M = np.array([[w / iw, 0, -x], [0, h / ih, -y]], np.float32)
        return cv2.warpAffine(img, M, (self.sw, self.sh), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def _scroll_at(self, p):
        if self.scroll is False:
            return 0.0
        a, b = self.scroll if isinstance(self.scroll, list) else (0.0, 1.0)
        return float(a) + (float(b) - float(a)) * _ease((p - 0.2) / 0.65)  # hold the top, scroll, hold the end

    def _content(self, t):
        """(screen picture, tap point or None, tap progress)."""
        life = max(self.t1 - self.t0, 0.01)
        u = max(0.0, t - self.t0)
        n = len(self.readers)
        if n == 1:
            img = self.reader.get(self.src_time(t))
            if img is None:
                return None, None, 0
            tap = self.taps[0] if self.taps else None
            return self._page(img, self._scroll_at(u / life)), tap, (u - life * 0.55) / 0.5
        step = life / n
        i = min(n - 1, int(u / step))
        local = u - i * step
        slide = min(0.35, step * 0.3)
        cur = self._page(self.readers[i].get(0), self._scroll_at(local / step) if self.scroll is not True else 0.0)
        if i > 0 and local < slide:  # the next screen comes in from the left (Arabic reading direction)
            prev = self._page(self.readers[i - 1].get(0), self._scroll_at(1.0) if self.scroll is not True else 0.0)
            off = int(round(self.sw * _ease(local / slide)))
            both = np.concatenate([cur, prev], axis=1)
            cur = both[:, self.sw - off:self.sw * 2 - off]
        tap = None
        if i < n - 1:
            tap = self.taps[i] if i < len(self.taps) else (0.5, 0.82)
        press = min(0.45, step - slide)  # never before this screen has arrived
        return np.ascontiguousarray(cur), tap, (local - (step - press)) / press

    def _device(self, t):
        img, tap, tp = self._content(t)
        if img is None:
            return None
        img = img.astype(np.float32)
        if tap is not None and 0 <= tp <= 1:  # a finger: a dot and a ring that opens
            cx, cy = tap[0] * self.sw, tap[1] * self.sh
            yy, xx = np.ogrid[0:self.sh, 0:self.sw]
            d = np.hypot(xx - cx, yy - cy).astype(np.float32)
            unit = self.sw if self.what == "phone" else self.sw * 0.45
            ring = np.clip(1 - np.abs(d - unit * (0.04 + 0.11 * tp)) / (unit * 0.012), 0, 1) * (1 - tp)
            dot = np.clip(unit * 0.045 - d, 0, 1) * 0.55 * min(1.0, (1 - tp) * 2)
            m = np.maximum(ring, dot)[..., None]
            img = img * (1 - m) + self.accent * m
        rgb, a = self.body_rgb.copy(), self.body_a.copy()
        x, y, sw, sh = self.sx, self.sy, self.sw, self.sh
        m = self.smask[..., None]
        rgb[y:y + sh, x:x + sw] = rgb[y:y + sh, x:x + sw] * (1 - m) + img * m
        if self.what == "phone":  # the front camera
            r = max(2, int(sw * 0.022))
            cv2.circle(rgb, (x + sw // 2, y + int(sw * 0.055)), r, (6, 7, 9), -1, cv2.LINE_AA)
        return rgb * a[..., None], a

    def _turn(self, rgb, a, yaw):
        """Turn the flat device around its vertical axis (perspective), on a padded canvas."""
        h, w = a.shape
        pad = int(max(w, h) * 0.08)
        W, H = w + pad * 2, h + pad * 2
        ang, f = np.radians(yaw), max(w, h) * 2.6
        dst = []
        for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
            z = x * np.sin(ang)
            k = f / (f + z)
            dst.append((x * np.cos(ang) * k + W / 2, y * k + H / 2))
        src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
        M = cv2.getPerspectiveTransform(src, np.float32(dst))
        rgba = np.dstack([rgb, a * 255]).astype(np.float32)
        out = cv2.warpPerspective(rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        return out[..., :3], out[..., 3] / 255

    def draw(self, frame, t):
        s = self.state(t)
        if s is None or s.alpha <= 0.003:
            return
        bubble = self._bubble(frame, t) if self.face else None
        got = self._device(t)
        if got is None:
            return
        u = max(0.0, t - self.t0)
        settle = moves.out_cubic(moves.clamp(u / 0.9))
        life = max(self.t1 - self.t0, 0.01)
        yaw = self.tilt * (1 - settle) + self.tilt * 0.28 * np.sin(u / life * np.pi * 1.4 - 0.6)
        rgb, a = self._turn(*got, yaw)
        sp = fx.Sprite(rgb, a)
        shadow = fx.Sprite.solid(cv2.resize(fx.soft(cv2.resize(a, (a.shape[1] // 4, a.shape[0] // 4)), 9),
                                            (a.shape[1], a.shape[0])) * 0.55, "#000000")
        sp = fx.Sprite.blank(sp.h, sp.w).over(shadow, 0, int(sp.h * 0.022)).over(sp, 0, 0)
        if self.full:  # the video behind steps back: blurred and darker
            p = min(1.0, s.alpha) * moves.clamp(u / 0.3)
            h, w = frame.shape[:2]
            small = cv2.GaussianBlur(cv2.resize(frame, (w // 8, h // 8), interpolation=cv2.INTER_AREA), (0, 0), 3)
            back = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) * 0.45
            frame[:] = (frame.astype(np.float32) * (1 - p) + back * p).astype(np.uint8)
        k = s.scale
        cx, cy = self.x * self.W + s.dx, self.y * self.H + s.dy
        if self.focus is not None and self.zoom > 1:  # push into one point of the screen, then come back
            z = _ease((u / life - 0.35) / 0.2) - _ease((u / life - 0.82) / 0.15)
            k *= 1 + (self.zoom - 1) * z
            px = (self.sx + self.focus[0] * self.sw) - self.body_a.shape[1] / 2
            py = (self.sy + self.focus[1] * self.sh) - self.body_a.shape[0] / 2
            cx -= px * (self.zoom - 1) * z
            cy -= py * (self.zoom - 1) * z
        fx.place(frame, sp.transformed(scale=k, blur=s.blur, alpha=s.alpha), cx, cy)
        if bubble is not None:
            m = int(min(self.W, self.H) * 0.045)
            right = self.face != "left"
            bx = self.W - m - bubble.w / 2 + 26 if right else m + bubble.w / 2 - 26
            fx.place(frame, bubble.transformed(alpha=s.alpha), bx, self.H - m - bubble.h / 2 + 26)
