"""Turn plan items into drawable layers."""
from __future__ import annotations

import math
import re
from pathlib import Path

import cv2
import numpy as np

from . import fx, moves, shapes, text

POS_Y = {"top": 0.17, "upper": 0.30, "center": 0.47, "lower": 0.62, "bottom": 0.86}


def unit(W, H):
    """Sizes in plans/themes are written for a 1080-wide reel; scale by the short side
    so a 1920x1080 YouTube frame gets the same visual size as a 1080x1920 reel."""
    return min(W, H) / 1080


def landscape(W, H):
    return W > H * 1.1
TASHKEEL = re.compile(r"[ً-ْـ]")


def norm(s: str) -> str:
    s = TASHKEEL.sub("", s)
    s = re.sub(r"[أإآٱ]", "ا", s).replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"[^\w]", "", s).lower()


# ---------------- timing ----------------
def find_word(words, query: str, after: float = -1.0):
    """'السعر' / 'السعر#2' / 'نزل سعره' -> (start, end) on the cut timeline."""
    nth = 1
    if "#" in query:
        query, n = query.rsplit("#", 1)
        nth = int(n)
    q = [norm(x) for x in query.split() if norm(x)]
    hits = 0
    for i in range(len(words)):
        if words[i]["s"] < after:
            continue
        ok = all(i + k < len(words) and (q[k] in norm(words[i + k]["w"]) or norm(words[i + k]["w"]) in q[k] and len(norm(words[i + k]["w"])) > 2)
                 for k in range(len(q)))
        if ok:
            hits += 1
            if hits == nth:
                return words[i]["s"], words[i + len(q) - 1]["e"]
    raise ValueError(f"word not found in transcript: «{query}»")


def span(item, words, default_len=2.6):
    if "on" in item:
        s, e = find_word(words, item["on"])
        t0 = s - item.get("lead", 0.1)
    else:
        t0 = float(item.get("at", 0))
        e = t0
    if "until" in item:
        t1 = find_word(words, item["until"], after=t0)[1] + 0.25
    elif "for" in item:
        t1 = t0 + float(item["for"])
    else:
        t1 = max(t0 + default_len, e + 0.6)
    return max(t0, 0.0), t1


# ---------------- helpers ----------------
def color_of(theme, c):
    if c is None:
        return theme["colors"]["text"]
    return theme["colors"].get(c, c)


def resolve_box(theme, box):
    if not box:
        return None
    b = dict(box)
    if "color" in b:
        b["color"] = color_of(theme, b["color"])
    return b


def rotate(sp: fx.Sprite, deg: float) -> fx.Sprite:
    if abs(deg) < 0.05:
        return sp
    h, w = sp.h, sp.w
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    warp = lambda img: cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR)
    return fx.Sprite(warp(sp.rgb), warp(sp.a), None if sp.glass is None else warp(sp.glass), sp.glass_blur)


def shine_mask(h, w, p, width=0.18):
    """Diagonal light band crossing the sprite (p 0..1)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx / max(w, 1)) * 0.8 + (yy / max(h, 1)) * 0.2
    c = 1.2 - p * 1.4
    return np.clip(1 - np.abs(u - c) / width, 0, 1) ** 2


class Layer:
    kind = "layer"
    z = 10

    def __init__(self, t0, t1, enter="fade", fx_=(), exit_="fade", tin=0.35, tout=0.3, x=0.5, y=0.5):
        self.t0, self.t1 = t0, t1
        self.enter, self.fx, self.exit = enter, list(fx_), exit_
        self.tin, self.tout = tin, tout
        self.x, self.y = x, y

    def state(self, t):
        return moves.evaluate(t, self.t0, self.t1, self.enter, self.fx, self.exit, self.tin, self.tout)

    def visible(self, t):
        return self.t0 <= t <= self.t1

    def draw(self, frame, t):
        raise NotImplementedError


class TextLayer(Layer):
    kind = "text"
    z = 20

    def __init__(self, item, theme, words, W, H, style_key):
        st = dict(theme.get(style_key, {}))
        st.update({k: v for k, v in item.items() if k in ("size", "color", "box", "shadow", "glow", "stroke")})
        t0, t1 = span(item, words)
        pos = item.get("pos", st.get("pos", "center"))
        x, y = (pos if isinstance(pos, list) else (0.5, POS_Y.get(pos, 0.47)))
        super().__init__(t0, t1, item.get("enter", st.get("enter", "fade")), item.get("fx", st.get("fx", [])),
                         item.get("exit", st.get("exit", "fade")), item.get("in", 0.4), item.get("out", 0.3), x, y)
        self.kind = style_key
        self.W, self.H = W, H
        self.theme, self.st = theme, st
        self.font = item.get("font", theme["fonts"]["body" if style_key in ("tag", "note") else "title"])
        self.text = item["text"]
        self.mark = item.get("mark", [])
        self.rot = float(item.get("rot", 0))
        self._build(self.text)

    def _build(self, s):
        st, th = self.st, self.theme
        px = int(st.get("size", 90) * unit(self.W, self.H))
        maxw = int(self.W * st.get("width", 0.62 if landscape(self.W, self.H) else 0.84))
        self.ts = text.render(s, self.font, px, max_w=maxw)
        kw = dict(stroke=st.get("stroke", 0), stroke_color=color_of(th, st.get("stroke_color", "ink")),
                  shadow=st.get("shadow", 0), glow=st.get("glow", 0), box=resolve_box(th, st.get("box")))
        self.sp = fx.text_sprite(self.ts, color_of(th, st.get("color")), **kw)
        self.off = self.sp.text_offset
        self.mark_sp = None
        if self.mark:
            marks = [norm(m) for m in self.mark]
            m = np.zeros_like(self.sp.a)
            for wd in self.ts.words:
                if norm(wd.text) in marks:
                    y0 = self.ts.baseline[wd.line] - self.ts.line_h
                    m[self.off + max(y0, 0): self.off + y0 + int(self.ts.line_h * 1.35), self.off + wd.x0 - 4: self.off + wd.x1 + 4] = 1
            A = np.pad(self.ts.alpha, self.off) * m
            self.mark_sp = fx.Sprite.solid(A, color_of(th, self.st.get("mark_color", "accent")))

    def _word_mask(self, p):
        n = len(self.ts.words)
        shown = p * n
        m = np.zeros_like(self.sp.a)
        if self.st.get("box"):
            m[:] = min(1.0, p * 4)  # box arrives first, words follow
            base = np.zeros_like(m)
        for i, wd in enumerate(self.ts.words):
            k = np.clip(shown - i, 0, 1)
            if k <= 0:
                continue
            y0 = self.ts.baseline[wd.line] - self.ts.line_h
            ys = slice(self.off + max(y0, 0), self.off + y0 + int(self.ts.line_h * 1.4))
            xs = slice(self.off + wd.x0 - 6, self.off + wd.x1 + 6)
            m[ys, xs] = np.maximum(m[ys, xs], k) if not self.st.get("box") else 1.0
        return m

    def draw(self, frame, t):
        s = self.state(t)
        if s is None or s.alpha <= 0.003:
            return
        sp = self.sp
        if self.mark_sp is not None:
            sp = fx.Sprite(sp.rgb.copy(), sp.a.copy(), sp.glass, sp.glass_blur).over(self.mark_sp)
        if s.shine >= 0:
            band = shine_mask(sp.h, sp.w, s.shine) * np.pad(self.ts.alpha, self.off) * 0.85
            sp = fx.Sprite(sp.rgb.copy(), sp.a.copy(), sp.glass, sp.glass_blur).over(fx.Sprite.solid(band, "#FFFFFF"))
        mask = None
        if s.reveal < 1:
            xx = np.linspace(0, 1, sp.w, dtype=np.float32)
            edge = 1 - s.reveal
            mask = np.broadcast_to(np.clip((xx - edge) / 0.06 + 0.5, 0, 1), sp.a.shape).copy()
        if s.words < 1:
            wm = self._word_mask(s.words)
            mask = wm if mask is None else mask * wm
        out = sp.transformed(scale=s.scale, blur=s.blur, alpha=s.alpha, mask=mask)
        out = rotate(out, self.rot + s.rot)
        fx.place(frame, out, self.x * self.W + s.dx, self.y * self.H + s.dy)


class NumberLayer(TextLayer):
    """Counter that rolls from `from` to `to`."""

    def __init__(self, item, theme, words, W, H):
        self.v0, self.v1 = float(item.get("from", 0)), float(item["to"])
        self.dec = int(item.get("decimals", 0))
        self.pre, self.suf = item.get("prefix", ""), item.get("suffix", "")
        self.count = float(item.get("count", 1.2))
        self.arabic_digits = bool(item.get("arabic_digits", False))
        item = dict(item, text=self._fmt(self.v1))
        super().__init__(item, theme, words, W, H, "number")
        self._cache = {}

    def _fmt(self, v):
        s = f"{v:,.{self.dec}f}"
        if self.arabic_digits:
            s = s.translate(str.maketrans("0123456789,.", "٠١٢٣٤٥٦٧٨٩٬٫"))
        return f"{self.pre}{s}{self.suf}".strip()

    def draw(self, frame, t):
        if not self.visible(t):
            return
        p = moves.out_cubic(moves.clamp((t - self.t0) / max(self.count, 0.01)))
        label = self._fmt(self.v0 + (self.v1 - self.v0) * p)
        if label not in self._cache:
            self._build(label)
            self._cache[label] = (self.ts, self.sp, self.off)
            if len(self._cache) > 400:
                self._cache.clear()
        self.ts, self.sp, self.off = self._cache[label]
        super().draw(frame, t)


class ShapeLayer(Layer):
    z = 15

    def __init__(self, item, theme, words, W, H):
        st = dict(theme.get("shape", {}))
        st.update(item)
        anchored = "near" in item and not any(k in item for k in ("on", "at"))
        t0, t1 = (0.0, 0.0) if anchored else span(item, words)
        pos = item.get("pos", "center")
        x, y = (pos if isinstance(pos, list) else (0.5, POS_Y.get(pos, 0.47)))
        self.near, self.side, self.target = item.get("near"), item.get("side", "under"), None
        self.size_given = "size" in item
        super().__init__(t0, t1, item.get("enter", st.get("enter", "draw")), item.get("fx", []),
                         item.get("exit", st.get("exit", "fade")), item.get("in", 0.6), item.get("out", 0.3), x, y)
        self.W, self.H = W, H
        self.name = item.get("shape", "arrow")
        self.size = int(item.get("size", 300) * unit(W, H))
        self.aspect = float(item.get("aspect", 1.0))
        self.width = float(st.get("width", 10)) * unit(W, H)
        self.color = color_of(theme, st.get("color", "accent"))
        self.rot = float(item.get("rot", 0))
        self.flip = bool(item.get("flip", False))
        self.glow = float(item.get("glow", 0))
        self._cache = {}

    def draw(self, frame, t):
        s = self.state(t)
        if s is None or s.alpha <= 0.003:
            return
        cx, cy = self.x * self.W + s.dx, self.y * self.H + s.dy
        if self.target is not None:
            cx, cy = self._follow(t, s)
        key = (round(s.draw, 2), self.size, round(self.aspect, 3))
        if key not in self._cache:
            if len(self._cache) > 120:
                self._cache.clear()
            a = shapes.render(self.name, self.size, self.width, s.draw, self.aspect)
            if self.flip:
                a = a[:, ::-1].copy()
            sp = fx.Sprite.solid(a, self.color)
            if self.glow:
                g = fx.Sprite.solid(np.clip(fx.soft(a, self.glow) * 1.5, 0, 1), self.color)
                sp = g.over(sp)
            self._cache[key] = sp
        out = self._cache[key].transformed(scale=s.scale, blur=s.blur, alpha=s.alpha)
        out = rotate(out, self.rot + s.rot)
        fx.place(frame, out, cx, cy)

    def _follow(self, t, s):
        """Sit under / over / around / beside the text this shape belongs to, and move with it."""
        tg = self.target
        ts = tg.state(t) or moves.State()
        tw, th = tg.sp.w - 2 * tg.off + 40, tg.ts.h - int(tg.ts.line_h * 0.35)
        if tg.st.get("box"):
            tw, th = tg.sp.w, tg.sp.h
        bx, by = tg.x * self.W + ts.dx, tg.y * self.H + ts.dy
        side = self.side
        if side == "around":
            self.size = int(tw * 1.12)
            self.aspect = (th * 1.45) / max(self.size, 1)
            return bx + s.dx, by + s.dy
        if not self.size_given:
            self.size = int(tw * 0.9) if side in ("under", "over") else self.size
        h = self.size * self.aspect
        if side == "under":
            return bx + s.dx, by + th / 2 + h * 0.2 + s.dy
        if side == "over":
            return bx + s.dx, by - th / 2 - h / 2 + s.dy
        if side == "right":
            return bx + tw / 2 + self.size / 2 + 8 + s.dx, by + s.dy
        return bx - tw / 2 - self.size / 2 - 8 + s.dx, by + s.dy  # left


class ImageLayer(Layer):
    z = 12

    def __init__(self, item, theme, words, W, H):
        t0, t1 = span(item, words)
        pos = item.get("pos", "center")
        x, y = (pos if isinstance(pos, list) else (0.5, POS_Y.get(pos, 0.47)))
        super().__init__(t0, t1, item.get("enter", "pop"), item.get("fx", []), item.get("exit", "fade"),
                         item.get("in", 0.4), item.get("out", 0.3), x, y)
        self.W, self.H = W, H
        img = cv2.imread(str(Path(item["src"]).expanduser()), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(item["src"])
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        tw = int(item.get("width", 420) * unit(W, H))
        img = cv2.resize(img, (tw, int(img.shape[0] * tw / img.shape[1])), interpolation=cv2.INTER_AREA)
        a = img[..., 3].astype(np.float32) / 255
        rgb_ = img[..., :3][..., ::-1].astype(np.float32) * a[..., None]
        if item.get("round"):
            rr = fx.rounded_rect(a.shape[0], a.shape[1], int(item["round"]))
            a, rgb_ = a * rr, rgb_ * rr[..., None]
        self.sp = fx.Sprite(rgb_, a)
        if item.get("shadow", True):
            pad = 30
            sh = fx.Sprite.solid(fx.soft(np.pad(a, pad), 16) * 0.45, "#000000")
            base = fx.Sprite.blank(sh.h, sh.w).over(sh, 0, 8)
            self.sp = base.over(self.sp, pad, pad)
        self.rot = float(item.get("rot", 0))

    def draw(self, frame, t):
        s = self.state(t)
        if s is None or s.alpha <= 0.003:
            return
        out = rotate(self.sp.transformed(scale=s.scale, blur=s.blur, alpha=s.alpha), self.rot + s.rot)
        fx.place(frame, out, self.x * self.W + s.dx, self.y * self.H + s.dy)


class ScreenLayer(Layer):
    """A screen recording over the talking head, zooming toward where things happen.

    mode "full":   fills the frame; the speaker stays in a round face bubble in a corner
    mode "window": a rounded card over the video (pos like other items)
    zoom: "auto" (follow the activity) | false | a fixed number
    """
    kind = "screen"
    z = 4  # under captions and titles

    def __init__(self, item, theme, words, W, H):
        from . import screen
        t0, t1 = span(item, words, default_len=6)
        self.mode = item.get("mode", "full")
        pos = item.get("pos", "center")
        x, y = (pos if isinstance(pos, list) else (0.5, POS_Y.get(pos, 0.47)))
        super().__init__(t0, t1, item.get("enter", "fade"), item.get("fx", []), item.get("exit", "fade"),
                         item.get("in", 0.3), item.get("out", 0.3), x if self.mode == "window" else 0.5,
                         y if self.mode == "window" else 0.5)
        self.W, self.H = W, H
        path = str(Path(item["src"]).expanduser())
        if not Path(path).is_file():
            raise FileNotFoundError(item["src"])
        self.src = path
        self.reader = screen.Reader(path)
        self.start = float(item.get("from", 0))
        self.speed = float(item.get("speed", 1))
        zm = item.get("zoom", "auto")
        self.auto, self.zmax, self._track = zm == "auto", float(item.get("max", 2.2)), None
        self.fixed = float(zm) if isinstance(zm, (int, float)) and not isinstance(zm, bool) else 1.0
        sw, sh = self.reader.size
        if self.mode == "full":
            self.ow, self.oh = W, H
        else:
            maxw = W * (0.92 if H > W else 0.62)
            maxh = H * (0.5 if H > W else 0.72)
            k = min(maxw / sw, maxh / sh)
            self.ow, self.oh = int(sw * k) // 2 * 2, int(sh * k) // 2 * 2
        r = int(item.get("round", 0 if self.mode == "full" else 28) * unit(W, H))
        self.mask = fx.rounded_rect(self.oh, self.ow, r) if r else None
        self.shadow = None
        if self.mode == "window":
            pad = 40
            base = self.mask if self.mask is not None else np.ones((self.oh, self.ow), np.float32)
            self.shadow = fx.Sprite.solid(fx.soft(np.pad(base, pad), 22) * 0.5, "#000000")
            self.pad = pad
        face = item.get("face", "auto" if self.mode == "full" else False)
        self.face = face
        self.fit = item.get("fit", "auto")
        self.ring = color_of(theme, item.get("ring", "accent"))
        self._fbox, self._ft, self._seen, self._bub = None, -9.0, -9.0, None
        self._det = None

    def src_time(self, t):
        return self.start + max(0.0, t - self.t0) * self.speed

    def content(self, t):
        from . import screen
        img = self.reader.get(self.src_time(t))
        if img is None:
            return None
        if self.auto and self._track is None:  # analysed on first use (a short preview skips unused items)
            self._track = screen.track(self.src, zmax=self.zmax)
        cx, cy, z = screen.at(self._track, self.src_time(t)) if self.auto else (0.5, 0.5, self.fixed)
        if self.mode == "full":
            return screen.compose(img, cx, cy, z, self.ow, self.oh, self.fit)
        return screen.view(img, cx, cy, z, self.ow, self.oh)

    # --- the speaker's face bubble (full mode) ---
    def _find_face(self, frame, t):
        if 0 <= t - self._ft < 0.25:  # look again 4 times a second, found or not
            return self._fbox
        self._ft = t
        from .guard import MODEL
        if self._det is None:
            if not MODEL.exists():
                return None
            self._det = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), 0.7)
        h, w = frame.shape[:2]
        k = 640 / max(h, w)
        small = cv2.resize(frame, (int(w * k), int(h * k)))
        self._det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self._det.detect(small[..., ::-1].copy())
        if faces is not None and len(faces):
            f = max(faces, key=lambda f: f[2] * f[3])
            box = np.array([f[0] + f[2] / 2, f[1] + f[3] / 2, max(f[2], f[3])]) / k
            self._fbox = box if self._fbox is None else self._fbox * 0.6 + box * 0.4  # no jumps
            self._seen = t
        elif t - self._seen > 0.6:
            self._fbox = None  # no speaker on screen (e.g. showing a product): no bubble
        return self._fbox

    def _bubble(self, frame, t):
        fb = self._find_face(frame, t)
        H, W = self.H, self.W
        if fb is None:
            return None
        cx, cy, side = fb[0], fb[1] + fb[2] * 0.12, fb[2] * 2.1
        side = max(8, int(min(side, W, H)))
        # keep the face in the middle of the circle even at the frame edge (pad instead of shifting)
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        crop = frame[max(y0, 0):y0 + side, max(x0, 0):x0 + side]
        crop = cv2.copyMakeBorder(crop, max(-y0, 0), side - crop.shape[0] - max(-y0, 0),
                                  max(-x0, 0), side - crop.shape[1] - max(-x0, 0), cv2.BORDER_REPLICATE)
        d = int((W * 0.36) if H > W else (H * 0.3))
        crop = cv2.resize(crop, (d, d), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._bub is None:  # masks and shadow are the same every frame: build once
            ring = max(4, d // 40)
            big = d + ring * 2
            yy, xx = np.mgrid[0:big, 0:big].astype(np.float32)
            rr = np.hypot(xx - big / 2 + 0.5, yy - big / 2 + 0.5)
            outer = np.clip(big / 2 - rr, 0, 1)
            inner = np.clip(d / 2 - rr, 0, 1)
            ring_rgb = np.array(fx.rgb(self.ring), np.float32) * (outer - inner)[..., None]
            pad = 26
            sh = fx.Sprite.solid(fx.soft(np.pad(outer, pad), 14) * 0.5, "#000000")
            self._bub = (ring, big, outer, inner, ring_rgb, pad, fx.Sprite.blank(sh.h, sh.w).over(sh, 0, 8))
        ring, big, outer, inner, ring_rgb, pad, shadow = self._bub
        pic = np.zeros((big, big, 3), np.float32)
        pic[ring:ring + d, ring:ring + d] = crop
        sp = fx.Sprite(pic * inner[..., None] + ring_rgb, outer)
        return fx.Sprite(shadow.rgb.copy(), shadow.a.copy()).over(sp, pad, pad)

    def draw(self, frame, t):
        s = self.state(t)
        if s is None or s.alpha <= 0.003:
            return
        bubble = self._bubble(frame, t) if self.mode == "full" and self.face else None
        img = self.content(t)
        if img is None:
            return
        a = np.ones(img.shape[:2], np.float32) if self.mask is None else self.mask
        sp = fx.Sprite(img.astype(np.float32) * a[..., None], a.copy())
        if self.shadow is not None:
            sp = fx.Sprite.blank(self.shadow.h, self.shadow.w).over(self.shadow, 0, 12).over(sp, self.pad, self.pad)
        out = sp.transformed(scale=s.scale, blur=s.blur, alpha=s.alpha)
        fx.place(frame, out, self.x * self.W + s.dx, self.y * self.H + s.dy)
        if bubble is not None:
            m = int(min(self.W, self.H) * 0.045)
            right = self.face != "left"
            bx = self.W - m - bubble.w / 2 + 26 if right else m + bubble.w / 2 - 26
            by = self.H - m - bubble.h / 2 + 26
            fx.place(frame, bubble.transformed(scale=0.85 + 0.15 * min(1, s.alpha), alpha=s.alpha), bx, by)


class BRollLayer(ScreenLayer):
    """Cutaway footage (video or photo) over the talking head; the voice keeps playing.

    enter / exit: cut | fade | slide | push-up | zoom | wipe | blur
    Photos (and video unless "move": false) get a slow push-in so they never look frozen.
    """
    kind = "broll"
    z = 4
    TRANS = ("cut", "fade", "slide", "push-up", "zoom", "wipe", "blur")

    def __init__(self, item, theme, words, W, H):
        it = dict(item, mode="full", zoom=False, face=item.get("face", False), fit=item.get("fit", "cover"))
        if "until" not in it and "for" not in it:
            it["for"] = 2.5  # a cutaway is short by default
        super().__init__(it, theme, words, W, H)
        self.trans_in = item.get("enter", "cut")
        self.trans_out = item.get("exit", "cut")
        for tr in (self.trans_in, self.trans_out):
            if tr not in self.TRANS:
                raise ValueError(f"broll transition «{tr}»: use one of {', '.join(self.TRANS)}")
        self.tin = float(item.get("in", 0.0 if self.trans_in == "cut" else 0.35))
        self.tout = float(item.get("out", 0.0 if self.trans_out == "cut" else 0.3))
        room = max(self.t1 - self.t0, 0.05) * 0.8  # a short cutaway: both transitions still fit
        if self.tin + self.tout > room:
            k = room / (self.tin + self.tout)
            self.tin, self.tout = self.tin * k, self.tout * k
        self.enter, self.exit = "none", "none"  # sounds come from the transition (sfx.py)
        self.push = float(item.get("push", 1.08)) if item.get("move", True) else 1.0

    def state(self, t):  # visibility only; the look is done in draw()
        return None if not (self.t0 <= t <= self.t1) else moves.State()

    def content(self, t):
        from . import screen
        img = self.reader.get(self.src_time(t))
        if img is None:
            return None
        p = (t - self.t0) / max(self.t1 - self.t0, 0.01)
        z = 1 + (self.push - 1) * p
        return screen.compose(img, 0.5, 0.5, z, self.W, self.H, self.fit)

    def _amount(self, t):
        """(name, p) for the running transition; p goes 0 -> 1 as the cutaway takes over."""
        if self.tin > 0 and t < self.t0 + self.tin:
            return self.trans_in, moves.out_cubic(moves.clamp((t - self.t0) / self.tin)), True
        if self.tout > 0 and t > self.t1 - self.tout:
            return self.trans_out, moves.in_cubic(moves.clamp((self.t1 - t) / self.tout)), False
        return "cut", 1.0, True

    def draw(self, frame, t):
        if not (self.t0 <= t <= self.t1):
            return
        bubble = self._bubble(frame, t) if self.face else None
        img = self.content(t)
        if img is None:
            return
        name, p, coming = self._amount(t)
        H, W = self.H, self.W
        if p >= 0.999 or name == "cut":
            frame[:] = img
        elif name == "fade":
            frame[:] = (img.astype(np.float32) * p + frame.astype(np.float32) * (1 - p)).astype(np.uint8)
        elif name in ("slide", "push-up"):
            # in from the right (Arabic reading direction) / from below; out the same way it came
            off = int(round((1 - p) * (W if name == "slide" else H)))
            if name == "slide":
                frame[:, off:] = img[:, :W - off] if off < W else frame[:, off:]
            else:
                frame[off:] = img[:H - off] if off < H else frame[off:]
        elif name == "zoom":
            k = 1.25 - 0.25 * p
            big = cv2.resize(img, (int(W * k), int(H * k)), interpolation=cv2.INTER_LINEAR)
            y0, x0 = (big.shape[0] - H) // 2, (big.shape[1] - W) // 2
            frame[:] = (big[y0:y0 + H, x0:x0 + W].astype(np.float32) * p + frame.astype(np.float32) * (1 - p)).astype(np.uint8)
        elif name == "wipe":
            x = int(round(W * (1 - p)))  # revealed from the right edge
            frame[:, x:] = img[:, x:]
        elif name == "blur":
            r = (1 - p) * 18
            im = cv2.GaussianBlur(img, (0, 0), r) if r > 0.5 else img
            frame[:] = (im.astype(np.float32) * p + frame.astype(np.float32) * (1 - p)).astype(np.uint8)
        if bubble is not None:
            m = int(min(W, H) * 0.045)
            right = self.face != "left"
            bx = W - m - bubble.w / 2 + 26 if right else m + bubble.w / 2 - 26
            fx.place(frame, bubble.transformed(alpha=p if name != "cut" else 1.0), bx, H - m - bubble.h / 2 + 26)


class Captions(Layer):
    """Word-timed captions in small chunks; current word gets the active colour."""
    z = 5

    def __init__(self, words, theme, W, H, cfg):
        st = dict(theme["caption"])
        st.update({k: v for k, v in cfg.items() if k not in ("on",)})
        super().__init__(0, 1e9)
        self.W, self.H, self.st, self.theme = W, H, st, theme
        self.font = st.get("font", theme["fonts"]["caption"])
        self.y = st.get("y_wide", 0.85) if landscape(W, H) else st.get("y", 0.74)
        self.mode = st.get("mode", "karaoke")
        self.chunks = self._chunk(words, st.get("max_words", 3), st.get("max_chars", 24))
        self._cache = {}
        self.blockers: list[Layer] = []

    @staticmethod
    def _chunk(words, max_words, max_chars):
        out, cur = [], []
        for i, w in enumerate(words):
            gap = (w["s"] - cur[-1]["e"]) if cur else 0
            text_len = sum(len(x["w"]) + 1 for x in cur) + len(w["w"])
            if cur and (len(cur) >= max_words or text_len > max_chars or gap > 0.45):
                out.append(cur)
                cur = []
            cur.append(w)
            if re.search(r"[.!؟?،,]$", w["w"]):
                out.append(cur)
                cur = []
        if cur:
            out.append(cur)
        res = []
        for i, c in enumerate(out):
            end = c[-1]["e"] + 0.25
            if i + 1 < len(out):
                end = min(end, out[i + 1][0]["s"])
            res.append((c[0]["s"], end, c))
        return res

    def _sprites(self, idx):
        if idx in self._cache:
            return self._cache[idx]
        st, th = self.st, self.theme
        c = self.chunks[idx][2]
        s = " ".join(re.sub(r"[.،,]$", "", w["w"]) for w in c)
        px = int(st.get("size", 64) * unit(self.W, self.H))
        ts = text.render(s, self.font, px, max_w=int(self.W * (0.6 if landscape(self.W, self.H) else 0.82)))
        base = fx.text_sprite(ts, color_of(th, st.get("color")), shadow=st.get("shadow", 0),
                              stroke=st.get("stroke", 0), stroke_color=color_of(th, st.get("stroke_color", "ink")),
                              box=resolve_box(th, st.get("box")))
        off = base.text_offset
        A = np.pad(ts.alpha, off)
        boxes = []
        for wd in ts.words:
            y0 = ts.baseline[wd.line] - ts.line_h
            boxes.append((off + max(y0, 0), off + y0 + int(ts.line_h * 1.4), off + wd.x0 - 3, off + wd.x1 + 3))
        act = color_of(th, st.get("active", "accent"))
        self._cache[idx] = (base, A, boxes, act)
        if len(self._cache) > 30:
            self._cache.pop(next(iter(self._cache)))
        return self._cache[idx]

    def draw(self, frame, t):
        if any(b.visible(t) for b in self.blockers):
            return
        last = len(self.chunks) - 1
        for i, (t0, t1, c) in enumerate(self.chunks):
            if t0 <= t < t1 or (i == last and t == t1):
                base, A, boxes, act = self._sprites(i)
                sp = base
                if self.mode in ("karaoke", "pill"):
                    j = max((k for k, w in enumerate(c) if w["s"] <= t), default=None)
                    if j is not None and j < len(boxes):
                        y0, y1, x0, x1 = boxes[j]
                        m = np.zeros_like(A)
                        m[y0:y1, x0:x1] = 1
                        if self.mode == "pill":  # the spoken word sits on a coloured pill, under the letters
                            sp = fx.Sprite(np.zeros_like(base.rgb), np.zeros_like(base.a), base.glass, base.glass_blur)
                            ph, pw = y1 - y0, x1 - x0 + 16
                            pill = fx.rounded_rect(ph, pw, ph // 3)
                            sp.over(fx.Sprite.solid(pill, act), x0 - 8, y0)
                            sp.over(fx.Sprite(base.rgb, base.a))
                            sp.over(fx.Sprite.solid(A * m, color_of(self.theme, self.st.get("on_pill", "ink"))))
                        else:
                            sp = fx.Sprite(base.rgb.copy(), base.a.copy(), base.glass, base.glass_blur)
                            sp.over(fx.Sprite.solid(A * m, act))
                p = moves.clamp((t - t0) / 0.14)
                sc = 0.9 + 0.1 * moves.out_back(p, 2.0)
                out = sp.transformed(scale=sc, alpha=moves.clamp(p * 2.5))
                fx.place(frame, out, self.W / 2, self.y * self.H)
                return


def caption_cfg(plan: dict) -> dict:
    """captions.show: "auto" (hide while a title is up) | "always" (with titles) | "off"."""
    cap = plan.get("captions", {})
    if cap is False:
        cap = {"show": "off"}
    cap = dict(cap)
    if "show" not in cap:
        cap["show"] = "auto" if cap.get("on", True) else "off"
    return cap


def build(plan: dict, theme: dict, words: list[dict], W: int, H: int):
    layers, cam, explicit = [], [], set()
    for item in plan.get("items", []):
        k = item.get("kind", "title")
        n_before = len(layers)
        if k in ("title", "tag", "note"):
            layers.append(TextLayer(item, theme, words, W, H, k))
        elif k == "number":
            layers.append(NumberLayer(item, theme, words, W, H))
        elif k == "shape":
            layers.append(ShapeLayer(item, theme, words, W, H))
        elif k == "image":
            layers.append(ImageLayer(item, theme, words, W, H))
        elif k == "screen":
            layers.append(ScreenLayer(item, theme, words, W, H))
        elif k == "broll":
            layers.append(BRollLayer(item, theme, words, W, H))
        elif k in ("zoom", "push", "flash", "shake"):
            t0, t1 = span(item, words, default_len=1.2 if k != "push" else 4)
            cam.append(dict(item, kind=k, t0=t0, t1=t1))
        else:
            raise ValueError(f"unknown kind: {k}")
        if len(layers) > n_before:
            layers[-1].sfx = item.get("sfx")
        if "pos" in item and len(layers) > n_before:
            explicit.add(id(layers[-1]))
    texts = [l for l in layers if isinstance(l, TextLayer)]
    for l in layers:
        if isinstance(l, ShapeLayer) and l.near:
            q = norm(l.near)
            tg = next((x for x in texts if q in norm(x.text) or norm(x.text) in q), None)
            if tg is None:
                raise ValueError(f"near: no text item matches «{l.near}»")
            l.target = tg
            l.z = tg.z + 5  # drawn on top of the text it marks
            explicit.add(id(l))  # follows its text; the guard moves the text instead
            if l.t1 <= l.t0:
                l.t0, l.t1 = tg.t0 + 0.15, tg.t1
    cap = caption_cfg(plan)
    if cap["show"] != "off":
        c = Captions(words, theme, W, H, cap)
        hide = cap.get("hide_under", ["title", "note", "number"])
        c.show = cap["show"]
        c.hide_kinds = set(hide) if cap["show"] == "auto" else set()
        c.blockers = [l for l in layers if getattr(l, "kind", "") in c.hide_kinds]
        layers.append(c)
    layers.sort(key=lambda l: l.z)
    return layers, cam, explicit


def camera(frame: np.ndarray, t: float, cam: list[dict]) -> np.ndarray:
    """Zoom / push / shake / flash applied to the video frame."""
    z, dx, dy, flash = 1.0, 0.0, 0.0, 0.0
    for c in cam:
        if not (c["t0"] <= t <= c["t1"]):
            continue
        k = c["kind"]
        if k == "zoom":
            amt = float(c.get("zoom", 1.15)) - 1
            a = moves.out_cubic(moves.clamp((t - c["t0"]) / 0.22))
            b = 1 - moves.clamp((t - (c["t1"] - 0.3)) / 0.3) if c.get("ease_out", True) else 1
            z *= 1 + amt * min(a, b)
        elif k == "push":
            amt = float(c.get("zoom", 1.08)) - 1
            z *= 1 + amt * (t - c["t0"]) / max(c["t1"] - c["t0"], 0.01)
        elif k == "shake":
            k_ = 1 - (t - c["t0"]) / max(c["t1"] - c["t0"], 0.01)
            amp = float(c.get("amount", 14)) * k_
            dx += amp * math.sin(t * 83)
            dy += amp * math.cos(t * 61)
        elif k == "flash":
            p = (t - c["t0"]) / max(c["t1"] - c["t0"], 0.01)
            flash = max(flash, (1 - p) ** 2 * float(c.get("amount", 0.8)))
    if z != 1.0 or dx or dy:
        H, W = frame.shape[:2]
        fy = float(next((c.get("focus_y", 0.4) for c in cam if c["t0"] <= t <= c["t1"]), 0.4))
        M = np.array([[z, 0, (1 - z) * W / 2 + dx], [0, z, (1 - z) * H * fy + dy]], np.float32)
        frame = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if flash > 0.002:
        frame = (frame.astype(np.float32) * (1 - flash) + 255 * flash).astype(np.uint8)
    return frame
