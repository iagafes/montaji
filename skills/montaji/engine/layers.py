"""Turn plan items into drawable layers."""
from __future__ import annotations

import sys
import math
import random
import re
from pathlib import Path

import cv2
import numpy as np

from . import fx, moves, shapes, text

ARABIC_POOL = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
LATIN_POOL = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789#$%&@"
CLASSIC_ONLY = {"write", "dots", "marker", "glitch", "knockout"}  # text moves only the classic drawing makes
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


# ---------------- kashida (fx "stretch") ----------------
NO_LEFT_JOIN = set("اأإآٱدذرزوؤةءى")  # letters that never join the next one: no tatweel after them
TATWEEL = "\u0640"


def _ar_letter(c: str) -> bool:
    return "\u0620" <= c <= "\u064A" or c in "پچژگکیٹ"


def kashida_spot(word: str) -> int | None:
    """Where a tatweel goes in this word: before its last joined letter (the calligrapher's usual place)."""
    idx = [i for i, c in enumerate(word) if _ar_letter(c)]
    best = None
    for a, b in zip(idx, idx[1:]):
        if word[a] in NO_LEFT_JOIN or word[b] == "ء" or any(not TASHKEEL.match(c) for c in word[a + 1:b]):
            continue  # does not join, or something other than a mark sits between
        if word[a] == "ل" and word[b] in "اأإآٱ":
            continue  # lam-alef is one shape
        best = b
    return best


def kashida_word(text: str, want: str | None = None, marks=()) -> int | None:
    """Which word of the text gets stretched: the one asked for, else a marked one, else the longest that can."""
    ws = text.split(" ")
    ok = [i for i, w in enumerate(ws) if kashida_spot(w) is not None]
    if not ok:
        return None
    for q in ([want] if want else []) + list(marks):
        hit = [i for i in ok if norm(q) and norm(q) == norm(ws[i])]
        if hit:
            return hit[0]
    return max(ok, key=lambda i: sum(_ar_letter(c) for c in ws[i]))


def kashida_text(text: str, wi: int | None, n: int) -> str:
    if wi is None or n <= 0:
        return text
    ws = text.split(" ")
    k = kashida_spot(ws[wi])
    ws[wi] = ws[wi][:k] + TATWEEL * n + ws[wi][k:]
    return " ".join(ws)


# ---------------- timing ----------------
def find_word(words, query: str, after: float = -1.0):
    """'السعر' / 'السعر#2' / 'نزل سعره' -> (start, end) on the cut timeline."""
    nth = 1
    m = re.match(r"^(.*\S)#(\d+)$", query.strip())
    if m and int(m.group(2)) > 0:  # «السعر#2» = the second time; a «#» inside a word (C#) is just text
        query, nth = m.group(1), int(m.group(2))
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


def _rgb(c):
    c = str(c).lstrip("#")
    try:
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) if len(c) >= 6 else None
    except ValueError:
        return None


def mark_color(theme, st):
    """The highlight colour for marked words: kept when it stands out from the rest of the words and from the
    box behind them, otherwise the theme colour that stands out most (a mark that vanishes is no mark)."""
    want = color_of(theme, st.get("mark_color", "accent"))
    box = resolve_box(theme, st.get("box"))
    bc = _rgb(box.get("color")) if box and box.get("kind", "solid") in ("solid", "glass") and box.get("opacity", 1) >= 0.5 else None
    tc = _rgb(color_of(theme, st.get("color")))

    def dist(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5

    def ok(c):
        r = _rgb(c)
        return r is not None and (tc is None or dist(r, tc) >= 90) and (bc is None or dist(r, bc) >= 120)

    if ok(want) or _rgb(want) is None:
        return want

    def score(c):
        r = _rgb(c)
        return -1 if r is None else min(dist(r, tc) if tc else 999, dist(r, bc) if bc else 999)
    cols = theme["colors"]
    opts = [cols.get("accent"), cols.get("accent2"), color_of(theme, st.get("stroke_color", "ink")), cols.get("ink"), cols.get("text"), "#FFD60A", "#FFFFFF", "#111111"]
    return max((c for c in opts if c), key=score)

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
    behind = False  # "behind": true in the plan: drawn behind the person (needs the person cut-out)

    def __init__(self, t0, t1, enter="fade", fx_=(), exit_="fade", tin=0.35, tout=0.3, x=0.5, y=0.5):
        self.t0, self.t1 = t0, t1
        self.enter, self.fx, self.exit = enter, list(fx_), exit_
        self.tin, self.tout = tin, tout
        self.x, self.y = x, y

    def state(self, t):
        s = moves.evaluate(t, self.t0, self.t1, self.enter, self.fx, self.exit, self.tin, self.tout)
        fa = getattr(self, "_fa", 1.0) * getattr(getattr(self, "target", None), "_fa", 1.0)  # fades while its hand / face (or its title's) is lost
        if s is not None and fa < 1.0:
            s.alpha *= fa
        return s

    def visible(self, t):
        return not getattr(self, "gone", False) and self.t0 <= t <= self.t1 and getattr(self, "_fa", 1.0) > 0.003  # a lost target hides nothing

    def draw(self, frame, t):
        raise NotImplementedError


def draw_web(frame, frames, info, k, cx, cy, blur=22, scale=1.0, alpha=1.0, dx=0.0, dy=0.0):
    """Composite frame k of a browser drawing whose crop centre goes to (cx, cy)."""
    k = min(len(frames) - 1, max(0, k))
    f = np.asarray(frames[k])
    a = f[..., 3].astype(np.float32) / 255
    g = np.asarray(info["glass"][k]).astype(np.float32) / 255 if info.get("glass") is not None else None
    if a.max() <= 0.003 and (g is None or g.max() <= 0.003):
        return
    sp = fx.Sprite(f[..., :3][..., ::-1].astype(np.float32) * a[..., None], a, g, blur)
    if scale != 1 or alpha < 1:
        sp = sp.transformed(scale=scale, alpha=alpha)
    fx.place(frame, sp, cx + dx, cy + dy)


def web_times(t0, t1, fps, t_off=0.0):
    """Video frame numbers m0..m1 inside [t0, t1] and their times from t0 (frames fall on t_off + m / fps)."""
    m0 = math.ceil((t0 - t_off) * fps - 1e-6)
    m1 = math.floor((t1 - t_off) * fps + 1e-6)
    if m1 < m0:
        raise ValueError("too short to draw")
    return m0, [t_off + m / fps - t0 for m in range(m0, m1 + 1)]


def web_render(lay, page, vars_, fps, t_off, text_="", font=None, log=None):
    """Draw one engine element with the browser at the exact video frame times.
    Returns the tuple the draw code keeps: (frames, info, ox, oy, fps, t_off, m0)."""
    from . import web
    m0, times = web_times(lay.t0, lay.t1, fps, t_off)
    data = {"text": text_, "vars": vars_, "dur": lay.t1 - lay.t0, "fps": fps, "W": lay.W, "H": lay.H,
            "clip": True, "canvas": (lay.W * 2, lay.H * 2)}  # room to grow past any edge before it is moved
    if font:
        data["font"] = font
    frames, info = web.html_frames(web.LIB / page, getattr(lay, "theme", {}) or {}, data, len(times), fps, lay.W, lay.H, log, times=times)
    x0, y0, x1, y1 = info["crop"]
    cw, ch = data["canvas"]
    return frames, info, (x0 + x1) / 2 - cw / 2, (y0 + y1) / 2 - ch / 2, fps, t_off, m0


def web_frame(lay, frame, t, ax, ay, blur=22):
    """Put the browser's picture for time t with its anchor at (ax, ay). False = nothing drawn there."""
    frames, info, ox, oy, fps, t_off, m0 = lay.web
    k = int(round((t - t_off) * fps)) - m0
    if not 0 <= k < len(frames):
        return False
    draw_web(frame, frames, info, k, ax + ox, ay + oy, blur=blur, alpha=getattr(lay, "_fa", 1.0) * getattr(getattr(lay, "target", None), "_fa", 1.0))
    return True


def _glitch_sprite(sp, g, t):
    """Colour channels pulled apart and a few rows torn sideways."""
    rng = np.random.default_rng(int(t * 30) + 3)
    sh = max(1, int(sp.w * 0.02 * g + 2))
    pad = sh * 2
    rgb = np.pad(sp.rgb, ((0, 0), (pad, pad), (0, 0)))
    a = np.pad(sp.a, ((0, 0), (pad, pad)))
    r = np.roll(rgb[..., 0], sh, axis=1)
    b = np.roll(rgb[..., 2], -sh, axis=1)
    ar, ab = np.roll(a, sh, axis=1), np.roll(a, -sh, axis=1)
    out = np.stack([r, rgb[..., 1], b], -1)
    a2 = np.maximum(a, np.maximum(ar, ab) * 0.85)
    for _ in range(int(2 + 5 * g)):
        y0 = int(rng.integers(0, max(1, sp.h - 4)))
        h = int(rng.integers(3, max(4, sp.h // 8)))
        dx = int(rng.normal() * sp.w * 0.04 * g)
        out[y0:y0 + h] = np.roll(out[y0:y0 + h], dx, axis=1)
        a2[y0:y0 + h] = np.roll(a2[y0:y0 + h], dx, axis=1)
    return fx.Sprite(out, a2)


class TextLayer(Layer):
    kind = "text"
    z = 20

    def __init__(self, item, theme, words, W, H, style_key):
        st = dict(theme.get(style_key, {}))
        st.update({k: v for k, v in item.items() if k in ("size", "color", "box", "shadow", "shadow_strength", "glow", "stroke")})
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
        # the stretch works on the words in order (any run of spaces is one gap; a typed line break stays a break)
        self._kwords = self.text.split()
        self.kword = kashida_word(" ".join(self._kwords), item.get("stretch_word"), self.mark) if "stretch" in self.fx else None
        self.kmax = max(1, min(int(item.get("kashida", 6)), 20))
        self.klines = None
        if self.kword is not None:  # the lines are fixed by the fully stretched look: no jump to a new line mid-move
            px = int(st.get("size", 90) * unit(W, H))
            maxw = int(W * st.get("width", 0.62 if landscape(W, H) else 0.84)) - 8  # a little spare for the browser
            full = kashida_text(" ".join(self._kwords), self.kword, self.kmax).split(" ")
            i, lines = 0, []
            for part in self.text.split("\n"):  # each typed line keeps its words, then wrap like the drawing will
                k = len(part.split())
                if k:
                    lines.append(" ".join(full[i:i + k]))
                    i += k
            self.klines = [len(x.split()) for x in text.wrap("\n".join(lines), self.font, px, maxw)]
        self._kcache = {}
        self.swap = [str(x) for x in item.get("swap", [])]
        if self.swap and self.swap[0] != self.text:
            self.swap = [self.text] + self.swap
        self.swap_every = float(item.get("every", 0.9))
        self.typing = self.enter if self.enter in ("type", "decrypt") else None
        if self.typing and "in" not in item:  # typing needs time: about 20 letters a second, never over 1.8 s
            self.tin = min(1.8, 0.05 * len(self.text) + 0.15)
        self._tfull = self.text
        if self.typing:  # the lines are fixed by the whole text: a word never jumps to the next line mid-typing
            px = int(st.get("size", 90) * unit(W, H))
            maxw = int(W * st.get("width", 0.62 if landscape(W, H) else 0.84)) - 8
            self._tfull = "\n".join(text.wrap(self.text, self.font, px, maxw))
        self._labelled = self.kword is not None or bool(self.swap) or bool(self.typing)
        self.dots = None  # "dots" enter: the dotless writing first, then the dots fall into place
        # built at full stretch first: the guard places it by its widest look
        widest = max(self.swap, key=len) if self.swap else self.text
        self._build(widest if self.kword is None else self._ktext(self.kmax))
        self._klabel = (widest if self.swap else None) if self.kword is None else self._ktext(self.kmax)
        if self.swap:  # the guard placed it by its widest word; drawing starts from the first
            self._kashida_to(self.text)

    def _build(self, s):
        st, th = self.st, self.theme
        px = int(st.get("size", 90) * unit(self.W, self.H))
        maxw = int(self.W * st.get("width", 0.62 if landscape(self.W, self.H) else 0.84))
        self.ts = text.render(s, self.font, px, max_w=maxw)
        kw = dict(stroke=st.get("stroke", 0), stroke_color=color_of(th, st.get("stroke_color", "ink")),
                  shadow=st.get("shadow", 0), glow=st.get("glow", 0), box=resolve_box(th, st.get("box")),
                  shadow_strength=st.get("shadow_strength", 0.55))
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
            self.mark_sp = fx.Sprite.solid(A, mark_color(th, self.st))

    def web_vars(self) -> dict:
        st, th = self.st, self.theme
        return {"st": {k: st[k] for k in ("size", "shadow", "shadow_strength", "glow", "stroke") if k in st},
                "u": unit(self.W, self.H), "color": color_of(th, st.get("color")), "font": self.font,
                "maxw": st.get("width", 0.62 if landscape(self.W, self.H) else 0.84),
                "box": resolve_box(th, st.get("box")), "stroke_color": color_of(th, st.get("stroke_color", "ink")),
                "mark": list(self.mark), "mark_color": mark_color(th, st),
                "enter": self.enter, "fx": list(self.fx), "exit": self.exit, "tin": self.tin, "tout": self.tout, "rot": self.rot,
                **self._metrics()}

    def _metrics(self) -> dict:
        """The classic drawing's line step and text height, so the browser's box comes out the same size."""
        try:
            px = int(self.st.get("size", 90) * unit(self.W, self.H))
            face = text._ft_face(text.font_path(self.font), px)
            asc, desc = face.size.ascender / 64, -face.size.descender / 64
            line_h = int(round(px * 1.25))
            return {"line_h": line_h, "vextra": asc + desc + 4 + 2 * int(px * 0.30) - line_h}
        except Exception:
            return {}

    def label_at(self, t):
        """The text at time t from the item's start: differs from `text` while a word stretches, while it is
        being typed or decoded, and for each word of a "swap" list."""
        if not self._labelled:
            return None
        if self.swap:
            return self.swap[min(int(max(t, 0) / max(self.swap_every, 0.1)), len(self.swap) - 1)]
        if self.typing:
            p = moves.clamp(t / max(self.tin, 0.01))
            full = self._tfull
            k = int(round(p * len(full)))
            if self.typing == "type":
                return full[:max(k, 1)].rstrip("\n") or full[:1]
            rng = random.Random(int(t * 24))
            pool = ARABIC_POOL if any("\u0600" <= c <= "\u06ff" for c in full) else LATIN_POOL
            return "".join(c if i < k or c in " \n" else rng.choice(pool) for i, c in enumerate(full))
        s = moves.evaluate(self.t0 + t, self.t0, self.t1, self.enter, self.fx, self.exit, self.tin, self.tout)
        k = 0.0 if s is None or s.kashida < 0 else s.kashida
        return self._ktext(int(round(k * self.kmax)))

    def _ktext(self, n):
        ws = kashida_text(" ".join(self._kwords), self.kword, n).split(" ")
        if not self.klines:
            return " ".join(ws)
        lines, i = [], 0
        for c in self.klines:
            lines.append(" ".join(ws[i:i + c]))
            i += c
        return "\n".join(lines)

    def web_labels(self, times):
        if not self._labelled:
            return None
        return [self.label_at(x) for x in times]

    def _kashida_to(self, label):
        if label is None or label == self._klabel:
            return
        if self._klabel is not None:
            if len(self._kcache) > 300:
                self._kcache.clear()
            self._kcache[self._klabel] = (self.ts, self.sp, self.off, self.mark_sp)
        if label in self._kcache:
            self.ts, self.sp, self.off, self.mark_sp = self._kcache[label]
        else:
            self._build(label)
        self._klabel = label
        self.dots = None  # the falling dots belong to the text now shown: found again for it

    def use_web(self, fps, log=None, t_off=0.0):
        """Draw this text with the browser (same style, same move names, finer motion). Python stays the fallback.
        Frames are drawn at the exact times the video frames fall on (t_off + m / fps), not a grid from t0."""
        from . import web
        only = CLASSIC_ONLY & ({self.enter, self.exit} | set(self.fx))
        if only:
            raise ValueError(f"«{', '.join(sorted(only))}» is drawn by the classic way")
        fp = Path(text.font_path(self.font)).resolve()
        if fp.parent != web.FONTS.resolve():  # a font of your own: the classic drawing knows it, the page would guess
            raise ValueError(f"font {fp.name} is not one of montaji's fonts")
        m0, times = web_times(self.t0, self.t1, fps, t_off)
        vars_ = self.web_vars()
        vars_["font"] = fp.stem
        labels = self.web_labels(times)
        if labels is not None:
            vars_["labels"], vars_["ltimes"] = labels, [round(x, 6) for x in times]
        self.web = web_render(self, "_text.html", vars_, fps, t_off, self.text, fp.stem, log)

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
        if getattr(self, "web", None):
            if not self.visible(t):
                return
            web_frame(self, frame, t, self.x * self.W, self.y * self.H, blur=(self.st.get("box") or {}).get("blur", 22))
            return
        s = self.state(t)
        if s is None or s.alpha <= 0.003:
            return
        if self._labelled and type(self).label_at is TextLayer.label_at:
            self._kashida_to(self.label_at(t - self.t0))
        sp = self.sp
        if self.mark_sp is not None and "marker" not in self.fx:
            sp = fx.Sprite(sp.rgb.copy(), sp.a.copy(), sp.glass, sp.glass_blur).over(self.mark_sp)
        if s.marker > 0 and self.mark:  # over the box (if any), under the letters
            letters = fx.Sprite.solid(np.pad(self.ts.alpha, self.off), color_of(self.theme, self.st.get("color")))
            sp = fx.Sprite(sp.rgb.copy(), sp.a.copy(), sp.glass, sp.glass_blur).over(self._marker(s.marker)).over(letters)
        if s.dots < 1:
            sp = self._dots(sp, s.dots)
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
        if s.write < 1:
            wm = self._write_mask(sp, s.write)
            mask = wm if mask is None else mask * wm
        out = sp.transformed(scale=s.scale, blur=s.blur, alpha=s.alpha, mask=mask)
        out = rotate(out, self.rot + s.rot)
        if s.glitch > 0.02:
            out = _glitch_sprite(out, s.glitch, t)
        cx, cy = self.x * self.W + s.dx, self.y * self.H + s.dy
        if s.knockout > 0.01:  # the letters become windows onto the video; everything around goes dark
            A = np.zeros(frame.shape, np.uint8)
            fx.place(A, fx.Sprite.solid(np.clip(out.a, 0, 1), "#FFFFFF"), cx, cy)
            A = A[..., :1].astype(np.float32) / 255
            k = s.knockout
            f = frame.astype(np.float32)
            frame[:] = np.clip(f * (1 - 0.78 * k * (1 - A)) * (1 + 0.12 * k * A), 0, 255).astype(np.uint8)
            if k >= 0.99:
                return
            out = out.transformed(alpha=1 - k)
        fx.place(frame, out, cx, cy)

    def _marker(self, p):
        """A highlighter stroke behind the marked words, drawn in reading direction."""
        marks = [norm(m) for m in self.mark]
        A = np.zeros_like(self.sp.a)
        rtl = any("\u0600" <= c <= "\u06ff" for c in self.text)
        lh = self.ts.line_h
        for wd in self.ts.words:
            if norm(wd.text) not in marks:
                continue
            y0 = self.off + self.ts.baseline[wd.line] - int(lh * 0.62)
            y1 = self.off + self.ts.baseline[wd.line] + int(lh * 0.16)
            x0, x1 = self.off + wd.x0 - 10, self.off + wd.x1 + 10
            n = int((x1 - x0) * p)
            if n <= 0:
                continue
            xs = slice(x1 - n, x1) if rtl else slice(x0, x0 + n)
            A[max(y0, 0):y1, xs] = 0.9
        A = cv2.GaussianBlur(A, (0, 0), 1.5)
        return fx.Sprite.solid(A, mark_color(self.theme, self.st))

    def _write_mask(self, sp, p):
        """Line after line, each line appears in reading direction with a soft pen edge."""
        m = np.zeros_like(sp.a)
        lines = sorted({wd.line for wd in self.ts.words})
        if not lines:
            return m + 1
        rtl = any("\u0600" <= c <= "\u06ff" for c in self.text)
        lh = self.ts.line_h
        n = len(lines)
        xx = np.arange(sp.w, dtype=np.float32)
        for i, ln in enumerate(lines):
            q = moves.clamp(p * n - i)
            if q <= 0:
                continue
            ws = [wd for wd in self.ts.words if wd.line == ln]
            x0, x1 = self.off + min(w.x0 for w in ws) - 8, self.off + max(w.x1 for w in ws) + 8
            edge = (x1 - (x1 - x0) * q) if rtl else (x0 + (x1 - x0) * q)
            soft = max(6.0, lh * 0.25)
            row = np.clip(((xx - edge) if rtl else (edge - xx)) / soft + 0.5, 0, 1)
            y0 = max(self.off + self.ts.baseline[ln] - int(lh * 1.05), 0)
            y1 = self.off + self.ts.baseline[ln] + int(lh * 0.45)
            m[y0:y1] = np.maximum(m[y0:y1], row[None, :])
        if self.st.get("box"):
            m = np.maximum(m, moves.clamp(p * 4) * (1 - np.pad(self.ts.alpha, self.off)) * (sp.a > 0.01))
        return m

    def _dots(self, sp, p):
        """The writing without its dots first; the dots fall in from above and settle with a small bounce."""
        if self.dots is None:  # the dots are the small separate marks of the writing (and the hamzas)
            full = np.pad(self.ts.alpha, self.off)
            px = int(self.st.get("size", 90) * unit(self.W, self.H))
            n, lab, stats, _ = cv2.connectedComponentsWithStats((full > 0.35).astype(np.uint8), 8)
            small = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] < 0.05 * px * px
                     and stats[i, cv2.CC_STAT_HEIGHT] < 0.32 * px and stats[i, cv2.CC_STAT_WIDTH] < 0.5 * px]
            if small:
                d = np.isin(lab, small).astype(np.uint8)
                d = cv2.dilate(d, np.ones((3, 3), np.uint8)).astype(np.float32) * full
                self.dots = (d, full)
            else:
                self.dots = False
        if not self.dots:
            return sp
        d, full = self.dots
        e = moves.out_back(moves.clamp((p - 0.25) / 0.75), 2.4) if p > 0.25 else 0.0
        fall = int((1 - e) * self.ts.line_h * 0.9)
        dm = np.zeros_like(d)  # moved up by `fall` (nothing wraps round from the other edge)
        if fall <= 0:
            dm = d.copy()
        elif fall < d.shape[0]:
            dm[:d.shape[0] - fall] = d[fall:]
        dm *= moves.clamp((p - 0.1) * 4)
        keep = np.clip(1 - d / np.maximum(full, 1e-3), 0, 1)  # the letters without their dots
        a_new = np.clip(sp.a * keep + dm, 0, 1)
        rgb = sp.rgb / np.maximum(sp.a, 1e-3)[..., None]  # un-premultiply, then the dots take the text colour
        solid = rgb[(sp.a > 0.9) & (full > 0.9)]
        col = np.median(solid, 0) if len(solid) else np.array([255, 255, 255], np.float32)
        rgb = np.where((dm > 0.01)[..., None] & (sp.a < 0.5)[..., None], col, rgb)
        return fx.Sprite(rgb * a_new[..., None], a_new, sp.glass, sp.glass_blur)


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

    def label_at(self, t):
        """The counter text at time t (from the start of the item): one place for both drawings."""
        p = moves.out_cubic(moves.clamp(t / max(self.count, 0.01)))
        return self._fmt(self.v0 + (self.v1 - self.v0) * p)

    def web_vars(self) -> dict:
        v = super().web_vars()
        v["label0"] = self._fmt(self.v0)
        return v

    def web_labels(self, times):
        return [self.label_at(t) for t in times]

    def draw(self, frame, t):
        if getattr(self, "web", None):
            return TextLayer.draw(self, frame, t)
        if not self.visible(t):
            return
        label = self.label_at(t - self.t0)
        if label not in self._cache:
            if len(self._cache) >= 400:
                self._cache.clear()
            self._build(label)
            self._cache[label] = (self.ts, self.sp, self.off, self.mark_sp)
        self.ts, self.sp, self.off, self.mark_sp = self._cache[label]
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

    def use_web(self, fps, log=None, t_off=0.0):
        """Draw this shape with the browser: an SVG line that draws itself with a glowing pen tip."""
        if isinstance(self.target, NumberLayer):  # the counter's size changes while it counts: classic follows it
            raise ValueError("follows a counter")
        if self.target is not None:  # its size comes from the text it belongs to
            self._follow(self.t0, moves.State())
        path, fill = shapes._load(self.name)
        vars_ = {"path": path, "fill": fill, "size": self.size, "aspect": self.aspect, "width": self.width,
                 "color": self.color, "glow": self.glow, "flip": self.flip, "rot": self.rot, "u": unit(self.W, self.H),
                 "enter": self.enter, "fx": list(self.fx), "exit": self.exit, "tin": self.tin, "tout": self.tout}
        self.web = web_render(self, "_shape.html", vars_, fps, t_off, log=log)

    def draw(self, frame, t):
        if getattr(self, "web", None):
            if not self.visible(t) or getattr(self.target, "_fa", 1.0) <= 0.003:
                return
            if self.target is not None:
                ax, ay = self._follow(t, moves.State())  # the page makes the shape's own motion
            else:
                ax, ay = self.x * self.W, self.y * self.H
            web_frame(self, frame, t, ax, ay)
            return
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
        self.y = st.get("y_wide", 0.85) if landscape(W, H) else st.get("y", 0.69)
        from . import safe
        if safe.tall(W, H):  # a reel: the lower part belongs to the app's own caption and buttons
            self.y = min(self.y, 0.70)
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

    def web_chunk(self, i, fps, t_off=0.0, log=None):
        """One caption chunk drawn by the browser. Only the frames that change are photographed: the
        entrance, the start of every word (the colour or pill moving over) and one still per word."""
        from . import web
        t0, t1, c = self.chunks[i]
        st, th = self.st, self.theme
        m0, times = web_times(t0, t1, fps, t_off)
        starts = [max(0.0, w["s"] - t0) for w in c]
        keys = set()
        for k, x in enumerate(times):
            if x < 0.16 or any(0 <= x - s0 < 0.14 for s0 in starts):
                keys.add(k)
        for s0 in starts:  # the settled look after each change
            k = next((k for k, x in enumerate(times) if x >= s0 + 0.14), None)
            if k is not None:
                keys.add(k)
        keys = sorted(keys | {0})
        fp = Path(text.font_path(self.font)).resolve()
        if fp.parent != web.FONTS.resolve():
            raise ValueError(f"font {fp.name} is not one of montaji's fonts")
        px = int(st.get("size", 64) * unit(self.W, self.H))
        face = text._ft_face(str(fp), px)
        line_h = int(round(px * 1.25))
        vars_ = {"st": dict({k: st[k] for k in ("shadow", "shadow_strength", "glow", "stroke") if k in st}, size=st.get("size", 64)),
                 "u": unit(self.W, self.H), "color": color_of(th, st.get("color")), "font": fp.stem,
                 "maxw": 0.6 if landscape(self.W, self.H) else 0.82, "box": resolve_box(th, st.get("box")),
                 "stroke_color": color_of(th, st.get("stroke_color", "ink")), "mark": [],
                 "enter": "cap", "fx": [], "exit": "none", "tin": 0.14, "tout": 0, "rot": 0,
                 "line_h": line_h, "vextra": face.size.ascender / 64 - face.size.descender / 64 + 4 + 2 * int(px * 0.30) - line_h,
                 "cap": {"mode": self.mode, "active": color_of(th, st.get("active", "accent")),
                         "on_pill": color_of(th, st.get("on_pill", "ink")), "starts": starts}}
        s_ = " ".join(re.sub(r"[.،,]$", "", w["w"]) for w in c)
        data = {"text": s_, "vars": vars_, "dur": t1 - t0, "fps": fps, "W": self.W, "H": self.H,
                "clip": True, "canvas": (self.W * 2, self.H * 2), "font": fp.stem}
        frames, info = web.html_frames(web.LIB / "_text.html", th, data, len(keys), fps, self.W, self.H, log,
                                       times=[times[k] for k in keys])
        x0, y0, x1, y1 = info["crop"]
        return frames, info, (x0 + x1) / 2 - self.W, (y0 + y1) / 2 - self.H, m0, keys

    def use_web(self, fps, log=None, t_off=0.0, t_end=None, workers=4):
        """Every caption chunk drawn by the browser (side by side); a chunk that fails stays classic."""
        from concurrent.futures import ThreadPoolExecutor
        todo = [i for i, (t0, t1, _) in enumerate(self.chunks) if t1 >= t_off and (t_end is None or t0 <= t_end)
                and not any(b.visible(t0) and b.visible(t1) and not getattr(b, "follow", None) for b in self.blockers)]  # a chunk a title hides all along is never seen
        self.web, self.web_fps, self.web_off = {}, fps, t_off

        def one(i):
            try:
                self.web[i] = self.web_chunk(i, fps, t_off, log)
                return True
            except Exception as e:
                print(f"web: caption «{' '.join(w['w'] for w in self.chunks[i][2])}» drawn the classic way "
                      f"({str(e).splitlines()[-1][:100] if str(e) else type(e).__name__})", file=sys.stderr)
                return False
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo) or 1))) as ex:
            return sum(ex.map(one, todo))

    def _draw_web(self, frame, i, t):
        import bisect
        frames, info, ox, oy, m0, keys = self.web[i]
        m = int(round((t - self.web_off) * self.web_fps)) - m0
        k = bisect.bisect_right(keys, m) - 1  # the last photographed frame at or before this one
        if k < 0:
            return
        draw_web(frame, frames, info, k, self.W / 2 + ox, self.y * self.H + oy, blur=(self.st.get("box") or {}).get("blur", 22))

    def draw(self, frame, t):
        if any(b.visible(t) for b in self.blockers):
            return
        last = len(self.chunks) - 1
        for i, (t0, t1, c) in enumerate(self.chunks):
            if t0 <= t < t1 or (i == last and t == t1):
                if i in (getattr(self, "web", None) or {}):
                    return self._draw_web(frame, i, t)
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


class WebLayer(Layer):
    """A page drawn by the browser (kind "html") or a Remotion scene (kind "remotion"), frame by frame.
    The page makes its own motion; enter/exit moves are off unless the plan asks for them."""
    kind = "web"
    z = 14

    def __init__(self, item, theme, words, W, H, log=None):
        from . import web
        t0, t1 = span(item, words, default_len=3.0)
        super().__init__(t0, t1, item.get("enter", "none"), item.get("fx", []), item.get("exit", "none"),
                         item.get("in", 0.3), item.get("out", 0.3))
        self.W, self.H, self.item = W, H, item
        self.name = str(item.get("src") or item.get("comp") or item.get("kind"))
        self.fps = web._cfg["fps"]
        n = max(1, int(round((t1 - t0) * self.fps)) + 1)
        if item.get("kind") == "remotion":
            self.frames, box = web.remotion_frames(item["project"], item["comp"], item.get("props", {}), n, self.fps, W, H, log)
        else:
            data = {"text": item.get("text", ""), "vars": item.get("vars", {}), "dur": round(t1 - t0, 3), "fps": self.fps,
                    "W": W, "H": H, "theme": theme.get("name", "")}
            self.frames, box = web.html_frames(item["src"], theme, data, n, self.fps, W, H, log)
        x0, y0, x1, y1 = box["crop"]  # everything the page ever draws (entrance and glass included): what the guard checks
        self.home = ((x0 + x1) / 2 / W, (y0 + y1) / 2 / H)
        pos = item.get("pos")
        self.x, self.y = (pos if isinstance(pos, list) else self.home)
        self.core_wh = (max(1, x1 - x0), max(1, y1 - y0))
        self.glass = box.get("glass")
        self.blur = float(item.get("glass_blur", 22))
        self.set_scale(float(item.get("scale", 1.0)))

    def set_scale(self, k):
        """The guard may shrink a page that has no free spot (like it does with text)."""
        self.k = k
        self.sp = fx.Sprite.blank(max(1, int(self.core_wh[1] * k)), max(1, int(self.core_wh[0] * k)))  # the settled size: what the guard and the safe-zone check use

    def draw(self, frame, t):
        s = self.state(t)
        if s is None or s.alpha <= 0.003:
            return
        k = min(len(self.frames) - 1, max(0, int(round((t - self.t0) * self.fps))))
        f = np.asarray(self.frames[k])
        a = f[..., 3].astype(np.float32) / 255
        g = np.asarray(self.glass[k]).astype(np.float32) / 255 if self.glass is not None else None
        if a.max() <= 0.003 and (g is None or g.max() <= 0.003):
            return
        sp = fx.Sprite(f[..., :3][..., ::-1].astype(np.float32) * a[..., None], a, g, self.blur)
        sc = s.scale * self.k
        if sc != 1 or s.blur or s.alpha < 1:
            sp = sp.transformed(scale=sc, blur=s.blur, alpha=s.alpha)  # scales around its own centre = (x, y)
        fx.place(frame, sp, self.x * self.W + s.dx, self.y * self.H + s.dy)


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
        elif k in ("html", "remotion"):
            from . import web
            try:
                layers.append(WebLayer(item, theme, words, W, H, log=lambda m: print(m, file=sys.stderr)))
            except web.Missing as e:  # no browser / no Node here: skip this one, the rest renders
                print(f"web: skipped «{item.get('src') or item.get('comp')}»: {e}", file=sys.stderr)
        elif k == "screen":
            layers.append(ScreenLayer(item, theme, words, W, H))
        elif k == "broll":
            layers.append(BRollLayer(item, theme, words, W, H))
        elif k == "device":
            from .device import DeviceLayer
            layers.append(DeviceLayer(item, theme, words, W, H))
        elif k in CAM_KINDS:
            t0, t1 = span(item, words, default_len=CAM_LEN.get(k, 1.2))
            c = dict(item, kind=k, t0=t0, t1=t1)
            if item.get("follow"):
                from . import track
                if item["follow"] != "face":
                    raise ValueError("camera moves can follow the face only: \"follow\": \"face\"")
                c["follow"] = track.item_follow(item)
            cam.append(c)
        elif k == "person":
            pass  # effects on the person: person.py, at render time (they need the cut-out)
        else:
            raise ValueError(f"unknown kind: {k}")
        if len(layers) > n_before:
            layers[-1].sfx = item.get("sfx")
            layers[-1].behind = bool(item.get("behind", False))
            if layers[-1].behind:
                explicit.add(id(layers[-1]))  # meant to sit behind the head: the guard leaves it where it is
        if len(layers) > n_before and item.get("follow"):
            from . import track
            layers[-1].follow = track.item_follow(item)
            layers[-1].trk = None
            explicit.add(id(layers[-1]))  # the guard never moves an element that follows something
        if len(layers) > n_before and ("pos" in item or (k in ("html", "remotion") and item.get("guard") is False)):
            explicit.add(id(layers[-1]))  # "guard": false keeps a page exactly where it drew itself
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
        hide = cap.get("hide_under", ["title", "note", "number", "web"])
        c.show = cap["show"]
        c.hide_kinds = set(hide) if cap["show"] == "auto" else set()
        c.blockers = [l for l in layers if getattr(l, "kind", "") in c.hide_kinds]
        layers.append(c)
    layers.sort(key=lambda l: l.z)
    return layers, cam, explicit


CAM_KINDS = ("zoom", "push", "flash", "shake", "snap", "handheld", "kenburns", "whip", "tilt",
             "rack", "dolly", "parallax", "orbit", "crane",
             "punch", "burst", "glitch", "dip", "slices", "leak")
CUT_FX = ("burst", "glitch", "dip", "slices", "leak", "flash", "whip")  # transitions that sit on a cut
DEPTH_CAM = {"rack", "dolly", "parallax", "orbit", "crane"}  # these move the person and the background apart
CAM_LEN = {"push": 4, "kenburns": 5, "handheld": 4, "whip": 0.45, "snap": 1.2, "tilt": 2.2,
           "rack": 2.4, "dolly": 2.6, "parallax": 3, "orbit": 3, "crane": 3,
           "punch": 3, "burst": 0.32, "glitch": 0.26, "dip": 0.34, "slices": 0.34, "leak": 0.7}
FALLBACK_CAM = {"dolly": "push", "parallax": "kenburns", "orbit": "kenburns", "crane": "tilt"}  # no cut-out here


def _smooth(p):
    p = moves.clamp(p)
    return p * p * (3 - 2 * p)


def _edge(c, t, tin=0.3, tout=0.3):
    """0 -> 1 -> 0 at the ends of a camera move, so it never starts or stops with a jump."""
    d = max(c["t1"] - c["t0"], 0.01)
    tin, tout = min(tin, d / 2), min(tout, d / 2)
    return min(_smooth((t - c["t0"]) / max(tin, 1e-3)), _smooth((c["t1"] - t) / max(tout, 1e-3)))


def _mat(z, dx, dy, rot, cx, cy):
    M = cv2.getRotationMatrix2D((cx, cy), rot, z)
    M[0, 2] += dx
    M[1, 2] += dy
    return M.astype(np.float32)


def needs_matte(cam: list[dict], t: float) -> bool:
    return any(c["kind"] in DEPTH_CAM and c["t0"] <= t <= c["t1"] for c in cam)


def _person_centre(mask, W, H):
    m = cv2.moments((mask > 0.5).astype(np.uint8), True)
    if m["m00"] < W * H * 0.01:
        return W / 2, H * 0.45
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def _depth(frame, mask, t, cam):
    """Person and background moved apart: the background (with the person painted out) gets its own move,
    then the person is laid back on top. Returns (frame, person mask) or None when no depth move runs."""
    act = [c for c in cam if c["kind"] in DEPTH_CAM and c["t0"] <= t <= c["t1"]]
    if not act or mask is None:
        return None
    H, W = frame.shape[:2]
    u = W / 1080
    bz, bdx, bdy, brot, blur = 1.0, 0.0, 0.0, 0.0, 0.0
    pz, pdx, pdy, psx = 1.0, 0.0, 0.0, 1.0
    for c in act:
        d = max(c["t1"] - c["t0"], 0.01)
        e = _smooth((t - c["t0"]) / d)
        k = c["kind"]
        if k == "rack":  # focus pulls onto the person: the background goes soft, then comes back
            blur = max(blur, float(c.get("amount", 10)) * u * _edge(c, t, 0.5, 0.45))
        elif k == "dolly":  # the vertigo shot: the person stays, the room behind stretches
            bz *= 1 + (float(c.get("zoom", 1.25)) - 1) * e
            pz *= 1 - 0.02 * e
        elif k == "parallax":  # a slow slide with depth: the person and the wall move by different amounts
            a = float(c.get("amount", 0.05)) * W * (-1 if c.get("dir", "left") == "right" else 1)
            g = _edge(c, t, d * 0.25, d * 0.25)  # eases in and out: no jump at either end
            bdx += a * (0.5 - e) * 2 * g
            pdx += -a * 0.35 * (0.5 - e) * 2 * g
        elif k == "orbit":  # the 360 feel: the room swings past behind the person while the person turns a little
            sgn = -1 if c.get("dir", "left") == "right" else 1
            g = _edge(c, t, d * 0.22, d * 0.22)
            bz *= 1 + 0.32 * float(c.get("amount", 1.0)) * g
            bdx += sgn * math.cos(math.pi * e) * W * 0.15 * float(c.get("amount", 1.0)) * g
            sw = math.sin(math.pi * e)
            psx *= 1 - 0.06 * sw
            pdx += sgn * 0.02 * W * math.sin(2 * math.pi * e)
            blur = max(blur, 2.5 * u * sw)
        elif k == "crane":  # the camera rises (or drops): the background travels further than the person
            a = float(c.get("amount", 0.07)) * H * (-1 if c.get("dir", "up") == "down" else 1)
            bdy += a * e
            pdy += a * 0.3 * e
            pz *= 1 + 0.02 * e
    if (bz == 1 and not (bdx or bdy or brot) and blur <= 0.3 and pz == 1 and psx == 1 and not (pdx or pdy)):
        return None  # at the very ends of a move nothing changes: leave the frame as it is
    cx, cy = _person_centre(mask, W, H)
    area = float(mask.mean())
    blur *= moves.clamp(area / 0.04)  # nobody in the shot: nothing to focus on
    bz = max(bz, 1 + 2 * max(abs(bdx) / W, abs(bdy) / H) + 0.004)  # never show the frame's edge
    from .matte import fill_background
    bg = fill_background(frame, mask)
    Mb = _mat(bz, bdx, bdy, brot, W / 2, H / 2)
    if bz != 1 or bdx or bdy:
        bg = cv2.warpAffine(bg, Mb, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if blur > 0.3:
        bg = cv2.GaussianBlur(bg, (0, 0), blur)
    person, pm = frame, mask
    if pz != 1 or pdx or pdy or psx != 1:
        Mp = np.array([[pz * psx, 0, cx - pz * psx * cx + pdx], [0, pz, cy - pz * cy + pdy]], np.float32)
        person = cv2.warpAffine(frame, Mp, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        pm = cv2.warpAffine(mask, Mp, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = pm[..., None]
    out = person.astype(np.float32) * a + bg.astype(np.float32) * (1 - a)
    return np.clip(out, 0, 255).astype(np.uint8), pm


def camera_m(frame: np.ndarray, t: float, cam: list[dict], mask: np.ndarray | None = None):
    """The camera at time t: the depth moves first (they need the person mask), then the moves of the whole
    picture (zoom, push, shake, snap, handheld, ken burns, whip, tilt), then the flash.
    Returns (frame, mask) with the mask moved the same way (None when no mask was given)."""
    got = _depth(frame, mask, t, cam)
    if got is not None:
        frame, mask = got
    H, W = frame.shape[:2]
    u = W / 1080
    z, dx, dy, rot, flash, whip, roll = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    burst, post, ctr = 0.0, [], None
    sx = sy = 0.0  # the shake: small, may show a sliver of mirrored edge as before
    for c in cam:
        if not (c["t0"] <= t <= c["t1"]):
            continue
        k = c["kind"]
        d = max(c["t1"] - c["t0"], 0.01)
        if c.get("follow") and "cx" in c:  # follows the face: zoom around it
            ctr = (float(c["cx"]), float(c.get("cy", 0.4)))
        if k == "zoom":
            amt = float(c.get("zoom", 1.15)) - 1
            a = moves.out_cubic(moves.clamp((t - c["t0"]) / 0.22))
            b = 1 - moves.clamp((t - (c["t1"] - 0.3)) / 0.3) if c.get("ease_out", True) else 1
            z *= 1 + amt * min(a, b)
        elif k == "snap":  # a hard punch-in that holds, then snaps back
            amt = float(c.get("zoom", 1.3)) - 1
            a = moves.out_cubic(moves.clamp((t - c["t0"]) / 0.07))
            b = 1 - moves.clamp((t - (c["t1"] - 0.07)) / 0.07) if c.get("ease_out", True) else 1
            z *= 1 + amt * min(a, b)
        elif k == "punch":  # a jump-cut punch-in: closer at once, held for the whole stretch, no easing
            z *= float(c.get("zoom", 1.12))
            if "cx" in c:
                ctr = (float(c["cx"]), float(c.get("cy", 0.4)))
        elif k == "burst":  # the next shot lands with a quick zoom that settles, motion-blurred
            p = moves.clamp((t - c["t0"]) / d)
            g = (1 - p) ** 2 * float(c.get("amount", 1.0))
            z *= 1 + 0.22 * g
            burst = max(burst, g)
        elif k in ("glitch", "dip", "slices", "leak"):
            post.append(c)
        elif k == "push":
            amt = float(c.get("zoom", 1.08)) - 1
            z *= 1 + amt * (t - c["t0"]) / d
        elif k == "kenburns":  # slow zoom with a slow drift sideways
            e = _smooth((t - c["t0"]) / d)
            z *= 1 + (float(c.get("zoom", 1.12)) - 1) * e
            dx += float(c.get("amount", 0.03)) * W * e * (-1 if c.get("dir", "left") == "right" else 1)
        elif k == "handheld":  # a gentle hand-held sway (slow, uneven, never a shake)
            amp = float(c.get("amount", 9)) * u * _edge(c, t, 0.5, 0.5)
            dx += amp * (math.sin(t * 1.7) + 0.5 * math.sin(t * 3.1 + 1.3))
            dy += amp * 0.8 * (math.sin(t * 1.3 + 0.7) + 0.4 * math.sin(t * 2.7))
            rot += 0.25 * amp / max(u, 1e-3) / 9 * math.sin(t * 1.1 + 0.4)
            z *= 1 + 0.03 * _edge(c, t, 0.5, 0.5)
        elif k == "whip":  # a fast pan that runs a full frame width past and lands back on the shot, motion-blurred
            p = moves.clamp((t - c["t0"]) / d)
            sgn = -1 if c.get("dir", "left") == "right" else 1
            roll += sgn * W * _smooth(p)
            whip = max(whip, 6 * p * (1 - p) * W / d / 60 * 1.6 + 24 * u * math.sin(math.pi * p))  # px per frame
        elif k == "tilt":  # the camera tilts down onto the shot (or up with "dir": "up")
            amt = float(c.get("amount", 0.1))
            e = moves.out_cubic(moves.clamp((t - c["t0"]) / d))
            z *= 1 + amt * (1 - e)
            dy += (1 if c.get("dir", "down") == "down" else -1) * H * amt * 0.5 * (1 - e)
        elif k == "shake":
            k_ = 1 - (t - c["t0"]) / d
            amp = float(c.get("amount", 14)) * k_
            sx += amp * math.sin(t * 83)
            sy += amp * math.cos(t * 61)
        elif k == "flash":
            p = (t - c["t0"]) / d
            flash = max(flash, (1 - p) ** 2 * float(c.get("amount", 0.8)))
    if dx or dy or rot:  # zoom in enough that a move never shows the frame's edge
        z = max(z, 1 + 2 * max(abs(dx) / W, abs(dy) / H) + abs(math.radians(rot)) * (W + H) / min(W, H) * 0.5 + 0.004)
    dx, dy = dx + sx, dy + sy
    if z != 1.0 or dx or dy or rot:
        fy = float(next((c.get("focus_y", 0.4) for c in cam if c["t0"] <= t <= c["t1"] and "focus_y" in c), 0.4))
        cxn, cyn = ctr if ctr else (0.5, fy)
        M = _mat(z, dx, dy, rot, W * cxn, H * cyn)
        frame = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if mask is not None:
            mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if roll:
        r = int(round(roll)) % W
        frame = np.roll(frame, r, axis=1)
        if mask is not None:
            mask = np.roll(mask, r, axis=1)
    if whip > 1.5:
        kx = int(min(whip, W * 0.25)) | 1
        frame = cv2.blur(frame, (kx, 1))
        if mask is not None:
            mask = cv2.blur(mask, (kx, 1))
    if burst > 0.03:  # zoom blur: the frame blended with a few larger copies of itself
        acc = frame.astype(np.float32)
        for i, sc in enumerate((1.03, 1.06, 1.1)):
            Mz = _mat(1 + (sc - 1) * burst, 0, 0, 0, W / 2, H * 0.42)
            acc += cv2.warpAffine(frame, Mz, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        frame = (acc / 4).astype(np.uint8)
    for c in post:
        frame = _cut_fx(frame, t, c)
    if flash > 0.002:
        frame = (frame.astype(np.float32) * (1 - flash) + 255 * flash).astype(np.uint8)
    return frame, mask


def _cut_fx(frame, t, c):
    """The looks that sit on a cut: glitch (colour split + torn rows), dip (to black and back),
    slices (bands that slide in), leak (a warm light that washes over)."""
    H, W = frame.shape[:2]
    d = max(c["t1"] - c["t0"], 0.01)
    p = moves.clamp((t - c["t0"]) / d)
    a = float(c.get("amount", 1.0))
    k = c["kind"]
    if k == "glitch":
        g = math.sin(math.pi * p) * a
        if g < 0.05:
            return frame
        rng = np.random.default_rng(int(t * 60) + 11)
        sh = int(W * 0.025 * g)
        out = frame.copy()
        out[..., 0] = np.roll(frame[..., 0], sh, axis=1)
        out[..., 2] = np.roll(frame[..., 2], -sh, axis=1)
        for _ in range(int(3 + 6 * g)):  # torn rows
            y0 = int(rng.integers(0, H - 8))
            h = int(rng.integers(6, max(8, int(H * 0.06))))
            out[y0:y0 + h] = np.roll(out[y0:y0 + h], int(rng.integers(-1, 2) * W * 0.06 * g + rng.normal() * W * 0.02 * g), axis=1)
        return out
    if k == "dip":
        g = math.sin(math.pi * p) ** 1.5 * a
        return (frame.astype(np.float32) * (1 - 0.92 * g)).astype(np.uint8)
    if k == "slices":  # the new shot comes in as bands that slide into place, alternate directions
        n = int(c.get("bands", 6))
        out = frame.copy()
        e = 1 - moves.out_cubic(p)
        bh = H / n
        for i in range(n):
            y0, y1 = int(i * bh), int((i + 1) * bh)
            off = int((1 if i % 2 else -1) * W * 0.5 * e * a * (1 + 0.15 * i / n))
            out[y0:y1] = np.roll(frame[y0:y1], off, axis=1)
            if e > 0.02:
                out[y0:y1] = (out[y0:y1].astype(np.float32) * (1 - 0.35 * e)).astype(np.uint8)
        return out
    if k == "leak":
        g = math.sin(math.pi * p) * a
        if g < 0.02:
            return frame
        yy, xx = np.mgrid[0:H:8, 0:W:8].astype(np.float32)
        cx = W * (1.1 - 1.2 * p)
        cy = H * 0.15
        r = np.exp(-(((xx - cx) / (W * 0.55)) ** 2 + ((yy - cy) / (H * 0.45)) ** 2))
        r = cv2.resize(r, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        col = np.array(c.get("color", (255, 168, 80)), np.float32)
        f = frame.astype(np.float32)
        out = 255 - (255 - f) * (1 - np.minimum(r * g * 1.25, 1) * col / 255)  # screen blend
        return np.clip(out, 0, 255).astype(np.uint8)
    return frame


def camera(frame: np.ndarray, t: float, cam: list[dict]) -> np.ndarray:
    """The camera without a person mask (depth moves are skipped)."""
    return camera_m(frame, t, cam)[0]
