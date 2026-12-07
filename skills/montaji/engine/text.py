"""Arabic-aware text rasterizer: HarfBuzz shaping + FreeType glyphs -> numpy alpha.

Layout is word based so callers can know where each word sits (for per-word
reveals and highlights). Paragraph direction is RTL; runs of Latin words or
numbers are kept left-to-right inside it.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from pathlib import Path

import freetype
import numpy as np
import uharfbuzz as hb

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
_ARABIC = re.compile(r"[ء-يٮ-ۓۺ-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")


def font_path(name: str) -> str:
    p = Path(name)
    if p.is_file():
        return str(p)
    for cand in (FONT_DIR / name, FONT_DIR / f"{name}.ttf"):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(f"font not found: {name}")


@functools.lru_cache(maxsize=16)
def _hb_font(path: str):
    blob = hb.Blob.from_file_path(path)
    face = hb.Face(blob)
    font = hb.Font(face)
    return font, face.upem


@functools.lru_cache(maxsize=32)
def _ft_face(path: str, px: int):
    f = freetype.Face(path)
    f.set_char_size(px * 64)
    return f


def _is_rtl(word: str) -> bool:
    return bool(_ARABIC.search(word))


@dataclass
class Word:
    text: str
    x0: int = 0
    x1: int = 0
    line: int = 0


@dataclass
class TextSprite:
    alpha: np.ndarray            # HxW float32 0..1
    words: list[Word] = field(default_factory=list)
    line_h: int = 0
    baseline: list[int] = field(default_factory=list)

    @property
    def h(self):
        return self.alpha.shape[0]

    @property
    def w(self):
        return self.alpha.shape[1]


def _shape(word: str, path: str, px: int):
    font, upem = _hb_font(path)
    buf = hb.Buffer()
    buf.add_str(word)
    buf.guess_segment_properties()
    if _is_rtl(word):
        buf.direction = "rtl"
        buf.script = "Arab"
    else:
        buf.direction = "ltr"  # numbers (incl. Arabic-Indic) and Latin read left-to-right
    hb.shape(font, buf, {"kern": True, "liga": True})
    k = px / upem
    glyphs = []
    pen = 0.0
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        glyphs.append((info.codepoint, pen + pos.x_offset * k, pos.y_offset * k))
        pen += pos.x_advance * k
    return glyphs, pen


@functools.lru_cache(maxsize=4096)
def _glyph_bitmap(path: str, px: int, gid: int):
    face = _ft_face(path, px)
    face.load_glyph(gid, freetype.FT_LOAD_DEFAULT | freetype.FT_LOAD_NO_HINTING)
    face.glyph.render(freetype.FT_RENDER_MODE_NORMAL)
    bm = face.glyph.bitmap
    arr = np.array(bm.buffer, dtype=np.uint8).reshape(bm.rows, bm.width) if bm.rows else np.zeros((0, 0), np.uint8)
    return arr, face.glyph.bitmap_left, face.glyph.bitmap_top


def _space(path: str, px: int) -> float:
    return _shape(" ", path, px)[1]


def _runs(words: list[str]):
    """Group words into direction runs; returns visual-order list of runs (RTL paragraph)."""
    runs: list[list[str]] = []
    for w in words:
        rtl = _is_rtl(w) or not any(ch.isalnum() for ch in w)
        if runs and (not rtl) and runs[-1][0]:
            runs[-1][1].append(w)
        else:
            runs.append([not rtl, [w]])
    return runs  # logical order; each item [is_ltr, words]


def wrap(text: str, font: str, px: int, max_w: int) -> list[str]:
    if "\n" in text:  # a hard line break (the stretch move keeps its lines this way)
        return [ln for part in text.split("\n") for ln in wrap(part, font, px, max_w)]
    path = font_path(font)
    sp = _space(path, px)
    lines, cur, cur_w = [], [], 0.0
    for w in text.split():
        ww = _shape(w, path, px)[1]
        add = ww + (sp if cur else 0)
        if cur and cur_w + add > max_w:
            lines.append(" ".join(cur))
            cur, cur_w = [w], ww
        else:
            cur.append(w)
            cur_w += add
    if cur:
        lines.append(" ".join(cur))
    return lines


def render(text: str, font: str, px: int, max_w: int | None = None,
           line_gap: float = 1.25, align: str = "center", pad: int = 0) -> TextSprite:
    """Rasterize (possibly multi-line) text. Returns alpha + word boxes."""
    path = font_path(font)
    lines = wrap(text, font, px, max_w) if max_w else text.split("\n")
    face = _ft_face(path, px)
    asc = face.size.ascender / 64
    desc = -face.size.descender / 64
    line_h = int(round(px * line_gap))
    sp = _space(path, px)

    shaped_lines = []
    for li, line in enumerate(lines):
        placed = []  # (word, x_start, glyphs, width) in visual left->right order
        runs = _runs(line.split())
        # RTL paragraph: logical runs go right-to-left visually
        visual = list(reversed(runs))
        x = 0.0
        for is_ltr, ws in visual:
            seq = ws if is_ltr else list(reversed(ws))
            for w in seq:
                g, adv = _shape(w, path, px)
                placed.append((w, x, g, adv))
                x += adv + sp
        width = max(0.0, x - sp)
        shaped_lines.append((placed, width))

    mt = int(px * 0.30)  # room for marks above/below (madda, hamza, dots)
    W = int(np.ceil(max(w for _, w in shaped_lines))) + 2 * pad + 4
    H = int(np.ceil(asc + desc + line_h * (len(lines) - 1))) + 2 * pad + 4 + 2 * mt
    out = np.zeros((H, W), np.float32)
    words: list[Word] = []
    baselines = []
    for li, (placed, width) in enumerate(shaped_lines):
        if align == "center":
            off = (W - width) / 2
        elif align == "right":
            off = W - width - pad - 2
        else:
            off = pad + 2
        base = pad + 2 + mt + asc + li * line_h
        baselines.append(int(base))
        for w, x, glyphs, adv in placed:
            for gid, gx, gy in glyphs:
                bm, left, top = _glyph_bitmap(path, px, gid)
                if bm.size == 0:
                    continue
                X = int(round(off + x + gx + left))
                Y = int(round(base - gy - top))
                h, w_ = bm.shape
                x0, y0 = max(X, 0), max(Y, 0)
                x1, y1 = min(X + w_, W), min(Y + h, H)
                if x1 <= x0 or y1 <= y0:
                    continue
                src = bm[y0 - Y:y1 - Y, x0 - X:x1 - X].astype(np.float32) / 255.0
                np.maximum(out[y0:y1, x0:x1], src, out=out[y0:y1, x0:x1])
            words.append(Word(w, int(off + x), int(np.ceil(off + x + adv)), li))
    # words were appended in visual order; restore logical (reading) order
    logical = []
    for li in range(len(lines)):
        row = [w for w in words if w.line == li]
        toks = lines[li].split()
        used = set()
        for t in toks:
            for i, w in enumerate(row):
                if i not in used and w.text == t:
                    used.add(i)
                    logical.append(w)
                    break
    return TextSprite(out, logical, line_h, baselines)
