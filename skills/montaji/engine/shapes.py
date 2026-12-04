"""Line-art shapes that can 'draw themselves' (stroke progress 0..1).

Shapes live in a 100x100 box written as a tiny path language:
    M x y      move
    L x y      line
    Q cx cy x y          quadratic curve
    C c1x c1y c2x c2y x y cubic curve
    O cx cy r            full circle (starts at top, clockwise)
    Z          close
Built-in shapes are below; new ones are JSON files in assets/shapes/
({"path": "...", "fill": false}). That is how «ارسم لي شكل» requests are saved.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

SHAPE_DIR = Path(__file__).resolve().parent.parent / "assets" / "shapes"

BUILTIN = {
    "arrow": "M 8 70 Q 40 20 88 30 M 88 30 L 72 18 M 88 30 L 76 46",
    "arrow-down": "M 50 6 L 50 90 M 50 90 L 34 72 M 50 90 L 66 72",
    "circle": "O 50 50 44",
    "underline": "M 4 60 Q 30 48 52 56 Q 76 64 96 50",
    "check": "M 14 54 L 40 80 L 88 22",
    "cross": "M 18 18 L 82 82 M 82 18 L 18 82",
    "bracket": "M 30 8 Q 12 8 12 26 L 12 74 Q 12 92 30 92 M 70 8 Q 88 8 88 26 L 88 74 Q 88 92 70 92",
    "spark": "M 50 4 L 50 26 M 50 74 L 50 96 M 4 50 L 26 50 M 74 50 L 96 50 M 18 18 L 32 32 M 68 68 L 82 82 M 82 18 L 68 32 M 32 68 L 18 82",
    "box": "M 6 6 L 94 6 L 94 94 L 6 94 Z",
    "star": "M 50 6 L 61 38 L 95 38 L 67 58 L 78 92 L 50 71 L 22 92 L 33 58 L 5 38 L 39 38 Z",
    "bubble": "M 10 10 L 90 10 Q 96 10 96 18 L 96 58 Q 96 66 88 66 L 40 66 L 24 84 L 28 66 L 12 66 Q 4 66 4 58 L 4 18 Q 4 10 10 10 Z",
    "bolt": "M 58 4 L 26 54 L 48 54 L 38 96 L 76 40 L 54 40 L 66 4 Z",
    "loop-arrow": "M 80 30 Q 60 6 34 16 Q 8 30 18 60 Q 30 86 62 80 M 62 80 L 50 70 M 62 80 L 52 92",
    "heart": "M 50 88 C 10 60 4 30 26 16 C 40 8 50 20 50 28 C 50 20 60 8 74 16 C 96 30 90 60 50 88 Z",
}


def names():
    extra = sorted(p.stem for p in SHAPE_DIR.glob("*.json")) if SHAPE_DIR.exists() else []
    return list(BUILTIN) + [n for n in extra if n not in BUILTIN]


def _load(name: str) -> tuple[str, bool]:
    if name in BUILTIN:
        return BUILTIN[name], False
    f = SHAPE_DIR / f"{name}.json"
    if f.exists():
        d = json.loads(f.read_text())
        return d["path"], bool(d.get("fill", False))
    if any(c in name for c in "MLQCO"):
        return name, False  # inline path
    raise KeyError(f"unknown shape: {name}")


def _parse(path: str, steps=24) -> list[np.ndarray]:
    tok = path.replace(",", " ").split()
    i, polys, cur, pos, start = 0, [], [], (0.0, 0.0), (0.0, 0.0)

    def num():
        nonlocal i
        i += 1
        return float(tok[i - 1])

    while i < len(tok):
        c = tok[i]
        i += 1
        if c == "M":
            if len(cur) > 1:
                polys.append(np.array(cur))
            pos = (num(), num())
            start = pos
            cur = [pos]
        elif c == "L":
            pos = (num(), num())
            cur.append(pos)
        elif c == "Q":
            c1, p2 = (num(), num()), (num(), num())
            for k in range(1, steps + 1):
                u = k / steps
                cur.append(((1 - u) ** 2 * pos[0] + 2 * (1 - u) * u * c1[0] + u * u * p2[0],
                            (1 - u) ** 2 * pos[1] + 2 * (1 - u) * u * c1[1] + u * u * p2[1]))
            pos = p2
        elif c == "C":
            c1, c2, p2 = (num(), num()), (num(), num()), (num(), num())
            for k in range(1, steps + 1):
                u = k / steps
                a, b, cc, d = (1 - u) ** 3, 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u * u, u ** 3
                cur.append((a * pos[0] + b * c1[0] + cc * c2[0] + d * p2[0],
                            a * pos[1] + b * c1[1] + cc * c2[1] + d * p2[1]))
            pos = p2
        elif c == "O":
            cx, cy, r = num(), num(), num()
            if len(cur) > 1:
                polys.append(np.array(cur))
            n = steps * 4
            cur = [(cx + r * math.sin(2 * math.pi * k / n), cy - r * math.cos(2 * math.pi * k / n)) for k in range(n + 1)]
            polys.append(np.array(cur))
            cur = []
        elif c == "Z":
            cur.append(start)
            pos = start
    if len(cur) > 1:
        polys.append(np.array(cur))
    return polys


def _truncate(polys, p):
    """Keep the first p (0..1) of the total stroke length, in drawing order."""
    if p >= 1:
        return polys
    lens = [np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1)) for q in polys]
    left = sum(lens) * max(p, 0)
    out = []
    for q, L in zip(polys, lens):
        if left <= 0:
            break
        if L <= left:
            out.append(q)
            left -= L
            continue
        seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
        acc = np.concatenate([[0], np.cumsum(seg)])
        k = np.searchsorted(acc, left) - 1
        u = (left - acc[k]) / max(seg[k], 1e-6)
        out.append(np.vstack([q[:k + 1], q[k] + (q[k + 1] - q[k]) * u]))
        break
    return out


def render(name: str, size: int, width: float = 10, draw: float = 1.0, aspect: float = 1.0) -> np.ndarray:
    """Alpha mask (float32) of a shape `size` px wide (height = size*aspect)."""
    path, fill = _load(name)
    ss = 3
    W, H = int(size), int(size * aspect)
    pad = int(width * 2) + 4
    canvas = np.zeros(((H + 2 * pad) * ss, (W + 2 * pad) * ss), np.uint8)
    polys = _parse(path)
    sx, sy = W / 100 * ss, H / 100 * ss
    drawn = _truncate(polys, draw)
    pts = [np.round((q * [sx, sy]) + pad * ss).astype(np.int32) for q in drawn]
    if fill and draw >= 1:
        cv2.fillPoly(canvas, pts, 255, cv2.LINE_AA)
    if pts:
        cv2.polylines(canvas, pts, False, 255, int(width * ss), cv2.LINE_AA)
        r = int(width * ss / 2)
        for q in pts:  # round caps AND round joins on every corner, so no shape mixes soft and sharp corners
            for e in q:
                cv2.circle(canvas, (int(e[0]), int(e[1])), r, 255, -1, cv2.LINE_AA)
    return cv2.resize(canvas, (W + 2 * pad, H + 2 * pad), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def save(name: str, path: str, fill: bool = False, note: str = ""):
    SHAPE_DIR.mkdir(parents=True, exist_ok=True)
    _parse(path)  # validate
    (SHAPE_DIR / f"{name}.json").write_text(json.dumps({"path": path, "fill": fill, "note": note}, ensure_ascii=False, indent=1))
