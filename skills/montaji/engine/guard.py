"""Smart guard: keep graphics off the face and make sure text stays readable.

Runs once before rendering, looks at a few frames only (cheap), and moves or
boxes elements that would clash. Every change is reported in one short line.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import layers as L

MODEL = Path(__file__).resolve().parent.parent / "assets" / "models" / "face_yunet.onnx"


class Probe:
    def __init__(self, video: str, out_w: int, out_h: int, focus_y=0.5, fit="cover", focus_x=0.5):
        self.cap = cv2.VideoCapture(video)
        self.W, self.H, self.fy, self.fit, self.fx = out_w, out_h, focus_y, fit, focus_x
        self.det = None
        if MODEL.exists():
            self.det = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), 0.7)
        self._faces = {}

    def frame(self, t: float) -> np.ndarray | None:
        """Small RGB frame cropped like the output (width 360)."""
        self.cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000)
        ok, img = self.cap.read()
        if not ok:
            return None
        h, w = img.shape[:2]
        tw = 360
        th = int(tw * self.H / self.W)
        if self.fit == "blur":  # whole video centred; the sides are only a blurred copy
            s = min(tw / w, th / h)
            small = cv2.resize(img, (int(w * s + 0.5), int(h * s + 0.5)), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((th, tw, 3), np.uint8)
            y0, x0 = (th - small.shape[0]) // 2, (tw - small.shape[1]) // 2
            canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
            return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        s = max(tw / w, th / h)
        img = cv2.resize(img, (int(w * s + 0.5), int(h * s + 0.5)), interpolation=cv2.INTER_AREA)
        y0 = int((img.shape[0] - th) * self.fy)
        x0 = int((img.shape[1] - tw) * self.fx)
        return cv2.cvtColor(img[y0:y0 + th, x0:x0 + tw], cv2.COLOR_BGR2RGB)

    def face(self, t: float):
        """Normalised (x0, y0, x1, y1) of the largest face, or None."""
        k = round(t, 1)
        if k in self._faces:
            return self._faces[k]
        res = None
        img = self.frame(t)
        if img is not None and self.det is not None:
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, faces = self.det.detect(bgr)
            if faces is not None and len(faces):
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
                H, W = bgr.shape[:2]
                # grow a little: hair on top, chin below
                res = ((x - 0.15 * w) / W, (y - 0.30 * h) / H, (x + 1.15 * w) / W, (y + 1.15 * h) / H)
        self._faces[k] = res
        return res


def _overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _rect(lay, W, H, x=None, y=None):
    sp = getattr(lay, "sp", None)
    w = (sp.w if sp is not None else getattr(lay, "size", 200)) / W
    h = (sp.h if sp is not None else getattr(lay, "size", 200)) / H
    x = lay.x if x is None else x
    y = lay.y if y is None else y
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def _lum(c):
    c = np.asarray(c, np.float32) / 255
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def _slots(lay, wide):
    """Candidate spots, nearest first. Wide frames try the free sides first
    (right before left, the way Arabic reads), with text wrapped narrower."""
    out = []
    if wide:
        for y in (lay.y, 0.42, 0.26, 0.6):
            out += [("right", 0.79, y, True), ("left", 0.21, y, True)]
    out += [(k, 0.5, y, False) for k, y in sorted(L.POS_Y.items(), key=lambda kv: abs(kv[1] - lay.y))]
    return out


def run(layers, probe: Probe, W: int, H: int, explicit: set[int], log=print):
    notes = []
    wide = L.landscape(W, H)
    placed = []  # (t0, t1, rect) of elements already settled

    cap = next((l for l in layers if isinstance(l, L.Captions)), None)
    band = None
    if cap is not None:
        band = (0.05, cap.y - 0.055, 0.95, cap.y + 0.055)

    def busy(r, lay, faces):
        if any(_overlap(r, f) for f in faces):
            return True
        # keep clear of the caption line unless captions hide under this kind of element
        if band and getattr(lay, "kind", "") not in cap.hide_kinds and _overlap(r, band):
            return True
        return any(a < lay.t1 and lay.t0 < b and _overlap(r, pr) for a, b, pr in placed)

    for lay in sorted(layers, key=lambda l: l.t0):
        if isinstance(lay, (L.Captions, L.ScreenLayer)) or lay.t1 - lay.t0 <= 0:
            continue
        if getattr(lay, "target", None) is not None:
            continue  # follows its text
        times = [lay.t0 + 0.2, (lay.t0 + lay.t1) / 2, max(lay.t1 - 0.2, lay.t0)]
        faces = [f for f in (probe.face(t) for t in times) if f]
        if wide:  # in a wide frame the whole person column is off limits, not just the face
            faces = [(f[0] - 0.03, f[1], f[2] + 0.03, 1.0) for f in faces]
        name = getattr(lay, "text", getattr(lay, "name", lay.__class__.__name__))
        # 1) keep off the face and off other elements on screen at the same time
        #    (only when the plan did not pin a position)
        if id(lay) not in explicit and busy(_rect(lay, W, H), lay, faces):
            r0 = _rect(lay, W, H)
            best = None
            for slot, x, y, narrow in _slots(lay, wide):
                if narrow and isinstance(lay, L.TextLayer):
                    old_w = lay.st.get("width")
                    lay.st["width"] = 0.32
                    lay._build(lay.text)
                r = _rect(lay, W, H, x=x, y=y)
                ok = r[0] >= 0.02 and r[2] <= 0.98 and r[1] >= 0.06 and r[3] <= 0.95 and not busy(r, lay, faces)
                if ok:
                    best = (slot, x, y)
                    break
                if narrow and isinstance(lay, L.TextLayer):  # did not fit: undo the narrow wrap
                    if old_w is None:
                        lay.st.pop("width", None)
                    else:
                        lay.st["width"] = old_w
                    lay._build(lay.text)
            if best:
                why = ("the face" if any(_overlap(r0, f) for f in faces)
                       else "the captions" if band and _overlap(r0, band) else "another element")
                notes.append(f"moved «{name}» off {why} -> {best[0]}")
                lay.x, lay.y = best[1], best[2]
        placed.append((lay.t0, lay.t1, _rect(lay, W, H)))
        # 2) readable on what is behind it
        if isinstance(lay, L.TextLayer) and not lay.st.get("box"):
            img = probe.frame(times[1])
            if img is None:
                continue
            r = _rect(lay, W, H)
            h, w = img.shape[:2]
            x0, y0 = int(max(r[0], 0) * w), int(max(r[1], 0) * h)
            x1, y1 = int(min(r[2], 1) * w), int(min(r[3], 1) * h)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            bg = img[y0:y1, x0:x1].reshape(-1, 3)
            bg_l = float(np.percentile([_lum(p) for p in bg[:: max(1, len(bg) // 400)]], 75))
            tx_l = _lum(L.fx.rgb(L.color_of(lay.theme, lay.st.get("color"))))
            if abs(tx_l - bg_l) < 0.42:
                dark_text = tx_l < 0.5
                lay.st["box"] = {"kind": "solid", "pad": 24, "opacity": 0.82,
                                 "color": lay.theme["colors"].get("panel" if dark_text else "ink", "#000000")}
                if not dark_text and _lum(L.fx.rgb(lay.st["box"]["color"])) > 0.5:
                    lay.st["box"]["color"] = "#0B0B0F"
                lay._build(lay.text)
                notes.append(f"«{name}» was hard to read -> added a backing box")
    for n in notes:
        log("guard: " + n)
    return notes
