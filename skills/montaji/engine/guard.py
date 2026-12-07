"""Smart guard: keep graphics off the face and make sure text stays readable.

Runs once before rendering, looks at a few frames only (cheap), and moves or
boxes elements that would clash. Every change is reported in one short line.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import layers as L
from . import safe

MODEL = Path(__file__).resolve().parent.parent / "assets" / "models" / "face_yunet.onnx"
# salient-object model for `avoid_held` (not shipped: ~/.montaji/models or the rembg folder ~/.u2net)
HELD_MODELS = [Path("~/.montaji/models/isnet-general-use.onnx").expanduser(),
               Path("~/.u2net/isnet-general-use.onnx").expanduser()]
READABLE = ("box", "glass", "shadow", "off")


def config(plan: dict, theme: dict) -> dict:
    """How the guard behaves: the theme's "guard" block, then the plan's (when "guard" is a dict).
    readable: what to do with text that is hard to read (box = dark plate, glass = light glass,
    shadow = deeper shadow and no plate, off = leave it). avoid_held: keep elements off what the
    person holds up (a phone, a product), found with a salient-object model."""
    cfg = {"readable": "box", "avoid_held": False}
    for src in (theme.get("guard"), plan.get("guard")):
        if isinstance(src, dict):
            cfg.update({k: v for k, v in src.items() if k in cfg})
    if cfg["readable"] not in READABLE:
        raise ValueError(f"guard readable: {' | '.join(READABLE)}")
    return cfg


class Probe:
    def __init__(self, video: str, out_w: int, out_h: int, focus_y=0.5, fit="cover", focus_x=0.5):
        self.cap = cv2.VideoCapture(video)
        self.W, self.H, self.fy, self.fit, self.fx = out_w, out_h, focus_y, fit, focus_x
        self.det = None
        if MODEL.exists():
            self.det = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), 0.7)
        self._faces = {}
        self._held = {}
        self.sal = None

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


    def use_held(self) -> bool:
        if self.sal is None:
            m = next((m for m in HELD_MODELS if m.exists()), None)
            if m is None:
                self.sal = False
            else:
                import onnxruntime as ort
                self.sal = ort.InferenceSession(str(m), providers=["CPUExecutionProvider"])
        return bool(self.sal)

    def held(self, t: float):
        """Normalised boxes of what the person holds up: with no face, the main object in the frame;
        with a face, what sticks out beside the body (a raised hand with a phone)."""
        k = round(t, 1)
        if k in self._held:
            return self._held[k]
        res = []
        img = self.frame(t)
        if img is not None and self.use_held():
            inp = self.sal.get_inputs()[0]
            x = (cv2.resize(img, (1024, 1024)).astype(np.float32) / 255 - 0.5).transpose(2, 0, 1)[None]
            m = self.sal.run(None, {inp.name: x})[0][0, 0]
            m = (m - m.min()) / (m.max() - m.min() + 1e-6)
            h, w = img.shape[:2]
            m = (cv2.resize(m, (w, h)) > 0.5).astype(np.uint8)
            f = self.face(t)
            if f is not None:  # keep the head and the body column under it; what is left is a raised hand/object
                fw = f[2] - f[0]
                c0, c1 = int((f[0] - 0.35 * fw) * w), int((f[2] + 0.35 * fw) * w)
                m[:, max(c0, 0):max(min(c1, w), 0)] = 0
                m[:max(int(f[1] * h), 0), :] = 0
            n, _, stats, _ = cv2.connectedComponentsWithStats(m)
            for i in range(1, n):
                x0, y0, bw, bh, area = stats[i]
                share = area / (w * h)
                if share < (0.02 if f is not None else 0.05) or share > 0.75:
                    continue
                res.append((x0 / w - 0.02, y0 / h - 0.015, (x0 + bw) / w + 0.02, (y0 + bh) / h + 0.015))
            if f is None and res:  # no face: only the biggest thing is the held item, not people walking past
                res = [max(res, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))]
        self._held[k] = res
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


def _tight(lay, W, H, x=None, y=None):
    """The letters only (no soft-shadow margin): what must stay off the held item and out of the app zones."""
    x = lay.x if x is None else x
    y = lay.y if y is None else y
    pad = 12 * L.unit(W, H)
    w, h = (lay.ts.w + 2 * pad) / W, (lay.ts.h + 2 * pad) / H
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def seen(lay, W, H, x=None, y=None):
    """What the viewer must be able to read: the letters of plain text (a soft shadow may fall anywhere),
    the whole sprite for anything with a box and for other elements."""
    if isinstance(lay, L.TextLayer) and not lay.st.get("box"):
        return _tight(lay, W, H, x, y)
    return _rect(lay, W, H, x, y)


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
    ys = dict(L.POS_Y, mid_up=0.40, mid=0.53, mid_low=0.58, low2=0.64, low3=0.67, low4=0.70)
    out += [(k, 0.5, y, False) for k, y in sorted(ys.items(), key=lambda kv: abs(kv[1] - lay.y))]
    return out


def run(layers, probe: Probe, W: int, H: int, explicit: set[int], log=print, cfg: dict | None = None):
    cfg = cfg or {"readable": "box", "avoid_held": False}
    notes = []
    held = cfg.get("avoid_held") and probe.use_held()
    if cfg.get("avoid_held") and not held:
        notes.append("avoid_held is on but the salient-object model is missing (isnet-general-use.onnx in ~/.montaji/models) -> skipped")
    wide = L.landscape(W, H)
    placed = []  # (t0, t1, rect) of elements already settled

    cap = next((l for l in layers if isinstance(l, L.Captions)), None)
    band = None
    if cap is not None:
        band = (0.05, cap.y - 0.055, 0.95, cap.y + 0.055)

    tall = safe.tall(W, H)  # a 9:16 reel: keep out of the zones the apps cover

    def outside_safe(r):
        return tall and safe.outside(r)

    def area(lay, x=None, y=None):
        """The box placement works with: the full sprite while a backing box may still be added
        (readable box/glass), only the letters when the text stays plate-free."""
        if cfg["readable"] in ("box", "glass"):
            return _rect(lay, W, H, x, y)
        return seen(lay, W, H, x, y)

    def busy(r, lay, faces):
        if isinstance(lay, L.TextLayer) and not lay.st.get("box") and cfg["readable"] in ("box", "glass"):  # leave room for the backing box added later if the text is hard to read
            m = 24 * L.unit(W, H) / W
            r = (r[0] - m, r[1] - m * W / H, r[2] + m, r[3] + m * W / H)
        if outside_safe(r):
            return True
        if any(_overlap(r, f) for f in faces):
            return True
        # keep clear of the caption line unless captions hide under this kind of element
        if band and getattr(lay, "kind", "") not in cap.hide_kinds and _overlap(r, band):
            return True
        return any(min(b, lay.t1) - max(a, lay.t0) > 0.5 and _overlap(r, pr) for a, b, pr in placed)  # a short hand-over between two elements is fine

    for lay in sorted(layers, key=lambda l: l.t0):
        if isinstance(lay, (L.Captions, L.ScreenLayer)) or lay.t1 - lay.t0 <= 0:
            continue
        if getattr(lay, "target", None) is not None:
            continue  # follows its text
        times = [lay.t0 + 0.2, (lay.t0 + lay.t1) / 2, max(lay.t1 - 0.2, lay.t0)]
        faces = [(f[0] - 0.02, f[1] - 0.03, f[2] + 0.02, f[3] + 0.04) for f in (probe.face(t) for t in times) if f]
        if wide:  # in a wide frame the whole person column is off limits, not just the face
            faces = [(f[0] - 0.03, f[1], f[2] + 0.03, 1.0) for f in faces]
        held_r = [r for t in times for r in probe.held(t)] if held and isinstance(lay, L.TextLayer) else []
        faces += held_r  # text never covers the phone/product in the person's hand
        name = getattr(lay, "text", getattr(lay, "name", lay.__class__.__name__))
        if tall and isinstance(lay, L.TextLayer):  # wide text would run under the buttons at the right edge
            r = _rect(lay, W, H)
            if r[0] < safe.SIDE or r[2] > safe.RIGHT_BTN:
                old = lay.st.get("width")
                lay.st["width"] = min(old or 0.84, 0.68)
                lay._build(lay.text)
        # 1) keep off the face and off other elements on screen at the same time
        #    (only when the plan did not pin a position)
        if id(lay) not in explicit and busy(area(lay), lay, faces):
            r0 = area(lay)
            best = None
            size0 = lay.st.get("size", 90) if isinstance(lay, L.TextLayer) else None
            web_k0 = lay.k if isinstance(lay, L.WebLayer) else None
            for scale in ((1.0, 0.85, 0.72) if size0 and tall else (1.0, 0.85, 0.72, 0.6) if web_k0 else (1.0,)):  # no free spot: try smaller
                if scale < 1.0 and web_k0:
                    lay.set_scale(web_k0 * scale)
                if scale < 1.0 and size0:
                    lay.st["size"] = size0 * scale
                    lay._build(lay.text)
                for slot, x, y, narrow in _slots(lay, wide):
                    if narrow and isinstance(lay, L.TextLayer):
                        old_w = lay.st.get("width")
                        lay.st["width"] = 0.32
                        lay._build(lay.text)
                    r = area(lay, x, y)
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
                    if scale < 1.0:
                        notes.append(f"made «{name}» smaller to fit the safe area")
                    break
            if not best and held_r:  # the held item fills the middle: hug its top or bottom edge, smaller if needed
                top_e, bot_e = min(r[1] for r in held_r), max(r[3] for r in held_r)
                for scale in (1.0, 0.85, 0.72, 0.6):
                    if size0:
                        lay.st["size"] = size0 * scale
                        lay._build(lay.text)
                    t = _tight(lay, W, H, 0.5, 0.5)
                    h = t[3] - t[1]
                    for slot, y in (("above the held item", top_e - h / 2), ("under the held item", bot_e + h / 2)):
                        r = _tight(lay, W, H, 0.5, y)
                        if r[1] >= 0.06 and r[3] <= 0.95 and not busy(r, lay, faces) and not busy(area(lay, 0.5, y), lay, []):
                            best = (slot, 0.5, y)
                            break
                    if best:
                        if scale < 1.0:
                            notes.append(f"made «{name}» smaller to fit beside what the person holds")
                        break
            if not best and held_r:
                notes.append(f"«{name}» has no free spot around what the person holds: shorten it or pin a place")
            if not best and web_k0 is not None:
                lay.set_scale(web_k0)
            if not best and not held_r:
                notes.append(f"«{name}» has no free spot off the face: shorten it, make it smaller or pin a place")
            if not best and size0 and lay.st.get("size") != size0:
                lay.st["size"] = size0
                lay._build(lay.text)
            if best:
                why = ("what the person holds" if any(_overlap(r0, f) for f in held_r)
                       else "the face" if any(_overlap(r0, f) for f in faces)
                       else "the captions" if band and _overlap(r0, band) else "another element")
                notes.append(f"moved «{name}» off {why} -> {best[0]}")
                lay.x, lay.y = best[1], best[2]
        rr = area(lay)
        placed_idx = len(placed)
        if outside_safe(rr):
            notes.append(f"«{name}» sits where Instagram/TikTok buttons or captions cover it ({'pinned by the plan' if id(lay) in explicit else 'no free spot'})")
        elif id(lay) in explicit and any(_overlap(rr, f) for f in held_r):
            notes.append(f"«{name}» covers what the person holds (pinned by the plan)")
        elif id(lay) in explicit and any(_overlap(rr, f) for f in faces):
            notes.append(f"«{name}» sits on the face (pinned by the plan)")
        placed.append((lay.t0, lay.t1, rr))
        # 2) readable on what is behind it
        if isinstance(lay, L.TextLayer) and not lay.st.get("box") and cfg["readable"] != "off":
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
                if cfg["readable"] == "shadow":  # the look stays plate-free: a deeper, wider shadow
                    lay.st["shadow"] = max(lay.st.get("shadow", 0), 16)
                    lay.st["shadow_strength"] = max(lay.st.get("shadow_strength", 0.55), 1.1)
                    what = "a deeper shadow"
                elif cfg["readable"] == "glass":
                    lay.st["box"] = {"kind": "glass", "pad": 24, "opacity": 0.16 if not dark_text else 0.5, "color": "#FFFFFF"}
                    lay.st["shadow"] = max(lay.st.get("shadow", 0), 10)
                    what = "a light glass"
                else:
                    lay.st["box"] = {"kind": "solid", "pad": 24, "opacity": 0.82,
                                     "color": lay.theme["colors"].get("panel" if dark_text else "ink", "#000000")}
                    if not dark_text and _lum(L.fx.rgb(lay.st["box"]["color"])) > 0.5:
                        lay.st["box"]["color"] = "#0B0B0F"
                    what = "a backing box"
                lay._build(lay.text)
                notes.append(f"«{name}» was hard to read -> added {what}")
                placed[-1] = (lay.t0, lay.t1, _rect(lay, W, H))  # the box made it bigger
                if what != "a deeper shadow" and outside_safe(seen(lay, W, H)):
                    notes.append(f"«{name}» with its {what} reaches the area the apps cover")
    for n in notes:
        log("guard: " + n)
    return notes
