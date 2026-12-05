"""Reel cover and YouTube thumbnails from a work folder.

`moments()` samples the cut video, scores each frame (a clear face, sharp,
well lit, a bit of a smile) and returns the best distinct moments plus a
numbered contact sheet, so the assistant can look and pick.
`reel_cover()` makes a 1080x1920 cover whose title sits inside the centre
square, the part the profile grid still shows.
`thumbnails()` makes three 1280x720 ideas (face + title, full shot, one big
word) and a sheet that shows them at phone size too.

A person cut-out is used when a BiRefNet model is on the machine (optional);
without it every layout still works from the frame itself.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from . import fx, text
from .guard import MODEL

REEL = (1080, 1920)
THUMB = (1280, 720)


# ---------------- frames ----------------
def _video(work: Path) -> Path:
    proj = json.loads((work / "project.json").read_text(encoding="utf-8"))
    return work / proj.get("cut", "cut.mov")


def _detector():
    return cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), 0.7) if MODEL.exists() else None


def _face(det, img):
    """Biggest face as (x, y, w, h, smile) in image pixels, or None."""
    if det is None:
        return None
    tw = min(960, img.shape[1])
    k = tw / img.shape[1]
    small = cv2.resize(img, (tw, int(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    det.setInputSize((small.shape[1], small.shape[0]))
    _, faces = det.detect(small)
    if faces is None or not len(faces):
        return None
    f = max(faces, key=lambda f: f[2] * f[3])
    eyes = np.hypot(f[4] - f[6], f[5] - f[7]) or 1.0
    mouth = np.hypot(f[10] - f[12], f[11] - f[13])
    yaw = abs(f[8] - (f[4] + f[6]) / 2) / eyes  # nose off the eye centre = head turned away
    return (f[0] / k, f[1] / k, f[2] / k, f[3] / k, float(mouth / eyes), float(yaw))


def _frame(work: Path, t: float, use_cutout: bool) -> tuple[np.ndarray, bool]:
    """BGRA frame; A = the person (from the cut-out model) or all 255 when there is none."""
    img = frame_at(work, t)
    a = cutout(img) if use_cutout else None
    alpha = (a * 255).astype(np.uint8) if a is not None else np.full(img.shape[:2], 255, np.uint8)
    return np.dstack([img, alpha]), a is not None


def frame_at(work: Path, t: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(_video(work)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.clip(round(t * fps), 0, count - 1)))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"couldn't read a frame at {t:.2f}s of the cut video")
    return img  # BGR


def moments(work: Path, n=6, samples=48) -> list[dict]:
    """The n best distinct moments: [{t, score, face}] best first."""
    cap = cv2.VideoCapture(str(_video(work)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    dur = count / fps
    det = _detector()
    found = []
    idxs = sorted({int(np.clip((i + 0.5) * count / samples, 0, count - 1)) for i in range(max(samples, 1))})
    for fi in idxs:
        t = fi / fps
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, img = cap.read()
        if not ok:
            continue
        H, W = img.shape[:2]
        g = cv2.cvtColor(cv2.resize(img, (W // 4, H // 4)), cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(g, cv2.CV_64F).var()
        light = g.mean() / 255
        f = _face(det, img)
        score = min(sharp / 400, 1.0) * 0.35 + (1 - abs(light - 0.5) * 2) * 0.15
        if f:
            x, y, w, h, smile, yaw = f
            size = h / H
            centred = 1 - min(abs((x + w / 2) / W - 0.5) * 2, 1)
            facing = 1 - min(yaw / 0.3, 1)
            if y < H * 0.02 or y + h > H * 0.97 or x < W * 0.01 or x + w > W * 0.99:
                score -= 0.3  # the frame cuts the face (chin or forehead outside it)
            score += (min(size / 0.2, 1) * 0.15 + facing * 0.25 + centred * 0.05
                      + min(max(smile - 0.75, 0) * 1.5, 0.05))
        found.append({"t": round(fi / fps, 3), "score": round(score, 3), "face": [round(v) for v in f[:4]] if f else None})
    cap.release()
    found.sort(key=lambda m: -m["score"])
    out, gap = [], min(max(dur / (max(n, 1) * 2.5), 0.8), dur / max(n, 1))
    for m in found:
        if all(abs(m["t"] - o["t"]) >= gap for o in out):
            out.append(m)
        if len(out) == n:
            break
    return out


def moments_sheet(work: Path, ms: list[dict], dst: Path) -> Path:
    cells = []
    for i, m in enumerate(ms, 1):
        img = frame_at(work, m["t"])
        h = 360
        img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img, (0, 0), (150, 44), (0, 0, 0), -1)
        cv2.putText(img, f"{i}  {m['t']:.1f}s", (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (90, 220, 255), 2)
        cells.append(img)
    hmax = max(c.shape[0] for c in cells)
    row = np.hstack([cv2.copyMakeBorder(c, 0, hmax - c.shape[0], 0, 6, cv2.BORDER_CONSTANT) for c in cells])
    dst.parent.mkdir(parents=True, exist_ok=True)
    _save(dst, row, 88)
    return dst


# ---------------- optional person cut-out ----------------
def _matte_model() -> Path | None:
    env = os.environ.get("MONTAJI_MATTE")
    cands = [Path(env).expanduser()] if env else []
    home = Path.home()
    cands += [home / ".montaji" / "models" / "birefnet-portrait.onnx", home / ".u2net" / "birefnet-portrait.onnx"]
    cands += sorted((home / ".u2net").glob("BiRefNet*.onnx")) if (home / ".u2net").exists() else []
    return next((p for p in cands if p.is_file()), None)


def cutout(img: np.ndarray) -> np.ndarray | None:
    """Person alpha (HxW 0..1) with a BiRefNet model, or None when there is no model."""
    path = _matte_model()
    if path is None:
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    try:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = (x - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        o = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x})[0]).squeeze()
        if o.ndim != 2:
            raise ValueError(f"unexpected output shape {o.shape}")
    except Exception as e:  # a broken or different model must not stop the covers
        print(f"note: the cut-out model didn't run ({e}); the shot fades into the background instead")
        return None
    o = 1 / (1 + np.exp(-o))
    a = cv2.resize(o.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip((a - 0.1) / 0.8, 0, 1)


# ---------------- drawing helpers ----------------
def _save(path: Path, img_bgr: np.ndarray, q: int) -> Path:
    if not cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q]):
        raise ValueError(f"couldn't save the image to {path}")
    return path


def _fill(img, W, H, cx=0.5, cy=0.45):
    """Scale-and-crop img to WxH, keeping (cx, cy) (0..1 of img) in view."""
    h, w = img.shape[:2]
    s = max(W / w, H / h)
    r = cv2.resize(img, (int(np.ceil(w * s)), int(np.ceil(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x = int(np.clip(cx * r.shape[1] - W / 2, 0, r.shape[1] - W))
    y = int(np.clip(cy * r.shape[0] - H / 2, 0, r.shape[0] - H))
    return r[y:y + H, x:x + W], (s, x, y)


def _grade(rgb: np.ndarray, contrast=1.08, sat=1.12) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    return np.clip((out - 128) * contrast + 128, 0, 255).astype(np.uint8)


def _shade(frame: np.ndarray, y0: float, y1: float, strength=0.75, color=(0, 0, 0)):
    """Darken a vertical band that fades in from y0 to y1 (fractions; y1 < y0 fades upward)."""
    H = frame.shape[0]
    ys = np.linspace(0, 1, H, dtype=np.float32)
    ramp = np.clip((ys - y0) / (y1 - y0), 0, 1) if y1 != y0 else np.zeros(H, np.float32)
    a = (ramp ** 1.4 * strength)[:, None, None]
    frame[:] = np.clip(frame * (1 - a) + np.array(color, np.float32) * a, 0, 255).astype(np.uint8)


def _title(theme: dict, words: str, hi: list[str], max_w: int, max_h: int, max_lines=3, color=None,
           hi_color=None, stroke=None, font=None, start_px=200, min_px=56) -> fx.Sprite:
    """Biggest title that fits max_w x max_h in max_lines; the words in `hi` take the accent colour."""
    font = font or theme["fonts"].get("title", "Tajawal-Black")
    color = color or theme["colors"]["text"]
    hi_color = hi_color or theme["colors"].get("accent", "#FF6B4A")
    ink = theme["colors"].get("ink", "#000000")
    px = start_px
    while px >= min_px:  # smaller than this stops being readable on a phone
        ts = text.render(words, font, px, max_w=max_w, line_gap=1.12)
        st = max(3, px // 14) if stroke is None else stroke
        sp = fx.text_sprite(ts, color, stroke=st, stroke_color=ink, shadow=max(6, px // 9))
        m = sp.text_offset - st  # the room around the text that is only soft shadow
        if len(ts.baseline) <= max_lines and sp.w - 2 * m <= max_w and sp.h - 2 * m <= max_h:
            break
        px -= 6
    else:
        raise ValueError(f"the title «{words}» is too long for this design: shorten --text (or --yt-text)")
    if hi:
        off = sp.text_offset
        clean = lambda w: w.strip("«»\"'.,!?؟،:؛-")
        want = {clean(w) for w in hi}
        m = np.zeros_like(ts.alpha)
        for wd in ts.words:
            if clean(wd.text) in want:
                b = ts.baseline[wd.line]
                y0, y1 = max(int(b - ts.line_h * 0.95), 0), int(b + ts.line_h * 0.35)
                m[y0:y1, max(wd.x0 - 4, 0):wd.x1 + 4] = 1
        if m.any():
            sp.over(fx.Sprite.solid(ts.alpha * m, hi_color), off, off)
    return sp


def _over(frame: np.ndarray, sp: fx.Sprite, cx: float, cy: float):
    fx.place(frame, sp, cx, cy)


def _paste_person(frame: np.ndarray, person: np.ndarray, alpha: np.ndarray, rim_color=None, rim=10):
    """Alpha-composite a cut-out person (same size as frame), with an optional coloured rim."""
    a = alpha[..., None]
    if rim_color is not None and rim > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1))
        ring = np.clip(cv2.dilate(alpha, k) - alpha, 0, 1)[..., None]
        ring = cv2.GaussianBlur(ring, (0, 0), 1.2)[..., None] if ring.ndim == 3 else ring
        frame[:] = np.clip(frame * (1 - ring) + np.array(fx.rgb(rim_color)) * ring, 0, 255).astype(np.uint8)
    frame[:] = np.clip(person * a + frame * (1 - a), 0, 255).astype(np.uint8)


def _default_text(work: Path, given: str | None = None) -> str:
    """The given title, else the plan's first title, else the first five spoken words."""
    if given and given.strip():
        return " ".join(given.split())
    pf = work / "plan.json"
    plan = json.loads(pf.read_text(encoding="utf-8")) if pf.exists() else {}
    for it in plan.get("items", []):
        if it.get("kind", "title") == "title" and str(it.get("text") or "").strip():
            return " ".join(str(it["text"]).split())
    wf = work / "words.json"
    words = json.loads(wf.read_text(encoding="utf-8")) if wf.exists() else []
    said = [str(w.get("w", "")).strip() for w in words if str(w.get("w", "")).strip()][:5]
    if said:
        return " ".join(said)
    raise ValueError("no title for the cover: pass --text (and --yt-text for YouTube)")


def _theme(work: Path, name=None) -> dict:
    from .render import load_theme
    pf = work / "plan.json"
    plan = json.loads(pf.read_text(encoding="utf-8")) if pf.exists() else {}
    return load_theme(name or plan.get("theme", "midnight"))


# ---------------- reel cover ----------------
def reel_cover(work: Path, t: float, words: str | None = None, hi: list[str] | None = None,
               theme: str | None = None) -> dict:
    """1080x1920 cover. The title stays inside the centre 1080x1080 square (what the profile grid shows)."""
    th = _theme(work, theme)
    words = _default_text(work, words)
    W, H = REEL
    img = frame_at(work, t)
    f = _face(_detector(), img)
    sq0, sq1 = (H - W) / 2, (H + W) / 2  # the centre square, in pixels
    ih, iw = img.shape[:2]
    s0 = s = max(W / iw, H / ih)
    target = sq0 + 0.3 * W
    if f:
        # face size: zoom in on a small far face (max 1.6x), shrink a very close one (the box + hair + chin
        # room must fit the square); the shot can end up smaller than the cover, a blurred copy fills the rest
        s = min(max(s0, 0.2 * W / f[3]), 0.28 * W / f[3], s0 * 1.6)
        s = max(s, min(s0, 0.45 * W / f[3]))
        target = sq0 + max(0.25 * W, f[3] * s * 0.85 + 24)
    r = cv2.resize(img, (int(np.ceil(iw * s)), int(np.ceil(ih * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    rh, rw = r.shape[:2]
    fx_ = (f[0] + f[2] / 2) * s if f else rw / 2
    fy_ = (f[1] + f[3] / 2) * s if f else rh * 0.35
    # where the shot goes on the cover: face centred and at `target`, the shot covering the cover where it can
    dx = W / 2 - fx_
    dx = np.clip(dx, W - rw, 0) if rw >= W else np.clip(dx, 0, W - rw)
    dy = target - fy_
    dy = np.clip(dy, H - rh, min(0.25 * H, max(0.0, dy))) if rh >= H else np.clip(dy, 0, H - rh)
    dx, dy = int(round(dx)), int(round(dy))
    bg, _ = _fill(img, W, H, 0.5, 0.4)
    crop = (cv2.GaussianBlur(bg, (0, 0), 30) * 0.7).astype(np.float32)
    x0, y0, x1, y1 = max(dx, 0), max(dy, 0), min(dx + rw, W), min(dy + rh, H)
    part = r[y0 - dy:y1 - dy, x0 - dx:x1 - dx].astype(np.float32)
    # feather only the edges that end inside the cover
    m = np.ones(part.shape[:2], np.float32)
    ys, xs = np.arange(y1 - y0, dtype=np.float32), np.arange(x1 - x0, dtype=np.float32)
    if y0 > 0:
        m *= np.clip(ys / 60, 0, 1)[:, None]
    if y1 < H:
        m *= np.clip(ys[::-1] / 60, 0, 1)[:, None]
    if x0 > 0:
        m *= np.clip(xs / 60, 0, 1)[None, :]
    if x1 < W:
        m *= np.clip(xs[::-1] / 60, 0, 1)[None, :]
    crop[y0:y1, x0:x1] = part * m[..., None] + crop[y0:y1, x0:x1] * (1 - m[..., None])
    crop = crop.astype(np.uint8)
    fy_ += dy
    frame = _grade(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    # the title goes under the face, in what is left of the square (the whole lower part when there is no face)
    ink = fx.rgb(th["colors"].get("ink", "#000000"))
    top = fy_ + (f[3] * s * 0.55 if f else 0.0) + 20
    top = min(max(top, sq0 + 0.4 * W), sq1 - 0.24 * W)
    room = sq1 - 24 - top
    _shade(frame, max(top / H - 0.12, 0.0), min((top + room * 0.6) / H, 1.0), 0.8, ink)
    sp = _title(th, words, hi or [], int(W * 0.86), int(room), max_lines=3, start_px=190, min_px=80)
    ty = top + room / 2
    _over(frame, sp, W / 2, ty)
    out = work / "cover"
    out.mkdir(exist_ok=True)
    dst = out / "cover-reel.jpg"
    _save(dst, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 94)
    # check sheet: full cover, the 3:4 and 1:1 grid crops, and the grid at phone size
    g34 = frame[(H - 1440) // 2:(H + 1440) // 2]
    g11 = frame[int(sq0):int(sq1)]
    tile = lambda im, h: cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_AREA)
    small = tile(g11, 120)
    phone = np.full((120 * 2 + 6, 120 * 3 + 12, 3), 30, np.uint8)
    for k in range(6):
        r, c = divmod(k, 3)
        phone[r * 126:r * 126 + 120, c * 126:c * 126 + 120] = small if k == 1 else (small * 0.35).astype(np.uint8)
    parts = [tile(frame, 640), tile(g34, 640), tile(g11, 640),
             cv2.copyMakeBorder(tile(phone, 260), 190, 190, 10, 10, cv2.BORDER_CONSTANT, value=(30, 30, 30))]
    sheet = np.hstack([cv2.copyMakeBorder(p, 0, 640 - p.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(30, 30, 30)) for p in parts])
    chk = out / "cover-reel-check.jpg"
    _save(chk, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), 85)
    return {"cover": str(dst), "check": str(chk), "t": t}


# ---------------- YouTube thumbnails ----------------
def _panel(W, H, th, side="left"):
    """Theme-coloured background: ink with a soft accent glow."""
    ink = np.array(fx.rgb(th["colors"].get("ink", "#0B1220")), np.float32)
    acc = np.array(fx.rgb(th["colors"].get("accent", "#FF6B4A")), np.float32)
    acc2 = np.array(fx.rgb(th["colors"].get("accent2", th["colors"].get("accent", "#5CE1E6"))), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx = 0.28 if side == "left" else 0.72
    d1 = np.exp(-(((xx / W - gx) ** 2) / 0.06 + ((yy / H - 0.55) ** 2) / 0.12))
    d2 = np.exp(-(((xx / W - (1 - gx)) ** 2) / 0.10 + ((yy / H - 1.0) ** 2) / 0.10))
    img = ink + (acc - ink) * d1[..., None] * 0.55 + (acc2 - ink) * d2[..., None] * 0.25
    return np.clip(img, 0, 255).astype(np.uint8)


def thumbnails(work: Path, t: float, words: str | None = None, hi: list[str] | None = None,
               big: str | None = None, theme: str | None = None, use_cutout=True) -> dict:
    """Three 1280x720 ideas: A face + title on the theme colours, B the full shot with a title band,
    C one big word. Plus a sheet with all three at full and at phone size."""
    th = _theme(work, theme)
    words = _default_text(work, words)
    hi = hi or []
    W, H = THUMB
    img, has_cut = _frame(work, t, use_cutout)
    f = _face(_detector(), img[..., :3])
    ih, iw = img.shape[:2]
    out = work / "cover"
    out.mkdir(exist_ok=True)
    ink = th["colors"].get("ink", "#000000")
    acc = th["colors"].get("accent", "#FF6B4A")

    def shot(w, h, face_h, top=0.1):
        """BGRA crop w x h where the face is face_h of the height and its top sits `top` from the top."""
        if not f:
            c, _ = _fill(img, w, h, 0.5, 0.4)
            return c
        s = max(w / iw, h / ih, face_h * h / f[3])
        r = cv2.resize(img, (int(np.ceil(iw * s)), int(np.ceil(ih * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        x = int(np.clip((f[0] + f[2] / 2) * s - w / 2, 0, r.shape[1] - w))
        y = int(np.clip(f[1] * s - f[3] * s * 0.35 - top * h, 0, r.shape[0] - h))  # 0.35: forehead + hair
        return r[y:y + h, x:x + w]

    def put_person(bg, c, rim_color, side):
        """The person over a coloured panel: cut-out with a rim, or the shot fading into the panel."""
        rgb = _grade(cv2.cvtColor(c[..., :3], cv2.COLOR_BGR2RGB)).astype(np.float32)
        if has_cut:
            _paste_person(bg, rgb, c[..., 3].astype(np.float32) / 255, rim_color=rim_color, rim=7)
        else:
            n = bg.shape[1]
            ramp = np.arange(n, dtype=np.float32) if side == "right" else (n - np.arange(n, dtype=np.float32))
            fade = (np.clip(ramp / (n * 0.35), 0, 1) ** 1.2)[None, :, None]
            bg[:] = (rgb * fade + bg * (1 - fade)).astype(np.uint8)

    res = {}
    # A: the person on the left half over the theme colours, the title on the right
    pw = int(W * 0.5)
    a = _panel(W, H, th, "left")
    left = a[:, :pw].copy()
    put_person(left, shot(pw, H, 0.42), "#FFFFFF", "left")
    a[:, :pw] = left
    sp = _title(th, words, hi, int(W * 0.44), int(H * 0.8), max_lines=3, start_px=150)
    _over(a, sp, W * 0.74, H * 0.5)
    res["A"] = a

    # B: the whole shot, face big, a title band at the bottom
    if iw / ih >= 1.2:  # a wide source fills the thumbnail as it is
        b = _grade(cv2.cvtColor(shot(W, H, 0.36, 0.08)[..., :3], cv2.COLOR_BGR2RGB))
    else:  # an upright source: the sharp shot in the middle over a blurred, darker copy of the same frame
        bg, _ = _fill(img[..., :3], W, H, 0.5, 0.4)
        b = (_grade(cv2.cvtColor(cv2.GaussianBlur(bg, (0, 0), 28), cv2.COLOR_BGR2RGB)) * 0.55).astype(np.uint8)
        mw = int(W * 0.5)
        mid = _grade(cv2.cvtColor(shot(mw, H, 0.3, 0.08)[..., :3], cv2.COLOR_BGR2RGB)).astype(np.float32)
        edge = np.minimum(np.arange(mw), np.arange(mw)[::-1]).astype(np.float32)
        fade = np.clip(edge / (mw * 0.12), 0, 1)[None, :, None]
        x0 = (W - mw) // 2
        b[:, x0:x0 + mw] = (mid * fade + b[:, x0:x0 + mw] * (1 - fade)).astype(np.uint8)
    _shade(b, 0.45, 1.0, 0.85, fx.rgb(ink))
    sp = _title(th, words, hi, int(W * 0.9), int(H * 0.36), max_lines=2, start_px=140)
    _over(b, sp, W / 2, H - sp.h / 2 - H * 0.04)
    res["B"] = b

    # C: one big word (or number) in the accent colour, the person on the right
    big = (big or "").strip() or (hi[0] if hi else words.split()[0])
    ws = words.split()
    k = ws.index(big) if big in ws else -1
    before = " ".join(ws[:k]) if k > 0 else ""
    after = " ".join(ws[k + 1:]) if k >= 0 else " ".join(w for w in ws if w != big)
    c = _panel(W, H, th, "right")
    cw = int(W * 0.48)
    region = c[:, W - cw:].copy()
    put_person(region, shot(cw, H, 0.42), acc, "right")
    c[:, W - cw:] = region
    # reading order: the words before the big one above it, the words after it below
    small_h = int(H * (0.18 if before and after else 0.26))
    parts = []
    if before:
        parts.append(_title(th, before, [], int(W * 0.5), small_h, max_lines=1 if after else 2, start_px=96, min_px=44))
    parts.append(_title(th, big, [], int(W * 0.5), int(H * (0.45 if before and after else 0.55)), max_lines=1,
                        start_px=320, color=acc))
    if after:
        parts.append(_title(th, after, [], int(W * 0.5), small_h, max_lines=1 if before else 2, start_px=96, min_px=44))
    total = sum(p.h for p in parts) * 0.8
    y = H / 2 - total / 2
    for p in parts:
        _over(c, p, W * 0.29, y + p.h * 0.4)
        y += p.h * 0.8
    res["C"] = c

    files = {}
    for k, im in res.items():
        p = out / f"thumb-{k}.jpg"
        _save(p, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), 93)
        files[k] = str(p)
    # sheet: each idea big, and the three at the size a phone shows them in a feed
    row = np.hstack([cv2.copyMakeBorder(cv2.resize(res[k], (640, 360), interpolation=cv2.INTER_AREA),
                                        0, 0, 0, 8, cv2.BORDER_CONSTANT, value=(30, 30, 30)) for k in "ABC"])
    phone = np.hstack([cv2.copyMakeBorder(cv2.resize(res[k], (168, 94), interpolation=cv2.INTER_AREA),
                                          0, 0, 0, 12, cv2.BORDER_CONSTANT, value=(30, 30, 30)) for k in "ABC"])
    phone = cv2.copyMakeBorder(phone, 20, 20, 20, row.shape[1] - phone.shape[1] - 20, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    sheet = np.vstack([row, phone])
    for i, k in enumerate("ABC"):
        cv2.putText(sheet, k, (i * 648 + 14, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    sp_ = out / "thumbs-sheet.jpg"
    _save(sp_, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), 88)
    return {"thumbs": files, "sheet": str(sp_), "t": t, "cutout": has_cut}


def into_video(video: Path, cover: Path, dst: Path, frames=2) -> Path:
    """Copy of the finished reel whose first frames are the cover (so apps that take frame 0 show it)."""
    from . import media
    info = media.probe(str(video))
    fps = info.get("fps") or 30
    media.run(["ffmpeg", "-y", "-i", str(video), "-i", str(cover), "-filter_complex",
               f"[1:v]scale={info['w']}:{info['h']}[c];[0:v][c]overlay=enable='lt(t,{frames / fps:.4f})'",
               "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
               "-c:a", "copy", "-movflags", "+faststart", str(dst)])
    return dst
