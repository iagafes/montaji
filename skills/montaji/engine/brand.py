"""Make a theme from a logo or brand image: pull its main colours, build a
dark or light theme around them, and save a swatch so the user can approve."""
from __future__ import annotations

import colorsys
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _hex(c):
    return "#{:02X}{:02X}{:02X}".format(*(int(round(v)) for v in c))


def _hls(c):
    return colorsys.rgb_to_hls(*(np.asarray(c) / 255))


def _from_hls(h, l, s):
    return np.array(colorsys.hls_to_rgb(h % 1, min(max(l, 0), 1), min(max(s, 0), 1))) * 255


def _rel_lum(c):
    v = np.asarray(c, np.float64) / 255
    v = np.where(v <= 0.03928, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2])


def _contrast_fix(c, light: bool):
    """Darken (light theme) or brighten (dark theme) until it reads on the base."""
    h, l, s = _hls(c)
    for _ in range(40):
        y = _rel_lum(_from_hls(h, l, s))
        if (light and y <= 0.22) or (not light and y >= 0.20):
            break
        l += -0.02 if light else 0.02
    return _from_hls(h, l, s)


def palette(img_path: str, k=6) -> list[tuple[np.ndarray, float]]:
    img = cv2.imread(str(Path(img_path).expanduser()), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(img_path)
    if img.shape[0] * img.shape[1] > 60_000_000:
        raise ValueError("الصورة كبيرة جداً")
    if img.dtype != np.uint8:  # 16-bit PNG
        img = (img / 257).astype(np.uint8) if img.dtype == np.uint16 else cv2.convertScaleAbs(img)
    if max(img.shape[:2]) > 1200:
        k = 1200 / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        px = img[img[..., 3] > 128][:, :3]
    else:
        px = img.reshape(-1, 3)
    if len(px) < 8:
        raise ValueError("ما لقيت ألوان في الشعار (كله شفاف؟)")
    px = px[:, ::-1].astype(np.float32)  # RGB
    if len(px) > 40000:
        px = px[np.random.default_rng(0).choice(len(px), 40000, replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lab, cen = cv2.kmeans(px, min(k, len(px)), None, crit, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lab.ravel(), minlength=len(cen)) / len(px)
    return sorted(zip(cen, counts), key=lambda x: -x[1])


def make(img_path: str, name: str, light=False, font=None) -> tuple[Path, Path]:
    return make_from_palette(palette(img_path), name, light, font, about=f"من شعار {Path(img_path).name}")


def make_from_colors(colors: list[str], name: str, light=False, font=None, about="") -> tuple[Path, Path]:
    """Theme from colours the creator typed (the first is the main one)."""
    pal = [(np.array(fx_rgb(c), np.float32), 1.0 / (i + 1)) for i, c in enumerate(colors) if c]
    if not pal:
        raise ValueError("no colours given")
    return make_from_palette(pal, name, light, font, about=about or "من ألوانك", keep_order=True)


def fx_rgb(c):
    from .fx import rgb
    return rgb(c)


def make_from_palette(pal, name: str, light=False, font=None, about="", keep_order=False) -> tuple[Path, Path]:
    if keep_order:  # typed colours: the first is the main one, the second the highlight, as the creator chose
        acc = np.array(pal[0][0], np.float32)
        h1 = _hls(acc)[0]
        acc2 = np.array(pal[1][0], np.float32) if len(pal) > 1 else _from_hls(h1 + 0.42, 0.62, 0.6)
        return _finish(acc, acc2, h1, name, light, font, about, keep=True)
    vivid = []
    for c, share in pal:
        h, l, s = _hls(c)
        if 0.12 < l < 0.9 and s > 0.22:
            vivid.append((c, share * (0.4 + s), h))
    vivid.sort(key=lambda x: -x[1])
    if vivid:
        acc, _, h1 = vivid[0]
    else:  # monochrome logo: pick a calm blue so the theme still has life
        acc, h1 = _from_hls(0.58, 0.55, 0.65), 0.58
    acc2 = next((c for c, _, h in vivid[1:] if min(abs(h - h1), 1 - abs(h - h1)) > 0.11), None)
    if acc2 is None:
        acc2 = _from_hls(h1 + 0.42, 0.62, 0.6)
    return _finish(acc, acc2, h1, name, light, font, about)


def _finish(acc, acc2, h1, name, light, font, about, keep=False):
    # keep accents readable on the base
    ha, la, sa = _hls(acc)
    acc = _from_hls(ha, min(max(la, 0.5 if not light else 0.38), 0.62 if not light else 0.5), max(sa, 0.55))
    hb, lb, sb = _hls(acc2)
    acc2 = _from_hls(hb, min(max(lb, 0.55 if not light else 0.32), 0.7 if not light else 0.45), max(sb, 0.45))
    if not keep and light and _rel_lum(acc) > 0.5 and _rel_lum(acc2) < _rel_lum(acc):
        acc, acc2 = acc2, acc  # very bright brand colour (yellow) reads badly on a light base
    acc, acc2 = _contrast_fix(acc, light), _contrast_fix(acc2, light)
    if light:
        base = json.loads((ROOT / "themes" / "sand.json").read_text())
        ink = _from_hls(h1, 0.12, 0.25)
        panel = _from_hls(h1, 0.95, 0.35)
        text = ink
    else:
        base = json.loads((ROOT / "themes" / "midnight.json").read_text())
        ink = _from_hls(h1, 0.07, 0.45)
        panel = ink
        text = np.array([255, 255, 255])
    old = {base["colors"]["ink"].upper(): _hex(ink), base["colors"]["panel"].upper(): _hex(panel),
           base["colors"]["text"].upper(): _hex(text)}
    raw = json.dumps(base, ensure_ascii=False)
    for o, n in old.items():
        raw = raw.replace(f'"{o}"', f'"{n}"').replace(f'"{o.lower()}"', f'"{n}"')
    th = json.loads(raw)
    th["name"], th["label"] = name, name
    th["about"] = about
    th["colors"] = {"text": _hex(text), "accent": _hex(acc), "accent2": _hex(acc2), "ink": _hex(ink), "panel": _hex(panel)}
    if font:
        th["fonts"] = {k: font for k in th["fonts"]}
    from .profile import THEMES
    THEMES.mkdir(parents=True, exist_ok=True)  # outside the skill, so an update never wipes it
    out = THEMES / f"{name}.json"
    out.write_text(json.dumps(th, ensure_ascii=False, indent=1), encoding="utf-8")
    return out, swatch(th, THEMES / f"{name}.png")


def swatch(th: dict, out: Path) -> Path:
    from . import fx, text
    W, H = 900, 300
    img = np.zeros((H, W, 3), np.uint8)
    keys = ["panel", "ink", "accent", "accent2", "text"]
    w = W // len(keys)
    for i, k in enumerate(keys):
        img[:200, i * w:(i + 1) * w] = fx.rgb(th["colors"][k])
        cv2.putText(img, k, (i * w + 10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(img, th["colors"][k], (i * w + 10, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)
    ts = text.render("عنوان بألوانك", th["fonts"]["title"], 64)
    sp = fx.text_sprite(ts, th["colors"]["accent"], shadow=6)
    frame = img[:, :, :].copy()
    fx.place(frame, sp, W / 2, 100)
    cv2.imwrite(str(out), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return out
