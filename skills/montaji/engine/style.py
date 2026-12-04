"""Style from a reference: the creator's channel, a video they like, or one of their
old videos. Only the general feel is measured (main colours, how fast it cuts, how
much text is on screen and where, how busy the motion is), never a design copied
from someone.

  analyze_source(src)  -> what was found (+ Arabic notes)
  adopt(found, name)   -> a theme from those colours + profile motion / captions
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from . import media

SEC = 45          # seconds looked at per video
FPS = 2
SW = 360          # analysis width
DIR = media.CACHE / "style"


def _ytdlp() -> list[str]:
    exe = shutil.which("yt-dlp") or str(Path.home() / ".local" / "bin" / "yt-dlp")
    if Path(exe).exists():
        return [exe]
    try:
        import yt_dlp  # noqa: F401
        return [sys.executable, "-m", "yt_dlp"]
    except ImportError:
        raise ValueError("تحليل الروابط يحتاج yt-dlp: python3 -m pip install yt-dlp (أو ارفع ملف فيديو بدل الرابط)")


def fetch(src: str, n=3, log=print) -> list[Path]:
    """Local file(s) as they are; a link to a video, or to a channel/profile (its latest n videos)."""
    p = Path(src).expanduser()
    if p.exists():
        return [p]
    if not re.match(r"^https?://", src):
        raise ValueError("حط رابط يبدأ بـ https:// أو مسار ملف فيديو")
    DIR.mkdir(parents=True, exist_ok=True)
    y = _ytdlp()
    r = subprocess.run([*y, "--flat-playlist", "--playlist-end", str(n), "-J", "--no-warnings", "--", src],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        msg = (r.stderr or "").strip().splitlines()[-1:] or [""]
        if "login" in msg[0].lower() or "instagram" in src:
            raise ValueError("المنصة طلبت تسجيل دخول. جرّب رابط يوتيوب أو تيك توك، أو نزّل الفيديو وارفعه كملف")
        raise ValueError(f"ما قدرت أقرأ الرابط: {msg[0][:160]}")
    info = json.loads(r.stdout)
    urls = []
    if info.get("entries"):
        for e in info["entries"]:
            if not isinstance(e, dict):
                continue  # an unavailable video in the list
            u = e.get("url") or e.get("webpage_url")
            if e.get("entries"):  # a channel page with tabs (videos / shorts)
                for x in e["entries"]:
                    if isinstance(x, dict) and (x.get("url") or x.get("webpage_url")):
                        urls.append(x.get("url") or x.get("webpage_url"))
                    if len(urls) >= n:
                        break
            elif u:
                urls.append(u)
            if len(urls) >= n:
                break
    else:
        urls = [info.get("webpage_url") or src]
    out = []
    for u in [u for u in urls if isinstance(u, str) and re.match(r"^https?://", u)][:n]:
        log(f"downloading the first {SEC}s of {u}")
        r = subprocess.run([*y, "--no-warnings", "--no-playlist", "-f", "b[height<=720]/bv*[height<=720]/b",
                            "--download-sections", f"*0-{SEC}", "--force-keyframes-at-cuts",
                            "-o", str(DIR / "%(id)s.%(ext)s"), "--print", "after_move:filepath", "--", u],
                           capture_output=True, text=True, timeout=600)
        f = next((Path(x) for x in r.stdout.splitlines()[::-1] if x.strip() and Path(x.strip()).exists()), None)
        if f:
            out.append(f)
    if not out:
        raise ValueError("ما قدرت أنزّل أي فيديو من الرابط")
    return out


def _frames(path: Path):
    info = media.probe(str(path))
    h = int(round(SW * info["h"] / info["w"] / 2) * 2)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-t", str(SEC), "-i", str(path), "-vf",
                          f"fps={FPS},scale={SW}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = SW * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, SW, 3)
    p.stdout.close()
    p.wait()


def _text_lines(rgb: np.ndarray) -> list[tuple[float, float, float]]:
    """Bands that look like a line of overlaid text: (y centre 0..1, height 0..1, width 0..1)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = g.shape
    grad = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, W // 30), 3)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    out = []
    for x, y, w, h, area in stats[1:]:
        if 0.018 * H < h < 0.11 * H and w > 0.18 * W and w > 3 * h and area > 0.45 * w * h:
            roi = g[y:y + h, x:x + w]
            white = float((roi > 215).mean())  # overlaid text is usually near-white letters
            if roi.std() > 38 and 0.08 < white < 0.6:
                out.append(((y + h / 2) / H, h / H, w / W))
    return out


def _hex(c) -> str:
    return "#%02X%02X%02X" % tuple(int(max(0, min(255, v))) for v in c)


def analyze(path: Path) -> dict:
    prev_h, cuts, energy, frames, text_frames, ys, pix = None, 0, [], 0, 0, [], []
    prev_g = None
    for f in _frames(path):
        frames += 1
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 4], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if prev_h is not None:
            if cv2.compareHist(prev_h, hist, cv2.HISTCMP_CORREL) < 0.6:
                cuts += 1
            else:
                energy.append(float(np.mean(np.abs(g - prev_g))))
        prev_h, prev_g = hist, g
        lines = _text_lines(f)
        if lines:
            text_frames += 1
            ys += [y for y, _, _ in lines]
        # flat, saturated, bright pixels: usually graphics and text colours, not the filmed scene
        s, v = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
        flat = cv2.blur(v, (5, 5))
        flat = np.abs(v - flat) < 6
        m = (s > 115) & (v > 120) & flat
        if m.sum() > 30:
            px = f[m]
            pix.append(px[np.random.default_rng(frames).choice(len(px), min(len(px), 400), replace=False)])
    if frames < 4:
        raise ValueError(f"الفيديو قصير جداً أو ما ينقرا: {path.name}")
    dur = frames / FPS
    colors = []
    if pix:
        allp = np.concatenate(pix).astype(np.float32)
        k = min(5, len(allp))
        _, lab, cen = cv2.kmeans(allp, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                                 cv2.KMEANS_PP_CENTERS)
        cnt = np.bincount(lab.ravel(), minlength=k) / len(allp)
        colors = [(_hex(c), float(w)) for c, w in sorted(zip(cen, cnt), key=lambda x: -x[1]) if w > 0.06]
    return {"file": path.name, "seconds": round(dur, 1), "cuts_per_min": round(cuts / dur * 60, 1),
            "energy": round(float(np.median(energy)) if energy else 0.0, 2),
            "text_share": round(text_frames / frames, 2),
            "caption_y": round(float(np.median(ys)), 2) if len(ys) >= 3 else None,
            "colors": colors}


def _distinct(colors: list[str], n=2) -> list[str]:
    import colorsys
    out = []
    for c in colors:
        r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        if all(min(abs(h - h2), 1 - abs(h - h2)) > 0.08 for h2, _ in out):
            out.append((h, c))
        if len(out) == n:
            break
    return [c for _, c in out]


def summarize(results: list[dict]) -> dict:
    cpm = float(np.mean([r["cuts_per_min"] for r in results]))
    en = float(np.mean([r["energy"] for r in results]))
    ts = float(np.mean([r["text_share"] for r in results]))
    ys = [r["caption_y"] for r in results if r["caption_y"] is not None]
    import colorsys
    weights = {}
    for r in results:
        for c, w in r["colors"]:
            sat = colorsys.rgb_to_hls(*(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)))[2]
            weights[c] = weights.get(c, 0) + w * (0.3 + sat)  # a vivid brand colour beats a skin/wood tone
    colors = _distinct([c for c, _ in sorted(weights.items(), key=lambda x: -x[1])])
    # camera shake makes «energy» high on any phone video, so the choice rests on cuts and text
    if cpm >= 24 or (cpm >= 14 and ts >= 0.5):
        motion = "bold"
    elif cpm >= 10 or ts >= 0.45:
        motion = "lively"
    elif ts < 0.1 and cpm < 6:
        motion = "minimal"
    else:
        motion = "calm"
    if ts < 0.1:
        colors = []  # no on-screen graphics: the colours found are the filmed scene, not a style
    cap_y = float(np.median(ys)) if ys else None
    from .profile import PACKS
    pace = "سريع" if cpm >= 24 else "متوسط" if cpm >= 10 else "هادي"
    n = round(cpm)
    notes = [f"القص {pace} (تقريباً {n} {'قصّات' if 3 <= n <= 10 else 'قصّة'} بالدقيقة)",
             f"النص ظاهر في {ts * 100:.0f}% من الوقت" + (f"، وغالباً {'تحت' if cap_y > 0.6 else 'فوق' if cap_y < 0.4 else 'في النص'}" if cap_y else ""),
             f"الحركات المقترحة: {PACKS[motion]['label']}"]
    if colors:
        notes.append("الألوان: " + " ".join(colors))
    else:
        notes.append("ما لقيت ألوان رسومات واضحة، اختر ألوانك بنفسك")
    return {"cuts_per_min": round(cpm, 1), "energy": round(en, 1), "text_share": round(ts, 2),
            "caption_y": round(cap_y, 2) if cap_y else None, "colors": colors, "motion": motion,
            "notes": " · ".join(notes), "videos": [r["file"] for r in results]}


def analyze_source(src: str, log=print) -> dict:
    files = fetch(src, log=log)
    res = []
    for f in files:
        log(f"analysing {f.name}")
        try:
            res.append(analyze(f))
        except ValueError as e:
            log(str(e))
    if not res:
        raise ValueError("ما قدرت أحلل الفيديو")
    out = summarize(res)
    out["source"] = src
    return out


def adopt(found: dict, name="my-style", colors: list[str] | None = None, done=True) -> dict:
    """Make the theme and save it with the suggested motion into the profile."""
    from . import brand, profile
    cols = found.get("colors") or [] if colors is None else colors  # [] = keep the current colours
    d = profile.load()
    if cols:
        th_path, _ = brand.make_from_colors(cols, name, about="من المرجع: " + str(found.get("source", ""))[:80])
        th = json.loads(th_path.read_text(encoding="utf-8"))
        y = found.get("caption_y")
        if y and 0.55 <= y <= 0.9:  # the reference keeps its text low: so do the captions
            th["caption"]["y"] = round(y, 2)
        th_path.write_text(json.dumps(th, ensure_ascii=False, indent=1), encoding="utf-8")
        d["theme"] = name
    d["motion"] = found.get("motion", d["motion"])
    d["sfx"] = None
    d["style"] = {k: found.get(k) for k in ("source", "notes", "cuts_per_min", "text_share", "caption_y", "colors", "motion")}
    if done:
        d["done"] = True
    return profile.save(d)
