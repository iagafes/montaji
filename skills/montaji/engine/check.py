"""Checks before publishing, and a numbered sheet of the shots.

check(work): one list of problems with times, in plain words:
  - clicks at the cuts (the sound jumps where two pieces were joined)
  - pieces so short they look like a glitch
  - black or frozen stretches in the rendered video
  - loudness too low / too high, and clipping (the sound hits the ceiling)
  - too dark / too bright, and a colour cast (everything too orange, too blue, too green)
  - titles and captions under the app buttons (the safe-zone check)
shots(work): every shot change (the cuts and the scene changes inside the footage) on one numbered picture.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np


def _video(work: Path) -> Path | None:
    """The newest full render (final, else review), or None."""
    c = [p for p in (work / "final.mp4", work / "review.mp4") if p.exists()]
    return max(c, key=lambda p: p.stat().st_mtime) if c else None


def _pcm(path: Path, sr=16000) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       capture_output=True)
    return np.frombuffer(r.stdout, np.float32)


def seams(work: Path, proj: dict) -> list[dict]:
    """Clicks where two kept pieces meet, and pieces that are too short."""
    from .cuts import boundaries
    out = []
    segs = proj.get("segments", [])
    t = 0.0
    for i, (a, b) in enumerate(segs):
        if b - a < 0.25 and 0 < i < len(segs) - 1:
            out.append({"t": round(t, 2), "kind": "short", "what": f"a piece of only {b - a:.2f}s (may look like a jump)"})
        t += b - a
    sr = 16000
    x = _pcm(work / proj["cut"], sr)
    if not len(x):
        return out
    for b in boundaries(proj):
        i = int(b * sr)
        if i < 200 or i > len(x) - 200:
            continue
        w = x[i - 160:i + 160]
        d = np.abs(np.diff(w))
        around = np.median(np.abs(np.diff(x[max(0, i - 2000):min(len(x), i + 2000)]))) + 1e-5
        jump = float(d[150:170].max())
        if jump > 0.12 and jump > around * 14:
            out.append({"t": round(b, 2), "kind": "click", "what": "a click where two pieces join (the sound jumps)"})
    return out


def picture(video: Path) -> list[dict]:
    """Black and frozen stretches, then exposure and colour cast from 12 frames."""
    out = []
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", str(video), "-vf",
                        "blackdetect=d=0.25:pix_th=0.06,freezedetect=n=0.002:d=1.2", "-an", "-f", "null", "-"],
                       capture_output=True, text=True)
    for m in re.finditer(r"black_start:([\d.]+) black_end:([\d.]+)", r.stderr):
        out.append({"t": round(float(m.group(1)), 2), "kind": "black",
                    "what": f"black screen for {float(m.group(2)) - float(m.group(1)):.1f}s"})
    starts = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", r.stderr)]
    durs = [float(x) for x in re.findall(r"freeze_duration: ([\d.]+)", r.stderr)]
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    for k, s in enumerate(starts):  # a freeze that lasts to the end has a start and no duration
        d = durs[k] if k < len(durs) else max(n / fps - s, 0.0)
        out.append({"t": round(s, 2), "kind": "frozen", "what": f"the picture stands still for {d:.1f}s"
                    + ("" if k < len(durs) else " (to the end)")})
    lum, cast = [], []
    for k in range(12):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * n / 12))
        ok, img = cap.read()
        if not ok:
            continue
        small = cv2.resize(img, (90, 160))
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        lum.append((lab[..., 0].mean(), (k + 0.5) * n / 12 / fps))
        cast.append((lab[..., 1].mean() - 128, lab[..., 2].mean() - 128))
    cap.release()
    dark = [t for l, t in lum if l < 55]
    bright = [t for l, t in lum if l > 215]
    if dark:
        out.append({"t": round(dark[0], 2), "kind": "dark", "what": f"too dark in {len(dark)} of 12 sampled moments"})
    if bright:
        out.append({"t": round(bright[0], 2), "kind": "bright", "what": f"too bright in {len(bright)} of 12 sampled moments"})
    if cast:
        a, b = np.mean([c[0] for c in cast]), np.mean([c[1] for c in cast])
        tone = None
        if b > 16 and a > 4:
            tone = "orange / warm"
        elif b > 18:
            tone = "yellow"
        elif b < -14:
            tone = "blue / cold"
        elif a < -12:
            tone = "green"
        elif a > 16:
            tone = "pink / magenta"
        if tone:
            out.append({"t": 0.0, "kind": "colour", "what": f"the whole video leans {tone} (try a grade)"})
    return out


def loudness(video: Path) -> list[dict]:
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", str(video), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.search(r"Integrated loudness:\s+I:\s+(-?[\d.]+) LUFS", r.stderr)
    p = re.search(r"True peak:\s+Peak:\s+(-?[\d.]+|-inf) dBFS", r.stderr)
    out = []
    if not m:
        return [{"t": 0.0, "kind": "sound", "what": "no sound in the video"}]
    i = float(m.group(1))
    if i < -19:
        out.append({"t": 0.0, "kind": "quiet", "what": f"quiet: {i:.0f} LUFS (phones play around -14)"})
    elif i > -10:
        out.append({"t": 0.0, "kind": "loud", "what": f"too loud: {i:.0f} LUFS (around -14 is right)"})
    if p and p.group(1) != "-inf" and float(p.group(1)) > -0.3:
        out.append({"t": 0.0, "kind": "clip", "what": f"the sound touches the ceiling ({float(p.group(1)):.1f} dB): may crackle"})
    return out


def run(work: Path) -> dict:
    work = Path(work)
    proj = json.loads((work / "project.json").read_text(encoding="utf-8"))
    res = {"problems": [], "video": None, "notes": [], "skipped": []}
    res["problems"] += seams(work, proj)
    v = _video(work)
    if v is None:
        res["notes"].append("no render yet: run render, then check again for the picture and the loudness")
        res["skipped"].append("picture and loudness")
    else:
        from . import edit
        stamp = v.with_suffix(".stamp")
        if not (stamp.exists() and stamp.read_text() == edit.stamp(work)):
            res["notes"].append(f"{v.name} is older than the current plan: the picture and sound checks are for that older render")
        res["video"] = str(v)
        res["problems"] += picture(v) + loudness(v)
    try:
        from . import safe
        s = safe.check(work)
        if not s.get("tall", True):
            res["skipped"].append("safe zone (only for tall reels)")
        elif not s.get("enabled", True):
            res["skipped"].append("safe zone (turned off)")
        for p in s.get("problems", []):
            res["problems"].append({"t": p["t0"], "kind": "safe", "what": f"«{p['what']}» sits under the app buttons/captions"})
    except Exception as e:
        res["notes"].append(f"safe zone not checked ({e})")
        res["skipped"].append("safe zone")
    res["problems"].sort(key=lambda p: p["t"])
    return res


# ---------------------------------------------------------------- shots
def shots(work: Path, threshold=0.32, cols=4, max_shots=24):
    """The first 24 shot changes (cuts + scene changes; changes 0.4 s apart or less count as one) on one numbered
    picture. Returns (times, picture, the video it was read from, how many more were left out)."""
    from .cuts import boundaries
    work = Path(work)
    proj = json.loads((work / "project.json").read_text(encoding="utf-8"))
    src = work / proj["cut"]
    v = _video(work)  # the newest full render when it matches the plan (B-roll and transitions show), else the cut
    if v is not None:
        from . import edit
        st = v.with_suffix(".stamp")
        if st.exists() and st.read_text() == edit.stamp(work):
            src = v
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", str(src), "-vf", f"scale=160:-2,select='gt(scene,{threshold})',showinfo",
                        "-an", "-f", "null", "-"], capture_output=True, text=True)
    scene = [float(x) for x in re.findall(r"pts_time:([\d.]+)", r.stderr)]
    ts = sorted(set([0.0] + [round(b, 2) for b in boundaries(proj)] + [round(s, 2) for s in scene]))
    keep = []
    for t in ts:  # two changes closer than 0.4 s are one
        if not keep or t - keep[-1] > 0.4:
            keep.append(t)
    more = max(0, len(keep) - max_shots)
    keep = keep[:max_shots]
    cap = cv2.VideoCapture(str(src))
    last = max(0.0, (cap.get(cv2.CAP_PROP_FRAME_COUNT) - 2) / (cap.get(cv2.CAP_PROP_FPS) or 30))
    tiles = []
    for i, t in enumerate(keep):
        cap.set(cv2.CAP_PROP_POS_MSEC, min(t + 0.15, last) * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        tw = 270
        img = cv2.resize(img, (tw, int(h * tw / w)))
        cv2.rectangle(img, (0, 0), (tw, 34), (0, 0, 0), -1)
        cv2.putText(img, f"#{i + 1}  {t:.1f}s", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    cap.release()
    out = work / "shots.jpg"
    if not tiles:
        raise RuntimeError(f"shots: could not read any frame from {src.name}")
    if tiles:
        th = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return keep, out, src.name, more
