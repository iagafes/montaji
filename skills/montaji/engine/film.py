"""A film with no person: a voice (the user's recording, or the computer's own voice reading a script)
over a slowly moving colour backdrop in the theme's colours. `start` then treats it like any video,
so titles, numbers, cards, shapes, devices and captions all work on top of it."""
from __future__ import annotations
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from . import fx, media

ROOT = Path(__file__).resolve().parent.parent


def theme_colors(name: str) -> tuple[list, list]:
    p = ROOT / "themes" / f"{name}.json"
    if not p.exists():
        p = Path.home() / ".montaji" / "themes" / f"{name}.json"
    if not p.exists():
        raise ValueError(f"theme not found: {name}")
    c = json.loads(p.read_text(encoding="utf-8"))["colors"]
    return [fx.rgb(c.get(k, "#FFFFFF")) for k in ("accent", "accent2")], fx.rgb(c.get("ink", "#0B1220"))


def say(text: str, out: Path, voice="Majed") -> Path:
    if platform.system() != "Darwin":
        raise ValueError("--say works on a Mac only. Give --voice with a recording instead")
    aiff = out.with_name(f".say-{os.getpid()}.aiff")
    try:
        r = subprocess.run(["say", "-v", voice, "-o", str(aiff), "--", text], capture_output=True, text=True)
        if r.returncode != 0:
            raise ValueError(f"say failed for voice «{voice}»: {r.stderr.strip()[:200] or r.returncode} "
                             "(voices: System Settings > Accessibility > Spoken Content)")
        media.run(["ffmpeg", "-y", "-v", "error", "-i", str(aiff), "-ar", "48000", "-ac", "1", str(out)])
    finally:
        aiff.unlink(missing_ok=True)
    return out


def backdrop(path: Path, audio: Path, W: int, H: int, theme: str, fps=30, tail=0.8) -> float:
    (c1, c2), ink = theme_colors(theme)
    dur = float(media.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(audio)]).stdout.strip()) + tail
    n = int(round(dur * fps))
    sw, sh = 160, max(2, int(160 * H / W))
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    xx, yy = xx / sw, yy / sh
    base = np.array(ink, np.float32)
    blobs = [(c1, 0.22, 0.18, 0.0), (c2, 0.20, 0.17, 2.1), (c1, 0.14, 0.15, 4.2), (c2, 0.12, 0.14, 5.5)]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           "-i", str(audio), "-map", "0:v", "-map", "1:a", "-af", f"apad=pad_dur={tail}", "-t", f"{dur:.3f}",
           "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for k in range(n):
            t = k / fps
            img = np.tile(base * 0.75, (sh, sw, 1))
            for col, rad, speed, ph in blobs:
                cx = 0.5 + 0.38 * np.sin(t * speed + ph)
                cy = 0.5 + 0.34 * np.cos(t * speed * 0.8 + ph * 1.3)
                d = (xx - cx) ** 2 + ((yy - cy) * H / W) ** 2
                g = np.exp(-d / (2 * rad ** 2 * 0.16))[..., None]
                img = img + col * g * 0.42
            vig = 1 - 0.45 * (((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 2)[..., None]
            img = np.clip(img * vig, 0, 255).astype(np.uint8)
            big = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
            noise = np.random.default_rng(k).integers(-2, 3, big.shape[:2], dtype=np.int16)[..., None]  # no banding
            p.stdin.write(np.clip(big[..., ::-1].astype(np.int16) + noise, 0, 255).astype(np.uint8).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg could not write the film backdrop")
    finally:
        if p.poll() is None:
            p.kill()
    return dur


def make(work: Path, voice: str | None, text: str | None, fmt: str, theme: str, say_voice="Majed") -> Path:
    work.mkdir(parents=True, exist_ok=True)
    if voice:
        v = Path(voice).expanduser()
        if not v.is_file():
            raise ValueError(f"voice file not found: {voice}")
        audio = work / "voice.wav"
        media.run(["ffmpeg", "-y", "-v", "error", "-i", str(v), "-vn", "-ar", "48000", "-ac", "1", str(audio)])
    elif text:
        (work / "script.txt").write_text(text, encoding="utf-8")
        audio = say(text, work / "voice.wav", say_voice)
    else:
        raise ValueError("film needs --voice FILE or --say \"script\"")
    W, H = (1080, 1920) if fmt == "reel" else (1920, 1080)
    out = work / "film.mp4"
    (work / "film.json").write_text(json.dumps({"voice": bool(voice), "format": fmt, "theme": theme}), encoding="utf-8")
    dur = backdrop(out, audio, W, H, theme)
    print(f"film: {dur:.1f}s {W}x{H} → {out}", file=sys.stderr)
    return out
