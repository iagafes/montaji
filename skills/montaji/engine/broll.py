"""B-roll folder -> numbered list + one contact-sheet image, so the assistant can see
what each clip shows (one picture, few tokens) and place it on the matching words."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import media
from .screen import Reader

VIDEO = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
IMAGE = set(Reader.IMAGES)


def scan(folder: Path) -> list[dict]:
    folder = Path(folder).expanduser()
    if folder.is_file():
        files = [folder]
    elif folder.is_dir():
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO | IMAGE and not p.name.startswith("."))
    else:
        raise ValueError(f"not found: {folder}")
    out = []
    for p in files:
        try:
            if p.suffix.lower() in VIDEO:
                i = media.probe(str(p))
                out.append({"src": str(p), "kind": "video", "w": i["w"], "h": i["h"], "dur": round(i["dur"], 1)})
            else:
                img = cv2.imread(str(p))
                if img is None:
                    continue
                out.append({"src": str(p), "kind": "photo", "w": img.shape[1], "h": img.shape[0], "dur": None})
        except Exception:
            continue
    for n, c in enumerate(out, 1):
        c["n"] = n
        c["shape"] = "wide" if c["w"] > c["h"] * 1.15 else "tall" if c["h"] > c["w"] * 1.15 else "square"
    return out


def _thumb(c: dict, t: float, w=240, h=240) -> np.ndarray:
    if c["kind"] == "photo":
        img = cv2.imread(c["src"])
    else:
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", c["src"], "-frames:v", "1",
                            "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
        img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None
    if img is None:
        return np.zeros((h, w, 3), np.uint8)
    k = max(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, (int(img.shape[1] * k) + 1, int(img.shape[0] * k) + 1), interpolation=cv2.INTER_AREA)
    y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return img[y0:y0 + h, x0:x0 + w]


def sheet(clips: list[dict], out: Path, cols=4) -> Path:
    tiles = []
    for c in clips:
        if c["kind"] == "video":
            a, b = _thumb(c, c["dur"] * 0.25), _thumb(c, c["dur"] * 0.7)
            t = np.hstack([a[:, :120], b[:, 120:]])
            cv2.line(t, (120, 0), (120, 239), (255, 255, 255), 1)
        else:
            t = _thumb(c, 0)
        t = t.copy()
        cv2.rectangle(t, (0, 0), (240, 26), (0, 0, 0), -1)
        label = f"#{c['n']} {c['kind']} {c['dur']}s" if c["dur"] else f"#{c['n']} photo"
        cv2.putText(t, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    if not tiles:
        raise ValueError("no videos or photos in that folder")
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    img = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError("could not make the contact sheet")
    Path(out).write_bytes(buf.tobytes())  # works with any path (Windows + Arabic names)
    return out


PAGE = 24  # clips per sheet image


def prepare(work: Path, folder: str) -> tuple[list[dict], list[Path]]:
    clips = scan(Path(folder))
    if not clips:
        raise ValueError("no videos or photos in that folder")
    work = Path(work)
    (work / "broll.json").write_text(json.dumps(clips, ensure_ascii=False, indent=1), encoding="utf-8")
    for old in work.glob("broll_sheet*.jpg"):
        old.unlink()
    sheets = []
    for i in range(0, len(clips), PAGE):
        name = "broll_sheet.jpg" if i == 0 else f"broll_sheet-{i // PAGE + 1}.jpg"
        sheets.append(sheet(clips[i:i + PAGE], work / name))
    return clips, sheets
