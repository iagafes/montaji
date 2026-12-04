"""Shorts from a long video.

`sentences()` splits the talk into numbered sentences (by the pauses in the
original recording). The assistant reads that list, picks the moments, and
`make()` turns sentences N..M into a child work folder (shorts/<name>) with its
own cut, plan and renders. The child shares the parent's transcript, so a fix
made anywhere reaches every short.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from . import media
from .edit import Work, norm

HOOK = {"ليش", "لماذا", "كيف", "وش", "ايش", "شو", "هل", "تخيل", "تعرف", "تدري", "اقوى", "افضل", "اسوا",
        "سر", "انتبه", "لا", "اول", "اغلب", "معقول", "صدق", "رهيب", "ما", "احذر", "اكبر", "اغلى", "ارخص"}
LINK = {"و", "بس", "لكن", "لان", "عشان", "هذا", "هذي", "هذه", "كذلك", "ايضا", "يعني", "ثم", "اللي", "بعدين",
        "وبعدين", "فلذلك", "فهذا", "وهذا", "لذلك", "طيب", "او"}
FORMATS = {"reel": (1080, 1920), "youtube": (1920, 1080), "square": (1080, 1080)}


def sentences(work: Work, gap=0.45, max_words=28) -> list[dict]:
    cw = work.cut_words()
    src = work.words
    out, cur = [], []
    for i, w in enumerate(cw):
        if cur:
            pause = src[w["k"]]["s"] - src[cw[i - 1]["k"]]["e"]  # pause in the original recording
            if pause >= gap or len(cur) >= max_words:
                out.append(cur)
                cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    res = []
    for n, idx in enumerate(out, 1):
        ws = [cw[i] for i in idx]
        first = norm(ws[0]["w"])
        res.append({"n": n, "i0": idx[0], "i1": idx[-1], "k0": ws[0]["k"], "k1": ws[-1]["k"],
                    "s": ws[0]["s"], "e": ws[-1]["e"], "text": " ".join(w["w"] for w in ws),
                    "hook": first in HOOK or any(norm(w["w"]) in HOOK - {"ما", "لا"} for w in ws[1:3])
                            or any(ch.isdigit() for ch in ws[0]["w"]) or "؟" in ws[-1]["w"],
                    "link": first in LINK or (first.startswith("و") and len(first) > 3)})
    return res


def listing(work: Work) -> str:
    lines = []
    for s in sentences(work):
        mark = "⭐" if s["hook"] else ("↩" if s["link"] else " ")
        lines.append(f"{s['n']:>4} {mark} {_mmss(s['s'])}  {s['text']}")
    lines.append("⭐ يصلح بداية (سؤال/رقم/كلمة شد) · ↩ يعتمد على اللي قبله، ما يصلح بداية")
    return "\n".join(lines)


def options(work: Work, n0: int, targets=(30, 45, 60)) -> list[dict]:
    """Three ways to end a short that starts at sentence n0."""
    ss = sentences(work)
    if not 1 <= n0 <= len(ss):
        raise ValueError(f"no sentence #{n0} (1..{len(ss)})")
    start = ss[n0 - 1]
    out = []
    for t in targets:
        best = min(ss[n0 - 1:], key=lambda s: abs((s["e"] - start["s"]) - t))
        if best["n"] not in [o["to"] for o in out]:
            out.append({"from": n0, "to": best["n"], "dur": round(best["e"] - start["s"], 1),
                        "first": start["text"], "last": best["text"]})
    return out


def warnings(work: Work, n0: int, n1: int) -> list[str]:
    ss = sentences(work)
    if not (1 <= n0 <= n1 <= len(ss)):
        raise ValueError(f"sentences must be 1..{len(ss)} and FROM ≤ TO")
    w = []
    if ss[n0 - 1]["link"]:
        w.append(f"البداية «{ss[n0 - 1]['text'][:40]}…» تعتمد على كلام قبلها. يمكن تبدأ من #{max(1, n0 - 1)}")
    d = ss[n1 - 1]["e"] - ss[n0 - 1]["s"]
    if d > 90:
        w.append(f"المدة {d:.0f} ثانية: طويلة على شورت (الأفضل 20–60)")
    if d < 12:
        w.append(f"المدة {d:.0f} ثواني: قصيرة")
    return w


def make(work: Work, n0: int, n1: int, name: str | None = None, fmt="reel") -> Path:
    ss = sentences(work)
    if not (1 <= n0 <= n1 <= len(ss)):
        raise ValueError(f"sentences must be 1..{len(ss)} and FROM ≤ TO")
    a, _ = work.word_span(ss[n0 - 1]["k0"], ss[n0 - 1]["k0"])      # quiet point before the first word
    a = max(a, work.words[ss[n0 - 1]["k0"]]["s"] - 0.35)          # not a long silence before it
    _, b = work.word_span(ss[n1 - 1]["k1"], ss[n1 - 1]["k1"])      # quiet point after the last word
    b = min(b, work.words[ss[n1 - 1]["k1"]]["e"] + 0.35)
    segs = [(max(x, a), min(y, b)) for x, y in work.segs if min(y, b) - max(x, a) > 0.04]
    if not segs:
        raise ValueError("that part of the video was cut out")
    name = safe_name(name or f"short-{n0:03d}-{n1:03d}")
    root = work.dir / "shorts" / name
    if root.exists():
        raise ValueError(f"a short named «{name}» already exists; pick another --name")
    root.mkdir(parents=True)
    W, H = FORMATS[fmt]
    proj = dict(work.proj, size=[W, H], segments=[list(x) for x in segs], parent=str(work.dir.resolve()),
                span=[n0, n1], cut="cut.mov")
    (root / "project.json").write_text(json.dumps(proj, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(work.dir / "source_words.json", root / "source_words.json")
    wav = root / "audio16k.wav"
    if not wav.exists():
        try:
            os.link(work.dir / "audio16k.wav", wav)
        except OSError:
            shutil.copyfile(work.dir / "audio16k.wav", wav)
    child = Work(root)
    child.save(recut=True, label=f"شورت من الجملة {n0} إلى {n1}")
    plan = root / "plan.json"
    if not plan.exists():
        parent_plan = json.loads((work.dir / "plan.json").read_text(encoding="utf-8")) if (work.dir / "plan.json").exists() else {}
        d = {"theme": parent_plan.get("theme", "midnight"), "captions": parent_plan.get("captions", {"show": "auto"}), "items": []}
        for k in ("motion", "sfx"):
            if k in parent_plan:
                d[k] = parent_plan[k]
        fx = face_focus(root / "cut.mov", W, H)
        if fx is not None:  # crop on the speaker's face instead of a blurred background
            d["focus_x"] = fx
            d["fit"] = "cover"
        plan.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return root


def face_focus(video: Path, W: int, H: int) -> float | None:
    """focus_x that keeps the speaker's face in the middle when a wide video is cropped narrower."""
    import cv2
    from .guard import MODEL
    cap = cv2.VideoCapture(str(video))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not w or not h or not MODEL.exists():
        return None
    scale = max(W / w, H / h)
    sw = w * scale
    if sw - W < 2:  # nothing is cropped sideways
        return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    det = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), 0.7)
    xs = []
    for k in range(8):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (k + 0.5) / 8))
        ok, img = cap.read()
        if not ok:
            continue
        tw = min(1280, img.shape[1])  # big enough to find a face that is small in a wide shot
        small = cv2.resize(img, (tw, int(img.shape[0] * tw / img.shape[1])))
        det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = det.detect(small)
        if faces is not None and len(faces):
            f = max(faces, key=lambda f: f[2] * f[3])
            xs.append(((f[0] + f[2] / 2) / small.shape[1], f[2]))
    if not xs:
        return None
    big = max(size for _, size in xs)
    xs = [x for x, size in xs if size >= 0.6 * big]  # the speaker, not people walking behind
    cx = float(np.median(xs)) * sw
    return round(min(1.0, max(0.0, (cx - W / 2) / (sw - W))), 3)


def children(work_dir: Path) -> list[Path]:
    d = Path(work_dir) / "shorts"
    return sorted(p for p in d.iterdir() if (p / "project.json").exists()) if d.exists() else []


_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}


def safe_name(name: str) -> str:
    """A plain folder name (letters, digits, - and _), safe on every system."""
    n = re.sub(r"[^\w\-]+", "-", name.strip()).strip("-._")[:40]
    if not n or n.lower() in _RESERVED:
        raise ValueError(f"bad short name «{name}»")
    return n


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"
