"""Notes the creator leaves on the review page: voice, a drawing on the frame, or typed text.

Each note keeps its time in the cut video and the words said there (so it can still be found after a later
cut). Voice is turned into text on this machine. «خلصت» writes WORK/notes.md for the assistant to read.
"""
from __future__ import annotations

import base64
import json
import secrets
import threading
from pathlib import Path

from . import media

MAX_AUDIO, MAX_IMAGE = 20 << 20, 12 << 20
AUDIO_TYPES = {"audio/webm": "webm", "audio/mp4": "m4a", "audio/ogg": "ogg", "audio/wav": "wav"}
_lock = threading.Lock()
_one = threading.Lock()  # one transcription at a time (the model is heavy)
_jobs: set[str] = set()


def _dir(work: Path) -> Path:
    d = work / "notes"
    d.mkdir(exist_ok=True)
    return d


def load(work: Path) -> list[dict]:
    f = work / "notes" / "notes.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _save(work: Path, items: list[dict]):
    f = _dir(work) / "notes.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(f)


def _update(work: Path, nid: str, **kw):
    with _lock:
        items = load(work)
        for n in items:
            if n["id"] == nid:
                n.update(kw)
        _save(work, items)


def _data(url: str, limit: int) -> tuple[str, bytes]:
    head, _, body = str(url).partition(",")
    if not head.startswith("data:") or not head.endswith(";base64"):
        raise ValueError("bad attachment")
    raw = base64.b64decode(body, validate=True)
    if len(raw) > limit:
        raise ValueError("الملف كبير، قصّر التسجيل")
    return head[5:].split(";")[0], raw


def add(work: Path, t: float, text="", audio=None, image=None, near="", src=None) -> dict:
    text = str(text or "").strip()
    if len(text) > 2000:
        raise ValueError("الملاحظة طويلة، اختصرها إلى 2000 حرف")
    if not (text or audio or image):
        raise ValueError("الملاحظة فاضية: سجّل صوتك أو ارسم أو اكتب")
    t = round(max(0.0, float(t)), 2)
    nid = secrets.token_hex(4)
    note = {"id": nid, "t": t, "text": text, "heard": "", "audio": "", "image": "", "pending": False,
            # the words as the creator saw them, and the frame's time in the ORIGINAL video (survives a later cut)
            "near": str(near or "")[:400], "src": round(float(src), 3) if isinstance(src, (int, float)) else None}
    if audio:
        kind, raw = _data(audio, MAX_AUDIO)
        if kind not in AUDIO_TYPES:
            raise ValueError("صيغة التسجيل غير مدعومة")
        note["audio"], note["pending"] = f"{nid}.{AUDIO_TYPES[kind]}", True
    if image:
        kind, png = _data(image, MAX_IMAGE)
        if kind != "image/png" or not png.startswith(b"\x89PNG"):
            raise ValueError("bad image")
        note["image"] = f"{nid}.png"
    d = _dir(work)
    if audio:
        (d / note["audio"]).write_bytes(raw)
    if image:
        (d / note["image"]).write_bytes(png)
    with _lock:
        _save(work, load(work) + [note])
    if note["pending"]:
        listen(work, note)
    return note


def listen(work: Path, note: dict):
    """Turn a note's recording into text in the background."""
    nid = note["id"]
    with _lock:
        if nid in _jobs:
            return
        _jobs.add(nid)

    def job():
        wav = work / "notes" / f"{nid}.wav16"
        try:
            with _one:
                src = work / "notes" / note["audio"]
                media.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
                           "-c:a", "pcm_s16le", "-f", "wav", str(wav)])
                words = media.transcribe(str(wav), media.file_hash(str(wav)))
            heard = " ".join(w["w"] for w in words).strip()
            _update(work, nid, heard=heard, pending=False, **({} if heard else {"failed": "ما طلع كلام واضح من التسجيل"}))
        except Exception as e:  # the recording is kept; the assistant is told it could not be read
            _update(work, nid, heard="", pending=False, failed=(str(e).splitlines() or [e.__class__.__name__])[-1][:200])
        finally:
            wav.unlink(missing_ok=True)
            _jobs.discard(nid)
    threading.Thread(target=job, daemon=True).start()


def delete(work: Path, nid: str):
    with _lock:
        items = load(work)
        gone = [n for n in items if n["id"] == nid]
        _save(work, [n for n in items if n["id"] != nid])
    for n in gone:
        for f in (n["audio"], n["image"]):
            if f:
                (work / "notes" / f).unlink(missing_ok=True)


def resume(work: Path):
    """Recordings left unread by a page that was closed half way."""
    for n in load(work):
        if n.get("pending"):
            listen(work, n)


def cut_time(segs, src):
    """Original-video seconds -> seconds in the current cut, or None when that moment was cut away."""
    acc = 0.0
    for i, (a, b) in enumerate(segs):
        if a - 0.0005 <= src < b or (i == len(segs) - 1 and a <= src <= b + 0.02):
            return acc + max(0.0, src - a)
        acc += b - a
    return None


def finish(work: Path) -> int:
    """Write WORK/notes.md from the open notes, then start a clean list."""
    with _lock:
        items = sorted(load(work), key=lambda n: n["t"])
        if not items:
            (work / "notes.md").unlink(missing_ok=True)  # an older round must not be read as this one
            return 0
        if any(n.get("pending") for n in items):
            raise ValueError("لحظة، أفرّغ تسجيلك")
        try:
            segs = json.loads((work / "project.json").read_text(encoding="utf-8"))["segments"]
        except (OSError, ValueError, KeyError):
            segs = []
        out = ["# ملاحظات صاحب الفيديو (من صفحة المراجعة)", ""]
        for i, n in enumerate(items, 1):
            src = n.get("src")
            t = n["t"] if src is None or not segs else cut_time(segs, src)
            when = f"عند {t:.2f}s" if t is not None else "على لحظة انقصّت من الفيديو الحالي"
            orig = f" (في الفيديو الأصلي {src:.2f}s)" if src is not None else ""
            out.append(f"## {i}) {when}{orig} — الكلام هنا: «{n['near']}»")
            if n["heard"]:
                out.append(f"- قال بصوته: {n['heard']}")
            if n["text"]:
                out.append(f"- كتب: {n['text']}")
            if n.get("failed"):
                out.append(f"- التسجيل ما انقرا ({n['failed']}): notes/{n['audio']}")
            if n["image"]:
                out.append(f"- رسم على الفريم، اقرأ الصورة: notes/{n['image']}")
            out.append("")
        (work / "notes.md").write_text("\n".join(out), encoding="utf-8")
        _save(work, [])
    return len(items)
