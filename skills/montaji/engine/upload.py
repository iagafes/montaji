"""Upload pack: everything YouTube (or any platform) needs next to the video.

  upload/captions.srt     the full spoken text, timed to the final video
                          (complete even where burned-in captions hide under titles)
  upload/chapters.txt     chapter list that passes YouTube's rules
  upload/description.txt  description + chapters, ready to paste

Chapters live in plan.json, anchored to spoken words so they survive any cut:
  "chapters": [{"on": "بسم", "title": "المقدمة"}, {"on": "الفويس", "title": "قارئ الشاشة"}]
  "youtube": {"title": "...", "description": "...", "tags": ["..."]}
"""
from __future__ import annotations

import json
from pathlib import Path

from . import layers as L

MIN_CHAPTER = 10.0   # YouTube: every chapter at least 10 s
MIN_COUNT = 3        # YouTube: at least 3 chapters, the first at 0:00


def srt_chunks(words, end: float, max_chars=42, max_words=8, max_dur=6.0, gap=0.5):
    out, cur = [], []
    for w in words:
        if cur:
            text = " ".join(x["w"] for x in cur + [w])
            if (w["s"] - cur[-1]["e"] > gap or len(text) > max_chars or len(cur) >= max_words
                    or w["e"] - cur[0]["s"] > max_dur):
                out.append(cur)
                cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    res = []
    for i, c in enumerate(out):
        s, e = c[0]["s"], c[-1]["e"]
        nxt = out[i + 1][0]["s"] if i + 1 < len(out) else end
        e = min(max(e + 0.25, s + 0.8), nxt - 0.02)  # readable, but never into the next line or past the end
        res.append((s, max(e, s + 0.02), " ".join(x["w"] for x in c)))
    return res


def _find_exact(words, query: str) -> float:
    """Start of a whole-word match («AI» never matches inside «wait»); «كلمة#2» = second time."""
    from .edit import _match, norm
    nth = 1
    if "#" in query:
        query, n = query.rsplit("#", 1)
        nth = int(n)
    q = [norm(x) for x in query.split() if norm(x)]
    hits = 0
    for i in range(len(words)):
        if q and _match(words, i, q) is not None:
            hits += 1
            if hits == nth:
                return words[i]["s"]
    raise ValueError(f"word not found in transcript: «{query}»")


def _ts(t: float, sep=","):
    t = max(0.0, t)
    h, rem = divmod(int(round(t * 1000)), 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _clock(t: float) -> str:
    t = int(t)
    h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def chapters(plan: dict, words: list[dict], dur: float) -> tuple[list[tuple[float, str]], list[str]]:
    items = plan.get("chapters") or []
    warn, out = [], []
    for it in items:
        title = str(it.get("title", "")).strip()
        if not title:
            warn.append("chapter without a title was skipped")
            continue
        try:
            t = float(it["at"]) if "at" in it else _find_exact(words, it["on"])
        except (KeyError, ValueError) as e:
            warn.append(f"chapter «{title}»: {str(e).splitlines()[-1]}")
            continue
        out.append((float(int(max(0.0, t - 0.2))), title[:100]))  # whole seconds, as YouTube shows them
    out.sort()
    if out:
        out[0] = (0.0, out[0][1])  # YouTube needs the first chapter at 0:00
    merged = []
    for t, title in out:
        if merged and t - merged[-1][0] < MIN_CHAPTER:
            warn.append(f"chapter «{title}» starts {t - merged[-1][0]:.0f}s after the one before (needs 10s): dropped")
            continue
        merged.append((t, title))
    if merged and dur - merged[-1][0] < MIN_CHAPTER:
        warn.append(f"last chapter «{merged[-1][1]}» is shorter than 10s: dropped")
        merged.pop()
    if items and len(merged) < MIN_COUNT:
        warn.append(f"YouTube shows chapters only with {MIN_COUNT}+ (have {len(merged)}); chapters.txt not written")
        merged = []
    return merged, warn


def build(work: Path) -> tuple[Path, list[str]]:
    work = Path(work)
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    words = json.loads((work / "words.json").read_text(encoding="utf-8"))
    proj = json.loads((work / "project.json").read_text(encoding="utf-8"))
    dur = proj["duration"]
    out = work / "upload"
    out.mkdir(exist_ok=True)
    notes = []

    srt = srt_chunks(words, dur)
    if not srt:
        notes.append("no speech found: captions.srt not written")
        (out / "captions.srt").unlink(missing_ok=True)
    else:
        (out / "captions.srt").write_text(
            "\n".join(f"{i}\n{_ts(s)} --> {_ts(e)}\n{t}\n" for i, (s, e, t) in enumerate(srt, 1)), encoding="utf-8")
        notes.append(f"captions.srt: {len(srt)} lines")

    chs, warn = chapters(plan, words, dur)
    block = "\n".join(f"{_clock(t)} {title}" for t, title in chs)
    if chs:
        (out / "chapters.txt").write_text(block + "\n", encoding="utf-8")
        notes.append(f"chapters.txt: {len(chs)} chapters")
    else:
        (out / "chapters.txt").unlink(missing_ok=True)
        if not plan.get("chapters") and dur > 120:
            notes.append("no chapters in plan.json (add \"chapters\" for videos over ~2 minutes)")

    yt = plan.get("youtube", {})
    desc = [yt.get("title", "").strip(), yt.get("description", "").strip(), block,
            " ".join("#" + "_".join(t.strip().lstrip("#").split()) for t in yt.get("tags", []) if t.strip())]
    text = "\n\n".join(x for x in desc if x)
    if text:
        (out / "description.txt").write_text(text + "\n", encoding="utf-8")
        notes.append("description.txt")
    else:
        (out / "description.txt").unlink(missing_ok=True)

    final = work / "final.mp4"
    if not final.exists():
        notes.append("note: final.mp4 not rendered yet (times match the edit, so render --final before uploading)")
    else:
        from .edit import stamp
        st = final.with_suffix(".stamp")
        stale = st.read_text() != stamp(work) if st.exists() else final.stat().st_mtime < (work / "words.json").stat().st_mtime
        if stale:
            notes.append("note: final.mp4 is older than the latest edits; render --final again")
    return out, warn + notes
