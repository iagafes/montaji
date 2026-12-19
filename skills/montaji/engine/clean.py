"""Find stretches the speech-to-text is unsure about: mumbling, side talk, a stumble that fell apart.
A second, bigger model transcribes the video too. Low agreement between the two together with low word
confidence flags a stretch for automatic cutting; low agreement alone is only shown for the creator (or the
assistant) to listen to first. Applying cuts in one undoable step.
"""
from __future__ import annotations

from difflib import SequenceMatcher

from . import media
from .edit import Work, norm

SURE, MAYBE = 0.5, 0.72        # agreement of the two transcripts (1 = same words)
WEAK_P = 0.75                  # average word confidence under this = doubtful on its own


def _text(words, a, b):
    return "".join(norm(w["w"]) for w in words if a - 0.05 <= (w["s"] + w["e"]) / 2 <= b + 0.05)


def _at(segs, t):
    """Source time -> time in the cut video (what transcript.txt and `remove` use)."""
    acc = 0.0
    for a, b in segs:
        if t < a:
            return acc
        if t <= b:
            return acc + t - a
        acc += b - a
    return acc


def find(work: Work, stats: list[dict], second: list[dict], everything=True) -> list[dict]:
    kept = work.segs
    out = []
    for s in stats:
        if not any(max(a, s["s"]) < min(b, s["e"]) for a, b in kept):
            continue  # already cut
        t1 = _text(s["words"], s["s"], s["e"])
        if not t1:
            continue
        t2 = _text(second, s["s"], s["e"])
        agree = SequenceMatcher(None, t1, t2).ratio() if t2 else 0.0
        p = sum(w["p"] for w in s["words"]) / max(1, len(s["words"]))
        why, on = [], False
        if agree < SURE:
            why.append(f"الموديلين سمعوها مختلف ({agree:.0%} اتفاق)")
            on = p < WEAK_P  # the two models can differ on clear speech too: tick only when the words are shaky as well
        elif agree < MAYBE:
            why.append(f"الموديلين مو متفقين تماما ({agree:.0%})")
        if p < WEAK_P:
            why.append(f"ثقة الكلمات واطية ({p:.2f})")
        if True:
            out.append({"a": s["s"], "b": s["e"], "at": round(_at(kept, s["s"]), 2), "to": round(_at(kept, s["e"]), 2), "text": s["text"], "second": " ".join(
                w["w"] for w in second if s["s"] - 0.05 <= (w["s"] + w["e"]) / 2 <= s["e"] + 0.05),
                "why": "، ".join(why), "on": on})
    for k, x in enumerate(out):
        x["id"] = k + 1
    return out


def span(sug: list[dict], first: int, last: int) -> dict:
    """One pick from sentence `first` to sentence `last`, including the stretch before the next sentence
    (the junk between a stumble and the take that is kept)."""
    a = next(x for x in sug if x["id"] == first)
    b = next(x for x in sug if x["id"] == last)
    nxt = next((x for x in sug if x["id"] == last + 1), None)
    end = max(b["b"], nxt["a"] - 0.05) if nxt else b["b"]
    return {"a": a["a"], "b": end, "text": f"{a['text']} … {b['text']}"}


def apply(work: Work, picks: list[dict]) -> str:
    if not picks:
        return "nothing picked"
    spans = [(max(0.0, p["a"] - 0.03), p["b"] + 0.03) for p in picks]
    label = f"قص {len(picks)} مقطع غير واضح"
    work.remove_spans(spans, label)
    return label


def trim_edges(segs, stats, lead=0.2, tail=0.35):
    """Drop what comes before the first sure word and after the last sure word: a tap on the phone, a breath,
    room noise, a half word the model could hardly hear. Only the edges; nothing inside the talk is touched."""
    good = [w for s in stats for w in s["words"] if w["p"] >= 0.5 and w["e"] - w["s"] >= 0.08]
    if not good or not segs:
        return segs
    lo, hi = min(w["s"] for w in good) - lead, max(w["e"] for w in good) + tail
    out = [(max(a, lo), min(b, hi)) for a, b in segs if b > lo and a < hi]
    return [(a, b) for a, b in out if b - a > 0.15] or segs
