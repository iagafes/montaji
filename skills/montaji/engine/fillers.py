"""Find what a creator usually cuts by hand: filler sounds, stutters, and retakes
(a sentence started, stopped, and said again). Everything is a suggestion with a
default tick; applying it is one step that can be undone or restored cut by cut.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np

from . import media
from .edit import Work, norm

# clear non-words: «اممم» «ممم» «امم» «ااا» «ehm» ...
_SOUND = re.compile(r"^(ا+م{3,}|ا{2,}م{2,}|م{3,}|ا{3,}|ه+م{2,}|e+h*m+|u+m+|u+h+|h+m{2,}|e+r+m*)$")
_MAYBE = re.compile(r"^(ا+م{2}|ا+ه+)$")  # «امم» could be «أمم» (nations), «اه» could be «yes»: suggested, not ticked
_SOFT = {"يعني"}                        # a filler only when it hangs alone
_EMPHASIS = {"جدا", "شوي", "شويه", "خطوه", "واحد", "مره", "كثير", "حبه", "وحده", "بشويش", "ها"}
_END = {"خلاص", "اوكي", "اوك", "تمام", "كت", "ok", "okay", "cut"}
KIND = {"filler": "حشو", "stutter": "تأتأة", "retake": "إعادة", "sound": "صوت بدون كلام"}


def _same(a: str, b: str) -> bool:
    """Same word, allowing for the speech-to-text hearing it a little differently."""
    return bool(a) and bool(b) and (a == b or (min(len(a), len(b)) >= 3 and SequenceMatcher(None, a, b).ratio() >= 0.8))


def find(work: Work) -> list[dict]:
    cw = work.cut_words()
    n = len(cw)
    toks = [norm(w["w"]) for w in cw]
    out = []

    def add(kind, i0, i1, on, why=""):
        out.append({"kind": kind, "i0": i0, "i1": i1, "k0": cw[i0]["k"], "k1": cw[i1]["k"],
                    "at": cw[i0]["s"], "len": round(cw[i1]["e"] - cw[i0]["s"], 2), "on": on, "why": why})

    # 1) retakes: «A B C ... A B C D» -> drop the first attempt
    i = 0
    while i < n:
        best = None
        for j in range(i + 2, min(n, i + 13)):
            if cw[j]["s"] - cw[i]["s"] > 12:
                break
            L = 0
            while j + L < n and i + L < j and _same(toks[i + L], toks[j + L]):
                L += 1
            chars = sum(len(t) for t in toks[i:i + L])
            # a retake: most of the first attempt is said again right after (a deliberate
            # repeat later in the talk has new words in between, so it does not match)
            if (L >= 3 or (L == 2 and chars >= 5)) and L >= 0.6 * (j - i):
                best = (j, L)
                break
        if best:
            j, L = best
            src = work.words
            pause = src[cw[j]["k"]]["s"] - src[cw[j - 1]["k"]]["e"]  # before pauses were cut
            stalled = pause >= 0.3 or j - i < L or any(_SOUND.match(t) for t in toks[i:j])
            only_fillers = all(_SOUND.match(toks[k]) and not cw[k]["w"].startswith(("أ", "إ")) for k in range(i + L, j))
            extra = j - i - L  # words in the first attempt that are not said again
            add("retake", i, j - 1, (L >= 5 and extra == 0) or (L >= 3 and stalled and extra <= 1 and only_fillers), f"قالها مرتين: «{' '.join(w['w'] for w in cw[j:j + L])}…»")
            i = j
        else:
            i += 1
    taken = set()
    for s in out:
        taken.update(range(s["i0"], s["i1"] + 1))

    # 2) stutters «في في» and 3) filler words
    for i in range(n):
        if i in taken or not toks[i]:
            continue
        if i + 1 < n and toks[i] == toks[i + 1] and cw[i + 1]["s"] - cw[i]["e"] < 0.6:
            add("stutter", i, i, toks[i] not in _EMPHASIS)
        elif (i + 1 < n and min(len(toks[i]), len(toks[i + 1])) >= 4 and cw[i + 1]["s"] - cw[i]["e"] < 0.8
              and SequenceMatcher(None, toks[i], toks[i + 1]).ratio() >= 0.75):
            add("stutter", i, i, False, f"يمكن غلط في النطق وصححها: «{cw[i + 1]['w']}»")
        elif _SOUND.match(toks[i]) and not cw[i]["w"].startswith(("أ", "إ")):
            add("filler", i, i, True)
        elif _MAYBE.match(toks[i]) and not cw[i]["w"].startswith(("أ", "إ")):
            add("filler", i, i, False)
        elif toks[i] in _SOFT:
            gap_b = cw[i]["s"] - cw[i - 1]["e"] if i else 1
            gap_a = cw[i + 1]["s"] - cw[i]["e"] if i + 1 < n else 1
            if gap_b > 0.25 or gap_a > 0.25:
                add("filler", i, i, False, "«يعني» واقفة لحالها")

    # 4) «خلاص» / «اوكي» said after the last sentence to end the take
    if n >= 3 and toks[-1] in _END and n - 1 not in taken and work.words[cw[-1]["k"]]["s"] - work.words[cw[-2]["k"]]["e"] >= 0.5:
        add("filler", n - 1, n - 1, True, "كلمة نهاية التصوير")

    # 5) voiced bits with no word: usually «اممم» or a breath the speech-to-text skipped
    out += _sounds(work, cw)
    out.sort(key=lambda s: s["at"])
    for k, s in enumerate(out):
        s["id"] = k + 1
        s["label"] = KIND[s["kind"]]
        # for a sound, i0 is the first word after it and i1 = i0 - 1 (no words inside)
        s["text"] = " ".join(w["w"] for w in cw[s["i0"]:s["i1"] + 1]) or "…"
        before = " ".join(w["w"] for w in cw[max(0, s["i0"] - 4):s["i0"]])
        after = " ".join(w["w"] for w in cw[s["i1"] + 1:s["i1"] + 5])
        s["ctx"] = f"…{before} «{s['text']}» {after}…"
    return out


def _sounds(work: Work, cw) -> list[dict]:
    wav = work.dir / "audio16k.wav"
    if not wav.exists():
        return []
    x, sr = media.read_wav(str(wav))
    hop = 0.01
    m = len(x) // int(hop * sr)
    if m < 10:
        return []
    db = 10 * np.log10(np.mean(x[: m * int(hop * sr)].reshape(m, -1) ** 2, axis=1) + 1e-10)
    db = np.convolve(db, np.ones(3) / 3, "same")
    thr = max(np.percentile(db, 90) - 30, -50)
    loud = db >= thr
    covered = np.zeros(m, bool)
    for w in work.words:
        covered[max(0, int((w["s"] - 0.06) / hop)):int((w["e"] + 0.06) / hop) + 1] = True
    kept = np.zeros(m, bool)
    for a, b in work.segs:
        kept[int(a / hop):int(b / hop)] = True
    free = loud & ~covered & kept
    out, i = [], 0
    starts = [(a, b, acc) for (a, b), acc in zip(work.segs, np.cumsum([0] + [b - a for a, b in work.segs])[:-1])]
    while i < m:
        if not free[i]:
            i += 1
            continue
        j = i
        while j < m and free[j]:
            j += 1
        a, b = i * hop, j * hop
        if 0.25 <= b - a <= 2.5:
            at = next((acc + a - sa for sa, sb, acc in starts if sa <= a < sb), None)
            if at is not None:
                nxt = next((q for q, w in enumerate(cw) if w["s"] >= at), len(cw))
                edge = nxt == 0 or nxt == len(cw)  # before the first or after the last word
                # inside the talk it may be a quiet word the speech-to-text missed: suggest, don't tick
                out.append({"kind": "sound", "i0": nxt, "i1": nxt - 1, "k0": None, "k1": None,
                            "a": round(a - 0.02, 3), "b": round(b + 0.02, 3), "at": round(float(at), 3),
                            "len": round(b - a, 2), "on": bool(edge), "why": "" if edge else "اسمعها قبل: يمكن كلمة خفيفة"})
        i = j
    return out


def spans(work: Work, picks: list[dict]) -> list[tuple[float, float]]:
    out = []
    for s in picks:
        if s["kind"] == "sound":
            out.append((s["a"], s["b"]))
        else:
            out.append(work.word_span(s["k0"], s["k1"]))
    return out


def apply(work: Work, picks: list[dict]) -> str:
    if not picks:
        return "nothing picked"
    count = {}
    for s in picks:
        count[s["label"]] = count.get(s["label"], 0) + 1
    label = "قص " + "، ".join(f"{v} {k}" for k, v in count.items())
    work.remove_spans(spans(work, picks), label)
    return label
