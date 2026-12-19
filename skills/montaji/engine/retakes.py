"""Clean takes before the first cut, so `start` already gives a clean video:

1. recheck(): the first speech-to-text pass runs over the whole video at once and can drop or garble a stretch
   (a retake said fast, mixed words, a few seconds with no words at all while the person is clearly talking).
   Every phrase (talk between two pauses) that has sound but no words, foreign-script junk, or shaky words is
   listened to again on its own. A new hearing replaces the old one only when it is better.
2. find(): failed takes and restarts. The person says a sentence, stops, and says it again: the earlier
   attempt goes and the last one stays. Also clear test words before or after the talk («طيب تست») and
   short noises with no words. Anything doubtful is left alone (the assistant reads `clean --all`).

Everything found here is printed (with its time) and can be put back with `montaji cuts` / `restore`.
"""
from __future__ import annotations

import bisect
import re
import sys
from difflib import SequenceMatcher

import numpy as np

from . import media
from .edit import norm

_FOREIGN = re.compile(r"[^\u0600-\u06FF\u0750-\u077Fa-zA-Z0-9\s\.,!?؟،%\-'’]")  # Hangul, CJK, Cyrillic ...
_TEST_SURE = {"تست", "تيست", "test", "testing"}     # said only when checking the mic / camera
_TEST = _TEST_SURE | {"طيب", "اوكي", "ok", "okay", "يلا", "اكشن", "action", "اوك"}
_LIGHT = {"و", "في", "من", "على", "او", "ما", "لك", "لي", "هذه", "هذي", "هذا", "اللي", "انك", "بانك", "انه", "يعني",
          "مثلا", "تقدر", "عشان", "حتى", "كل", "الا", "مع", "عن", "ان", "شي", "شيء"}
_JOIN = {"او", "ثم", "لكن", "بل", "ولا", "وبعدين", "بعدين", "و"}  # «غير لي الملابس أو غير لي المكان» is not a restart

_MODELS: dict = {}


def _model(name):
    if name not in _MODELS:
        import whisper
        _MODELS[name] = whisper.load_model(name)
    return _MODELS[name]


def _env(wav):
    x, sr = media.read_wav(wav)
    hop = 0.01
    n = int(hop * sr)
    m = len(x) // n
    db = 10 * np.log10(np.mean(x[: m * n].reshape(m, n) ** 2, axis=1) + 1e-10)
    return np.convolve(db, np.ones(3) / 3, "same"), hop, x, sr


def phrases(words, segs, merge=0.3):
    """Kept spans joined where the pause between them is short, each with the indexes of its words."""
    out = []
    for a, b in segs:
        if out and a - out[-1]["b"] < merge:
            out[-1]["b"] = b
        else:
            out.append({"a": a, "b": b})
    mids = [(w["s"] + w["e"]) / 2 for w in words]
    order = sorted(range(len(words)), key=lambda i: mids[i])
    sm = [mids[i] for i in order]
    for p in out:
        i0, i1 = bisect.bisect_left(sm, p["a"] - 0.02), bisect.bisect_right(sm, p["b"] + 0.02)
        p["k"] = sorted(order[i0:i1])
    return out


def _quality(ws):
    """(foreign junk, mean confidence) of a list of words with optional "p"."""
    if not ws:
        return True, 0.0
    junk = any(_FOREIGN.search(w["w"]) for w in ws)
    return junk, sum(w.get("p", 1.0) for w in ws) / len(ws)


def _doubtful(p, words, probs):
    if not p["k"]:
        return p["b"] - p["a"] >= 0.6  # sound, no words
    ws = [dict(words[i], p=probs.get((words[i]["s"], words[i]["e"]), 1.0)) for i in p["k"]]
    junk, mean = _quality(ws)
    if junk or mean < 0.6:
        return True
    if any(re.fullmatch(r"[A-Za-z]+", w["w"]) and w["p"] < 0.6 for w in ws):
        return True
    # a long phrase with very few words: something was dropped
    return (p["b"] - p["a"]) > 3.0 and len(ws) / (p["b"] - p["a"]) < 0.8


def recheck(words, stats, segs, wav, lang="ar", model="turbo", pad=0.2):
    """Listen again to each doubtful phrase on its own (one long pass drifts on fast repeats, and words land
    in the wrong phrase). Returns (words, stats, n_replaced): stats get the new words with their confidence,
    so the edge trim and later checks see what is really there."""
    probs = {(w["s"], w["e"]): w.get("p", 1.0) for s in stats for w in s.get("words", [])}
    ph = phrases(words, segs)
    bad = [p for p in ph if _doubtful(p, words, probs)]
    if not bad:
        return words, stats, 0
    x, sr = media.read_wav(wav)
    m = _model(model)
    drop, add, done = set(), [], []
    for p in bad:
        a, b = max(0.0, p["a"] - pad), p["b"] + pad
        clip = np.ascontiguousarray(x[int(a * sr):int(b * sr)], dtype=np.float32)
        if len(clip) < sr * 0.2:
            continue
        res = m.transcribe(clip, language=lang, word_timestamps=True, fp16=False, temperature=0,
                           condition_on_previous_text=False, verbose=None)
        new = []
        for seg in res["segments"]:
            for w in seg.get("words", []):
                t = w["word"].strip()
                s0, e0 = a + w["start"], a + w["end"]
                if not t or not (p["a"] - 0.15 <= (s0 + e0) / 2 <= p["b"] + 0.15):
                    continue  # a word heard in the padding belongs to the phrase next door
                s0 = min(max(s0, p["a"]), p["b"] - 0.02)
                e0 = min(max(e0, s0 + 0.02), p["b"])
                new.append({"w": t, "s": round(s0, 3), "e": round(e0, 3), "p": round(float(w.get("probability", 1)), 3)})
        old = [dict(words[i], p=probs.get((words[i]["s"], words[i]["e"]), 1.0)) for i in p["k"]]
        nj, nq = _quality(new)
        oj, oq = _quality(old)
        if not new or nj or (old and not oj and nq < oq - 0.05):
            continue  # the new hearing is not better: keep what was there
        # the old words of this phrase; a neighbour word that reaches into it goes only when a new word
        # was heard at the same time (its time swallowed a pause and it is heard again now)
        drop.update(p["k"])
        for i, w in enumerate(words):
            if i not in p["k"] and w["e"] > p["a"] and w["s"] < p["b"] and \
                    (any(norm(n["w"]) == norm(w["w"]) and n["s"] < w["e"] and n["e"] > w["s"] for n in new) or
                     w["e"] - w["s"] > 1.5):  # a "word" lasting seconds is a timing slip over a pause
                drop.add(i)
        add += new
        done.append((p["a"], p["b"], new))
    if not done:
        return words, stats, 0
    gone = {(words[i]["s"], words[i]["e"]) for i in drop}
    words = sorted([dict(w) for i, w in enumerate(words) if i not in drop] +
                   [{"w": w["w"], "s": w["s"], "e": w["e"]} for w in add], key=lambda w: w["s"])
    out = []
    cuts = sorted((a, b) for a, b, _ in done)
    for st in stats:  # the same words leave the confidence list; what is left of a sentence is split where a
        ws = [w for w in st.get("words", []) if (w["s"], w["e"]) not in gone]  # re-heard phrase sat inside it
        groups, cur = [], []
        for w in ws:
            if cur and any(cur[-1]["e"] <= a and w["s"] >= b - 1e-3 for a, b in cuts):
                groups.append(cur)
                cur = []
            cur.append(w)
        if cur:
            groups.append(cur)
        for g in groups:
            out.append(dict(st, words=g, s=g[0]["s"], e=g[-1]["e"], text=" ".join(w["w"] for w in g)))
    for a, b, new in done:
        out.append({"s": a, "e": b, "text": " ".join(w["w"] for w in new), "words": new, "recheck": True})
    stats = sorted(out, key=lambda st: st["s"])
    return words, stats, len(done)


# ---------------- failed takes ----------------
def _same(x, y):
    if x == y:
        return True
    if len(x) >= 3 and len(y) >= 3:
        return SequenceMatcher(None, x, y).ratio() >= 0.75
    return False


def _content(toks):
    return [t for t in toks if t not in _LIGHT and len(t) > 1]


def _uniq(toks):
    out = []
    for t in toks:  # each different word once: «نانو بنانا نانو بنانا» is two words, not four
        if not any(_same(t, u) for u in out):
            out.append(t)
    return out


def _shared(a, b):
    """Different content words of a that b also has (fuzzy)."""
    cb = _content(b)
    return [t for t in _uniq(_content(a)) if any(_same(t, u) for u in cb)]


def _quiet(db, hop, lo, hi):
    i0, i1 = max(int(lo / hop), 0), min(int(hi / hop) + 1, len(db))
    if i1 - i0 < 2:
        return (lo + hi) / 2
    return (i0 + int(np.argmin(db[i0:i1]))) * hop


def _pause_end(db, hop, thr, lo, hi, least=0.12, pad_in=0.07):
    """End (minus a little lead-in) of the longest quiet run between lo and hi, or None."""
    i0, i1 = max(int(lo / hop), 0), min(int(hi / hop) + 1, len(db))
    best, run0 = None, None
    for i in range(i0, i1 + 1):
        q = i < i1 and db[i] < thr
        if q and run0 is None:
            run0 = i
        elif not q and run0 is not None:
            if (i - run0) * hop >= least and (best is None or i - run0 > best[1] - best[0]):
                best = (run0, i)
            run0 = None
    if best is None:
        return None
    return max(best[0] * hop, best[1] * hop - pad_in)


def _is_test(t, n, ph):
    """Only the first or last spoken phrase, only test words, and at least one word said only when testing
    («تست»)."""
    if not t or not all(x in _TEST for x in t):
        return False
    spoken = [i for i, p in enumerate(ph) if p["k"]]
    if not spoken or n not in (spoken[0], spoken[-1]):
        return False
    return any(x in _TEST_SURE for x in t)  # «طيب» or «أكشن» alone may be real talk: left for review


def _retold(t, nxt, follow, chained=False):
    """Is phrase t said again by the phrases right after it (nxt = the next one, follow = it and the ones
    joined to it)? It has to start the same way, and the later take has to carry the same words."""
    if not nxt:
        return False
    ct = _uniq(_content(t))
    if len(ct) <= 1:
        # one-word false start («والخامس» … «والخامس واللي…»): the next phrase opens with that very word
        return len(t) <= 2 and len(t[0]) >= 4 and _same(nxt[0], t[0])
    # the next phrase opens with one of this phrase's first words («وآخر شيء والخامس…» → «والخامس…»)
    if not any(_same(nxt[0], x) for x in t[:3]):
        return False
    # it has to be said again by the very next phrase; only when that one is itself a cut-off start that the
    # phrase after it opens with again («…» → «والخامس» → «والخامس واللي…») is the take compared with both
    sh = _shared(t, follow if chained else nxt)
    if len(sh) < 2 or len(sh) / len(ct) < 0.6:
        return False
    # a distinctive word of the earlier phrase that the later one swaps for another («الملابس» → «المكان»)
    # means two different sentences, unless most of the phrase is said again anyway
    # (a long take said again is never word for word: 60% of its words is enough there)
    return len(sh) / len(ct) >= 0.75 or len(ct) - len(sh) <= 1 and len(ct) >= 4 or len(ct) >= 6


def find(words, segs, wav, join=4.0):
    """Spans (source seconds) to cut: [(a, b, why, text)]."""
    db, hop, _, _ = _env(wav)
    thr = media.pause_threshold(db)
    ph = phrases(words, segs)
    toks = [[norm(words[i]["w"]) for i in p["k"]] for p in ph]
    out = []
    for n, p in enumerate(ph):
        t = toks[n]
        text = " ".join(words[i]["w"] for i in p["k"])
        if _is_test(t, n, ph):
            out.append((p["a"], p["b"], "كلام تجربة", text))
            continue
        if not t:
            if p["b"] - p["a"] < 1.0:
                out.append((p["a"], p["b"], "صوت بدون كلام", ""))
            continue
        # the phrases said right after this one (each within a few seconds of the one before)
        follow, k, end = [], n + 1, p["b"]
        while k < len(ph) and ph[k]["a"] - end < join and len(follow) < len(t) + 8:
            follow += toks[k]
            end = ph[k]["b"]
            k += 1
        spoken = [toks[j] for j in range(n + 1, k) if toks[j]]
        nxt = spoken[0] if spoken else None
        chained = len(spoken) >= 2 and len(spoken[0]) <= 2 and _same(spoken[1][0], spoken[0][0])
        if _retold(t, nxt, follow, chained):
            out.append((p["a"], p["b"], "أخذ انعاد بعده", text))
            continue
        # a restart inside the phrase: its opening words come again a little later after a real pause
        if len(t) >= 3:
            last = None
            for j in range(1, min(len(t) - 1, 14)):
                if t[j - 1] in _JOIN:
                    continue
                if _same(t[j], t[0]) and (_same(t[j + 1], t[1]) if j >= 2 else len(t[0]) >= 4):
                    last = j
            if last is not None:
                k0 = p["k"][last]
                # word times drift on fast repeats (a word can swallow the pause): cut at the end of the real
                # pause between the word before and the kept word; no pause in the sound = not a restart
                cut_b = _pause_end(db, hop, thr, words[p["k"][last - 1]]["s"], words[k0]["e"])
                if cut_b is not None and cut_b > p["a"] + 0.1:
                    said = " ".join(words[i]["w"] for i in p["k"][:last])
                    out.append((p["a"], cut_b, "بداية انعادت", said))
    return out


def apply(segs, spans):
    from .edit import _subtract
    for a, b, *_ in sorted(spans):
        segs = _subtract(segs, a, b)
    return segs


def report(spans, final_segs):
    """One line per cut, with its source time and where it sits in the cut video."""
    from .clean import _at
    for a, b, why, text in sorted(spans):
        print(f"retake: {why} at {_at(final_segs, a):.1f}s in the cut (source {a:.1f}s, {b - a:.1f}s): «{text}»",
              file=sys.stderr)
