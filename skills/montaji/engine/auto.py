"""Automatic plan: when the creator only says «منتج لي الفيديو», montaji picks the elements from what is said.

It reads the transcript and places, at the density of the creator's motion pack:
  - the hook: a strong title from the first sentence (the strongest entry the profile allows)
  - prices -> a price card · percentages and numbers -> a counter · years -> a tag
  - questions -> a typed title · strong words (أقوى، أفضل، جديد، انتبه…) -> a title with that word highlighted,
    and a quick camera punch on bold / lively
  - English names (products, apps) -> a tag that decodes · ordinals (أولاً، ثانياً…) -> numbered titles
  - the closing call (تابع، اشترك…) -> a closing title
  - one person effect on the strongest moment when this computer can cut the person out
Banned moves are never used, favourite moves are used first. Everything is a normal plan item: the assistant
(or the creator) can change any of it after. Timing is anchored to the words, so it follows later corrections.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import layers as L

STRONG = ["رهيب", "رهيبة", "مذهل", "مذهلة", "قوي", "قوية", "ضخم", "ضخمة", "عجيب", "غريب", "غريبة", "سريع", "سريعة", "ممتاز", "ممتازة",
          "أقوى", "أفضل", "أسرع", "أرخص", "أغلى", "أخف", "أول", "جديد", "جديدة", "مجاني", "مجانا", "مجاناً", "خطير",
          "انتبه", "انتبهوا", "السر", "سر", "أهم", "الأفضل", "الأقوى", "الأسرع", "الأول", "الوحيد", "مستحيل", "صدمة",
          "رهيب", "رهيبة", "خرافي", "خرافية", "ممنوع", "تحذير", "لا تشتري", "قبل لا", "فرق", "ضعف", "نص السعر"]
FILLER = {"يعني", "طيب", "والله", "اللي", "هذا", "هذي", "هذه", "كذا", "شوف", "شوفوا", "ترى", "اممم", "امم", "اه", "يا", "و",
          "يا جماعة", "خلاص", "بس", "عاد", "أصلا", "أصلاً", "مثلا", "مثلاً", "الأمر", "الشي", "الشيء", "الوقت", "الحين",
          "أنه", "انه", "لكن", "بعدين", "تقريبا", "تقريباً", "أيضا", "أيضاً", "كذلك", "جداً", "جدا"}
ORDINAL = re.compile(r"^(أولا|أولاً|اولا|ثانيا|ثانياً|ثالثا|ثالثاً|رابعا|رابعاً|خامسا|خامساً|النقطة|رقم)$")
CTA = re.compile(r"(تابع|تابعني|تابعوني|اشترك|فولو|لايك|شاركه|شارك|احفظ|علق|علّق)")
CURRENCY = {"ريال": "ريال", "ريالات": "ريال", "دولار": "$", "دولارات": "$", "درهم": "درهم", "دينار": "دينار", "جنيه": "جنيه",
            "يورو": "€", "$": "$", "ر.س": "ريال"}
QUESTION = re.compile(r"^(هل|ليش|ليه|كيف|وش|ايش|إيش|متى|وين|كم|ليه|لماذا|ماذا)$")
NUM = re.compile(r"^[\d٠-٩][\d٠-٩,.٬٫]*[%٪]?$")
DENSITY = {"calm": 8.0, "lively": 5.5, "bold": 4.0, "minimal": 12.0}  # seconds between elements
HOOK_ENTER = {"calm": ["rise", "focus"], "lively": ["pop", "spring"], "bold": ["slam", "pop"], "minimal": ["fade"]}


def _stem(w: str) -> str:
    """The word without و/ف/ب/ل in front and without «ال», for matching (الرهيبة -> رهيبه)."""
    n = L.norm(w)
    if len(n) > 3 and n[0] in "وفبل":
        n2 = n[1:]
        if n2.startswith("ال") or len(n2) >= 4:
            n = n2
    if n.startswith("ال") and len(n) > 4:
        n = n[2:]
    return n


STRONG_STEMS = {_stem(s) for s in STRONG if " " not in s}


def _strong(w: str) -> bool:
    return _stem(w) in STRONG_STEMS


def _content(w: str) -> int:
    """How much a word carries the sentence (names, nouns with «ال», long words); fillers score nothing."""
    n = L.norm(w)
    if n in {L.norm(f) for f in FILLER} or len(n) < 3 or _n(w) is not None:
        return 0
    has_al = n.startswith("ال") or (len(n) > 3 and n[0] in "وفب" and n[1:].startswith("ال"))
    return (2 if has_al else 0) + (1 if len(_stem(w)) >= 5 else 0) + (3 if _strong(w) else 0)


def _ascii(s: str) -> str:
    return s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٬٫٪", "0123456789,.%"))


def _dec(s: str) -> int:
    """How many digits after the point were said (12.5 -> 1), so the counter ends on the same number."""
    s = _ascii(s).replace(",", "").rstrip("%")
    return len(s.split(".", 1)[1]) if "." in s else 0


def _n(s: str) -> float | None:
    s = _ascii(s).replace(",", "").rstrip("%")
    try:
        return float(s)
    except ValueError:
        return None


def _anchor(words, i):
    """An `on` value that finds exactly word i (with #n when the same word comes earlier)."""
    w = words[i]["w"]
    for n in range(1, 50):
        q = w if n == 1 else f"{w}#{n}"
        try:
            s, _ = L.find_word(words, q)
        except ValueError:
            break
        if abs(s - words[i]["s"]) < 1e-3:
            return q
    return None


STOP = {"في", "من", "على", "عن", "الى", "إلى", "أو", "او", "لأنه", "لانه", "هنا", "الذي", "التي", "اللي", "مع", "لما", "إن", "ان",
        "أن", "كل", "حتى", "خاصة", "خاصه", "فيه", "لي", "له", "ما", "لا", "هو", "هي"}


NOISE = ("يعني", "اممم", "امم", "اه")  # the only words that may be dropped from the middle of a phrase
END = "،,.!?؟؛:…"


def _short(ws, start=0, n=5, tidy=True):
    """Up to n words from `start`, said one after the other: cut at punctuation, and no filler or small linking
    word left hanging at either end. Words are never pulled out of the middle (that broke the phrase)."""
    fill = {L.norm(f) for f in FILLER}
    stop = {L.norm(f) for f in STOP}
    noise = {L.norm(f) for f in NOISE}
    out = []
    for w in ws[start:]:
        core = w.strip(END)
        if core and L.norm(core) not in noise:
            out.append(core)
        if len(out) >= n or (out and w[-1:] in END):
            break
    while len(out) > 1 and L.norm(out[-1]) in stop | fill:
        out.pop()
    # end on a noun or an adjective (a word with «ال», a strong word or a name), not on a verb left mid-sentence
    while tidy and len(out) > 2 and not (L.norm(out[-1]).startswith("ال") or _strong(out[-1]) or re.match(r"^[A-Za-z]", out[-1])):
        out.pop()
    while len(out) > 2 and start > 0 and L.norm(out[0]) in stop | fill:
        out.pop(0)
    return " ".join(out)


def _start(ws, j):
    """Where a short phrase around word j begins: up to two words back, never across punctuation."""
    s0 = max(0, j - 2)
    for k in range(j - 1, s0 - 1, -1):
        if ws[k][-1:] in END:
            return k + 1
    return s0


def _pick(lst, banned, fav, default):
    """The first favourite in `lst`, else the first allowed one, else `default` when it is allowed, else None."""
    for m in fav:
        if m in lst and m not in banned:
            return m
    for m in lst:
        if m not in banned:
            return m
    return default if default not in banned else None


CUR_SIGNS = {"$": "$", "€": "€", "£": "£", "﷼": "ريال"}


def _price_parts(w: str):
    """'1299$' / '$1299' / '1299' -> (number text, currency sign or None)."""
    for sg, name in CUR_SIGNS.items():
        if len(w) > 1 and w.endswith(sg):
            return w[:-1], name
        if len(w) > 1 and w.startswith(sg):
            return w[1:], name
    return w, None


def build(words: list[dict], motion: str, banned: dict, fav: dict, has_matte: bool) -> tuple[list[dict], list[str]]:
    from .cli import _lines
    lines = _lines(words)
    if not lines:
        return [], []
    gap = DENSITY.get(motion, 6.0)
    ban_e, ban_f, ban_c = set(banned.get("enter", [])), set(banned.get("fx", [])), set(banned.get("camera", []))
    fav_e = list(fav.get("enter", []))
    idx = {id(w): i for i, w in enumerate(words)}
    items, why, used = [], [], []

    def free(t, need=gap):
        return all(abs(t - u) >= need for u in used)

    # ---- the hook: the first line with a real word left, starting after any opening filler («والله، ...»)
    fill = {L.norm(f) for f in FILLER | set(NOISE)}
    for hi, first in enumerate(lines):
        ws = [w["w"] for w in first]
        h = next((j for j, w in enumerate(ws) if (core := L.norm(w.strip(END))) and core not in fill), None)
        text = _short(ws, h, 5, tidy=False) if h is not None else ""
        if text:
            break
    else:
        return [], []
    lines = lines[hi:]
    k = next((j for j, w in enumerate(ws) if _strong(w)), None)
    a0 = _anchor(words, idx[id(first[h])])
    hook = {"kind": "title", "text": text, **({"on": a0} if a0 else {"at": round(first[h]["s"], 2)}), "for": max(2.0, min(3.2, first[-1]["e"] - first[0]["s"] + 0.4)),
            "enter": _pick(HOOK_ENTER.get(motion, ["pop"]), ban_e, fav_e, "fade") or "none"}
    if k is not None and ws[k].strip(END) in text.split():
        hook["mark"] = [ws[k].strip(END)]
    if motion in ("lively", "bold") and "beat" not in ban_f:
        hook["fx"] = ["beat"]
    items.append(hook)
    used.append(first[0]["s"])
    why.append(f"{first[0]['s']:5.1f}s hook: «{text}»")
    if motion == "bold" and "snap" not in ban_c:
        items.append({"kind": "snap", **{k: hook[k] for k in ("on", "at") if k in hook}, "for": 1.0})

    # ---- the rest: score each line, keep the best that fit the density
    cands = []
    for li, ln in enumerate(lines[1:], 1):
        ws = [w["w"] for w in ln]
        t = ln[0]["s"]
        found = None
        for j, w in enumerate(ws):  # numbers first: a price, a percentage, a count
            core, sign = _price_parts(w.strip("،,!?؟؛:").rstrip("."))
            v = _n(core)
            if v is None:
                continue
            punct = "،,.!?؟؛:"
            nxt = ws[j + 1].strip(punct) if j + 1 < len(ws) else ""
            prev = ws[j - 1].strip(punct) if j > 0 else ""
            nxt2 = ws[j + 2].strip(punct) if j + 2 < len(ws) else ""
            cur = sign or CURRENCY.get(nxt) or CUR_SIGNS.get(prev) or CURRENCY.get(prev if prev in ("$", "€") else "")
            if cur:
                name = " ".join(x for x in ws if re.match(r"^[A-Za-z][\w+-]*$", x))[:24]
                found = (9, {"kind": "html", "src": "price-tag", "text": name, "vars": {"price": v, "currency": cur}, "for": 3.0},
                         ln[j], f"price {v:g} {cur}")
            elif _ascii(core).endswith("%") or nxt in ("بالمية", "بالمئة", "%", "٪") or (nxt == "في" and nxt2 in ("المية", "المئة")):
                found = (8, {"kind": "number", "from": 0, "to": v, "suffix": "%", "decimals": _dec(core), "for": 2.6}, ln[j], f"{v:g}%")
            elif 1900 <= v <= 2100 and float(v).is_integer():
                found = (4, {"kind": "tag", "text": f"{int(v)}", "for": 2.2}, ln[j], f"year {int(v)}")
            elif v >= 2:
                unit = nxt if nxt and len(nxt) <= 8 and _n(nxt) is None and L.norm(nxt) not in {L.norm(f) for f in FILLER} else ""
                found = (6, {"kind": "number", "from": 0, "to": v, "suffix": (" " + unit) if unit else "", "decimals": _dec(w), "for": 2.4}, ln[j],
                         f"number {v:g} {unit}".strip())
            if found:
                break
        if not found and ORDINAL.match(ws[0]):
            found = (7, {"kind": "title", "text": _short(ws, 0, 4), "for": 2.4, "pos": "upper"}, ln[0], "a numbered point")
        if not found and (QUESTION.match(ws[0]) or ws[-1].endswith("؟")):
            text = _short(ws, 0, 5)
            if text and "type" not in ban_e:
                found = (5, {"kind": "title", "text": text + "؟", "enter": "type", "for": 2.6}, ln[0], "a question")
        if not found:
            for j, w in enumerate(ws):
                if _strong(w):
                    s0 = _start(ws, j)
                    text = _short(ws, s0, 4)
                    if w.strip(END) not in text.split():
                        continue
                    it = {"kind": "title", "text": text, "mark": [w.strip(END)], "for": 2.4}
                    if "marker" not in ban_f and motion != "minimal":
                        it["fx"] = ["marker"]
                    found = (6, it, ln[s0], f"strong word «{w}»")
                    break
        if not found:
            lat = [w for w in ws if re.match(r"^[A-Za-z][\w+-]{2,}$", w)]
            if lat:
                j = ws.index(lat[0])
                it = {"kind": "tag", "text": " ".join(lat[:3]), "for": 2.2}
                if "decrypt" not in ban_e:
                    it["enter"] = "decrypt"
                found = (4, it, ln[j], f"name «{' '.join(lat[:3])}»")
        c = next((j for j, w in enumerate(ws)
                  if CTA.fullmatch(w.strip(END)) or CTA.fullmatch(re.sub("^[وف]", "", w.strip(END)))), None) if li == len(lines) - 1 else None
        if c is not None:  # from the call itself («تابعوني للمزيد»), not from the sentence before it
            found = (8, {"kind": "title", "text": _short(ws, c, 4, tidy=False), "for": 2.6, "pos": "lower"}, ln[c], "the closing call")
        if found:
            cands.append((found[0], t, found))
    cands.sort(key=lambda c: -c[0])
    best_t = None
    for score, t, (sc, it, w, reason) in cands:
        need = gap * (0.6 if score >= 8 else 1.0)  # prices and percentages may sit closer
        if not free(w["s"], need) or w["s"] < 2.5:
            continue
        a = _anchor(words, idx[id(w)])
        if a is None:
            continue
        it = dict(it, on=a)
        if it["kind"] == "title" and "enter" not in it and fav_e:
            e = _pick(fav_e, ban_e, [], fav_e[0])
            if e:
                it["enter"] = e
        items.append(it)
        used.append(w["s"])
        why.append(f"{w['s']:5.1f}s {it['kind']}{' ' + it.get('src', '') if it['kind'] == 'html' else ''}: {reason}")
        if it.get("mark") and motion in ("lively", "bold"):
            cam = "snap" if motion == "bold" else "zoom"
            if cam not in ban_c:
                items.append({"kind": cam, "on": a, "for": 1.1 if cam == "snap" else 1.4})
        if best_t is None and it.get("mark"):
            best_t = a
    # long stretches with nothing: a short title of that sentence's key words, its main word highlighted
    end = words[-1]["e"]
    for ln in lines[1:]:
        t = ln[0]["s"]
        if t < 2.5 or t > end - 1.5 or not free(t, gap * 1.25):
            continue
        ws = [w["w"] for w in ln]
        sc = [_content(w) for w in ws]
        if max(sc, default=0) < 2:
            continue
        j = max(range(len(ws)), key=lambda i: (sc[i], -i))
        s0 = _start(ws, j)
        while s0 < j and _content(ws[s0]) == 0:
            s0 += 1
        text = _short(ws, s0, 4)
        if len(text.split()) < 2:
            continue
        a = _anchor(words, idx[id(ln[s0])])
        if a is None:
            continue
        it = {"kind": "title", "text": text, "on": a, "for": 2.3}
        if ws[j].strip(END) in text.split():
            it["mark"] = [ws[j].strip(END)]
        e = _pick(fav_e, ban_e, [], fav_e[0]) if fav_e else None
        if e:
            it["enter"] = e
        items.append(it)
        used.append(ln[s0]["s"])
        why.append(f"{ln[s0]['s']:5.1f}s title: key words of the sentence («{ws[j]}»)")
        if best_t is None and _strong(ws[j]):
            best_t = a
    eff = "outline" if motion == "lively" else "pop"
    if has_matte and motion in ("lively", "bold") and best_t and eff not in banned.get("person", []):
        items.append({"kind": "person", "effect": eff, "on": best_t, "for": 2.4})
        why.append(f"      person effect on the strongest moment ({'outline' if motion == 'lively' else 'colour pop'})")
    items.sort(key=lambda it: L.find_word(words, it["on"])[0] if "on" in it else float(it.get("at", 0)))
    why.sort(key=lambda w: float(w.split("s", 1)[0]) if w.strip()[:1].isdigit() else 1e9)
    return items, why


def run(work: Path, replace=False, log=print) -> tuple[list[str], list[str]]:
    from . import profile
    work = Path(work)
    plan_p = work / "plan.json"
    plan = json.loads(plan_p.read_text(encoding="utf-8")) if plan_p.exists() else {}
    if plan.get("items") and not replace:
        raise SystemExit("auto: the plan already has elements. Use --replace to start them over from the transcript.")
    words = json.loads((work / "words.json").read_text(encoding="utf-8"))
    d = profile.load()
    motion = plan.get("motion") or d["motion"]
    try:
        from . import matte
        has_matte = matte.available() is not None
    except Exception:
        has_matte = False
    if (work / "film.json").exists():  # a film has no person to cut out
        has_matte = False
    items, why = build(words, motion, d["banned"], d["favorite"], has_matte)
    plan["items"] = items
    plan_p.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return why, drafts(items, words)


def drafts(items: list[dict], words: list[dict]) -> list[str]:
    """Each title with the sentence said there, so the assistant can write it properly."""
    out = []
    for n, it in enumerate(items):
        if it.get("kind") != "title":
            continue
        t = L.find_word(words, it["on"])[0] if "on" in it else float(it.get("at", 0)) + 0.01
        k = max((i for i, w in enumerate(words) if w["s"] <= t + 1e-6), default=0)
        said = " ".join(w["w"] for w in words[max(0, k - 6):k + 11])  # around it, across line breaks
        out.append(f"  items[{n}] «{it['text']}»  <- around it: «{said}»")
    if out:
        out.insert(0, "TITLES are drafts cut from the speech: rewrite them in plan.json (rules in SKILL.md), then render")
    return out
