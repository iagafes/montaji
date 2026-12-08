"""The creator's saved choices («ملفك»): set once on the setup page, changed any time.

~/.montaji/profile.json
  format    reel | youtube      the default; a request for another format wins for that video
  captions  auto | always | off
  theme     a built-in theme or one made from the creator's colours / logo / reference video
  motion    calm | lively | bold | minimal   (motion pack: how titles move, how loud the sounds are)
  sfx       0..1 volume of the sound effects (0 = none)
  favorite  {"enter": [...], "fx": [...], "exit": [...], "shape": [...], "camera": [...], "transition": [...], "sound": [...], "person": [...]}
  banned    same keys: never used, even if a plan asks for them
  broll     ask | never   ask for B-roll clips after the cut
  live      ask | auto | never   the live timeline: offer it · open it at start · never mention it
  review_page  ask | auto | never   the review page after the review video: offer · open · never
  safe_zone on | off   keep titles and captions out of the Instagram/TikTok button areas (tall reels)
  style     what the reference analysis found (shown back to the creator)
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

HOME = Path(os.environ.get("MONTAJI_HOME", Path.home() / ".montaji"))
FILE = HOME / "profile.json"
THEMES = HOME / "themes"

FORMATS = {"reel": (1080, 1920), "youtube": (1920, 1080)}
GROUPS = ("enter", "fx", "exit", "shape", "camera", "transition", "sound", "person")

# Motion packs: what each element does when the plan does not say.
PACKS = {
    "calm": {
        "label": "هادية", "about": "دخول ناعم وخروج هادي، أصوات خفيفة. للشروحات والمحتوى الهادي",
        "title": {"enter": "rise", "fx": ["float"], "exit": "fade"},
        "tag": {"enter": "fade", "exit": "fade"},
        "note": {"enter": "words", "exit": "fade"},
        "number": {"enter": "fade", "exit": "fade"},
        "sfx": 0.25, "camera": "push",
        "guide": "عنصر كل 8–12 ثانية تقريباً، بدون اهتزاز ولا وميض، وتقريب بطيء (push) بدل السريع",
    },
    "lively": {
        "label": "حيوية", "about": "ظهور بقفزة ونبضة خفيفة، أصوات متوسطة. للريلز والمراجعات",
        "title": {"enter": "pop", "fx": ["beat"], "exit": "sink"},
        "tag": {"enter": "slide", "exit": "fade"},
        "note": {"enter": "rise", "exit": "sink"},
        "number": {"enter": "pop", "exit": "fade"},
        "sfx": 0.45, "camera": "zoom",
        "guide": "عنصر كل 5–8 ثواني، وتقريب سريع (zoom) على الجمل القوية",
    },
    "bold": {
        "label": "قوية", "about": "ضربات واهتزاز وتقريب سريع، أصوات واضحة. للهوك والإعلانات والأخبار",
        "title": {"enter": "slam", "fx": ["shake"], "exit": "shrink"},
        "tag": {"enter": "pop", "exit": "fade"},
        "note": {"enter": "spring", "exit": "lift"},
        "number": {"enter": "slam", "exit": "shrink"},
        "sfx": 0.6, "camera": "zoom",
        "guide": "عنصر كل 3–6 ثواني، تقريب سريع واهتزاز ووميض على اللحظات القوية بس",
    },
    "minimal": {
        "label": "بسيطة", "about": "نص يظهر ويختفي بهدوء بدون أصوات. للمحتوى الرسمي",
        "title": {"enter": "fade", "fx": [], "exit": "fade"},
        "tag": {"enter": "fade", "exit": "fade"},
        "note": {"enter": "fade", "exit": "fade"},
        "number": {"enter": "fade", "exit": "fade"},
        "sfx": 0.0, "camera": None,
        "guide": "عناوين قليلة (كل 12 ثانية أو أكثر)، بدون حركات كاميرا",
    },
}

# Caption looks. Colours stay the theme's; these change the shape around the words.
CAPTION_STYLES = {
    "box": {"label": "مربع", "about": "مربع غامق خلف الكلام، والكلمة اللي تنقال ملوّنة",
            "caption": {"box": {"kind": "solid", "color": "ink", "opacity": 0.62, "pad": 18}, "shadow": 0, "stroke": 0,
                        "mode": "karaoke", "max_words": 3}},
    "clean": {"label": "بدون مربع", "about": "نص أبيض بظل ناعم، أنظف شكل",
              "caption": {"box": None, "shadow": 8, "stroke": 0, "mode": "karaoke", "max_words": 3}},
    "outline": {"label": "بحدود", "about": "نص أبيض بحدود غامقة، ينقرا فوق أي خلفية",
                "caption": {"box": None, "shadow": 3, "stroke": 6, "stroke_color": "ink", "mode": "karaoke", "max_words": 3}},
    "pill": {"label": "الكلمة بخلفية", "about": "الكلمة اللي تنقال عليها خلفية ملوّنة",
             "caption": {"box": None, "shadow": 6, "stroke": 0, "mode": "pill", "max_words": 3}},
    "glass": {"label": "زجاجي", "about": "لوحة زجاج مضبب خلف الكلام",
              "caption": {"box": {"kind": "glass", "color": "#FFFFFF", "opacity": 0.16, "pad": 20}, "shadow": 2, "stroke": 0,
                          "mode": "karaoke", "max_words": 3}},
    "word": {"label": "كلمة كلمة", "about": "كلمة وحدة كبيرة في كل مرة، إيقاعه سريع",
             "caption": {"box": None, "shadow": 8, "stroke": 4, "stroke_color": "ink", "mode": "karaoke", "max_words": 1,
                         "size_k": 1.45}},
}

DEFAULT = {"version": 1, "done": False, "format": "reel", "captions": "auto", "caption_style": "box", "theme": "midnight",
           "motion": "lively", "sfx": None, "favorite": {}, "banned": {}, "broll": "ask", "live": "ask", "review_page": "ask", "safe_zone": "on", "renderer": "auto", "cut_moves": "auto", "voice_clean": "light", "style": {}}


def load() -> dict:
    d = dict(DEFAULT)
    if FILE.exists():
        try:
            d.update(json.loads(FILE.read_text(encoding="utf-8")))
        except ValueError:
            pass
    for k in ("favorite", "banned"):
        d[k] = {g: list(d.get(k, {}).get(g, [])) for g in GROUPS}
    if d["format"] not in FORMATS:
        d["format"] = "reel"
    if d["motion"] not in PACKS:
        d["motion"] = "lively"
    if d["caption_style"] not in CAPTION_STYLES:
        d["caption_style"] = "box"
    return d


def save(d: dict) -> dict:
    HOME.mkdir(parents=True, exist_ok=True)
    clean = {k: d[k] for k in DEFAULT if k in d}
    tmp = FILE.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")  # never shared between writers
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, FILE)
    return load()


def volume(d: dict) -> float:
    return float(d["sfx"]) if d.get("sfx") is not None else PACKS[d["motion"]]["sfx"]


def set_value(key: str, value: str, done=True) -> dict:
    """`montaji profile set KEY VALUE` (what the assistant runs when the creator asks in chat)."""
    d = load()
    if key == "format" and value not in FORMATS:
        raise ValueError("format: reel | youtube")
    if key == "captions" and value not in ("auto", "always", "off"):
        raise ValueError("captions: auto | always | off")
    if key == "motion" and value not in PACKS:
        raise ValueError("motion: " + " | ".join(PACKS))
    if key == "caption_style" and value not in CAPTION_STYLES:
        raise ValueError("caption_style: " + " | ".join(CAPTION_STYLES))
    if key == "broll" and value not in ("ask", "never"):
        raise ValueError("broll: ask | never")
    if key in ("live", "review_page") and value not in ("ask", "auto", "never"):
        raise ValueError(f"{key}: ask | auto | never")
    if key == "safe_zone" and value not in ("on", "off"):
        raise ValueError("safe_zone: on | off")
    if key == "renderer" and value not in ("auto", "web", "classic"):
        raise ValueError("renderer: auto | web | classic")
    if key == "sfx":
        value = max(0.0, min(1.0, float(value)))
    if key == "theme":
        from .render import load_theme
        load_theme(value)  # must exist
    if key == "cut_moves" and value not in ("auto", "off"):
        raise ValueError("cut_moves: auto | off")
    if key == "voice_clean" and value not in ("light", "strong", "off"):
        raise ValueError("voice_clean: light | strong | off")
    if key not in ("format", "captions", "caption_style", "motion", "broll", "live", "review_page", "safe_zone", "renderer", "sfx", "theme",
                   "cut_moves", "voice_clean"):
        raise ValueError(f"unknown setting: {key}")
    d[key] = value
    if done:  # a choice made in chat counts as set up; the page waits for «خلصت»
        d["done"] = True
    return save(d)


def mark(group: str, name: str, how: str) -> dict:
    """how: favorite | banned | clear"""
    if group not in GROUPS:
        raise ValueError("group: " + " | ".join(GROUPS))
    d = load()
    for k in ("favorite", "banned"):
        lst = d[k][group]
        if name in lst:
            lst.remove(name)
    if how in ("favorite", "banned"):
        d[how][group].append(name)
    return save(d)


def summary(d: dict | None = None) -> str:
    d = d or load()
    p = PACKS[d["motion"]]
    lines = [f"setup: {'done' if d['done'] else 'NOT DONE (first run: offer `montaji setup`)'}",
             f"format: {d['format']} (default; another format only when the user asks for it)",
             f"captions: {d['captions']} · look: {d['caption_style']} ({CAPTION_STYLES[d['caption_style']]['label']})",
             f"theme: {d['theme']}",
             f"motion: {d['motion']} ({p['label']}): {p['guide']}",
             f"sfx volume: {volume(d)}", f"broll: {d['broll']}",
             f"live timeline: {d.get('live', 'ask')} · review page after the review video: {d.get('review_page', 'ask')} · "
             f"safe zone: {d.get('safe_zone', 'on')}"]
    for k in ("favorite", "banned"):
        got = {g: v for g, v in d[k].items() if v}
        if got:
            lines.append(f"{k}: " + " · ".join(f"{g}: {', '.join(v)}" for g, v in got.items()))
    st = d.get("style") or {}
    if st.get("notes"):
        lines.append("style: " + st["notes"])
    return "\n".join(lines)


# ---------------- applied at render time ----------------
def apply(plan: dict, theme: dict, log=print) -> tuple[dict, dict]:
    """Motion pack defaults into the theme, and banned moves / shapes / sounds out of the plan."""
    d = load()
    pack = PACKS.get(plan.get("motion") or d["motion"], PACKS["lively"])
    theme = json.loads(json.dumps(theme))
    for kind in ("title", "tag", "note", "number"):
        if kind in theme:
            theme[kind].update(pack[kind])
    cap = plan.get("captions") if isinstance(plan.get("captions"), dict) else {}
    look = cap.get("style") or d["caption_style"]
    if not isinstance(look, str) or look not in CAPTION_STYLES:
        log(f"caption style {look!r} unknown, using {d['caption_style']} ({' | '.join(CAPTION_STYLES)})")
        look = d["caption_style"]
    theme = caption_look(theme, look)
    ban = d["banned"]
    plan = json.loads(json.dumps(plan))
    # a fallback must not be banned itself
    fallback = {slot: next((m for m in ("fade", "none") if m not in ban[slot]), "none") for slot in ("enter", "exit")}
    tr_fallback = next((m for m in ("cut", "fade") if m not in ban["transition"]), "cut")
    for it in plan.get("items", []):
        k = it.get("kind", "title")
        if k in ban["camera"]:
            log(f"profile: «{k}» is off in your effects page, skipped")
            it["_skip"] = True
            continue
        if k == "person" and it.get("effect") in ban["person"]:
            log(f"profile: person effect «{it.get('effect')}» is off in your effects page, skipped")
            it["_skip"] = True
            continue
        if it.get("behind") and "behind" in ban["camera"]:
            log(f"profile: «behind the person» is off in your effects page, drawn in front")
            it["behind"] = False
        if k == "broll":
            pass
        else:
            for slot in ("enter", "exit"):
                if it.get(slot) in ban[slot]:
                    log(f"profile: {slot} «{it[slot]}» is off in your effects page, using «{fallback[slot]}»")
                    it[slot] = fallback[slot]
        if it.get("fx"):
            keep = [f for f in it["fx"] if f not in ban["fx"]]
            if keep != it["fx"]:
                log(f"profile: effect(s) {set(it['fx']) - set(keep)} are off in your effects page")
            it["fx"] = keep
        if k == "broll":
            for slot in ("enter", "exit"):
                cur = it.get(slot, "cut")
                if cur in ban["transition"]:
                    log(f"profile: transition «{cur}» is off in your effects page, using «{tr_fallback}»")
                    it[slot] = tr_fallback
            continue
        if k == "shape" and it.get("shape") in ban["shape"]:
            log(f"profile: shape «{it['shape']}» is off in your effects page, skipped")
            it["_skip"] = True
    plan["items"] = [it for it in plan.get("items", []) if not it.get("_skip")]
    for kind in ("title", "tag", "note", "number"):  # theme defaults must not use a banned move either
        st = theme.get(kind, {})
        for slot in ("enter", "exit"):
            if st.get(slot) in ban[slot]:
                st[slot] = fallback[slot]
        if st.get("fx"):
            st["fx"] = [f for f in st["fx"] if f not in ban["fx"]]
    if "sfx" not in plan:  # an older plan: the saved volume first, else the pack's
        v = float(d["sfx"]) if d.get("sfx") is not None else pack["sfx"]
        plan["sfx"] = {"volume": v} if v > 0 else False
    plan["_banned_sounds"] = list(ban["sound"])
    return plan, theme


def caption_look(theme: dict, look: str) -> dict:
    """The theme's caption with one of the CAPTION_STYLES shapes (colours stay the theme's)."""
    st = CAPTION_STYLES.get(look) if isinstance(look, str) else None
    if not st:
        return theme
    theme = json.loads(json.dumps(theme))
    c = dict(theme.get("caption", {}))
    k = st["caption"].get("size_k", 1.0)
    c.update({key: v for key, v in st["caption"].items() if key != "size_k"})
    if k != 1.0:
        c["size"] = int(c.get("size", 66) * k)
    theme["caption"] = c
    return theme
