"""Move-bank gallery: a short looping clip per move + one HTML page to browse,
pick and combine them. Also `try`: render any enter+fx+exit combo as a clip."""
from __future__ import annotations

import hashlib
import html
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import layers as L
from . import moves, shapes
from .media import CACHE
from .render import load_theme

S = 540          # clip size (square)
FPS = 30


def _backdrop(theme: dict) -> np.ndarray:
    """Soft abstract background in the theme colours so glass and glow read well."""
    c = theme["colors"]
    dark = sum(L.fx.rgb(c.get("panel", "#111111"))) < 380
    base = np.full((S, S, 3), (18, 22, 34) if dark else (236, 228, 216), np.float32)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    for (cx, cy, r, col) in ((0.25, 0.3, 0.45, c["accent"]), (0.8, 0.75, 0.5, c["accent2"])):
        d = np.sqrt((xx - cx * S) ** 2 + (yy - cy * S) ** 2) / (r * S)
        a = np.clip(1 - d, 0, 1) ** 2 * (0.55 if dark else 0.35)
        base = base * (1 - a[..., None]) + L.fx.rgb(col) * a[..., None]
    for i in range(0, S, 54):  # faint grid gives the eye a reference for motion
        base[i:i + 1, :] *= 0.92
        base[:, i:i + 1] *= 0.92
    return np.clip(base, 0, 255).astype(np.uint8)


def _figure(bg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A plain drawn bust (head and shoulders) on the backdrop and its mask: the stand-in person for the cards
    of the moves that need one (behind the person, the depth camera moves). No photo of anyone."""
    m = np.zeros((S, S), np.uint8)
    cv2.ellipse(m, (S // 2, int(S * 0.42)), (int(S * 0.12), int(S * 0.155)), 0, 0, 360, 255, -1)
    cv2.rectangle(m, (int(S * 0.45), int(S * 0.52)), (int(S * 0.55), int(S * 0.64)), 255, -1)
    cv2.ellipse(m, (S // 2, int(S * 1.0)), (int(S * 0.36), int(S * 0.38)), 0, 180, 360, 255, -1)
    mask = cv2.GaussianBlur(m, (0, 0), 2.5).astype(np.float32) / 255
    yy = np.linspace(0, 1, S, dtype=np.float32)[:, None, None]
    body = np.where(yy < 0.6, np.array([214, 170, 140], np.float32), np.array([58, 66, 84], np.float32))
    body = body * (1.08 - 0.25 * yy)
    img = bg.astype(np.float32) * (1 - mask[..., None]) + np.broadcast_to(body, (S, S, 3)) * mask[..., None]
    return np.clip(img, 0, 255).astype(np.uint8), mask


def _clip(items: list[dict], theme: dict, out: Path, dur=2.2, vol=0.8, web_text=False):
    from . import sfx
    bg = _backdrop(theme)
    person = None
    if any(it.get("behind") or it.get("kind") in L.DEPTH_CAM or it.get("kind") == "person" or it.get("follow") == "face" for it in items):
        bg, person = _figure(bg)
    from . import person as person_fx
    pfx = person_fx.build({"items": items}, [], theme, S, S, None, FPS, log=lambda m: None)
    lay, cam, _ = L.build({"items": items, "captions": {"on": False}}, theme, [], S, int(S * 1.0))
    if web_text:  # `try` shows the title the way the video will draw it (browser when the profile says so)
        from . import web
        from .render import web_text as draw_web_text
        web.configure(None, FPS)
        draw_web_text(lay, {}, FPS)
    follow = [l for l in lay if getattr(l, "follow", None)]
    if follow:  # a card shows the move with a made-up path (the real one comes from a hand / face in the video)
        from . import track
        n = int(dur * FPS) + 1
        k = np.arange(n) / FPS
        for l in follow:
            head = l.follow["kind"] == "face"
            arr = np.stack([0.5 + (0.03 if head else 0.2) * np.sin(k * 2.6), (0.42 if head else 0.55) + (0.02 if head else 0.1) * np.cos(k * 2.0),
                            np.full(n, 0.14 if head else 0.12), np.full(n, -90.0), np.full(n, 0.2), np.full(n, 0.27)], axis=1)
            l.trk = track.Track(0.0, FPS, arr, np.ones(n))
    wav = out.with_suffix(".wav")
    sfx.write_wav(wav, sfx.mix(sfx.auto_events(lay, cam), dur, vol))
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S}x{S}",
                          "-r", str(FPS), "-i", "-", "-i", str(wav), "-map", "0:v", "-map", "1:a",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-c:a", "aac", "-b:a", "128k",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-shortest", str(out)], stdin=subprocess.PIPE)
    for n in range(int(dur * FPS)):
        t = n / FPS
        if follow:
            from . import track
            track.update(lay, cam, L.camera_m, t, S, S)
        f, mask = L.camera_m(bg.copy(), t, cam, person) if cam else (bg.copy(), person)
        back = [l for l in lay if l.behind] if mask is not None else []
        if back:
            from .render import _over_person
            keep = f.copy()
            for l in back:
                l.draw(f, t)
            f = _over_person(f, keep, mask)
        if pfx and mask is not None:
            f = person_fx.apply_all(pfx, f, mask, t)
        for l in lay:
            if l not in back:
                l.draw(f, t)
        p.stdin.write(f.tobytes())
    p.stdin.close()
    rc = p.wait()
    wav.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError("ffmpeg could not write the preview clip")


def _title(**kw):
    d = {"kind": "title", "text": "مونتاجي", "at": 0.15, "for": 1.9, "pos": [0.5, 0.5], "size": 150,
         "enter": "fade", "fx": [], "exit": "fade", "in": 0.6, "out": 0.45}
    d.update(kw)
    return d


def entries() -> list[tuple[str, str, str, list[dict]]]:
    """(section, name, arabic description, plan items) for every card."""
    out = []
    for n, f in moves.ENTER.items():
        if n == "draw":
            continue
        out.append(("enter", n, (f.__doc__ or "").strip(), [_title(enter=n, fx=[], **({"in": 0.9} if n in ("words", "spring") else {}))]))
    for n, f in moves.FX.items():
        extra = {"text": "كلمة مهمة", "mark": ["مهمة"], "size": 120} if n == "marker" else {"size": 190} if n == "knockout" else {}
        out.append(("fx", n, (f.__doc__ or "").strip(), [_title(enter="fade", **{"in": 0.25}, fx=[n], **{"for": 2.0}, **extra)]))
    for n, f in moves.EXIT.items():
        out.append(("exit", n, (f.__doc__ or "").strip(), [_title(enter="none", exit=n, **{"in": 0.01, "out": 0.8})]))
    for n in shapes.names():
        note = ""
        f = shapes.SHAPE_DIR / f"{n}.json"
        if f.exists():
            note = json.loads(f.read_text()).get("note", "")
        out.append(("shape", n, note or "شكل ينرسم", [{"kind": "shape", "shape": n, "at": 0.1, "for": 2.0, "pos": [0.5, 0.5],
                                                      "size": 300, "in": 0.9, "aspect": 0.45 if n == "underline" else 1.0}]))
    out += [
        ("kind", "title", "عنوان كبير", [_title(text="عنوان قوي", enter="pop", fx=["beat"], mark=["قوي"], size=110)]),
        ("kind", "tag", "ملصق صغير", [{"kind": "tag", "text": "جديد ٢٠٢٦", "at": 0.15, "for": 1.9, "pos": [0.5, 0.5]}]),
        ("kind", "note", "لوحة زجاجية", [{"kind": "note", "text": "جملة مهمة تثبت في البال", "at": 0.15, "for": 1.9, "pos": [0.5, 0.5], "enter": "words", "in": 0.8}]),
        ("kind", "number", "عدّاد", [{"kind": "number", "from": 0, "to": 1299, "suffix": " ريال", "at": 0.15, "for": 1.9, "pos": [0.5, 0.5], "count": 1.1, "size": 110}]),
        ("kind", "around", "شكل حول النص", [_title(text="مهم", size=120), {"kind": "shape", "shape": "circle", "near": "مهم", "side": "around", "in": 0.8}]),
        ("kind", "under", "خط تحت النص", [_title(text="تحت النص", size=110), {"kind": "shape", "shape": "underline", "near": "تحت النص", "side": "under", "aspect": 0.25, "in": 0.8}]),
        ("kind", "zoom", "تقريب سريع على الفيديو", [_title(text="زووم", enter="none", **{"in": 0.01}), {"kind": "zoom", "at": 0.5, "for": 1.3, "zoom": 1.25, "focus_y": 0.5}]),
        ("kind", "shake", "اهتزاز الكاميرا", [_title(text="هزّة", enter="none", **{"in": 0.01}), {"kind": "shake", "at": 0.4, "for": 0.7, "amount": 16}]),
        ("kind", "flash", "وميض", [_title(text="فلاش", enter="none", **{"in": 0.01}), {"kind": "flash", "at": 0.5, "for": 0.35}]),
        ("kind", "push", "تقريب بطيء", [_title(text="تقريب", enter="none", **{"in": 0.01}), {"kind": "push", "at": 0.1, "for": 2.0, "zoom": 1.12, "focus_y": 0.5}]),
        ("kind", "snap", "تقريب خاطف يثبت ويرجع", [_title(text="خاطف", enter="none", **{"in": 0.01}), {"kind": "snap", "at": 0.4, "for": 1.2, "focus_y": 0.5}]),
        ("kind", "handheld", "كاميرا باليد (تمايل خفيف)", [_title(text="باليد", enter="none", **{"in": 0.01}), {"kind": "handheld", "at": 0.05, "for": 2.1, "amount": 14}]),
        ("kind", "kenburns", "تقريب بطيء مع انزلاق", [_title(text="كين بيرنز", enter="none", **{"in": 0.01}), {"kind": "kenburns", "at": 0.05, "for": 2.1, "zoom": 1.18}]),
        ("kind", "whip", "التفاف سريع (ويب)", [_title(text="ويب", enter="none", **{"in": 0.01}), {"kind": "whip", "at": 0.7, "for": 0.5}]),
        ("kind", "tilt", "الكاميرا تنزل على اللقطة", [_title(text="تيلت", enter="none", **{"in": 0.01}), {"kind": "tilt", "at": 0.1, "for": 1.6, "amount": 0.14}]),
        ("kind", "swap", "كلمة تتبدّل بكلمات ثانية بنفس المكان", [_title(text="أسرع", swap=["أخف", "أقوى"], every=0.55, enter="pop", **{"in": 0.3})]),
        ("kind", "punch", "تقريب القص: لقطة أقرب من اللي قبلها (يتحط لحاله على القصّات)", [_title(text="قص", enter="none", **{"in": 0.01}), {"kind": "punch", "at": 1.0, "for": 1.2, "zoom": 1.14}]),
        ("kind", "burst", "انتقال: تقريب خاطف مع ضبابية حركة", [_title(text="انتقال", enter="none", **{"in": 0.01}), {"kind": "burst", "at": 0.8, "for": 0.4}]),
        ("kind", "glitch", "انتقال: تشويش رقمي", [_title(text="انتقال", enter="none", **{"in": 0.01}), {"kind": "glitch", "at": 0.8, "for": 0.35}]),
        ("kind", "dip", "انتقال: يغمق ويرجع", [_title(text="انتقال", enter="none", **{"in": 0.01}), {"kind": "dip", "at": 0.8, "for": 0.45}]),
        ("kind", "slices", "انتقال: شرائح تنزلق لمكانها", [_title(text="انتقال", enter="none", **{"in": 0.01}), {"kind": "slices", "at": 0.8, "for": 0.45}]),
        ("kind", "leak", "انتقال: ضوء دافي يمر", [_title(text="انتقال", enter="none", **{"in": 0.01}), {"kind": "leak", "at": 0.6, "for": 0.9}]),
        ("kind", "follow-palm", "يلصق بكف اليد ويمشي معها (من الفيديو نفسه)", [_title(text="على الكف", enter="pop", follow="palm", anchor="center", size=120)]),
        ("kind", "follow-face", "يلحق الوجه: فوق الراس أو جنب الخد، والكاميرا تقدر تلحقه", [_title(text="فوق الراس", enter="pop", follow="face", anchor="above", size=120)]),
        ("kind", "behind", "النص خلف الشخص", [_title(text="خلف الرأس", pos=[0.5, 0.36], size=150, enter="pop", behind=True)]),
        ("kind", "rack", "الخلفية تتضبب والشخص واضح", [{"kind": "rack", "at": 0.1, "for": 2.0, "amount": 12}]),
        ("kind", "dolly", "دولي زوم: الخلفية تتمدد والشخص ثابت", [{"kind": "dolly", "at": 0.1, "for": 2.0, "zoom": 1.35}]),
        ("kind", "parallax", "عمق: الشخص والخلفية يتحركون بفرق", [{"kind": "parallax", "at": 0.05, "for": 2.1, "amount": 0.08}]),
        ("kind", "orbit", "دوران حول الشخص (إحساس 360)", [{"kind": "orbit", "at": 0.05, "for": 2.1}]),
        ("kind", "crane", "الكاميرا ترتفع (كرين)", [{"kind": "crane", "at": 0.05, "for": 2.1, "amount": 0.1}]),
    ]
    from . import person
    for n in person.EFFECTS:
        it = {"kind": "person", "effect": n, "at": 0.2, "for": 1.9}
        if n == "bg":
            it["bg"] = "#1d2b53"
        if n == "frame":
            it["cut"] = 0.45  # the stand-in's head sits lower than in a real selfie video
        extra = [{"kind": "handheld", "at": 0.0, "for": 2.2, "amount": 60}] if n == "echo" else []  # echo needs movement
        out.append(("person", n, PERSON_AR[n], [it] + extra))
    sample = _broll_sample()
    for n in L.BRollLayer.TRANS:
        out.append(("transition", n, TRANS_AR[n], [_title(text="الفيديو", enter="none", **{"in": 0.01, "for": 2.6}),
                                                   {"kind": "broll", "src": str(sample), "at": 0.5, "for": 1.3,
                                                    "enter": n, "exit": n, "in": 0.4, "out": 0.35}]))
    return out


PERSON_AR = {"outline": "خط ملوّن حول الشخص مع توهج", "glow": "هالة ضوء خلف الشخص", "pop": "الخلفية أبيض وأسود والشخص بألوانه",
             "spot": "إضاءة على الشخص والخلفية تغمق", "bg": "خلفية جديدة (لون أو صورة أو فيديو أو ضبابية)",
             "sticker": "اللحظة تتجمد والشخص يصير ستيكر بحدود بيضاء", "clones": "نسخ من الشخص على الجنبين",
             "echo": "أثر حركة الشخص وراه", "frame": "الفيديو يصغر لبطاقة والشخص يطلع من حدودها"}
TRANS_AR = {"cut": "قطع مباشر (الأكثر استخداماً)", "fade": "تلاشي ناعم", "slide": "يدخل من اليمين",
            "push-up": "يطلع من تحت", "zoom": "تقريب مع تلاشي", "wipe": "ينكشف من اليمين", "blur": "من ضبابي لواضح"}


def _broll_sample() -> Path:
    """A made-up cutaway picture for the transition previews (no stock footage needed)."""
    f = CACHE / "gallery" / "broll-sample.png"
    if f.exists():
        return f
    f.parent.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
    img = np.stack([40 + 160 * xx, 90 + 120 * yy, 200 - 90 * xx], -1)
    for cx, cy, r in ((0.3, 0.35, 0.16), (0.68, 0.6, 0.22), (0.45, 0.8, 0.1)):
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        img[d < r] = img[d < r] * 0.45 + 140
    cv2.imwrite(str(f), np.clip(img, 0, 255).astype(np.uint8)[..., ::-1])
    return f


SECTIONS = {"enter": ("دخول", "كيف يظهر العنصر"), "fx": ("تأثير", "وش يسوي وهو ظاهر — تقدر تجمع أكثر من وحدة"),
            "exit": ("خروج", "كيف يختفي"), "shape": ("أشكال", "تنرسم قدامك — وتقدر تضيف أشكالك"),
            "kind": ("أنواع العناصر", "عنوان، ملصق، لوحة، عدّاد، وحركات الكاميرا"),
            "transition": ("انتقالات اللقطات", "كيف تدخل لقطة B-roll وتطلع"),
            "person": ("تأثيرات على الشخص", "تحتاج قص الخلفية — في الخطة: {\"kind\": \"person\", \"effect\": \"outline\"}")}


def clips(theme_name="midnight", force=False, progress=None) -> tuple[Path, list[tuple[str, str, str, str]]]:
    """Render (or reuse) one looping clip per card. Returns (clip folder, cards)."""
    theme = load_theme(theme_name)
    root = CACHE / "gallery" / theme_name
    folder = root / "clips"
    folder.mkdir(parents=True, exist_ok=True)
    cards = []
    ent = entries()
    for i, (sec, name, desc, items) in enumerate(ent):
        h = hashlib.sha1(json.dumps([items, theme, "sfx1"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:10]
        f = folder / f"{sec}-{name}-{h}.mp4"
        if force or not f.exists():
            _clip(items, theme, f)
        cards.append((sec, name, desc, f.name))
        if progress:
            progress(i + 1, len(ent))
    return folder, cards


def pack_clips(theme_name="midnight", progress=None) -> dict[str, Path]:
    """One short clip per motion pack, in the creator's colours."""
    from .profile import PACKS
    base = load_theme(theme_name)
    folder = CACHE / "gallery" / theme_name / "packs"
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, (name, pk) in enumerate(PACKS.items()):
        th = json.loads(json.dumps(base))
        for k in ("title", "tag", "number"):
            th[k].update(pk[k])
        items = [{"kind": "title", "text": "عنوان قوي", "at": 0.15, "for": 1.6, "pos": [0.5, 0.36], "size": 150},
                 {"kind": "tag", "text": "جديد", "at": 0.55, "for": 1.2, "pos": [0.5, 0.58], "size": 80},
                 {"kind": "number", "from": 0, "to": 99, "suffix": "%", "at": 1.9, "for": 1.5, "pos": [0.5, 0.5],
                  "count": 0.8, "size": 190}]
        h = hashlib.sha1(json.dumps([items, th, pk], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:10]
        f = folder / f"{name}-{h}.mp4"
        if not f.exists():  # older versions stay (an open page may still be playing them)
            _clip(items, th, f, dur=3.6, vol=max(pk["sfx"], 0.0001) * 1.6)
        out[name] = f
        if progress:
            progress(i + 1, len(PACKS))
    return out


def _stamp(theme) -> list:
    """size+mtime of the preview background and every font file, so a changed file makes a new preview"""
    from . import text
    files = [_broll_sample()]
    for v in theme.get("fonts", {}).values():
        try:
            files.append(Path(text.font_path(v)))
        except Exception:
            pass
    out = []
    for f in files:
        try:
            st = Path(f).stat()
            out.append([str(f), st.st_size, int(st.st_mtime)])
        except OSError:
            out.append([str(f), 0, 0])
    return out


def caption_previews(theme_name="midnight") -> dict[str, Path]:
    """One still per caption look, in the creator's colours, over a photo-like background."""
    from .profile import CAPTION_STYLES, caption_look
    base = load_theme(theme_name)
    folder = CACHE / "gallery" / theme_name / "captions"
    folder.mkdir(parents=True, exist_ok=True)
    words = [{"w": w, "s": 0.4 * i, "e": 0.4 * i + 0.35} for i, w in enumerate(["الكابشن", "يمشي", "مع", "كلامك"])]
    bg = cv2.imread(str(_broll_sample()))[..., ::-1]
    bg = cv2.resize(bg, (S, S))
    bg = (bg.astype(np.float32) * 0.8).astype(np.uint8)
    out = {}
    for name in CAPTION_STYLES:
        th = caption_look(base, name)
        h = hashlib.sha1(json.dumps([th["caption"], th["colors"], th["fonts"], _stamp(th), "cap4"],
                                    sort_keys=True).encode()).hexdigest()[:10]
        f = folder / f"{name}-{h}.png"
        if not f.exists():
            cap = L.Captions(words, th, S, S, {"show": "always", "y": 0.5})
            frame = bg.copy()
            cap.draw(frame, 0.45)  # second word is being said
            ok, buf = cv2.imencode(".png", frame[..., ::-1])
            if not ok:
                continue
            tmp = f.with_suffix(".tmp")
            tmp.write_bytes(buf.tobytes())
            tmp.replace(f)
        out[name] = f
    return out


def sound_files() -> dict[str, Path]:
    from . import sfx
    folder = CACHE / "sounds"
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in sfx.SOUNDS:
        f = folder / f"{name}.wav"
        if not f.exists():
            sfx.write_wav(f, sfx.mix([(0.05, name, 0.9)], 1.4, 1.0))
        out[name] = f
    return out


def build(theme_name="midnight", force=False) -> Path:
    theme = load_theme(theme_name)
    root = CACHE / "gallery" / theme_name
    folder, cards = clips(theme_name, force)
    clips_dir = folder
    keep = {c[3] for c in cards}
    for old in clips_dir.glob("*.mp4"):
        if old.name not in keep:
            old.unlink()  # clips from older versions of a move or sound
    page = root / "index.html"
    page.write_text(_html(cards, theme), encoding="utf-8")
    return page


def try_combo(theme_name: str, text: str, enter: str, fx_: list[str], exit_: str, out: Path, web: str | None = None, vars_: dict | None = None) -> Path:
    theme = load_theme(theme_name)
    if web:  # a browser move from web/ (or your own .html)
        from . import web as webmod
        webmod.configure(None, FPS)
        if not webmod.find_chrome():
            raise webmod.Missing("Chrome / Edge / Chromium not found (set CHROME_PATH)")
        _clip([{"kind": "html", "src": web, "text": text, "vars": vars_ or {}, "at": 0.0, "for": 3.0, "guard": False}], theme, out, dur=3.0)
        return out
    _clip([_title(text=text, enter=enter, fx=fx_, exit=exit_, size=120, **{"for": 2.6, "in": 0.6, "out": 0.5})], theme, out, dur=3.0, web_text=True)
    return out


def _html(cards, theme) -> str:
    c = theme["colors"]
    secs = []
    for key, (title, sub) in SECTIONS.items():
        items = [x for x in cards if x[0] == key]
        if not items:
            continue
        cells = "".join(
            f'<button class="card" data-sec="{s}" data-name="{html.escape(n)}">'
            f'<video src="clips/{v}" muted loop playsinline preload="metadata"></video>'
            f'<span class="nm">{html.escape(n)}</span><span class="ds">{html.escape(d)}</span></button>'
            for s, n, d, v in items)
        secs.append(f'<section><h2>{title}</h2><p class="sub">{sub}</p><div class="grid">{cells}</div></section>')
    return f"""<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>مكتبة مؤثرات مونتاجي</title>
<style>
:root{{--acc:{c['accent']};--acc2:{c['accent2']};--bg:#0d1016;--card:#161b24;--line:#232a36;--tx:#e9edf3;--mut:#8a94a6}}
@media (prefers-color-scheme: light){{:root{{--bg:#f4f1ec;--card:#fff;--line:#e4ded4;--tx:#1d2027;--mut:#6b7280}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--tx);font:15px/1.6 system-ui,-apple-system,"Segoe UI",Tahoma,sans-serif;padding:28px 22px 170px}}
header{{max-width:1180px;margin:0 auto 8px}}h1{{margin:0;font-size:28px}}header p{{margin:4px 0 0;color:var(--mut)}}
section{{max-width:1180px;margin:30px auto 0}}h2{{margin:0;font-size:20px}}.sub{{margin:2px 0 12px;color:var(--mut);font-size:14px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(168px,1fr));gap:12px}}
.card{{all:unset;cursor:pointer;background:var(--card);border:1.5px solid var(--line);border-radius:14px;overflow:hidden;display:flex;flex-direction:column;transition:border-color .15s,transform .15s}}
.card:hover{{transform:translateY(-2px);border-color:var(--mut)}}.card:focus-visible{{outline:2px solid var(--acc)}}
.card.on{{border-color:var(--acc);box-shadow:0 0 0 3px color-mix(in srgb,var(--acc) 30%,transparent)}}
video{{width:100%;aspect-ratio:1;display:block;background:#000}}.nm{{font:600 13px ui-monospace,Menlo,monospace;padding:8px 10px 0;direction:ltr;text-align:right}}
.ds{{padding:0 10px 10px;color:var(--mut);font-size:13px}}
.dock{{position:fixed;inset:auto 0 0 0;background:color-mix(in srgb,var(--bg) 88%,transparent);backdrop-filter:blur(14px);border-top:1px solid var(--line);padding:12px 22px}}
.dock .in{{max-width:1180px;margin:0 auto;display:grid;gap:8px}}.slots{{display:flex;gap:8px;flex-wrap:wrap;align-items:center}}
.slot{{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:3px 12px;font-size:13px}}.slot b{{color:var(--acc);font-family:ui-monospace,Menlo,monospace}}
code{{display:block;direction:ltr;text-align:left;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px;font:12.5px ui-monospace,Menlo,monospace;white-space:pre-wrap;word-break:break-all}}
.row{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}.btn{{all:unset;cursor:pointer;background:var(--acc);color:#fff;border-radius:10px;padding:6px 14px;font-weight:600;font-size:13px}}
.btn.ghost{{background:transparent;color:var(--tx);border:1px solid var(--line)}}.toast{{color:var(--acc2);font-size:13px;min-height:1em}}
.snd{{display:inline-flex;gap:6px;align-items:center;font-size:13px;color:var(--mut);margin-top:6px;cursor:pointer}}
</style></head><body>
<header><h1>مكتبة مؤثرات مونتاجي</h1><label class="snd"><input type="checkbox" id="snd" checked> اسمع صوت الحركة لما تضغطها 🔊</label><p>اضغط أي بطاقة عشان تختارها. تقدر تختار دخول وخروج، وتأثير أو أكثر، وتحت ينكتب لك سطر جاهز تنسخه وتلصقه في الخطة، أو ترسله للمساعد (Claude أو ChatGPT).</p></header>
{''.join(secs)}
<div class="dock"><div class="in">
<div class="slots"><span class="slot">دخول: <b id="s-enter">pop</b></span><span class="slot">تأثير: <b id="s-fx">—</b></span><span class="slot">خروج: <b id="s-exit">fade</b></span><span class="slot">شكل: <b id="s-shape">—</b></span></div>
<code id="out"></code>
<div class="row"><button class="btn" id="copy">انسخ السطر</button><button class="btn ghost" id="copytry">انسخ أمر التجربة</button><button class="btn ghost" id="reset">ابدأ من جديد</button><span class="toast" id="toast"></span></div>
</div></div>
<script>
const st={{enter:"pop",fx:[],exit:"fade",shape:null,kind:"title",person:null}};
const $=id=>document.getElementById(id);
function line(){{
  if(st.person) return JSON.stringify({{kind:"person",effect:st.person,on:"<كلمة>",for:2.5}});
  if(st.shape) return JSON.stringify({{kind:"shape",shape:st.shape,on:"<كلمة>",enter:st.enter==="pop"?"draw":st.enter,fx:st.fx,exit:st.exit}});
  if(st.kind==="number") return JSON.stringify({{kind:"number",from:0,to:1299,suffix:" ريال",on:"<كلمة>",enter:st.enter,fx:st.fx,exit:st.exit}});
  return JSON.stringify({{kind:st.kind,text:"<النص>",on:"<كلمة>",enter:st.enter,fx:st.fx,exit:st.exit}});
}}
function paint(){{
  $("s-enter").textContent=st.enter;$("s-fx").textContent=st.fx.join(" + ")||"—";$("s-exit").textContent=st.exit;$("s-shape").textContent=st.shape||"—";
  $("out").textContent=line();
  document.querySelectorAll(".card").forEach(c=>{{const s=c.dataset.sec,n=c.dataset.name;
    c.classList.toggle("on",(s==="enter"&&st.enter===n)||(s==="exit"&&st.exit===n)||(s==="fx"&&st.fx.includes(n))||(s==="shape"&&st.shape===n)||(s==="kind"&&st.kind===n)||(s==="person"&&st.person===n));}});
}}
document.querySelectorAll(".card").forEach(c=>c.addEventListener("click",()=>{{
  const s=c.dataset.sec,n=c.dataset.name;
  if($("snd").checked){{document.querySelectorAll("video").forEach(v=>v.muted=true);const v=c.querySelector("video");v.muted=false;v.currentTime=0;v.play().catch(()=>{{}});}}
  if(s!=="person")st.person=null;
  if(s==="person")st.person=st.person===n?null:n;
  else if(s==="enter")st.enter=n;else if(s==="exit")st.exit=n;
  else if(s==="fx")st.fx=st.fx.includes(n)?st.fx.filter(x=>x!==n):[...st.fx,n];
  else if(s==="shape")st.shape=st.shape===n?null:n;
  else if(["title","tag","note","number"].includes(n)){{st.kind=n;st.shape=null;}}
  paint();}}));
const io=new IntersectionObserver(es=>es.forEach(e=>e.isIntersecting?e.target.play().catch(()=>{{}}):e.target.pause()),{{rootMargin:"120px"}});
document.querySelectorAll("video").forEach(v=>io.observe(v));$("snd")&&$("snd").addEventListener("change",()=>{{if(!$("snd").checked)document.querySelectorAll("video").forEach(v=>v.muted=true);}});
function copy(t,msg){{navigator.clipboard.writeText(t).then(()=>{{$("toast").textContent=msg;setTimeout(()=>$("toast").textContent="",1600)}})}}
$("copy").onclick=()=>copy(line(),"انسخ ✓ — الصقه في الخطة");
$("copytry").onclick=()=>copy(`montaji try "مونتاجي" --enter ${{st.enter}} ${{st.fx.map(f=>"--fx "+f).join(" ")}} --exit ${{st.exit}}`.replace(/  +/g," "),"انسخ ✓ — قول للمساعد يشغّله");
$("reset").onclick=()=>{{Object.assign(st,{{enter:"pop",fx:[],exit:"fade",shape:null,kind:"title",person:null}});paint();}};
paint();
</script></body></html>"""
