"""Move bank. Every element has three slots that combine freely:

    enter  - how it arrives      (runs over `in` seconds)
    fx     - what it does while on screen (any number, stacked)
    exit   - how it leaves       (runs over `out` seconds)

A move is a small function that edits a State. Adding a move = adding one
function with a docstring; `montaji moves` and the gallery read the docstrings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class State:
    alpha: float = 1.0
    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    blur: float = 0.0
    reveal: float = 1.0        # 0..1 wipe progress (right -> left)
    words: float = 1.0         # 0..1 word-by-word progress
    draw: float = 1.0          # 0..1 stroke progress for shapes
    shine: float = -1.0        # -1 off, else 0..1 sweep position
    rot: float = 0.0
    kashida: float = -1.0      # -1 off, else 0..1 how far an Arabic word is stretched (fx "stretch")
    write: float = 1.0         # 0..1 hand-writing progress, line by line (enter "write")
    dots: float = 1.0          # 0..1 the dots falling into place (enter "dots")
    marker: float = 0.0        # 0..1 a highlighter stroke behind the marked words (fx "marker")
    glitch: float = 0.0        # 0..1 colour split and torn rows (fx "glitch")
    knockout: float = 0.0      # 0..1 the video seen through the letters (fx "knockout")


# ---------- easing ----------
def out_cubic(p):
    return 1 - (1 - p) ** 3


def in_cubic(p):
    return p ** 3


def out_back(p, s=1.7):
    p -= 1
    return p * p * ((s + 1) * p + s) + 1


def out_elastic(p):
    if p in (0, 1):
        return p
    return 2 ** (-10 * p) * math.sin((p * 10 - 0.75) * (2 * math.pi) / 3) + 1


def clamp(p):
    return 0.0 if p < 0 else 1.0 if p > 1 else p


ENTER, FX, EXIT = {}, {}, {}


def enter(name):
    def deco(f):
        ENTER[name] = f
        return f
    return deco


def fx(name):
    def deco(f):
        FX[name] = f
        return f
    return deco


def exit_(name):
    def deco(f):
        EXIT[name] = f
        return f
    return deco


# ---------- enter (p goes 0 -> 1) ----------
@enter("none")
def _e_none(s, p):
    """يظهر مباشرة"""


@enter("fade")
def _e_fade(s, p):
    """يظهر بتلاشي ناعم"""
    s.alpha *= out_cubic(p)


@enter("rise")
def _e_rise(s, p):
    """يطلع من تحت مع تلاشي"""
    e = out_cubic(p)
    s.alpha *= e
    s.dy += (1 - e) * 70


@enter("drop")
def _e_drop(s, p):
    """ينزل من فوق مع تلاشي"""
    e = out_cubic(p)
    s.alpha *= e
    s.dy -= (1 - e) * 70


@enter("pop")
def _e_pop(s, p):
    """يكبر بنطّة خفيفة"""
    s.scale *= 0.55 + 0.45 * out_back(p, 2.2)
    s.alpha *= clamp(p * 3)


@enter("slam")
def _e_slam(s, p):
    """ينضرب على الشاشة من حجم كبير"""
    s.scale *= 1 + 1.4 * (1 - out_cubic(p))
    s.alpha *= clamp(p * 2.5)
    s.blur += (1 - p) * 6


@enter("slide")
def _e_slide(s, p):
    """يدخل من اليمين"""
    e = out_cubic(p)
    s.alpha *= clamp(p * 2)
    s.dx += (1 - e) * 220


@enter("slide-l")
def _e_slide_l(s, p):
    """يدخل من اليسار"""
    e = out_cubic(p)
    s.alpha *= clamp(p * 2)
    s.dx -= (1 - e) * 220


@enter("focus")
def _e_focus(s, p):
    """من ضبابي إلى واضح"""
    s.blur += (1 - out_cubic(p)) * 22
    s.alpha *= clamp(p * 1.6)
    s.scale *= 1.06 - 0.06 * out_cubic(p)


@enter("wipe")
def _e_wipe(s, p):
    """ينكشف من اليمين لليسار مثل اتجاه القراءة"""
    s.reveal = out_cubic(p)


@enter("words")
def _e_words(s, p):
    """كلمة كلمة"""
    s.words = p


@enter("draw")
def _e_draw(s, p):
    """للأشكال: ينرسم الخط قدامك"""
    s.draw = out_cubic(p)


@enter("type")
def _e_type(s, p):
    """آلة كاتبة: حرف حرف (يطول حسب طول النص)"""


@enter("decrypt")
def _e_decrypt(s, p):
    """فك تشفير: حروف عشوائية تثبت على الكلام الصح وحدة وحدة"""


@enter("write")
def _e_write(s, p):
    """كتابة باليد: كل سطر ينكتب من اليمين لليسار ورا الثاني"""
    s.write = p


@enter("dots")
def _e_dots(s, p):
    """النقاط تطيح: الكلام يظهر بدون نقاط، وبعدها تنزل النقاط في مكانها"""
    s.alpha *= clamp(p * 5)
    s.dots = p


@enter("spring")
def _e_spring(s, p):
    """نطّة مطاطية"""
    s.scale *= out_elastic(p) if p > 0 else 0.01
    s.alpha *= clamp(p * 4)


# ---------- fx (t = seconds since fully on screen, d = hold duration) ----------
@fx("pulse")
def _f_pulse(s, t, d):
    """نبض خفيف مستمر"""
    s.scale *= 1 + 0.025 * math.sin(t * 2 * math.pi / 1.2)


@fx("float")
def _f_float(s, t, d):
    """يطفو فوق وتحت بهدوء"""
    s.dy += 7 * math.sin(t * 2 * math.pi / 2.4)


@fx("beat")
def _f_beat(s, t, d):
    """ضربة تكبير وحدة أول ما يثبت"""
    if t < 0.35:
        s.scale *= 1 + 0.12 * math.sin(math.pi * t / 0.35)


@fx("shake")
def _f_shake(s, t, d):
    """اهتزاز قصير للتنبيه"""
    if t < 0.45:
        k = 1 - t / 0.45
        s.dx += 9 * k * math.sin(t * 90)
        s.rot += 2.0 * k * math.sin(t * 70)


@fx("shine")
def _f_shine(s, t, d):
    """لمعة تمر على النص مرة وحدة"""
    if t < 0.9:
        s.shine = t / 0.9


@fx("tilt")
def _f_tilt(s, t, d):
    """ميلان بسيط ثابت"""
    s.rot += -4.0


@fx("stretch")
def _f_stretch(s, t, d):
    """مطّ الكشيدة: كلمة عربية تمتد بالكشيدة وتبقى ممدودة"""
    s.kashida = out_cubic(clamp(t / 0.7)) if t > 0 else 0.0


@fx("marker")
def _f_marker(s, t, d):
    """قلم تحديد (هايلايتر) ينرسم خلف الكلمات المحددة في "mark\""""
    s.marker = out_cubic(clamp(t / 0.45)) if t > 0 else 0.0


@fx("glitch")
def _f_glitch(s, t, d):
    """تشويش رقمي: ألوان تنفصل وسطور تنقطع، دفعة أول ما يثبت وبعدها لمحات"""
    burst = clamp(1 - t / 0.4) if t >= 0 else 0
    blip = 0.6 if (t % 1.7) < 0.08 else 0
    s.glitch = max(burst, blip)


@fx("knockout")
def _f_knockout(s, t, d):
    """الفيديو يبان من داخل الحروف، وكل اللي حولها يغمق"""
    s.knockout = out_cubic(clamp(t / 0.5)) if t > 0 else 0.0


@fx("drift")
def _f_drift(s, t, d):
    """يكبر ببطء طول ما هو ظاهر"""
    s.scale *= 1 + 0.06 * clamp(t / max(d, 0.1))


# ---------- exit (p goes 0 -> 1) ----------
@exit_("none")
def _x_none(s, p):
    """يختفي مباشرة"""
    if p >= 1:
        s.alpha = 0


@exit_("fade")
def _x_fade(s, p):
    """يختفي بتلاشي"""
    s.alpha *= 1 - p


@exit_("sink")
def _x_sink(s, p):
    """ينزل لتحت ويختفي"""
    e = in_cubic(p)
    s.alpha *= 1 - p
    s.dy += e * 60


@exit_("lift")
def _x_lift(s, p):
    """يطلع لفوق ويختفي"""
    s.alpha *= 1 - p
    s.dy -= in_cubic(p) * 60


@exit_("shrink")
def _x_shrink(s, p):
    """يصغر ويختفي"""
    s.scale *= 1 - 0.6 * in_cubic(p)
    s.alpha *= 1 - p


@exit_("blur")
def _x_blur(s, p):
    """يتضبب ويختفي"""
    s.blur += p * 22
    s.alpha *= 1 - p


@exit_("wipe")
def _x_wipe(s, p):
    """ينمسح من اليمين"""
    s.reveal = 1 - out_cubic(p)


def evaluate(t, t0, t1, enter_name="fade", fx_names=(), exit_name="fade", tin=0.35, tout=0.3) -> State | None:
    """State at time t for an element shown from t0 to t1. None = not visible."""
    if t < t0 or t > t1:
        return None
    s = State()
    tin = min(tin, (t1 - t0) * 0.5)
    tout = min(tout, (t1 - t0) * 0.4)
    if t < t0 + tin and tin > 0:
        ENTER.get(enter_name, _e_fade)(s, (t - t0) / tin)
    else:
        for n in fx_names:
            if n in FX:
                FX[n](s, t - t0 - tin, t1 - t0 - tin - tout)
    if t > t1 - tout and tout > 0:
        EXIT.get(exit_name, _x_fade)(s, (t - (t1 - tout)) / tout)
    return s


def catalog() -> str:
    lines = []
    for title, reg in (("enter", ENTER), ("fx", FX), ("exit", EXIT)):
        lines.append(f"{title}: " + " · ".join(f"{k} ({(f.__doc__ or '').strip()})" for k, f in reg.items()))
    return "\n".join(lines)
