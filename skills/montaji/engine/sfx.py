"""Original sound effects, synthesised in code (no sample files, no licences).

Each sound is a function (rng, pitch) -> mono float32 at SR. `auto_events`
maps moves to sounds so every element gets a fitting sound without the plan
having to say so; `mix` builds one stereo track for the whole reel.
"""
from __future__ import annotations

import math
import wave

import numpy as np

SR = 48000


def _t(dur):
    return np.arange(int(dur * SR)) / SR


def _env(n, attack, release, curve=3.0):
    a = max(1, int(attack * SR))
    e = np.ones(n)
    e[:a] = np.linspace(0, 1, a) ** 2
    r = np.linspace(1, 0, n - a) ** curve
    e[a:] = r
    return e


def _bandnoise(rng, n, lo, hi):
    """Noise band-limited between lo..hi Hz (frequency-domain mask)."""
    x = rng.standard_normal(n)
    f = np.fft.rfft(x)
    fr = np.fft.rfftfreq(n, 1 / SR)
    lo, hi = np.broadcast_to(lo, ()), np.broadcast_to(hi, ())
    m = np.clip((fr - lo) / (lo * 0.3 + 1), 0, 1) * np.clip((hi - fr) / (hi * 0.3 + 1), 0, 1)
    return np.fft.irfft(f * m, n)


def _sweep_noise(rng, dur, f0, f1, q=0.35):
    """Noise whose centre frequency glides f0 -> f1 (made in overlapping slices)."""
    n = int(dur * SR)
    out = np.zeros(n)
    hop = 1024
    win = np.hanning(hop * 2)
    src = rng.standard_normal(n + hop * 2)
    for i in range(0, n, hop):
        p = i / max(n - 1, 1)
        fc = f0 * (f1 / f0) ** p
        seg = src[i:i + hop * 2]
        f = np.fft.rfft(seg * win)
        fr = np.fft.rfftfreq(len(seg), 1 / SR)
        m = np.exp(-((np.log(fr + 1) - math.log(fc)) ** 2) / (2 * q ** 2))
        y = np.fft.irfft(f * m, len(seg))
        j = min(n, i + hop * 2)
        out[i:j] += y[: j - i]
    return out / (np.max(np.abs(out)) + 1e-9)


def _norm(x, peak=0.9):
    return (x / (np.max(np.abs(x)) + 1e-9) * peak).astype(np.float32)


# ---------------- the sounds ----------------
def whoosh(rng, pitch=1.0, dur=0.42):
    """هبّة هوا للدخول والحركة"""
    x = _sweep_noise(rng, dur, 300 * pitch, 2600 * pitch)
    n = len(x)
    e = np.sin(np.linspace(0, math.pi, n)) ** 1.6
    return _norm(x * e, 0.7)


def swish(rng, pitch=1.0, dur=0.26):
    """هبّة قصيرة للخروج"""
    x = _sweep_noise(rng, dur, 2400 * pitch, 500 * pitch, q=0.4)
    e = _env(len(x), 0.05, 0.2, 2)
    return _norm(x * e, 0.55)


def pop(rng, pitch=1.0):
    """نقرة دائرية خفيفة"""
    t = _t(0.11)
    f = 620 * pitch * np.exp(-t * 28) + 180 * pitch
    s = np.sin(2 * math.pi * np.cumsum(f) / SR)
    click = _bandnoise(rng, len(t), 2000, 9000) * np.exp(-t * 400) * 0.3
    return _norm((s + click) * _env(len(t), 0.002, 0.1, 2.5), 0.8)


def boom(rng, pitch=1.0):
    """ضربة قوية للعناوين الكبيرة"""
    t = _t(0.9)
    f = 95 * pitch * np.exp(-t * 6) + 42 * pitch
    body = np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-t * 4.2)
    body = np.tanh(body * 2.2)
    hit = _bandnoise(rng, len(t), 120, 3500) * np.exp(-t * 38) * 0.8
    air = _bandnoise(rng, len(t), 3000, 12000) * np.exp(-t * 14) * 0.12
    return _norm(body + hit + air, 0.95)


def tick(rng, pitch=1.0):
    """تكة صغيرة للعدّاد"""
    t = _t(0.03)
    s = np.sin(2 * math.pi * 2400 * pitch * t) * np.exp(-t * 260)
    s += _bandnoise(rng, len(t), 3000, 10000) * np.exp(-t * 500) * 0.4
    return _norm(s, 0.5)


def ding(rng, pitch=1.0):
    """جرس صافي للنهاية والصح"""
    t = _t(1.1)
    s = sum(a * np.sin(2 * math.pi * f * pitch * t) * np.exp(-t * d)
            for f, a, d in ((1320, 1.0, 4.5), (2640, 0.35, 7), (3960, 0.15, 10), (1980, 0.2, 6)))
    return _norm(s * _env(len(t), 0.003, 1.0, 1.0), 0.6)


def sparkle(rng, pitch=1.0):
    """لمعة رنّانة"""
    t = _t(0.7)
    out = np.zeros(len(t))
    for k in range(7):
        st = int(k * 0.045 * SR)
        f = (2200 + 380 * k + rng.uniform(-60, 60)) * pitch
        tt = t[: len(t) - st]
        att = np.clip(tt / 0.004, 0, 1)
        out[st:] += np.sin(2 * math.pi * f * tt) * np.exp(-tt * 9) * att * (0.9 ** k)
    return _norm(out, 0.45)


def scribble(rng, pitch=1.0, dur=0.6):
    """خربشة قلم وقت رسم الشكل"""
    n = int(dur * SR)
    x = _bandnoise(rng, n, 1800 * pitch, 7000 * pitch)
    t = np.arange(n) / SR
    strokes = 0.55 + 0.45 * np.sin(2 * math.pi * 7 * t + rng.uniform(0, 6)) ** 2
    return _norm(x * strokes * _env(n, 0.02, 0.6, 1.2), 0.32)


def zap(rng, pitch=1.0):
    """وميض كهربائي للفلاش"""
    t = _t(0.25)
    f = 3200 * pitch * np.exp(-t * 18) + 300
    s = np.sign(np.sin(2 * math.pi * np.cumsum(f) / SR)) * 0.4 + _bandnoise(rng, len(t), 2000, 12000)
    return _norm(s * np.exp(-t * 16), 0.45)


def glitch(rng, pitch=1.0):
    """تقطيع رقمي قصير للانتقال المشوّش"""
    n = int(SR * 0.22)
    x = np.zeros(n, np.float32)
    i = 0
    while i < n:
        L = int(rng.integers(int(SR * 0.008), int(SR * 0.03)))
        f = float(rng.uniform(300, 2400)) * pitch
        seg = np.sign(np.sin(2 * np.pi * f * np.arange(min(L, n - i)) / SR)) * float(rng.uniform(0.2, 0.7))
        if rng.random() < 0.35:
            seg = rng.uniform(-0.6, 0.6, len(seg))
        x[i:i + len(seg)] = seg
        i += L + int(rng.integers(0, int(SR * 0.012)))
    return _norm(x * _env(n, 0.002, 0.05), 0.7)


def rumble(rng, pitch=1.0, dur=0.6):
    """هزّة منخفضة للاهتزاز"""
    n = int(dur * SR)
    x = _bandnoise(rng, n, 30, 180 * pitch)
    return _norm(x * _env(n, 0.03, 0.5, 1.5), 0.75)


def riser(rng, pitch=1.0, dur=0.9):
    """صوت يتصاعد قبل لحظة مهمة"""
    t = _t(dur)
    f = 180 * pitch * (8 ** (t / dur))
    tone = np.sin(2 * math.pi * np.cumsum(f) / SR) * 0.35
    air = _sweep_noise(rng, dur, 400 * pitch, 6000 * pitch) * 0.6
    return _norm((tone + air) * (t / dur) ** 2.2, 0.6)


def _edges(f, fi=0.0015, fo=0.025):
    """Soft start/end on every sound so nothing clicks."""
    def g(rng, pitch=1.0):
        x = f(rng, pitch).astype(np.float32)
        a, b = min(len(x) // 4, int(fi * SR)), min(len(x) // 3, int(fo * SR))
        if a > 1:
            x[:a] *= np.linspace(0, 1, a)
        if b > 1:
            x[-b:] *= np.linspace(1, 0, b) ** 2
        return x
    g.__name__, g.__doc__ = f.__name__, f.__doc__
    return g


SOUNDS = {f.__name__: _edges(f, fo=0.08 if f is riser else 0.025)
          for f in (whoosh, swish, pop, boom, tick, ding, sparkle, scribble, zap, rumble, riser, glitch)}

# move -> (sound, volume, where) ; where: "start" | "peak" (just before the move lands)
ENTER_SFX = {"slam": ("boom", 0.75, "peak"), "pop": ("pop", 0.55, "start"), "spring": ("pop", 0.55, "start"),
             "rise": ("whoosh", 0.35, "peak"), "drop": ("whoosh", 0.35, "peak"), "slide": ("whoosh", 0.4, "peak"),
             "slide-l": ("whoosh", 0.4, "peak"), "wipe": ("swish", 0.35, "start"), "focus": ("whoosh", 0.22, "peak"),
             "draw": ("scribble", 0.6, "start"), "words": ("tick", 0.25, "words")}
FX_SFX = {"beat": ("pop", 0.35), "shine": ("sparkle", 0.4), "shake": ("rumble", 0.45)}
EXIT_SFX = {"sink": ("swish", 0.22), "lift": ("swish", 0.22), "shrink": ("swish", 0.18), "blur": ("swish", 0.15),
            "wipe": ("swish", 0.25)}
CAM_SFX = {"zoom": ("whoosh", 0.3), "flash": ("zap", 0.4), "shake": ("rumble", 0.5), "push": None,
           "snap": ("whoosh", 0.38), "whip": ("whoosh", 0.5), "tilt": ("swish", 0.22), "dolly": ("riser", 0.3),
           "orbit": ("whoosh", 0.3), "crane": ("riser", 0.22),
           "burst": ("whoosh", 0.26), "glitch": ("glitch", 0.3), "slices": ("swish", 0.26), "leak": None, "dip": None,
           "punch": None}  # handheld, kenburns, rack, parallax: quiet
SHAPE_DING = {"check", "star"}
TRANS_SFX = {"slide": ("whoosh", 0.3), "push-up": ("whoosh", 0.3), "zoom": ("whoosh", 0.28), "wipe": ("swish", 0.3)}


def auto_events(layers, cam) -> list[tuple[float, str, float]]:
    """(time, sound, volume) for every element, from its moves. Items can set
    "sfx": "none" | "<sound>" | {"name":..., "vol":...}; set on the layer as .sfx."""
    from . import layers as L
    ev = []
    for l in layers:
        if isinstance(l, L.Captions):
            continue
        own = getattr(l, "sfx", None)
        if own == "none":
            continue
        if own:
            name, vol = (own, 0.5) if isinstance(own, str) else (own.get("name"), own.get("vol", 0.5))
            ev.append((l.t0, name, vol))
            continue
        if isinstance(l, L.BRollLayer):
            edges = [(l.trans_in, l.t0, l.tin)]
            if l.t1 - l.tout > l.t0 + 0.4:  # the exit sound only when it is not on top of the entrance
                edges.append((l.trans_out, l.t1 - l.tout, l.tout))
            for tr, at, length in edges:
                snd = TRANS_SFX.get(tr)
                if snd and length > 0:
                    ev.append((at - (0.12 if snd[0] == "whoosh" else 0), *snd))
            continue
        if isinstance(l, L.NumberLayer):
            n = int(min(18, max(6, l.count * 12)))
            for k in range(n):
                p = 1 - (1 - k / n) ** 2  # ticks slow down like the counter
                ev.append((l.t0 + p * l.count, "tick", 0.3))
            ev.append((l.t0 + l.count, "ding", 0.35))
            continue
        e = ENTER_SFX.get(l.enter)
        if e:
            name, vol, where = e
            if where == "peak":
                ev.append((l.t0 + l.tin * 0.75 - (0.25 if name == "whoosh" else 0.0), name, vol))
            elif where == "words" and isinstance(l, L.TextLayer):
                nw = max(1, len(l.ts.words))
                for k in range(nw):
                    ev.append((l.t0 + l.tin * k / nw, name, vol))
            else:
                ev.append((l.t0, name, vol))
        for f in l.fx:
            if f in FX_SFX:
                ev.append((l.t0 + l.tin, *FX_SFX[f]))
        if isinstance(l, L.ShapeLayer) and l.name in SHAPE_DING:
            ev.append((l.t0 + l.tin, "ding", 0.3))
        x = EXIT_SFX.get(l.exit)
        if x and l.t1 - l.t0 > 0.6:
            ev.append((l.t1 - l.tout, *x))
    for c in cam:
        s = CAM_SFX.get(c["kind"])
        if s and c.get("sfx") != "none":
            ev.append((c["t0"] - (0.12 if s[0] == "whoosh" else 0), *s))
    return sorted(ev)


def mix(events, duration: float, volume=1.0, seed=7) -> np.ndarray:
    """Stereo float32 track; sounds are slightly varied and panned so repeats feel alive."""
    rng = np.random.default_rng(seed)
    n = int(duration * SR) + SR
    out = np.zeros((n, 2), np.float32)
    cache = {}
    last = {}
    for t, name, vol in events:
        if name not in SOUNDS:
            continue
        if name in last and t - last[name] < (0.045 if name == "tick" else 0.12):
            continue  # do not stack the same sound on itself
        last[name] = t
        var = int(rng.integers(0, 3))
        key = (name, var)
        if key not in cache:
            cache[key] = SOUNDS[name](np.random.default_rng(sum(map(ord, name)) * 7 + var), 1.0 + (var - 1) * 0.04)
        s = cache[key] * vol * volume
        i = int(max(t, 0) * SR)
        j = min(n, i + len(s))
        if j <= i:
            continue
        pan = 0.5 + rng.uniform(-0.12, 0.12)
        out[i:j, 0] += s[: j - i] * math.sqrt(1 - pan)
        out[i:j, 1] += s[: j - i] * math.sqrt(pan)
    peak = np.max(np.abs(out))
    if peak > 0.98:
        out *= 0.98 / peak
    return out[: int(duration * SR)]


def write_wav(path, stereo: np.ndarray):
    x = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.tobytes())


def catalog() -> str:
    return " · ".join(f"{k} ({(f.__doc__ or '').strip()})" for k, f in SOUNDS.items())
