"""ffmpeg/ffprobe helpers, speech-to-text, and silence trimming."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

def _writable(d: Path) -> bool:
    try:
        d.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=d) as probe:  # a fresh unique file: never touches an existing one
            probe.write(b"\0")
            probe.flush()
        return True
    except OSError:
        return False


def _cache_dir() -> Path:
    # sandboxed assistants (Codex) may block ~/.cache: fall back to the temp folder so previews still work
    for d in (os.environ.get("MONTAJI_CACHE"), Path.home() / ".cache" / "montaji",
              Path(tempfile.gettempdir()) / "montaji-cache"):
        if d and _writable(Path(d)):
            return Path(d)
    return Path(tempfile.gettempdir()) / "montaji-cache"


CACHE = _cache_dir()


def run(cmd: list[str], quiet=True):
    r = subprocess.run(cmd, capture_output=quiet, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd[:6])}...\n{(r.stderr or '')[-1500:]}")
    return r


def probe(path: str) -> dict:
    r = run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path])
    d = json.loads(r.stdout)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    num, den = (int(x) for x in v.get("avg_frame_rate", "30/1").split("/"))
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    w, h = int(v["width"]), int(v["height"])
    if abs(rot) in (90, 270):
        w, h = h, w
    return {"w": w, "h": h, "fps": round(num / den, 3) if den else 30.0,
            "dur": float(d["format"]["duration"]),
            "audio": any(s["codec_type"] == "audio" for s in d["streams"])}


def file_hash(path: str) -> str:
    h = hashlib.sha1()
    p = Path(path)
    h.update(str(p.stat().st_size).encode())
    with open(p, "rb") as f:
        h.update(f.read(4 << 20))
    return h.hexdigest()[:16]


def extract_wav(src: str, dst: str, sr=16000):
    run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", dst])


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return x, sr


# ---------------- speech to text ----------------
def transcribe(wav: str, key: str, lang="ar", model="turbo", force=False) -> list[dict]:
    """Word-level transcript [{w, s, e}] (seconds, source timeline). Cached by file hash.
    Next to it a small file keeps how sure the model was about each sentence (see segment_stats)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / f"{key}-{lang}-{model}.json"
    if cf.exists() and not force:
        return json.loads(cf.read_text(encoding="utf-8"))
    import whisper  # heavy import only when needed
    m = whisper.load_model(model)
    res = m.transcribe(wav, language=lang, word_timestamps=True, fp16=False,
                       condition_on_previous_text=False, verbose=None)
    words, segs = [], []
    for seg in res["segments"]:
        segs.append({"s": round(seg["start"], 3), "e": round(seg["end"], 3), "text": seg["text"].strip(),
                     "lp": round(float(seg.get("avg_logprob", 0)), 3), "ns": round(float(seg.get("no_speech_prob", 0)), 3),
                     "cr": round(float(seg.get("compression_ratio", 0)), 3),
                     "words": [{"w": w["word"].strip(), "s": round(w["start"], 3), "e": round(w["end"], 3),
                                "p": round(float(w.get("probability", 1)), 3)} for w in seg.get("words", [])]})
        for w in seg.get("words", []):
            t = w["word"].strip()
            if t:
                words.append({"w": t, "s": round(w["start"], 3), "e": round(w["end"], 3)})
    cf.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    (CACHE / f"{key}-{lang}-{model}.segs.json").write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
    return words


def segment_stats(wav: str, key: str, lang="ar", model="turbo") -> list[dict]:
    """Per sentence: start, end, text, lp (average log-probability: lower = less sure), ns (chance it is not
    speech), cr (compression ratio: high = the same phrase looping). Listens again if the video was
    transcribed before this was kept."""
    sf = CACHE / f"{key}-{lang}-{model}.segs.json"
    if not sf.exists():
        transcribe(wav, key, lang, model, force=True)
    return json.loads(sf.read_text(encoding="utf-8"))


# ---------------- silence trimming ----------------
def _snap(env: np.ndarray, hop: float, t: float, radius=0.06) -> float:
    """Move a cut point to the quietest spot within +-radius."""
    i0 = max(int((t - radius) / hop), 0)
    i1 = min(int((t + radius) / hop) + 1, len(env))
    if i1 <= i0:
        return t
    return (i0 + int(np.argmin(env[i0:i1]))) * hop


def pause_threshold(db: np.ndarray) -> float:
    """Level (dB) under which a stretch counts as a pause. In a quiet room that is 30 dB under the loud speech.
    Street or crowd noise sits closer than that to the speech, so the threshold also has to rise above the noise
    floor (the quietest tenth of the recording), or no pause is ever found."""
    loud, floor = float(np.percentile(db, 90)), float(np.percentile(db, 10))
    thr = max(loud - 30, -50)
    thr = max(thr, floor + 4.0)
    return min(thr, loud - 12)


def keep_segments(words: list[dict], wav: str, dur: float, gap=0.35, pad_in=0.07, pad_out=0.12) -> list[tuple[float, float]]:
    """Spans to keep. Pauses are found from the audio level (speech-to-text
    timestamps stretch over pauses, so they are not trusted for this)."""
    x, sr = read_wav(wav)
    hop = 0.01
    n = int(hop * sr)
    m = len(x) // n
    db = 10 * np.log10(np.mean(x[: m * n].reshape(m, n) ** 2, axis=1) + 1e-10)
    db = np.convolve(db, np.ones(3) / 3, "same")
    thr = pause_threshold(db)
    quiet = db < thr
    segs, start, i = [], 0.0, 0
    while i < m:
        if quiet[i]:
            j = i
            while j < m and quiet[j]:
                j += 1
            a, b = i * hop, j * hop
            if b - a >= gap:
                cut_a, cut_b = a + pad_out, b - pad_in
                if a <= 0.01:          # leading silence
                    start = cut_b
                elif cut_b > cut_a:
                    segs.append((start, cut_a))
                    start = cut_b
            i = j
        else:
            i += 1
    segs.append((start, min(dur, m * hop)))
    if quiet[-1]:
        # trailing silence: end shortly after the last sound
        last = m - 1
        while last > 0 and quiet[last]:
            last -= 1
        segs[-1] = (segs[-1][0], min(dur, last * hop + pad_out))
    return [(round(a, 3), round(b, 3)) for a, b in segs if b - a > 0.15]


def grid(segs, fps: float):
    """Put cut points on whole frames so the video and the word times never drift apart."""
    out = []
    for a, b in segs:
        a, b = round(round(a * fps) / fps, 4), round(round(b * fps) / fps, 4)
        if b <= a:
            continue
        if out and a <= out[-1][1]:  # touching spans become one
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def remap(words: list[dict], segs: list[tuple[float, float]]) -> list[dict]:
    """Shift word times from the source timeline onto the trimmed timeline.
    A word stays only if some of it is inside a kept span."""
    out, acc, starts = [], 0.0, []
    for a, b in segs:
        starts.append((a, b, acc))
        acc += b - a
    for w in words:
        need = min(0.02, max(w["e"] - w["s"], 0) * 0.5)
        for a, b, base in starts:
            if min(w["e"], b) - max(w["s"], a) > need or (a <= w["s"] < b and w["e"] <= w["s"]):
                ns = base + max(w["s"], a) - a
                ne = base + min(w["e"], b) - a
                out.append(dict(w, s=round(ns, 3), e=round(max(ne, ns + 0.05), 3)))
                break
    return out


def cut_height(src_w: int, src_h: int, W: int, H: int) -> int:
    """How tall the cut file is kept. Normally the output height; a vertical video made into a wide one keeps
    enough height that its width still fills the wide frame (so a full-width crop stays sharp)."""
    if src_w and src_h and src_h > src_w and W > H:
        return int(min(src_h, -(-W * src_h // src_w))) // 2 * 2
    return H


def cut(src: str, segs: list[tuple[float, float]], dst: str, fps: float, max_h: int | None = None):
    """Render the kept spans into one file (high-quality intermediate)."""
    # read only the part of the source we need (a short from a long video), then select inside it
    t0 = max(0.0, segs[0][0] - 1.0)
    t1 = segs[-1][1] + 1.0
    seek = ["-ss", f"{t0:.4f}", "-to", f"{t1:.4f}"] if t0 > 2 else []
    if not seek:
        t0 = 0.0
    # half-open [a, b) so each span gives exactly its own frames (between() counts both ends)
    sel = "+".join(f"gte(t,{a - t0 - 1e-4:.4f})*lt(t,{b - t0 - 1e-4:.4f})" for a, b in segs)
    vf = f"select='{sel}',setpts=N/FRAME_RATE/TB"
    if max_h:  # no need to carry 4K through the pipeline for a 1080p reel
        vf += f",scale=-2:'min(ih,{max_h})':flags=lanczos"
    af = f"aselect='{sel}',asetpts=N/SR/TB"
    script = Path(dst).with_suffix(".filter.txt")
    script.write_text(f"[0:v]{vf}[v];[0:a]{af}[a]", encoding="utf-8")
    head = ["ffmpeg", "-y", "-v", "error", *seek, "-i", src, "-/filter_complex", str(script),
            "-map", "[v]", "-map", "[a]", "-r", str(fps)]
    tail = ["-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", dst]
    if _hw_ok():  # the Mac's own encoder: several times faster, and this file is only an intermediate
        h = max_h or 1920
        rate = int(min(150, max(40, h * h * 9 / 16 * fps * 0.6 / 1e6)))
        try:
            run(head + ["-c:v", "h264_videotoolbox", "-b:v", f"{rate}M", "-maxrate", f"{int(rate * 1.5)}M",
                        "-profile:v", "high"] + tail)
            return
        except Exception as e:
            print(f"note: fast encoder failed, using x264 ({e})", file=sys.stderr)
    run(head + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "12"] + tail)


def _hw_ok() -> bool:
    import platform
    if os.environ.get("MONTAJI_CUT_CODEC", "").lower() == "x264" or platform.system() != "Darwin":
        return False
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        return "h264_videotoolbox" in out
    except Exception:
        return False
