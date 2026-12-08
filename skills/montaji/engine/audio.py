"""The sound of the video: the voice cleaned and levelled, the sound effects, and an optional music bed that
ducks (goes quieter) under the voice. Everything is ffmpeg's own filters: nothing to download.

Plan keys:
  "voice": {"clean": "light" | "strong" | "off", "compress": true}   (default: light cleaning, gentle compression)
  "music": "song.mp3"  or  {"src": "song.mp3", "volume": 0.18, "duck": true, "from": 0, "fade": 1.5}
  "audio": "<ffmpeg filter chain>"  replaces the whole voice chain (advanced)
Music is the creator's own file (something they have the right to use); montaji ships no songs.
"""
from __future__ import annotations

from pathlib import Path

CLEAN = {
    "off": "",
    # FFT noise reduction that follows the room noise (tn=1); light keeps the voice natural
    "light": "afftdn=nr=10:nf=-50:tn=1",
    "strong": "afftdn=nr=24:nf=-38:tn=1,agate=threshold=0.012:ratio=2:attack=5:release=250",
}
LEVEL = "loudnorm=I=-14:TP=-1.2:LRA=9"


def voice_chain(plan: dict) -> str:
    if plan.get("audio"):
        return plan["audio"]
    v = plan.get("voice") or {}
    if not isinstance(v, dict):
        v = {"clean": str(v)}
    try:
        from . import profile
        dflt = profile.load().get("voice_clean", "light")
    except Exception:
        dflt = "light"
    clean = CLEAN.get(str(v.get("clean", dflt)), CLEAN["light"])
    parts = ["highpass=f=70"]
    if clean:
        parts.append(clean)
    if v.get("compress", True):  # evens out loud and soft words a little, then a touch of presence
        parts += ["acompressor=threshold=0.089:ratio=2.5:attack=12:release=180:makeup=1.6",
                  "equalizer=f=3200:t=q:w=1.1:g=1.5"]
    parts.append(LEVEL)
    return ",".join(parts)


def has_audio(path) -> bool:
    import subprocess
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True)
    return r.returncode == 0 and bool(r.stdout.strip())


def music_cfg(plan: dict, work: Path | None = None) -> dict | None:
    m = plan.get("music")
    if not m:
        return None
    if isinstance(m, str):
        m = {"src": m}
    src = Path(str(m.get("src", ""))).expanduser()
    if not src.is_absolute() and work is not None:
        src = Path(work) / src
    if not src.is_file():
        raise FileNotFoundError(f"music: file not found: {m.get('src')}")
    if not has_audio(src):
        raise FileNotFoundError(f"music: no readable audio in {src.name}")
    return {"src": src, "volume": float(m.get("volume", 0.18)), "duck": m.get("duck", True) is not False,
            "from": float(m.get("from", 0)), "fade": float(m.get("fade", 1.5))}


def graph(plan: dict, has_voice: bool, sfx_track: Path | None, start: float, total: float, work: Path | None = None,
          log=print, video_len: float | None = None) -> tuple[list[str], list[str]]:
    """ffmpeg inputs to add after the video (input 0) and the source (input 1), and the -map / -filter_complex
    for the audio. Returns (extra_inputs, audio_args)."""
    ins, labels, fc = [], [], []
    vlabel = "[voice]"
    k = 2
    if has_voice:
        fc.append(f"[1:a]{voice_chain(plan)},aformat=sample_rates=48000:channel_layouts=stereo[voice]")
    if sfx_track is not None:
        ins += ["-ss", f"{start:.3f}", "-i", str(sfx_track)]
        labels.append(f"[{k}:a]")
        k += 1
    mus = None
    try:
        mus = music_cfg(plan, work)
    except FileNotFoundError as e:
        log(str(e))
    if mus:
        ins += ["-stream_loop", "-1", "-ss", f"{mus['from'] + start:.3f}", "-i", str(mus["src"])]
        full = float(video_len if video_len is not None else start + total)  # the whole edited video
        fade = max(0.0, min(mus["fade"], full / 2))  # a short video: each fade gets at most half of it
        chain = f"[{k}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={mus['volume']:.3f}"
        if fade and start < fade:  # a preview from the middle hears the same fades as the whole video
            chain += (f",afade=t=in:st=0:d={fade:.3f}" if start <= 0 else
                      f",volume='min(1,(t+{start:.6f})/{fade:.6f})':eval=frame")
        out_at = full - fade - start  # where the fade-out begins, in this render's own time
        if fade and out_at < total:
            if out_at >= 0:
                chain += f",afade=t=out:st={out_at:.3f}:d={fade:.3f}"
            else:  # the render starts inside the fade-out
                chain += f",volume='max(0,({full:.3f}-{start:.3f}-t)/{fade:.3f})':eval=frame"
        k += 1
        if mus["duck"] and has_voice:  # the music steps back whenever the voice speaks
            fc.append("[voice]asplit=2[vmix][vkey]")
            vlabel = "[vmix]"
            fc.append(chain + "[mraw]")
            fc.append("[mraw][vkey]sidechaincompress=threshold=0.025:ratio=9:attack=25:release=420:makeup=1[music]")
        else:
            fc.append(chain + "[music]")
        labels.append("[music]")
        log(f"music: {mus['src'].name} at {mus['volume']:.2f}{' (ducks under the voice)' if mus['duck'] else ''}")
    mix_in = ([vlabel] if has_voice else []) + labels
    if not mix_in:
        return ins, ["-an"]
    if len(mix_in) == 1 and has_voice:
        fc.append(f"{vlabel}alimiter=limit=0.89:level=false[a]")
    else:
        fc.append(f"{''.join(mix_in)}amix=inputs={len(mix_in)}:normalize=0:duration=first,alimiter=limit=0.89:level=false[a]")
    return ins, ["-filter_complex", ";".join(fc), "-map", "[a]"]
