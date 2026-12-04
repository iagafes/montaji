"""Frame loop: decode -> camera moves -> layers -> encode."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import layers as L, media, screen

ROOT = Path(__file__).resolve().parent.parent


def fast_encoder() -> list[str]:
    """Hardware encoder for quick review copies when the machine has one."""
    try:
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except OSError:
        enc = ""
    for name, args in (("h264_videotoolbox", ["-b:v", "14M"]), ("h264_nvenc", ["-cq", "21", "-preset", "p4"]),
                       ("h264_qsv", ["-global_quality", "21"]), ("h264_amf", ["-quality", "speed", "-rc", "cqp", "-qp_i", "21", "-qp_p", "23"])):
        if f" {name} " in enc:
            return ["-c:v", name, *args]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19"]


def fit_mode(plan, proj, W, H) -> str:
    """"cover" fills the frame (crop); "blur" fits the whole video over a blurred copy.
    Auto: blur when the source shape is very different from the output (vertical -> YouTube)."""
    fit = plan.get("fit", "auto")
    if fit != "auto":
        return fit
    sw, sh = proj.get("source_size", [W, H])
    a_src, a_out = sw / sh, W / H
    return "blur" if max(a_src, a_out) / min(a_src, a_out) > 1.6 else "cover"


def load_theme(name: str) -> dict:
    """A theme file path, a theme the creator made (~/.montaji/themes) or a built-in one."""
    from .profile import THEMES
    p = Path(name).expanduser()
    if not p.is_file():
        p = THEMES / f"{name}.json"
    if not p.is_file():
        p = ROOT / "themes" / f"{name}.json"
    if not p.is_file():
        raise ValueError(f"no theme named «{name}» (see `montaji themes`)")
    return json.loads(p.read_text(encoding="utf-8"))


def render(work: Path, final=False, start=None, end=None, out=None) -> Path:
    from .edit import stamp
    st = stamp(work)  # what this render is made from (for the review page)
    proj = json.loads((work / "project.json").read_text(encoding="utf-8"))
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    words = json.loads((work / "words.json").read_text(encoding="utf-8"))
    theme = load_theme(plan.get("theme", "midnight"))
    from . import profile
    plan, theme = profile.apply(plan, theme, log=lambda m: print(m, file=sys.stderr))
    W, H = plan.get("size", proj["size"])
    fps = proj["fps"]
    src = str(work / proj["cut"])
    layers, cam, explicit = L.build(plan, theme, words, W, H)
    if plan.get("guard", True):
        from . import guard
        guard.run(layers, guard.Probe(src, W, H, plan.get("focus_y", 0.5), fit_mode(plan, proj, W, H), plan.get("focus_x", 0.5)), W, H, explicit,
                  log=lambda m: print(m, file=sys.stderr))

    grade = plan.get("grade", theme.get("video", {}).get("grade", ""))
    fy = plan.get("focus_y", 0.5)
    fxx = plan.get("focus_x", 0.5)  # where to crop sideways (a wide video made into a reel)
    fit = fit_mode(plan, proj, W, H)
    if fit == "blur":  # e.g. a vertical phone video inside a YouTube frame: sharp video over a blurred copy
        vf = (f"split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
              f"scale={W // 8}:{H // 8},gblur=sigma=6,scale={W}:{H},eq=brightness=-0.08:saturation=0.9[bg];"
              f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2")
    else:
        vf = (f"scale={W}:{H}:force_original_aspect_ratio=increase,"
              f"crop={W}:{H}:(in_w-{W})*{fxx}:(in_h-{H})*{fy}")
    az = plan.get("autozoom")
    ztrack = None
    if az:  # the main video is a screen recording: follow the activity
        cfg = az if isinstance(az, dict) else {}
        ztrack = screen.track(src, zmax=float(cfg.get("max", 2.2)))
        info = media.probe(src)
        sw, sh = info["w"], info["h"]
        k = min(1.0, 2560 / max(sw, sh))  # full detail for zooming in, but not huge frames
        DW, DH = int(sw * k) // 2 * 2, int(sh * k) // 2 * 2
        vf = f"scale={DW}:{DH}"
    else:
        DW, DH = W, H
    if grade:
        vf += "," + grade
    ss = ["-ss", str(start)] if start is not None else []
    to = ["-t", str(end - (start or 0))] if end is not None else []
    dec = subprocess.Popen(["ffmpeg", "-v", "error", *ss, "-i", src, *to, "-vf", vf, "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    part = start is not None or end is not None
    out = Path(out) if out else work / ("preview.mp4" if part else "final.mp4" if final else "review.mp4")
    if final:
        venc = ["-c:v", "libx264", "-preset", "medium", "-crf", str(plan.get("crf", 15)), "-profile:v", "high"]
    else:
        venc = fast_encoder()
    af = plan.get("audio", "highpass=f=70,loudnorm=I=-14:TP=-1.2:LRA=9")
    has_audio = media.probe(src).get("audio", True)
    sfx_cfg = plan.get("sfx", {"on": True})
    if sfx_cfg is False or (isinstance(sfx_cfg, dict) and not sfx_cfg.get("on", True)):
        sfx_in, amap = [], ["-map", "1:a?", "-af", af]
    else:
        from . import sfx
        vol = float(sfx_cfg.get("volume", 0.45)) if isinstance(sfx_cfg, dict) else 0.45
        events = [e for e in sfx.auto_events(layers, cam) if e[1] not in plan.get("_banned_sounds", [])]
        track = work / "sfx.wav"
        sfx.write_wav(track, sfx.mix(events, proj.get("duration", 60) + 1, vol))
        print(f"sfx: {len(events)} sounds", file=sys.stderr)
        sfx_in = [*ss, "-i", str(track)]
        amap = ["-map", "2:a"] if not has_audio else ["-filter_complex", f"[1:a]{af}[v];[v][2:a]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.89:level=false[a]",
                "-map", "[a]"]
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(fps), "-i", "-", *ss, "-i", src, *to, *sfx_in, "-map", "0:v", *amap,
                            *venc, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                            "-movflags", "+faststart", "-shortest", str(out)], stdin=subprocess.PIPE)
    n, fsize, t_start = 0, DW * DH * 3, time.time()
    t_off = start or 0.0
    while True:
        buf = dec.stdout.read(fsize)
        if len(buf) < fsize:
            break
        frame = np.frombuffer(bytearray(buf), np.uint8).reshape(DH, DW, 3)
        t = t_off + n / fps
        if ztrack is not None:
            frame = screen.compose(frame, *screen.at(ztrack, t), W, H, plan.get("fit", "auto"))
        frame = L.camera(frame, t, cam) if cam else frame
        for lay in layers:
            if lay.t0 - 0.05 <= t <= lay.t1 + 0.05:
                lay.draw(frame, t)
        enc.stdin.write(frame.tobytes())
        n += 1
        if n % int(fps * 5) == 0:
            sys.stderr.write(f"\r  {t:5.1f}s  ({n / (time.time() - t_start):.0f} fps)")
    enc.stdin.close()
    enc.wait()
    dec.wait()
    sys.stderr.write(f"\r  done: {n} frames in {time.time() - t_start:.0f}s\n")
    if enc.returncode != 0:
        raise RuntimeError("encode failed")
    if not part:
        out.with_suffix(".stamp").write_text(st)
    return out


def sheet(video: Path, times: list[float], out: Path, cols=4, w=270):
    """One contact-sheet image so a review costs one picture, not many."""
    tiles = []
    for t in times:
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                            "-vf", f"scale={w}:-2", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
        img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None
        if img is None:
            continue
        cv2.rectangle(img, (0, 0), (92, 30), (0, 0, 0), -1)
        cv2.putText(img, f"{t:5.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    if not tiles:
        raise RuntimeError("no frames for sheet")
    h = tiles[0].shape[0]
    tiles = [cv2.resize(t, (w, h)) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return out
