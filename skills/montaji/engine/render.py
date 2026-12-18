"""Frame loop: decode -> camera moves -> layers -> encode."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import layers as L, media, screen

ROOT = Path(__file__).resolve().parent.parent


_FAST = None


def fast_encoder() -> list[str]:
    """Hardware encoder for quick review copies when the machine has one and it really opens here
    (a sandbox, e.g. an assistant's, can list it but refuse it: then the normal encoder)."""
    global _FAST
    if _FAST is not None:
        return _FAST
    try:
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except OSError:
        enc = ""
    _FAST = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19"]
    for name, args in (("h264_videotoolbox", ["-b:v", "14M"]), ("h264_nvenc", ["-cq", "21", "-preset", "p4"]),
                       ("h264_qsv", ["-global_quality", "21"]), ("h264_amf", ["-quality", "speed", "-rc", "cqp", "-qp_i", "21", "-qp_p", "23"])):
        if f" {name} " not in enc:
            continue
        try:
            ok = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:r=30:d=0.1",
                                 "-c:v", name, *args, "-pix_fmt", "yuv420p", "-f", "null", "-"],
                                capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        if ok:
            _FAST = ["-c:v", name, *args]
            break
    return _FAST


def _cut_width(proj, W, H) -> float:
    """How wide the cut file really is (older projects kept only the output height)."""
    sw, sh = proj.get("source_size", [W, H])
    cut = Path(proj.get("_dir", ".")) / proj.get("cut", "cut.mov")
    if proj.get("_dir") and cut.exists():
        try:
            return float(media.probe(str(cut))["w"])
        except Exception:
            pass
    return sw * min(1.0, H / max(sh, 1))


def fit_mode(plan, proj, W, H) -> str:
    """"cover" fills the frame (crop); "blur" fits the whole video over a blurred copy.
    Auto: a vertical video in a wide frame becomes a full-width crop on the face when the video is sharp enough
    for it (e.g. 4K from a phone); otherwise (and for other big shape changes) the whole video over a blurred copy."""
    fit = plan.get("fit", "auto")
    if fit != "auto":
        return fit
    sw, sh = proj.get("source_size", [W, H])
    a_src, a_out = sw / sh, W / H
    if max(a_src, a_out) / min(a_src, a_out) <= 1.6:
        return "cover"
    if sh > sw and W > H and _cut_width(proj, W, H) >= 0.8 * W:
        return "cover"
    return "blur"


def focus_y(plan, proj, W, H) -> float:
    """Where the crop sits up/down. A vertical video cropped to a wide frame keeps the face (the top part)."""
    if "focus_y" in plan:
        return float(plan["focus_y"])
    sw, sh = proj.get("source_size", [W, H])
    if sh > sw and W > H and fit_mode(plan, proj, W, H) == "cover":
        return 0.18
    return 0.5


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


def _web_fits(lay) -> bool:
    """The guard placed this title by the classic drawing: the browser's must stay inside it on every frame.
    Each frame's visible edges (faint shadow left out), measured from the title's anchor, are compared with
    the classic drawing at the same moment (same move, same scale and turn, same counter text)."""
    import math
    import numpy as np
    frames, info, ox, oy, fps, t_off, m0 = lay.web
    cx0, cy0, cx1, cy1 = info["crop"]
    bx, by = ox - (cx1 - cx0) / 2, oy - (cy1 - cy0) / 2  # crop pixel -> offset from the anchor
    keep = (lay.ts, lay.sp, lay.off, lay.mark_sp)
    sizes = {}

    def classic_box(label):  # the classic sprite's visible box around its centre
        if label not in sizes:
            if label is not None:
                lay._build(label)
            vis = lay.sp.a > 60 / 255
            if lay.sp.glass is not None:  # the blurred video behind a glass box counts too
                vis = vis | (np.asarray(lay.sp.glass) > 60 / 255)
            ys, xs = np.nonzero(vis)
            sizes[label] = None if len(xs) == 0 else (xs.min() - lay.sp.w / 2, ys.min() - lay.sp.h / 2,
                                                       xs.max() + 1 - lay.sp.w / 2, ys.max() + 1 - lay.sp.h / 2)
        return sizes[label]
    try:
        for k in range(len(frames)):
            a = np.asarray(frames[k])[..., 3] > 60
            if info.get("glass") is not None:
                a = a | (np.asarray(info["glass"][k]) > 60)
            ys, xs = np.nonzero(a)
            if len(xs) == 0:
                continue
            t = t_off + (m0 + k) / fps
            s = lay.state(t)
            if s is None or s.alpha <= 0.02:
                continue
            c = classic_box(lay.label_at(t - lay.t0) if hasattr(lay, "label_at") else None)
            if c is None:
                continue
            ang = math.radians(lay.rot + s.rot)
            co, si = math.cos(ang), math.sin(ang)
            pts = [((x * co + y * si) * s.scale, (-x * si + y * co) * s.scale) for x in (c[0], c[2]) for y in (c[1], c[3])]
            qx0, qx1 = min(p[0] for p in pts) + s.dx, max(p[0] for p in pts) + s.dx
            qy0, qy1 = min(p[1] for p in pts) + s.dy, max(p[1] for p in pts) + s.dy
            tol = 0.04 * max(qx1 - qx0, qy1 - qy0) + 8
            wx0, wx1, wy0, wy1 = xs.min() + bx, xs.max() + 1 + bx, ys.min() + by, ys.max() + 1 + by
            if wx0 < qx0 - tol or wx1 > qx1 + tol or wy0 < qy0 - tol or wy1 > qy1 + tol:
                return False
        return True
    finally:
        lay.ts, lay.sp, lay.off, lay.mark_sp = keep


def web_text(layers, plan, fps, t_off=0.0, t_end=None):
    """Titles, tags, notes and numbers drawn by the browser (same style and move names, finer motion:
    real light on shine, motion blur, word by word, real glass). Python draws them if there is no browser."""
    from . import profile, web
    mode = plan.get("renderer") or profile.load().get("renderer", "auto")
    if mode == "classic":
        return
    if not web.find_chrome():
        if mode == "web":
            print("web: no Chrome / Edge / Chromium here: titles drawn the classic way", file=sys.stderr)
        return
    from concurrent.futures import ThreadPoolExecutor
    # a counter a shape follows stays classic with its shape: both use the counter's size on every frame
    linked = {id(l.target) for l in layers if isinstance(l, L.ShapeLayer) and isinstance(l.target, L.NumberLayer)}
    texts = [l for l in layers if isinstance(l, (L.TextLayer, L.ShapeLayer)) and id(l) not in linked
             and l.t1 >= t_off and (t_end is None or l.t0 <= t_end)]
    t_start, n = time.time(), 0

    def one(lay):
        why = None
        try:
            lay.use_web(fps, t_off=t_off)
            if not isinstance(lay, L.TextLayer) or _web_fits(lay):  # a shape is the same size by construction
                return True
            why = "bigger than the space the guard kept for it"
        except Exception as e:  # one bad title never stops the video: it is drawn the classic way
            why = str(e).splitlines()[-1][:120] if str(e) else type(e).__name__
        lay.web = None
        print(f"web: «{getattr(lay, 'text', None) or getattr(lay, 'name', '')}» drawn the classic way ({why})", file=sys.stderr)
        return False

    caps = [l for l in layers if isinstance(l, L.Captions)]
    workers = max(1, min(4, (os.cpu_count() or 2)))
    try:  # the browser waits for each picture, so a few side by side are much faster
        if texts:
            with ThreadPoolExecutor(max_workers=min(workers, len(texts))) as ex:
                n = sum(ex.map(one, texts))
        for cap in caps:
            n_cap = cap.use_web(fps, t_off=t_off, t_end=t_end, workers=workers)
            if n_cap:
                print(f"web: {n_cap} caption pieces drawn by the browser", file=sys.stderr)
    finally:
        web.close_all()
    if n:
        print(f"web: {n} titles and shapes drawn by the browser (all browser drawing took {time.time() - t_start:.0f}s)", file=sys.stderr)


def _over_person(frame, person, mask):
    """Lay the person (from before the behind-elements were drawn) back over the frame."""
    ys, xs = np.nonzero(mask > 0.02)
    if len(xs) == 0:
        return frame
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    a = mask[y0:y1, x0:x1, None]
    f = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (f + (person[y0:y1, x0:x1].astype(np.float32) - f) * a + 0.5).astype(np.uint8)
    return frame


def _matte_for(work, proj, plan, layers, cam, W, H, vf, pfx=()):
    """The person cut-out, only when something needs it (an element "behind" the person or a depth camera move).
    Returns (matte or None, time spans that need a mask). Without a cut-out, behind-elements are omitted (they would
    cover the face) and depth moves use their fallbacks; rack is omitted."""
    spans = [(l.t0 - 0.05, l.t1 + 0.05) for l in layers if l.behind]
    spans += [(c["t0"], c["t1"]) for c in cam if c["kind"] in L.DEPTH_CAM]
    spans += [(f.t0 - (0.5 if f.kind == "echo" else 0.05), f.t1 + 0.05) for f in pfx]
    if not spans:
        return None, []
    from . import matte
    cutp = work / proj["cut"]
    st = cutp.stat()
    sid = f"{cutp.name}|{st.st_size}|{st.st_mtime_ns}|{vf}|{json.dumps(plan.get('autozoom'))}|{plan.get('fit', 'auto')}"
    try:
        q = (plan.get("matte") or {}).get("quality", "accurate") if isinstance(plan.get("matte"), dict) else "accurate"
        mat = matte.Matte(W, H, cache=work / ".matte", quality=q, source_id=sid)
        print(f"matte: person cut-out ({mat.kind}) for {len(spans)} part(s)", file=sys.stderr)
        return mat, spans
    except matte.Missing as e:
        print(f"matte: {e}. Elements marked \"behind\" are left out (they would cover the face); depth camera moves "
              "fall back to plain ones" + ("; person effects are left out" if pfx else ""),
              file=sys.stderr)
        _no_matte(layers, cam)
        return None, []


def _no_matte(layers, cam):
    """Without a person cut-out: behind-elements are left out (they sit on the head and would cover the face),
    depth moves become their nearest plain move."""
    for l in layers:
        if l.behind:
            l.gone = True
            l.behind = False
    for c in cam:
        if c["kind"] in L.DEPTH_CAM:
            c["kind"] = L.FALLBACK_CAM.get(c["kind"], "none")
    cam[:] = [c for c in cam if c["kind"] != "none"]


def cut_moves(plan, proj, cam, W, H, src):
    """Punch-ins and transitions on the cuts (see cuts.py), placed on the face."""
    from . import cuts, guard, profile
    d = profile.load()
    plan = dict(plan)
    plan.setdefault("cut_moves", d.get("cut_moves", "auto"))
    probe = None

    def face(t):
        nonlocal probe
        if probe is None:
            probe = guard.Probe(src, W, H, focus_y(plan, proj, W, H), fit_mode(plan, proj, W, H), plan.get("focus_x", 0.5))
        return probe.face(t)
    return cuts.plan_moves(proj, plan, cam, plan.get("motion") or d["motion"], face, d["banned"].get("camera", []),
                           log=lambda m: print(m, file=sys.stderr))


def render(work: Path, final=False, start=None, end=None, out=None) -> Path:
    from .edit import stamp
    st = stamp(work)  # what this render is made from (for the review page)
    proj = json.loads((work / "project.json").read_text(encoding="utf-8"))
    proj["_dir"] = str(work)
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    words = json.loads((work / "words.json").read_text(encoding="utf-8"))
    theme = load_theme(plan.get("theme", "midnight"))
    from . import profile
    plan, theme = profile.apply(plan, theme, log=lambda m: print(m, file=sys.stderr))
    W, H = plan.get("size", proj["size"])
    from . import safe
    safe.configure(plan)
    fps = proj["fps"]
    from . import web
    web.configure(work, fps)
    src = str(work / proj["cut"])
    layers, cam, explicit = L.build(plan, theme, words, W, H)
    if plan.get("guard", True):
        from . import guard
        guard.run(layers, guard.Probe(src, W, H, focus_y(plan, proj, W, H), fit_mode(plan, proj, W, H), plan.get("focus_x", 0.5)), W, H, explicit,
                  log=lambda m: print(m, file=sys.stderr), cfg=guard.config(plan, theme))
    web_text(layers, plan, fps, t_off=start or 0.0, t_end=end)
    cam += cut_moves(plan, proj, cam, W, H, src)

    grade = plan.get("grade", theme.get("video", {}).get("grade", ""))
    fy = focus_y(plan, proj, W, H)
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
    from . import person as person_fx
    pfx = person_fx.build(plan, words, theme, W, H, work, fps, log=lambda m: print(m, file=sys.stderr))
    mat, depth_spans = _matte_for(work, proj, plan, layers, cam, W, H, vf, pfx)  # before the sounds: fallbacks change moves
    follow = [l for l in layers if getattr(l, "follow", None)] + [c for c in cam if c.get("follow")]
    if follow and plan.get("autozoom"):
        print("track: follow is for people and hands, not for a screen recording with autozoom: elements stay where they are", file=sys.stderr)
        for l in layers:
            l.follow = None
        for c in cam:
            c.pop("follow", None)
        follow = []
    if follow:
        from . import track as follow_track
        follow_track.prepare(follow, work, src, vf, fps, W, H, start or 0.0, end if end is not None else proj.get("duration", 1e9),
                      log=lambda m: print(m, file=sys.stderr))
    ss = ["-ss", str(start)] if start is not None else []
    to = ["-t", str(end - (start or 0))] if end is not None else []
    dec = subprocess.Popen(["ffmpeg", "-v", "error", *ss, "-i", src, *to, "-vf", vf, "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    part = start is not None or end is not None
    out = Path(out) if out else work / ("preview.mp4" if part else "final.mp4" if final else "review.mp4")
    if final:
        venc = ["-c:v", "libx264", "-preset", "medium", "-crf", str(plan.get("crf", 15)), "-profile:v", "high"]
        cap = plan.get("max_bitrate", 8 if H > W else None)  # reels: TikTok/Instagram re-encode anyway; YouTube keeps full quality
        if cap:
            venc += ["-maxrate", f"{float(cap):g}M", "-bufsize", f"{float(cap) * 2:g}M"]
            print(f"final: reel bitrate capped at {float(cap):g} Mbps", file=sys.stderr)
    else:
        venc = fast_encoder()
    has_audio = media.probe(src).get("audio", True)
    sfx_cfg = plan.get("sfx", {"on": True})
    track = None
    if not (sfx_cfg is False or (isinstance(sfx_cfg, dict) and not sfx_cfg.get("on", True))):
        from . import sfx
        vol = float(sfx_cfg.get("volume", 0.45)) if isinstance(sfx_cfg, dict) else 0.45
        events = [e for e in sfx.auto_events(layers, cam) if e[1] not in plan.get("_banned_sounds", [])]
        track = work / "sfx.wav"
        sfx.write_wav(track, sfx.mix(events, proj.get("duration", 60) + 1, vol))
        print(f"sfx: {len(events)} sounds", file=sys.stderr)
    from . import audio
    total = (end if end is not None else proj.get("duration", 60)) - (start or 0.0)
    a_in, amap = audio.graph(plan, has_audio, track, start or 0.0, total, work, log=lambda m: print(m, file=sys.stderr),
                             video_len=proj.get("duration"))
    sfx_in = a_in
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(fps), "-i", "-", *ss, "-i", src, *to, *sfx_in, "-map", "0:v", *amap,
                            *venc, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                            "-movflags", "+faststart", "-shortest", str(out)], stdin=subprocess.PIPE)
    if os.environ.get("MONTAJI_DEBUG"): print(enc.args, file=sys.stderr)
    n, fsize, t_start = 0, DW * DH * 3, time.time()
    t_off = start or 0.0
    on_grid = abs(t_off * fps - round(t_off * fps)) < 1e-3  # a preview from between two frames: masks not cached
    while True:
        buf = dec.stdout.read(fsize)
        if len(buf) < fsize:
            break
        frame = np.frombuffer(bytearray(buf), np.uint8).reshape(DH, DW, 3)
        t = t_off + n / fps
        if ztrack is not None:
            frame = screen.compose(frame, *screen.at(ztrack, t), W, H, plan.get("fit", "auto"))
        mask = None
        if mat is not None and any(a <= t <= b for a, b in depth_spans):
            try:
                mask = mat.mask(frame, key=int(round(t * fps)) if on_grid else None)
            except Exception as e:  # the cut-out broke mid-way: finish the video without it
                print(f"\nmatte: the person cut-out stopped ({e}); from here behind-elements are left out and "
                      "depth moves become plain ones", file=sys.stderr)
                mat.close()
                mat = None
                _no_matte(layers, cam)
        if follow:
            follow_track.update(layers, cam, L.camera_m, t, W, H)
        if cam:
            frame, mask = L.camera_m(frame, t, cam, mask)
        on = [lay for lay in layers if lay.t0 - 0.05 <= t <= lay.t1 + 0.05 and not getattr(lay, "gone", False)
              and getattr(lay, "_fa", 1.0) > 0.003]
        back = [lay for lay in on if lay.behind] if mask is not None else []
        if back:  # drawn first, then the person is laid back over them
            person = frame.copy()
            for lay in back:
                lay.draw(frame, t)
            frame = _over_person(frame, person, mask)
        if pfx and mask is not None:
            frame = person_fx.apply_all(pfx, frame, mask, t)
        for lay in on:
            if lay not in back:
                lay.draw(frame, t)
        enc.stdin.write(frame.tobytes())
        n += 1
        if n % int(fps * 5) == 0:
            sys.stderr.write(f"\r  {t:5.1f}s  ({n / (time.time() - t_start):.0f} fps)")
    enc.stdin.close()
    enc.wait()
    dec.wait()
    if mat is not None:
        mat.close()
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
