"""Safe zone for reels (Instagram Reels, TikTok, YouTube Shorts).

The apps cover part of a tall frame with their own buttons and text. Anything the viewer must read
(titles, tags, numbers, captions) has to stay out of those parts:
  top     ~11%   tabs and status bar
  bottom  ~23%   username, caption, music line
  right   ~14%   like / comment / share buttons, from the middle of the frame down
Only a tall (9:16) frame has them. `montaji safe WORK` checks the finished plan and draws the zones on frames.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOP, BOTTOM, SIDE, RIGHT_BTN, RIGHT_FROM = 0.11, 0.77, 0.05, 0.86, 0.45


ENABLED = True  # set per render from the profile (`safe_zone`) and the plan (`"safe_zone": false`)
OFF_BY = ""     # why it is off: "profile" or "plan"


def configure(plan: dict) -> bool:
    global ENABLED, OFF_BY
    from . import profile
    try:
        on = profile.load().get("safe_zone", "on") != "off"
    except Exception:
        on = True
    ENABLED = bool(on and plan.get("safe_zone", True))
    OFF_BY = "" if ENABLED else ("profile" if not on else "plan")
    return ENABLED


def tall(W: int, H: int) -> bool:
    return ENABLED and is_tall(W, H)


def is_tall(W: int, H: int) -> bool:
    return H / W > 1.5


def outside(r) -> bool:
    """r = (x0, y0, x1, y1) as fractions of the frame."""
    return bool(r[1] < TOP or r[3] > BOTTOM or r[0] < SIDE or r[2] > 1 - SIDE
                or (r[2] > RIGHT_BTN and r[3] > RIGHT_FROM))


def zones():
    """The unsafe rectangles, for drawing (the same ones `outside` tests)."""
    return [(0, 0, 1, TOP), (0, BOTTOM, 1, 1), (RIGHT_BTN, RIGHT_FROM, 1, BOTTOM),
            (0, TOP, SIDE, BOTTOM), (1 - SIDE, TOP, 1, RIGHT_FROM)]


def _layers(work: Path):
    from . import guard, layers as L, profile
    from .render import fit_mode, focus_y, load_theme
    proj = json.loads((work / "project.json").read_text(encoding="utf-8"))
    proj["_dir"] = str(work)
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    words = json.loads((work / "words.json").read_text(encoding="utf-8"))
    theme = load_theme(plan.get("theme", "midnight"))
    plan, theme = profile.apply(plan, theme, log=lambda m: None)
    configure(plan)
    from . import web
    web.configure(work, proj["fps"])
    W, H = plan.get("size", proj["size"])
    lays, cam, explicit = L.build(plan, theme, words, W, H)
    notes = []
    if plan.get("guard", True):
        guard.run(lays, guard.Probe(str(work / proj["cut"]), W, H, focus_y(plan, proj, W, H),
                                    fit_mode(plan, proj, W, H), plan.get("focus_x", 0.5)), W, H, explicit,
                  log=lambda m: notes.append(m), cfg=guard.config(plan, theme))
    return lays, W, H, notes


def check(work: Path) -> dict:
    """{"tall": bool, "problems": [{t0, t1, what, rect}], "rects": [...], "times": [...]}"""
    from . import guard, layers as L
    lays, W, H, notes = _layers(work)
    out = {"tall": is_tall(W, H), "enabled": ENABLED, "off_by": OFF_BY, "problems": [], "times": [], "size": [W, H]}
    if not out["tall"] or not ENABLED:
        return out
    for lay in lays:
        if isinstance(lay, L.ScreenLayer) or lay.t1 - lay.t0 <= 0:
            continue
        if isinstance(lay, L.Captions):  # measure the real sprite of every phrase, not a guess
            from . import moves
            for i, (c0, c1, _w) in enumerate(lay.chunks):
                try:
                    sp = lay._sprites(i)[0]
                    h, w = sp.rgb.shape[:2]
                except Exception:
                    continue
                bad, shown = [], []
                for k in range(int((c1 - c0) * 60) + 1):  # every frame the caption can be on screen (same scale rule as Captions.draw)
                    t = c0 + k / 60
                    if t >= c1 or any(b.visible(t) for b in lay.blockers):
                        continue
                    sc = 0.9 + 0.1 * moves.out_back(moves.clamp((t - c0) / 0.14), 2.0)
                    shown.append(t)
                    r = (0.5 - sc * w / 2 / W, lay.y - sc * h / 2 / H, 0.5 + sc * w / 2 / W, lay.y + sc * h / 2 / H)
                    if outside(r):
                        bad.append((t, r))
                if shown:
                    out["times"].append(round(shown[len(shown) // 2], 2))
                if bad:
                    out["problems"].append({"t0": round(bad[0][0], 2), "t1": round(bad[-1][0], 2), "what": "الكابشن", "mid": round(bad[0][0], 2), "rect": [round(v, 3) for v in bad[0][1]]})
            continue
        r = guard.seen(lay, W, H)
        what = getattr(lay, "text", None) or getattr(lay, "name", None) or lay.__class__.__name__
        if getattr(lay, "target", None) is not None:
            continue
        out["times"].append(round((lay.t0 + min(lay.t1, lay.t0 + 4)) / 2, 2))
        if outside(r):
            out["problems"].append({"t0": round(lay.t0, 2), "t1": round(lay.t1, 2), "what": str(what), "mid": round((lay.t0 + min(lay.t1, lay.t0 + 4)) / 2, 2),
                                    "rect": [round(v, 3) for v in r]})
    out["times"] = sorted(set(out["times"]))
    return out


def sheet(work: Path, res: dict, video: Path, out: Path, max_frames=8):
    """Frames from the review video with the unsafe zones shaded red. Problem times come first."""
    import cv2
    import numpy as np
    from . import media
    times = [p.get("mid", p["t0"] + 0.4) for p in res["problems"]] + res["times"]
    pick, seen = [], []
    for t in times:
        if all(abs(t - s) > 1.2 for s in seen):
            seen.append(t)
            pick.append(t)
        if len(pick) >= max_frames:
            break
    pick.sort()
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for t in pick:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (360, int(360 * fr.shape[0] / fr.shape[1])))
        h, w = fr.shape[:2]
        ov = fr.copy()
        for x0, y0, x1, y1 in zones():
            cv2.rectangle(ov, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (40, 40, 230), -1)
        fr = cv2.addWeighted(ov, 0.38, fr, 0.62, 0)
        cv2.putText(fr, f"{t:.1f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(fr)
    if not tiles:
        return None
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows))
    return out
