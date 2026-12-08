"""Motion on the cuts. Where the silences and mistakes were cut out, the picture jumps; this turns those jumps
into editing: every other stretch is punched in a little closer on the face (the classic jump-cut punch),
and some cuts get a short transition (zoom burst, glitch, slices, light leak, flash, dip, whip).

Plan key "cut_moves":
  "auto" (default, follows the motion pack) | false / "off" |
  {"punch": 1.12, "every": 3, "kinds": ["burst", "slices"], "skip": [12.4]}
    punch  how much closer the punched stretches are (1 = no punch)
    every  a transition on every Nth cut (0 = none)
    kinds  the transitions to rotate through
    skip   cut times (seconds in the edited video) to leave as plain cuts
"""
from __future__ import annotations

from . import layers as L

PACK = {
    "calm": {"punch": 1.06, "every": 0, "kinds": ["dip"]},
    "lively": {"punch": 1.12, "every": 4, "kinds": ["burst", "slices", "leak", "flash"]},
    "bold": {"punch": 1.16, "every": 2, "kinds": ["glitch", "burst", "whip", "slices", "flash"]},
    "minimal": None,
}


def boundaries(proj: dict) -> list[float]:
    """Times in the edited video where one kept piece ends and the next begins."""
    t, out = 0.0, []
    for a, b in proj.get("segments", []):
        t += b - a
        out.append(t)
    return out[:-1]


def config(plan: dict, pack: str) -> dict | None:
    v = plan.get("cut_moves", "auto")
    if v is False or v in ("off", "none"):
        return None
    base = PACK.get(pack, PACK["lively"])
    if base is None and not isinstance(v, dict):
        return None
    cfg = dict(base or {"punch": 1.1, "every": 0, "kinds": ["burst"]})
    if isinstance(v, dict):
        cfg.update(v)
    return cfg


def plan_moves(proj: dict, plan: dict, cam: list[dict], pack: str, face=None, banned=(), log=print) -> list[dict]:
    """Camera entries for the cuts. face(t) -> (x0, y0, x1, y1) normalised, or None."""
    cfg = config(plan, pack)
    if cfg is None or plan.get("autozoom"):
        return []
    dur = float(proj.get("duration", 0))
    all_cuts = [b for b in boundaries(proj) if 0.4 < b < dur - 0.4]
    skip = [float(x) for x in cfg.get("skip", [])]
    skipped = lambda b: any(abs(b - s) <= 0.15 for s in skip)
    cuts = [b for b in all_cuts if not skipped(b)]
    if not all_cuts:
        return []
    out = []
    punch = float(cfg.get("punch", 1.1))
    if punch > 1.001 and "punch" not in banned:
        edges = [0.0] + all_cuts + [dur]
        closer = False
        for i in range(1, len(edges)):  # every other shot is closer; a skipped cut keeps the same framing across it
            t0, t1 = edges[i - 1], edges[i]
            if i > 1 and not skipped(t0):
                closer = not closer
            if not closer or t1 - t0 < 0.5:
                continue
            c = {"kind": "punch", "t0": t0, "t1": t1 - 1e-3, "zoom": punch, "auto": True}
            f = face((t0 + t1) / 2) if face else None  # each shot is looked at on its own
            if f:
                c["cx"] = min(max((f[0] + f[2]) / 2, 0.2), 0.8)
                c["cy"] = min(max((f[1] + f[3]) / 2, 0.2), 0.7)
            out.append(c)
    every = int(cfg.get("every", 0))
    kinds = [k for k in cfg.get("kinds", []) if k in L.CUT_FX and k not in banned]
    if every > 0 and kinds:
        busy = [(c["t0"], c["t1"]) for c in cam if c["kind"] != "push"]
        j = 0
        for i, b in enumerate(cuts):
            if (i + 1) % every:
                continue
            if any(a - 0.3 < b < z + 0.3 for a, z in busy):  # the plan already moves the camera here
                continue
            k = kinds[j % len(kinds)]
            j += 1
            d = L.CAM_LEN.get(k, 0.3)
            t0 = b - (0.12 if k in ("dip", "glitch", "flash", "leak") else 0.0)
            if k == "whip":
                t0 = b - d / 2
            out.append({"kind": k, "t0": max(t0, 0.0), "t1": t0 + d, "auto": True})
    n_p = sum(1 for c in out if c["kind"] == "punch")
    log(f"cuts: {len(cuts)} cuts · {n_p} punched in · {len(out) - n_p} transitions")
    return out
