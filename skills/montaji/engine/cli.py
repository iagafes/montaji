"""montaji command line.

  montaji start VIDEO [--format reel|youtube] [--captions auto|always|off] [--work DIR] [--gap 0.35] [--no-cut] [--lang ar]
  montaji render WORK [--final] [--from S --to E]
  montaji sheet WORK [--n 12]
  montaji review WORK                   local review page (click to play, fix words, restore cuts, voice notes)
  montaji notes WORK                    what the creator said and drew on the review page
  montaji fix WORK "خطأ" "صح" [--once]   fix a word everywhere + remember it (glossary)
  montaji glossary [add|remove] ...     channel glossary
  montaji fillers WORK [--apply auto|all|ids]   fillers, stutters, retakes
  montaji live WORK [--open]                    live timeline (watch the edit; edit when idle)
  montaji safe WORK                             safe zone check for reels (picture + list)
  montaji clean WORK [--apply auto|all|ids]     garbled / mumbled / looping stretches
  montaji shorts WORK · short WORK FROM [TO] [--name N]   shorts from a long video
  montaji upload WORK                   captions.srt + chapters.txt + description.txt
  montaji cuts WORK · restore WORK N.. · remove WORK --from S --to E · undo WORK
  montaji profile [set KEY VALUE | favorite|ban|clear GROUP NAME | skip]   saved choices
  montaji setup [--open]                setup page (first run, or to change choices)
  montaji shortcut                      Desktop shortcut that opens the setup page
  montaji broll WORK FOLDER             B-roll clips: numbered list + one contact sheet
  montaji moves | shapes | themes | doctor
  montaji gallery [--theme T]           visual move bank (HTML page)
  montaji install claude|codex|all      add montaji to Claude Code / ChatGPT Codex
  montaji theme-from LOGO NAME [--light] [--font F]   theme from a logo
  montaji try "نص" --enter pop --fx beat --exit sink   preview any combo
  montaji shape-add NAME "PATH" [--fill] [--note TEXT]
"""
from __future__ import annotations

import argparse
import re
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

from . import media


def _lines(words, gap=0.5, max_words=12):
    out, cur = [], []
    for w in words:
        if cur and (w["s"] - cur[-1]["e"] > gap or len(cur) >= max_words):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def transcript_text(words) -> str:
    return "\n".join(f"{c[0]['s']:6.1f}  " + " ".join(w["w"] for w in c) for c in _lines(words))


def cmd_start(a):
    from . import edit
    from . import profile
    prof = profile.load()
    a.captions_set = a.captions is not None
    a.captions = a.captions or prof["captions"]
    _src = Path(a.video).expanduser().resolve()
    _w = Path(a.work).expanduser() if a.work else _src.parent / f"{_src.stem}-montaji"
    old_proj = json.loads((_w / "project.json").read_text(encoding="utf-8")) if (_w / "project.json").exists() else None
    a.theme_set = a.theme is not None
    if not a.format and not a.size and old_proj and old_proj.get("source") == str(_src) and not a.fresh:
        a.size = "x".join(str(x) for x in old_proj["size"])  # a re-run keeps this video's format
    a.format = a.format or (None if a.size else prof["format"])
    a.size = a.size or "1080x1920"
    a.theme = a.theme or prof["theme"]
    print(f"profile: {a.format or a.size} · captions {a.captions} · theme {a.theme} · motion {prof['motion']}", file=sys.stderr)
    src = Path(a.video).expanduser().resolve()
    work = Path(a.work).expanduser() if a.work else src.parent / f"{src.stem}-montaji"
    work.mkdir(parents=True, exist_ok=True)
    info = media.probe(str(src))
    if not info.get("audio", True):
        raise SystemExit("this video has no sound track: montaji needs the voice to transcribe and cut it")
    size = {"reel": "1080x1920", "youtube": "1920x1080"}.get(a.format, a.size)
    W, H = (int(x) for x in size.split("x"))
    fps = info["fps"] if 20 <= info["fps"] <= 61 else 30
    print(f"source {info['w']}x{info['h']} {info['fps']}fps {info['dur']:.1f}s", file=sys.stderr)
    wav = work / "audio16k.wav"
    media.extract_wav(str(src), str(wav))
    old = json.loads((work / "project.json").read_text(encoding="utf-8")) if (work / "project.json").exists() else {}
    same = old.get("source") == str(src) and not a.fresh
    if not same:  # new video or --fresh: old undo steps belong to something else
        edit.clear_history(work)
    sw = work / "source_words.json"
    if same and sw.exists():  # re-run: keep the fixes made in review
        words = json.loads(sw.read_text(encoding="utf-8"))
    else:
        print("listening (speech to text)...", file=sys.stderr)
        words = media.transcribe(str(wav), media.file_hash(str(src)), a.lang, a.model)
        (work / "stats.json").unlink(missing_ok=True)  # it belongs to the last transcription of this folder
        if not a.no_cut and not a.keep_retakes:  # listen again where the first pass dropped or garbled words
            try:
                from . import retakes
                rough = media.keep_segments(words, str(wav), info["dur"], gap=a.gap or 0.35)
                stats = media.segment_stats(str(wav), media.file_hash(str(src)), a.lang, a.model)
                new_words, new_stats, nwin = retakes.recheck(words, stats, rough, str(wav), a.lang, a.recheck_model)
                words, stats = new_words, new_stats
                (work / "stats.json").write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
                if nwin:
                    print(f"listened again to {nwin} unclear stretch(es) with {a.recheck_model}", file=sys.stderr)
            except Exception as e:
                print(f"note: recheck skipped ({e})", file=sys.stderr)
        words, notes = edit.apply_glossary(words)
        for n in notes:
            print(f"glossary: {n}", file=sys.stderr)
        sw.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    if a.no_cut:
        segs = [(0.0, info["dur"])]
    elif same and old.get("segments") and a.gap is None:  # keep restored/removed cuts
        segs = [tuple(x) for x in old["segments"]]
        if a.keep_retakes:
            print("note: --keep-retakes does not bring back cuts already made in this folder: put them back with "
                  "`montaji cuts WORK` / `restore WORK N`, or start over with --fresh --keep-retakes "
                  "(--fresh also drops the fixes made in review)", file=sys.stderr)
    else:
        segs = media.keep_segments(words, str(wav), info["dur"], gap=a.gap or 0.35)
        try:  # drop a tap / breath / noise before the first sure word and after the last one
            from . import clean
            st = work / "stats.json"  # word confidence after the recheck (the first pass may have missed the start)
            stats = json.loads(st.read_text(encoding="utf-8")) if st.exists() else \
                media.segment_stats(str(wav), media.file_hash(str(src)), a.lang, a.model)
            segs = clean.trim_edges(segs, stats)
        except Exception as e:
            print(f"note: edge trim skipped ({e})", file=sys.stderr)
        if not a.keep_retakes:  # failed takes, restarts, test words: the last good take stays
            try:
                from . import retakes
                found = retakes.find(words, segs, str(wav))
                after = media.grid(retakes.apply(segs, found), fps) if found else segs
                if found and after:
                    retakes.report(found, after)
                    segs = after
                    print(f"retakes: cut {len(found)} (see them with: montaji cuts WORK; put back with restore WORK N; "
                          "cuts next to each other come back together under one number)",
                          file=sys.stderr)
                elif found:
                    print("note: the retake check would cut everything; nothing was cut", file=sys.stderr)
            except Exception as e:
                print(f"note: retake check skipped ({e})", file=sys.stderr)
    segs = media.grid(segs, fps)
    if not segs:
        raise SystemExit("nothing left to keep in this video (no speech found)")
    kept = sum(b - a_ for a_, b in segs)
    print(f"cutting pauses: {info['dur']:.1f}s -> {kept:.1f}s ({len(segs)} pieces)", file=sys.stderr)
    if not a.no_cut and info["dur"] >= 30 and kept > 0.93 * info["dur"]:
        print("note: almost nothing was cut (noisy room or non-stop talking). Read transcript.txt and cut the "
              "stumbles, repeats and side talk by hand: montaji remove WORK --from S --to E", file=sys.stderr)
    media.cut(str(src), segs, str(work / "cut.mov"), fps, max_h=media.cut_height(info["w"], info["h"], W, H))
    (work / "cut_proxy.mp4").unlink(missing_ok=True)
    (work / "project.json").write_text(json.dumps({"source": str(src), "cut": "cut.mov", "fps": fps,
                                                   "size": [W, H], "source_size": [info["w"], info["h"]], "source_dur": info["dur"],
                                                   "segments": segs, "duration": kept}, indent=1), encoding="utf-8")
    cw = edit.Work(work).cut_words()
    cw = [{"w": w["w"], "s": w["s"], "e": w["e"]} for w in cw]
    (work / "words.json").write_text(json.dumps(cw, ensure_ascii=False), encoding="utf-8")
    (work / "transcript.txt").write_text(transcript_text(cw), encoding="utf-8")
    plan = work / "plan.json"
    if not plan.exists():
        v = profile.volume(prof)
        plan.write_text(json.dumps({"theme": a.theme, "motion": prof["motion"], "sfx": {"volume": v} if v > 0 else False,
                                    "captions": {"show": a.captions, "style": prof["caption_style"]}, "items": []},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    else:  # re-run on an existing work folder: keep the plan, update size/captions if asked
        d = json.loads(plan.read_text(encoding="utf-8"))
        if a.captions_set:
            from .layers import caption_cfg
            d["captions"] = dict(caption_cfg(d), show=a.captions)
        if a.theme_set:
            d["theme"] = a.theme
        plan.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"WORK {work}")
    mode = prof.get("live", "ask")
    if mode == "auto":
        from . import live
        url = live.launch(work)
        print(f"LIVE {url}  (the live timeline is open; tell the user in one line)" if url else "note: the live timeline did not start")
    elif mode == "ask":
        print("OFFER live timeline: tell the user in one line that if they want to follow the edit live they can say "
              "«افتح التايم لاين» and you will open the page (you run the command, they type nothing)")
    print(transcript_text(cw))


def cmd_render(a):
    from .render import render
    out = render(Path(a.work).expanduser(), final=a.final, start=a.start, end=a.end)
    print(out)
    if not a.final and a.start is None and a.end is None:
        from . import profile
        d = profile.load()
        rp, lv = d.get("review_page", "ask"), d.get("live", "ask")
        print(f"NEXT review page: {rp} (open it with: montaji review WORK) · live timeline: {lv} (montaji live WORK --open)")
    if a.final:
        from . import outro
        print("\nOUTRO (pass this to the user word for word after sending the file):")
        print(outro.message())


def cmd_sheet(a):
    from .render import sheet
    work = Path(a.work).expanduser()
    vid = work / ("final.mp4" if (work / "final.mp4").exists() and not (work / "review.mp4").exists() else "review.mp4")
    dur = media.probe(str(vid))["dur"]
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    times = []
    if plan.get("items"):
        from . import layers as L
        words = json.loads((work / "words.json").read_text(encoding="utf-8"))
        for it in plan["items"]:
            try:
                t0, t1 = L.span(it, words)
                times.append(min(t0 + 0.7, (t0 + t1) / 2))
            except ValueError:
                pass
    while len(times) < a.n:
        times.append(dur * (len(times) + 0.5) / a.n)
    seen, uniq = set(), []
    for t in sorted(t for t in times if t < dur):
        if round(t * 2) not in seen:  # one frame per half second at most
            seen.add(round(t * 2))
            uniq.append(t)
    times = uniq
    W, H = json.loads((work / "project.json").read_text(encoding="utf-8"))["size"]
    wide = W > H
    print(sheet(vid, times, work / "sheet.jpg", cols=3 if wide else 4, w=420 if wide else 270))


def cmd_moves(a):
    from . import moves
    print(moves.catalog())


def cmd_sounds(a):
    from . import sfx
    print(sfx.catalog())


def cmd_shapes(a):
    from . import shapes
    print(" · ".join(shapes.names()))


def cmd_shape_add(a):
    from . import shapes
    shapes.save(a.name, a.path, a.fill, a.note or "")
    print(f"saved shape {a.name}")


def cmd_gallery(a):
    from . import gallery
    print(gallery.build(a.theme, a.force))


def cmd_try(a):
    from . import gallery
    out = Path(a.out).expanduser() if a.out else media.CACHE / "try.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(gallery.try_combo(a.theme, a.text, a.enter, a.fx or [], a.exit, out, web=a.web, vars_=json.loads(a.vars) if a.vars else None))


def cmd_web(a):
    from . import web
    if not web.find_chrome():
        print("note: no Chrome / Edge / Chromium on this machine: browser moves are skipped (set CHROME_PATH if it is somewhere else)")
    for m in web.library():
        print(f"{m['name']}: {m['about']}")
    print('use: {"kind":"html","src":"<name or your .html>","text":"...","vars":{...},"on":"<word>","for":3}  ·  try: montaji try "نص" --web <name>')


def cmd_theme_from(a):
    from . import brand
    th, sw = brand.make(a.image, a.name, a.light, a.font)
    print(f"theme {th}\nswatch {sw}")


def cmd_profile(a):
    from . import profile
    if a.action == "set":
        if not (a.key and a.value is not None):
            raise ValueError("usage: montaji profile set KEY VALUE")
        profile.set_value(a.key, a.value)
    elif a.action in ("favorite", "ban", "clear"):
        if not (a.key and a.value):
            raise ValueError(f"usage: montaji profile {a.action} GROUP NAME")
        profile.mark(a.key, a.value, {"favorite": "favorite", "ban": "banned", "clear": "clear"}[a.action])
    elif a.action == "skip":  # the creator does not want the setup page: keep the defaults, stop offering it
        d = profile.load()
        d["done"] = True
        profile.save(d)
    print(profile.summary())


def cmd_broll(a):
    from . import broll
    clips, sheets = broll.prepare(Path(a.work).expanduser(), a.folder)
    for c in clips:
        d = f"{c['dur']}s" if c["dur"] else "photo"
        print(f"#{c['n']:<3} {c['kind']:<5} {d:<7} {c['shape']:<6} {c['src']}")
    for i, img in enumerate(sheets):
        print(f"SHEET {img}  (clips #{i * broll.PAGE + 1}-{min(len(clips), (i + 1) * broll.PAGE)}; read it to see what they show)")


def cmd_shortcut(a):
    """A double-click file on the Desktop that opens the setup page."""
    import os
    import shlex
    import stat
    import subprocess
    root = Path(__file__).resolve().parent.parent
    script = str(root / "montaji.py")
    py = sys.executable
    if os.name == "nt":
        # a real Windows shortcut (.lnk): Unicode-safe, no cmd.exe parsing of the paths
        env = dict(os.environ, M_PY=py, M_ARGS=f'"{script}" setup --open', M_DIR=str(root))
        ps = ("$d=[Environment]::GetFolderPath('Desktop');"
              "$f=Join-Path $d 'إعداد مونتاجي.lnk';"
              "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($f);"
              "$s.TargetPath=$env:M_PY;$s.Arguments=$env:M_ARGS;$s.WorkingDirectory=$env:M_DIR;"
              "$s.Description='montaji setup';$s.Save();Write-Output $f")
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                           env=env, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0 or not r.stdout.strip():
            raise SystemExit("could not make the shortcut: " + (r.stderr.strip() or "powershell failed")[-300:])
        print(f"shortcut {r.stdout.strip().splitlines()[-1]}")
        return
    if sys.platform == "darwin":
        desk = Path.home() / "Desktop"
        desk.mkdir(exist_ok=True)
        f = desk / "إعداد مونتاجي.command"
        f.write_text("#!/bin/sh\n# opens the montaji setup page; close this window to stop it\n"
                     f"exec {shlex.quote(py)} {shlex.quote(script)} setup --open\n", encoding="utf-8")
        f.chmod(f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
        print(f"shortcut {f}")
        return
    # Linux: a .desktop launcher in the XDG desktop folder
    desk = None
    try:
        out = subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True, text=True).stdout.strip()
        desk = Path(out) if out and out != str(Path.home()) else None
    except OSError:
        pass
    desk = desk or Path.home() / "Desktop"
    desk.mkdir(parents=True, exist_ok=True)

    def q(v):  # Exec quoting from the desktop-entry spec
        return '"' + "".join("\\" + c if c in '"`$\\' else c for c in v) + '"'
    f = desk / "montaji-setup.desktop"
    f.write_text("[Desktop Entry]\nType=Application\nName=إعداد مونتاجي\nName[en]=montaji setup\n"
                 f"Exec={q(py)} {q(script)} setup --open\nTerminal=true\nIcon=applications-multimedia\n",
                 encoding="utf-8")
    f.chmod(f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    try:  # GNOME asks to trust a launcher once; this marks it trusted where supported
        subprocess.run(["gio", "set", str(f), "metadata::trusted", "true"], capture_output=True)
    except OSError:
        pass
    print(f"shortcut {f}  (if the desktop asks, right-click it → Allow Launching)")


def cmd_setup(a):
    from . import setup
    setup.serve(a.port, a.open)


TARGETS = {"claude": Path.home() / ".claude" / "skills" / "montaji",
           "codex": Path.home() / ".codex" / "skills" / "montaji"}


def cmd_fix(a):
    from . import edit
    w = edit.Work(a.work)
    n = w.fix(a.wrong, a.right, family=not a.once)
    also = getattr(w, "family_fixed", [])
    if not n and not also:
        print(f"not found: «{a.wrong}» (copy it from transcript.txt)")
        return
    print(f"fixed «{a.wrong}» → «{a.right}» in {n} place(s)" + (f"; also in: {', '.join(also)}" if also else ""))
    if not a.once:
        edit.glossary_add(a.wrong, a.right)
        print("saved to the channel glossary (future videos get it too)")


def cmd_glossary(a):
    from . import edit
    if a.action == "add":
        edit.glossary_add(a.wrong, a.right)
        print(f"added «{a.wrong}» → «{a.right}»")
    elif a.action == "remove":
        print("removed" if edit.glossary_remove(a.wrong) else "not in glossary")
    else:
        g = edit.load_glossary()["fix"]
        print("\n".join(f"{k} → {v}" for k, v in g.items()) or "(empty)")
        print(f"file: {edit.GLOSSARY}")


def cmd_cuts(a):
    from . import edit
    w = edit.Work(a.work)
    words = w.words
    for c in w.cuts():
        before = " ".join(x["w"] for x in words if c["a"] - 2.5 <= x["e"] <= c["a"] + 0.05)[-40:]
        after = " ".join(x["w"] for x in words if c["b"] - 0.05 <= x["s"] <= c["b"] + 2.5)[:40]
        inside = " ".join(x["w"] for x in words if c["a"] + 0.05 < (x["s"] + x["e"]) / 2 < c["b"] - 0.05)
        print(f"#{c['j']:>3}  at {c['at']:6.1f}s  {c['len']:4.1f}s removed   …{before} ✂ {('«' + inside + '» ') if inside else ''}{after}…")


def cmd_restore(a):
    from . import edit
    w = edit.Work(a.work)
    for j in sorted(set(a.ids), reverse=True):  # back to front so ids stay valid
        c = w.restore(j)
        print(f"restored {c['len']:.1f}s at {c['at']:.1f}s")


def _to_source(segs, t, end=False):
    """Time in the cut video -> source time."""
    acc = 0.0
    for a, b in segs:
        d = b - a
        if t < acc + d or (end and t <= acc + d + 1e-6):
            return a + max(0.0, t - acc)
        acc += d
    return segs[-1][1]


def _ranges(a):
    """The ranges asked for (cut-video seconds), checked; cached on `a` so it is parsed once."""
    if getattr(a, "_ranges", None) is not None:
        return a._ranges
    out = []
    if a.start is not None or a.end is not None:
        if a.start is None or a.end is None:
            raise SystemExit("give both --from and --to")
        out.append((a.start, a.end))
    for r in a.ranges or []:
        m = re.fullmatch(r"\s*([\d.]+)\s*-\s*([\d.]+)\s*", r)
        if not m:
            raise SystemExit(f"bad range «{r}» (write it like 12.3-14.0)")
        out.append((float(m.group(1)), float(m.group(2))))
    if not out:
        raise SystemExit("nothing to remove: give ranges like 12.3-14.0 (or --from S --to E)")
    for t0, t1 in out:
        if not (math.isfinite(t0) and math.isfinite(t1)) or t1 <= t0:
            raise SystemExit(f"{t0:g}-{t1:g}: the end has to come after the start")
    a._ranges = out
    return out


def cmd_remove(a):
    """Cut exactly the given times (cut-video seconds, as transcript.txt shows them). Several ranges are cut
    in one step: one recut, one undo. Cut points move to the quietest spot nearby (inside the same piece),
    never to the next word. Refuses when a range holds speech the transcript does not show."""
    from . import edit, retakes
    w = edit.Work(a.work)
    dur = sum(b - a_ for a_, b in w.segs)
    db, hop, _, _ = retakes._env(str(w.dir / "audio16k.wav"))
    thr = media.pause_threshold(db)
    n = len(db)
    kept = np.zeros(n, bool)
    for s0, s1 in w.segs:
        kept[int(s0 / hop):int(s1 / hop) + 1] = True
    covered = np.zeros(n, bool)
    for x in w.words:
        covered[max(int(x["s"] / hop) - 2, 0):int(x["e"] / hop) + 3] = True
    uncovered = (db > thr) & kept & ~covered
    spans, said, warn = [], [], []
    for t0, t1 in _ranges(a):
        if t0 < 0 or t0 >= dur - 1e-3:
            raise SystemExit(f"{t0:g}-{t1:g}: the video is {dur:.1f}s long")
        t1 = min(t1, dur)
        s0, s1 = _to_source(w.segs, t0), _to_source(w.segs, t1, end=True)
        # move each end to the quietest spot nearby, but stay inside the piece it is in
        piece0 = next(p for p in w.segs if p[0] - 1e-6 <= s0 <= p[1] + 1e-6)
        piece1 = next(p for p in w.segs if p[0] - 1e-6 <= s1 <= p[1] + 1e-6)
        if t0 > 1e-3:
            s0 = retakes._quiet(db, hop, max(piece0[0], s0 - 0.06), min(piece0[1], s0 + 0.06))
        if t1 < dur - 1e-3:
            s1 = retakes._quiet(db, hop, max(piece1[0], s1 - 0.06), min(piece1[1], s1 + 0.06))
        if s1 - s0 < 0.02:
            raise SystemExit(f"{t0:g}-{t1:g}: too short to cut")
        spans.append((s0, s1))
        said.append(" ".join(x["w"] for x in w.words if s0 <= (x["s"] + x["e"]) / 2 <= s1))
        # speech with no transcript words inside the range: short dips do not reset it, small bits add up
        if uncovered[int(s0 / hop):int(s1 / hop) + 1].sum() * hop >= 0.25:
            warn.append(f"{t0:g}-{t1:g}")
    if warn and not a.force:
        raise SystemExit("STOP: these ranges have speech the transcript does not show: " + ", ".join(warn) +
                         ". Listen first (or run again with --force if you are sure). Nothing was cut.")
    before = list(w.segs)
    segs = before
    for s0, s1 in sorted(spans):
        segs = edit._subtract(segs, s0, s1)
    if media.grid(segs, w.proj["fps"]) == media.grid(before, w.proj["fps"]):
        raise SystemExit("nothing to cut in those ranges")
    label = "حذف «" + " … ".join(x for x in said if x) + "»"
    w.remove_spans(spans, label)
    for (t0, t1), x in zip(_ranges(a), said):
        print(f"removed {t0:g}-{t1:g}: {x or '(no words)'}")


def cmd_clean(a):
    from . import clean, edit
    w = edit.Work(a.work)
    proj = json.loads((w.dir / "project.json").read_text(encoding="utf-8"))
    st = w.dir / "stats.json"  # word confidence after start's recheck, when there is one
    stats = json.loads(st.read_text(encoding="utf-8")) if st.exists() else \
        media.segment_stats(str(w.dir / "audio16k.wav"), media.file_hash(proj["source"]), a.lang, a.model)
    key = media.file_hash(proj["source"])
    print(f"listening again with {a.check_model} to compare...", file=sys.stderr)
    second = media.transcribe(str(w.dir / "audio16k.wav"), key, a.lang, a.check_model)
    sug = clean.find(w, stats, second)  # ids count every sentence, so they match whatever is shown
    if not a.apply:
        shown = sug if a.all else [x for x in sug if x["why"]]
        if not shown:
            print("nothing unclear")
        for x in shown:
            print(f"{x['id']:>3} {'✓' if x['on'] else ' '} {x['at']:6.1f}-{x['to']:<6.1f} {x['text']}\n      ↳ {x['second'] or '(nothing)'}   [{x['why']}]")
        if shown:
            print("✓ = low agreement + low word confidence. apply: montaji clean WORK --apply auto   (or --apply 1 4, or --apply 8-14 = sentences 8 to 14, or all = every flagged one). "
                  "Listen to the unticked ones first.")
        return
    if a.apply == ["auto"]:
        picks = [x for x in sug if x["on"]]
    elif a.apply == ["all"]:
        picks = [x for x in sug if x["why"]]
    else:
        picks = []
        for tok in a.apply:  # «5» one sentence · «8-14» sentences 8 to 14 and the junk after them
            if not re.fullmatch(r"\d+(-\d+)?", tok):
                raise ValueError(f"invalid sentence number or range: {tok}")
            lo, _, hi = tok.partition("-")
            ids_ = {x["id"] for x in sug}
            if int(lo) not in ids_ or (hi and (int(hi) not in ids_ or int(hi) < int(lo))):
                raise ValueError(f"no such sentence or range: {tok}")
            picks.append(clean.span(sug, int(lo), int(hi)) if hi else next(x for x in sug if x["id"] == int(lo)))
    print(clean.apply(w, picks) if picks else "nothing to cut")


def cmd_live(a):
    from . import live
    live.serve(Path(a.work).expanduser(), a.port, a.open)


def cmd_safe(a):
    from . import safe
    work = Path(a.work)
    res = safe.check(work)
    if not res["tall"]:
        print("safe zone: only checked for tall (9:16) reels; this video is not one")
        return
    if not res["enabled"]:
        print(f"safe zone: check is off ({'in your profile' if res['off_by'] == 'profile' else 'in this plan'}); nothing was checked")
        return
    if not res["problems"]:
        print("safe zone: OK for titles, tags and numbers. captions measured from their real size")
    for p in res["problems"]:
        print(f"safe zone: «{p['what']}» at {p['t0']:.1f}-{p['t1']:.1f}s touches the top/bottom/right area the apps cover")
    rv = work / "review.mp4"
    from . import edit
    stale = rv.exists() and not ((work / "review.stamp").exists() and (work / "review.stamp").read_text() == edit.stamp(work))
    if stale:
        print("note: review.mp4 is older than the current plan. Run render, then safe again, to get a matching picture.")
    elif rv.exists():
        out = safe.sheet(work, res, rv, work / "safe_check.jpg")
        if out:
            print(f"SHEET {out}  (red = covered by Instagram/TikTok buttons and captions)")
    else:
        print("note: run render first to get the picture")
    if res["problems"]:
        sys.exit(2)


def cmd_auto(a):
    from . import auto
    why, title_drafts = auto.run(Path(a.work), replace=a.replace)
    print(f"auto: {len(why)} moments picked from what is said ({'motion ' + (json.loads((Path(a.work) / 'plan.json').read_text(encoding='utf-8')).get('motion') or 'from profile')})")
    for w in why + title_drafts:
        print("  " + w)
    print("plan.json written: read it, change anything that does not fit, then render")


def cmd_check(a):
    from . import check
    res = check.run(Path(a.work))
    for n in res["notes"]:
        print("note: " + n)
    done = ["cuts", "short pieces"] + ([] if "picture and loudness" in res["skipped"] else
                                       ["black/frozen picture", "loudness", "clipping", "exposure", "colour"]) \
        + ([] if any(x.startswith("safe zone") for x in res["skipped"]) else ["safe zone"])
    if res["skipped"]:
        print(f"check: incomplete ({', '.join(res['skipped'])} not checked)")
    if not res["problems"]:
        print(f"check: OK ({', '.join(done)})")
        return
    for i, p in enumerate(res["problems"], 1):
        print(f"{i:2d}. {p['t']:6.2f}s  [{p['kind']}] {p['what']}")
    sys.exit(2)


def cmd_shots(a):
    from . import check
    ts, out, src, more = check.shots(Path(a.work), threshold=a.threshold)
    for i, t in enumerate(ts, 1):
        print(f"#{i:<3d} {t:6.2f}s")
    print(f"from {src}" + (f" · {more} more changes after #{len(ts)} not shown" if more else ""))
    print(f"SHEET {out}")


def cmd_fillers(a):
    from . import edit, fillers
    w = edit.Work(a.work)
    sug = fillers.find(w)
    if not a.apply:
        if not sug:
            print("no fillers or retakes found")
        for x in sug:
            print(f"{x['id']:>3} {'✓' if x['on'] else ' '} {x['label']:<14} {x['at']:6.1f}s  {x['ctx']}  {x['why']}")
        if sug:
            print("✓ = suggested. apply: montaji fillers WORK --apply auto   (or --apply 1 4 7, or --apply all)")
        return
    if a.apply == ["auto"]:
        picks = [x for x in sug if x["on"]]
    elif a.apply == ["all"]:
        picks = sug
    else:
        ids = {int(i) for i in a.apply}
        picks = [x for x in sug if x["id"] in ids]
    print(fillers.apply(w, picks) if picks else "nothing to cut")


def cmd_shorts(a):
    from . import edit, shorts
    w = edit.Work(a.work)
    print(shorts.listing(w))
    made = shorts.children(w.dir)
    if made:
        print("\nshorts made: " + " · ".join(d.name for d in made))


def cmd_short(a):
    from . import edit, shorts
    w = edit.Work(a.work)
    if a.to is None:
        for o in shorts.options(w, a.start):
            print(f"{o['from']}-{o['to']}  {o['dur']:5.1f}s   «{o['first'][:50]}» … «{o['last'][-50:]}»")
        print("pick one: montaji short WORK FROM TO [--name NAME]")
        return
    for m in shorts.warnings(w, a.start, a.to):
        print(f"warning: {m}")
    d = shorts.make(w, a.start, a.to, a.name, a.format)
    print(f"WORK {d}")
    print((d / "transcript.txt").read_text(encoding="utf-8"))


def cmd_upload(a):
    from . import upload
    out, notes = upload.build(Path(a.work).expanduser())
    for n in notes:
        print(n)
    print(f"UPLOAD {out}")


def cmd_moments(a):
    from . import cover
    w = Path(a.work).expanduser()
    if a.n < 1:
        raise ValueError("-n must be 1 or more")
    ms = cover.moments(w, a.n)
    if not ms:
        raise ValueError("no frames could be read from the cut video")
    for i, m in enumerate(ms, 1):
        print(f"{i}  {m['t']:6.2f}s  score {m['score']:.2f}  {'face' if m['face'] else 'no face'}")
    print(f"SHEET {cover.moments_sheet(w, ms, w / 'cover' / 'moments.jpg')}")


def cmd_cover(a):
    from . import cover
    w = Path(a.work).expanduser()
    hi = [h.strip() for h in a.hi.split(",") if h.strip()] if a.hi else None
    kinds = ["reel", "youtube"] if a.kind == "both" else [a.kind]
    best = None

    def pick(given):
        nonlocal best
        if given is not None:
            return given
        if best is None:
            ms = cover.moments(w, 1)
            if not ms:
                raise ValueError("couldn't read any frame from the cut video")
            best = ms[0]["t"]
        return best

    if "reel" in kinds:
        t = pick(a.at)
        r = cover.reel_cover(w, t, a.text, hi, a.theme)
        print(f"COVER {r['cover']}\nCHECK {r['check']}\nframe {t:.2f}s")
        if a.video:
            v = Path(a.video).expanduser()
            print(f"VIDEO {cover.into_video(v, Path(r['cover']), v.with_name(v.stem + '-cover' + v.suffix))}")
    if "youtube" in kinds:
        t = pick(a.yt_at if a.yt_at is not None else a.at)
        r = cover.thumbnails(w, t, a.yt_text or a.text, hi, a.big, a.theme, not a.no_cutout)
        for k, f in r["thumbs"].items():
            print(f"THUMB {k} {f}")
        print(f"SHEET {r['sheet']}\nframe {t:.2f}s")


def cmd_undo(a):
    from . import edit
    lab = edit.Work(a.work).undo()
    print(f"undone: {lab}" if lab else "nothing to undo")


def cmd_notes(a):
    w = Path(a.work).expanduser()
    f = w / "notes.md"
    from . import notes
    open_ = notes.load(w)
    if open_:
        print(f"note: {len(open_)} notes not sent yet (the creator has not pressed «خلصت»)")
    print(f.read_text(encoding="utf-8") if f.exists() else "no notes")


def cmd_review(a):
    from . import review
    review.serve(Path(a.work).expanduser(), a.port, a.open)


def cmd_install(a):
    """Copy (or link) this skill into Claude Code and/or ChatGPT Codex skill folders."""
    src = Path(__file__).resolve().parent.parent
    names = list(TARGETS) if a.target == "all" else [a.target]
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "dist", ".git")
    for n in names:
        dst = TARGETS[n]
        if dst.resolve() == src:
            print(f"{n}: already here ({dst})")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.exists():
            shutil.rmtree(dst)
        if a.link:
            dst.symlink_to(src, target_is_directory=True)
        else:
            shutil.copytree(src, dst, ignore=skip)
        print(f"{n}: installed -> {dst}{' (linked)' if a.link else ''}")
    print("restart the assistant (or open a new chat) so it picks up the skill")


def cmd_themes(a):
    from .profile import THEMES
    root = Path(__file__).resolve().parent.parent / "themes"
    for p in sorted(root.glob("*.json")) + sorted(THEMES.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"{d['name']} ({d.get('label', '')}): {d.get('about', '')}")


def cmd_doctor(a):
    ok = True
    for b in ("ffmpeg", "ffprobe"):
        if not shutil.which(b):
            print(f"missing: {b}")
            ok = False
    for m in ("numpy", "cv2", "uharfbuzz", "freetype", "whisper"):
        try:
            __import__(m)
        except Exception:
            print(f"missing python module: {m}")
            ok = False
    try:  # only for style-from-link; the yt-dlp program or the module both work
        import yt_dlp  # noqa: F401
    except Exception:
        if not shutil.which("yt-dlp"):
            print("optional: yt-dlp (needed only to analyse a channel or video link)")
    try:  # optional: the person cut-out (text behind the person, depth camera moves)
        from . import matte
        kind = matte.available()
        print(f"person cut-out: {kind}" if kind else "optional: person cut-out (\"behind\" + depth camera moves): "
              + ("install the Xcode command line tools: xcode-select --install" if sys.platform == "darwin"
                 else "put a person-matting .onnx in ~/.montaji/models (see references/plan.md)"))
    except Exception as e:
        print(f"optional: person cut-out not available ({e})")
    from . import media, profile
    blocked = not media._writable(profile.HOME)
    if blocked:
        print(f"blocked: can't save to {profile.HOME} here. Run montaji from a terminal with write access, "
              "or approve running it outside the sandbox if your assistant session supports approval requests.")
    if media._writable(media.CACHE):
        print(f"cache: {media.CACHE}")
    else:
        print("missing: no writable montaji cache folder. Set MONTAJI_CACHE to a folder you can write to")
        ok = False
    print(f"python: {sys.executable}")
    if ok and blocked:
        print("not ready: run montaji outside the sandbox (see the blocked line above)")
        sys.exit(1)
    print("ready" if ok else "fix the items above: run `montaji.py deps` (and install ffmpeg), see references/setup.md")
    if not ok:
        sys.exit(1)


FEED_TEXT = {"remove": "قص كلام", "restore": "رجّع سكتة", "fillers": "قص الحشو والإعادات", "clean": "قص كلام غير واضح",
             "fix": "صحّح كلمة", "undo": "تراجع عن خطوة", "render": "رندر الفيديو", "broll": "حطّ لقطات B-roll"}


def _run(a):
    """Run a command. The ones that change the work folder tell the live timeline (busy + a feed line)."""
    work = getattr(a, "work", None)
    if a.cmd == "start":  # a re-run on an existing folder rewrites the plan: take the same lock
        src = Path(a.video).expanduser()
        work = a.work or src.parent / f"{src.stem}-montaji"
        if Path(work).expanduser().is_dir():
            from . import live
            with live.working(Path(work).expanduser(), "إعادة تجهيز الفيديو (start)"):
                return a.f(a)
    changes = a.cmd in FEED_TEXT and not (a.cmd in ("clean", "fillers") and not getattr(a, "apply", None))
    if changes and work and Path(work).expanduser().is_dir():
        from . import live
        text = FEED_TEXT[a.cmd]
        if a.cmd == "fix":
            text += f": «{a.wrong}» ← «{a.right}»"
        elif a.cmd == "remove":
            text += f" ({len(_ranges(a))} مقطع)"
        elif a.cmd == "render":
            text += " (نهائي)" if a.final else " (مراجعة)"
        with live.working(Path(work).expanduser(), text):
            return a.f(a)
    return a.f(a)


def main(argv=None):
    p = argparse.ArgumentParser(prog="montaji")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("video")
    s.add_argument("--work")
    s.add_argument("--gap", type=float, default=None)
    s.add_argument("--fresh", action="store_true", help="forget fixes and restored cuts made in review")
    s.add_argument("--no-cut", action="store_true")
    s.add_argument("--size", default=None)
    s.add_argument("--format", choices=["reel", "youtube"], help="reel 1080x1920 · youtube 1920x1080")
    s.add_argument("--captions", choices=["auto", "always", "off"], default=None,
                   help="auto: captions hide while a title shows · always: captions + titles · off: titles and graphics only")
    s.add_argument("--lang", default="ar")
    s.add_argument("--model", default="turbo")
    s.add_argument("--recheck-model", default="turbo", help="model that listens again to unclear stretches")
    s.add_argument("--keep-retakes", action="store_true", help="do not cut failed takes / restarts / test words")
    s.add_argument("--theme", default=None)
    s.set_defaults(f=cmd_start)
    r = sub.add_parser("render")
    r.add_argument("work")
    r.add_argument("--final", action="store_true")
    r.add_argument("--from", dest="start", type=float)
    r.add_argument("--to", dest="end", type=float)
    r.set_defaults(f=cmd_render)
    sh = sub.add_parser("sheet")
    sh.add_argument("work")
    sh.add_argument("--n", type=int, default=12)
    sh.set_defaults(f=cmd_sheet)
    for name, f in (("moves", cmd_moves), ("shapes", cmd_shapes), ("sounds", cmd_sounds), ("themes", cmd_themes), ("doctor", cmd_doctor)):
        sub.add_parser(name).set_defaults(f=f)
    g = sub.add_parser("gallery")
    g.add_argument("--theme", default="midnight")
    g.add_argument("--force", action="store_true")
    g.set_defaults(f=cmd_gallery)
    tr = sub.add_parser("try")
    tr.add_argument("text")
    tr.add_argument("--enter", default="pop")
    tr.add_argument("--fx", action="append")
    tr.add_argument("--exit", default="fade")
    tr.add_argument("--theme", default="midnight")
    tr.add_argument("--out")
    tr.add_argument("--web", help="a browser move from web/ (montaji web) or your own .html")
    tr.add_argument("--vars", help='JSON for the page, e.g. \'{"hi":"word"}\'')
    tr.set_defaults(f=cmd_try)
    wb = sub.add_parser("web", help="browser moves (HTML/CSS/JS pages drawn by Chrome over the video)")
    wb.set_defaults(f=cmd_web)
    tf = sub.add_parser("theme-from")
    tf.add_argument("image")
    tf.add_argument("name")
    tf.add_argument("--light", action="store_true")
    tf.add_argument("--font")
    tf.set_defaults(f=cmd_theme_from)
    ins = sub.add_parser("install", help="put montaji into Claude Code and/or ChatGPT Codex")
    ins.add_argument("target", choices=["claude", "codex", "all"])
    ins.add_argument("--link", action="store_true", help="symlink instead of copy (for developing montaji)")
    ins.set_defaults(f=cmd_install)
    fx_ = sub.add_parser("fix", help="correct a misheard word everywhere (and remember it for this channel)")
    fx_.add_argument("work")
    fx_.add_argument("wrong")
    fx_.add_argument("right")
    fx_.add_argument("--once", action="store_true", help="this folder only (not its shorts), and not added to the glossary")
    fx_.set_defaults(f=cmd_fix)
    gl = sub.add_parser("glossary", help="channel words that speech-to-text gets wrong")
    gl.add_argument("action", nargs="?", choices=["list", "add", "remove"], default="list")
    gl.add_argument("wrong", nargs="?")
    gl.add_argument("right", nargs="?")
    gl.set_defaults(f=cmd_glossary)
    cu = sub.add_parser("cuts", help="list removed pauses")
    cu.add_argument("work")
    cu.set_defaults(f=cmd_cuts)
    rs = sub.add_parser("restore", help="put removed pauses back")
    rs.add_argument("work")
    rs.add_argument("ids", type=int, nargs="+")
    rs.set_defaults(f=cmd_restore)
    rm = sub.add_parser("remove", help="cut out the words between two times")
    rm.add_argument("work")
    rm.add_argument("ranges", nargs="*", help="one or more ranges like 12.3-14.0 (cut-video seconds), cut in one go")
    rm.add_argument("--from", dest="start", type=float, default=None)
    rm.add_argument("--to", dest="end", type=float, default=None)
    rm.add_argument("--force", action="store_true", help="cut even where speech has no words in the transcript")
    rm.set_defaults(f=cmd_remove)
    lv = sub.add_parser("live", help="live timeline: watch the edit as it happens; edit it yourself when the assistant is idle")
    lv.add_argument("work")
    lv.add_argument("--port", type=int, default=0)
    lv.add_argument("--open", action="store_true", help="open it in the browser")
    lv.set_defaults(f=cmd_live)
    sf = sub.add_parser("safe", help="check titles and captions against the Instagram/TikTok safe zone (+ a picture)")
    sf.add_argument("work")
    sf.set_defaults(f=cmd_safe)
    au = sub.add_parser("auto", help="pick titles, numbers, cards, camera moves and effects from what is said (when no direction is given)")
    au.add_argument("work")
    au.add_argument("--replace", action="store_true", help="start the elements over even if the plan has some")
    au.set_defaults(f=cmd_auto)
    ck = sub.add_parser("check", help="before publishing: clicks at cuts, too-short pieces, black/frozen picture, loudness, clipping, exposure, colour cast, safe zone")
    ck.add_argument("work")
    ck.set_defaults(f=cmd_check)
    sz = sub.add_parser("shots", help="every shot change (cuts + scene changes) on one numbered picture")
    sz.add_argument("work")
    sz.add_argument("--threshold", type=float, default=0.32)
    sz.set_defaults(f=cmd_shots)
    cl = sub.add_parser("clean", help="find mumbled / garbled / looping stretches the speech-to-text was unsure about; --apply cuts them")
    cl.add_argument("work")
    cl.add_argument("--apply", nargs="+", help="auto (the ✓ ones) · all · or ids")
    cl.add_argument("--lang", default="ar")
    cl.add_argument("--model", default="turbo")
    cl.add_argument("--all", action="store_true", help="list every sentence with both versions (to read before cutting by hand)")
    cl.add_argument("--check-model", default="medium", help="second opinion (a different model)")
    cl.set_defaults(f=cmd_clean)
    fl = sub.add_parser("fillers", help="find «اممم», stutters and retakes; --apply cuts them (undoable)")
    fl.add_argument("work")
    fl.add_argument("--apply", nargs="+", help="auto (the ✓ ones) · all · or ids")
    fl.set_defaults(f=cmd_fillers)
    so = sub.add_parser("shorts", help="numbered sentences of a long video, to pick shorts from")
    so.add_argument("work")
    so.set_defaults(f=cmd_shorts)
    sh1 = sub.add_parser("short", help="make a short from sentences FROM..TO (or show 3 endings for FROM)")
    sh1.add_argument("work")
    sh1.add_argument("start", type=int)
    sh1.add_argument("to", type=int, nargs="?")
    sh1.add_argument("--name")
    sh1.add_argument("--format", choices=["reel", "youtube"], default="reel")
    sh1.set_defaults(f=cmd_short)
    mo = sub.add_parser("moments", help="best frames for a cover (clear face, sharp, lit) + a numbered sheet")
    mo.add_argument("work")
    mo.add_argument("-n", type=int, default=6)
    mo.set_defaults(f=cmd_moments)
    co = sub.add_parser("cover", help="reel cover (title inside the profile-grid square) and/or 3 YouTube thumbnails")
    co.add_argument("work")
    co.add_argument("--kind", choices=["reel", "youtube", "both"], default="both")
    co.add_argument("--text", help="the title; default: the first title in the plan, else the first spoken words")
    co.add_argument("--hi", help="comma-separated words in the accent colour")
    co.add_argument("--big", help="the one big word/number for thumbnail C")
    co.add_argument("--at", type=float, help="frame time in seconds (default: the best moment)")
    co.add_argument("--yt-at", type=float, help="a different frame for the thumbnails")
    co.add_argument("--yt-text", help="a different (shorter) title for the thumbnails")
    co.add_argument("--theme")
    co.add_argument("--no-cutout", action="store_true", help="never cut the person out, even when a model exists")
    co.add_argument("--video", help="finished reel: also write a copy whose first frames are the cover")
    co.set_defaults(f=cmd_cover)
    up = sub.add_parser("upload", help="captions.srt + chapters + description for YouTube")
    up.add_argument("work")
    up.set_defaults(f=cmd_upload)
    ud = sub.add_parser("undo")
    ud.add_argument("work")
    ud.set_defaults(f=cmd_undo)
    rv = sub.add_parser("review", help="local review page: click a sentence to play, fix words, restore cuts")
    rv.add_argument("work")
    rv.add_argument("--port", type=int, default=0)
    rv.add_argument("--open", action="store_true", help="open it in the default browser")
    rv.set_defaults(f=cmd_review)
    nt = sub.add_parser("notes", help="print the notes left on the review page")
    nt.add_argument("work")
    nt.set_defaults(f=cmd_notes)
    pr = sub.add_parser("profile", help="the creator's saved choices (format, captions, colours, motion, effects)")
    pr.add_argument("action", nargs="?", choices=["show", "set", "favorite", "ban", "clear", "skip"], default="show")
    pr.add_argument("key", nargs="?")
    pr.add_argument("value", nargs="?")
    pr.set_defaults(f=cmd_profile)
    sub.add_parser("shortcut", help="a Desktop shortcut that opens the setup page").set_defaults(f=cmd_shortcut)
    br = sub.add_parser("broll", help="list a B-roll folder + one contact sheet to pick clips from")
    br.add_argument("work")
    br.add_argument("folder")
    br.set_defaults(f=cmd_broll)
    su = sub.add_parser("setup", help="setup page: default format, captions, colours, style from a link, motion, effects")
    su.add_argument("--port", type=int, default=0)
    su.add_argument("--open", action="store_true")
    su.set_defaults(f=cmd_setup)
    sa = sub.add_parser("shape-add")
    sa.add_argument("name")
    sa.add_argument("path")
    sa.add_argument("--fill", action="store_true")
    sa.add_argument("--note")
    sa.set_defaults(f=cmd_shape_add)
    a = p.parse_args(argv)
    try:
        _run(a)
    except ValueError as e:  # a user-level problem: one clear line, no traceback
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
