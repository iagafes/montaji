"""Transcript fixes, the channel glossary, and restorable cuts.

The work folder keeps the truth on the SOURCE timeline:
  source_words.json   every spoken word [{w, s, e}] in source seconds (fixes applied here)
  project.json        "segments" = the kept spans of the source
Everything else (words.json, transcript.txt, cut.mov) is rebuilt from those two,
so a fix or a restored cut flows into captions, plan anchors and every export.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import media

GLOSSARY = Path.home() / ".montaji" / "glossary.json"
HISTORY = ".history"
# Arabic prefixes that stick to a word: «بالايفون» = «بال» + «ايفون»
_PREFIXES = ("وبال", "وال", "بال", "فال", "كال", "لل", "وب", "ول", "وف", "ال", "و", "ب", "ل", "ف", "ك")
_ARABIC = re.compile(r"[؀-ۿ]")


def norm(s: str) -> str:
    s = re.sub(r"[ً-ْـ]", "", s)
    s = re.sub(r"[أإآٱ]", "ا", s).replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"[^\w]", "", s).lower()


# ---------------- glossary ----------------
def load_glossary() -> dict:
    if GLOSSARY.exists():
        try:
            d = json.loads(GLOSSARY.read_text(encoding="utf-8"))
            return {"fix": dict(d.get("fix", {}))}
        except ValueError:
            pass
    return {"fix": {}}


def save_glossary(g: dict):
    GLOSSARY.parent.mkdir(parents=True, exist_ok=True)
    GLOSSARY.write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")


def glossary_add(wrong: str, right: str):
    g = load_glossary()
    g["fix"][wrong.strip()] = right.strip()
    save_glossary(g)


def glossary_remove(wrong: str) -> bool:
    g = load_glossary()
    hit = g["fix"].pop(wrong.strip(), None) is not None
    save_glossary(g)
    return hit


# ---------------- replacing words ----------------
def _match(words: list[dict], i: int, q: list[str]) -> str | None:
    """Does phrase q start at word i? Returns the Arabic prefix kept on the first word."""
    if i + len(q) > len(words):
        return None
    pre = ""
    first = norm(words[i]["w"])
    if first != q[0]:
        pre = next((p for p in _PREFIXES if first == norm(p) + q[0]), None)
        if pre is None:
            return None
    for k in range(1, len(q)):
        if norm(words[i + k]["w"]) != q[k]:
            return None
    return pre


def _split_time(s: float, e: float, toks: list[str]) -> list[tuple[float, float]]:
    total = sum(max(len(t), 1) for t in toks)
    out, t = [], s
    for tok in toks:
        d = (e - s) * max(len(tok), 1) / total
        out.append((round(t, 3), round(t + d, 3)))
        t += d
    return out


def replace(words: list[dict], wrong: str, right: str, only: tuple[int, int] | None = None) -> tuple[list[dict], int]:
    """Replace every spoken «wrong» with «right» (or only words only[0]..only[1]).
    Timing is kept: the new words share the old words' time span."""
    toks = right.split()
    if only is not None:
        hits = [(only[0], only[1] - only[0] + 1, "")]
    else:
        q = [norm(x) for x in wrong.split() if norm(x)]
        if not q:
            return words, 0
        hits, i = [], 0
        while i < len(words):
            pre = _match(words, i, q)
            if pre is not None:
                hits.append((i, len(q), pre))
                i += len(q)
            else:
                i += 1
    if not hits:
        return words, 0
    out, last = [], 0
    for i, n, pre in hits:
        out.extend(words[last:i])
        s, e = words[i]["s"], words[i + n - 1]["e"]
        new = list(toks)
        if pre and new:
            new[0] = pre + new[0]
        for tok, (a, b) in zip(new, _split_time(s, e, new)):
            out.append({"w": tok, "s": a, "e": b})
        last = i + n
    out.extend(words[last:])
    return out, len(hits)


def apply_glossary(words: list[dict]) -> tuple[list[dict], list[str]]:
    notes = []
    # longest phrases first so «ايفون 17 برو» wins over «ايفون»
    for wrong, right in sorted(load_glossary()["fix"].items(), key=lambda kv: -len(kv[0].split())):
        words, n = replace(words, wrong, right)
        if n:
            notes.append(f"«{wrong}» → «{right}» ×{n}")
    return words, notes


# ---------------- work folder state ----------------
class Work:
    def __init__(self, path):
        self.dir = Path(path).expanduser()
        self.proj = json.loads((self.dir / "project.json").read_text(encoding="utf-8"))
        sw = self.dir / "source_words.json"
        if not sw.exists():  # work folder made before v0.5: rebuild from the transcript cache
            sw.write_text(json.dumps(self._words_from_cache(), ensure_ascii=False), encoding="utf-8")
        self.words = json.loads(sw.read_text(encoding="utf-8"))
        self.segs = [tuple(x) for x in self.proj["segments"]]
        if "source_dur" not in self.proj:
            self.proj["source_dur"] = media.probe(self.proj["source"])["dur"]

    def _words_from_cache(self):
        key = media.file_hash(self.proj["source"])
        hits = sorted(media.CACHE.glob(f"{key}-*.json"))
        if not hits:
            raise RuntimeError("no transcript found; run `montaji start` again on this video")
        return json.loads(hits[0].read_text(encoding="utf-8"))

    # -- history (undo) --
    def _plan_text(self):
        p = self.dir / "plan.json"
        return p.read_text(encoding="utf-8") if p.exists() else None

    def _commit(self, label: str, words=None, segs=None, plan_edit=None):
        """Apply a change as one step: snapshot, write, recut if needed.
        If anything fails, the work folder goes back to how it was."""
        old = (self.words, self.segs, self._plan_text())
        h = self.dir / HISTORY
        h.mkdir(exist_ok=True)
        snap = h / f"{len(list(h.glob('*.json'))):04d}.json"
        snap.write_text(json.dumps({"label": label, "words": old[0], "segs": old[1], "plan": old[2]},
                                   ensure_ascii=False), encoding="utf-8")
        recut = segs is not None and [tuple(x) for x in segs] != self.segs
        try:
            if words is not None:
                self.words = words
            if segs is not None:
                if not segs:
                    raise ValueError("that would remove the whole video")
                self.segs = [tuple(x) for x in segs]
            if plan_edit:
                plan_edit()
            self.save(recut=recut, label=label)
        except Exception:
            self.words, self.segs = old[0], old[1]
            if old[2] is not None:
                (self.dir / "plan.json").write_text(old[2], encoding="utf-8")
            snap.unlink(missing_ok=True)
            self.save(recut=False)
            raise

    def undo(self) -> str | None:
        h = self.dir / HISTORY
        snaps = sorted(h.glob("*.json")) if h.exists() else []
        if not snaps:
            return None
        d = json.loads(snaps[-1].read_text(encoding="utf-8"))
        segs = [tuple(x) for x in d["segs"]]
        recut = segs != self.segs
        cur = (self.words, self.segs)
        self.words, self.segs = d["words"], segs
        try:
            self.save(recut=recut, label=f"تراجع عن: {d['label']}")
        except Exception:
            self.words, self.segs = cur
            self.save(recut=False)
            raise
        if d.get("plan") is not None:
            (self.dir / "plan.json").write_text(d["plan"], encoding="utf-8")
        snaps[-1].unlink()  # only after the undo really happened
        return d["label"]

    # -- timeline helpers --
    def cut_words(self) -> list[dict]:
        tagged = [dict(w, k=i) for i, w in enumerate(self.words)]
        return media.remap(tagged, self.segs)

    def cuts(self) -> list[dict]:
        """Removed spans: {j, a, b (source s), at (cut-timeline s), len}."""
        out, acc = [], 0.0
        dur = self.proj["source_dur"]
        short = bool(self.proj.get("parent"))  # a short keeps to its chosen sentences
        if self.segs[0][0] > 0.05 and not short:
            out.append({"j": -1, "a": 0.0, "b": self.segs[0][0], "at": 0.0})
        for j, (a, b) in enumerate(self.segs):
            acc += b - a
            nxt = self.segs[j + 1][0] if j + 1 < len(self.segs) else dur
            if nxt - b > 0.03 and not (short and j == len(self.segs) - 1):
                out.append({"j": j, "a": b, "b": nxt, "at": round(acc, 3)})
        for c in out:
            c["len"] = round(c["b"] - c["a"], 2)
        return out

    # -- edits --
    def fix(self, wrong: str, right: str, only=None, family=True) -> int:
        new, n = replace(self.words, wrong, right, only)
        if n:
            self._commit(f"تصحيح «{wrong}» ← «{right}» ×{n}", words=new, plan_edit=lambda: self._fix_plan(wrong, right))
        self.family_fixed = []
        if family and only is None:  # the long video and its shorts share one transcript
            for d in self.family():
                try:
                    if Work(d).fix(wrong, right, family=False):
                        self.family_fixed.append(d.name)
                except Exception as e:  # one broken short must not block the fix here
                    print(f"note: could not fix {d.name}: {e}")
        return n

    def family(self) -> list[Path]:
        """The other work folders that share this transcript (parent and its shorts)."""
        from .shorts import children
        parent = Path(self.proj["parent"]) if self.proj.get("parent") else self.dir
        dirs = [parent] + children(parent)
        me = self.dir.resolve()
        out = []
        for d in dirs:
            if d.resolve() == me or not (d / "project.json").exists():
                continue
            try:  # only folders made from the same video
                if json.loads((d / "project.json").read_text(encoding="utf-8")).get("source") == self.proj.get("source"):
                    out.append(d)
            except ValueError:
                pass
        return out

    def _fix_plan(self, wrong: str, right: str):
        """Keep plan anchors valid: words in on/until/near that were fixed get the new spelling."""
        p = self.dir / "plan.json"
        if not p.exists():
            return
        plan = json.loads(p.read_text(encoding="utf-8"))
        changed = False
        for it in plan.get("items", []) + plan.get("chapters", []):
            for key in ("on", "until", "near"):
                v = it.get(key)
                if isinstance(v, str):
                    base, hashn = (v.rsplit("#", 1) + [""])[:2] if "#" in v else (v, "")
                    toks = [{"w": t, "s": 0.0, "e": 0.0} for t in base.split()]
                    new, n = replace(toks, wrong, right)  # whole words only, like the transcript
                    if n:
                        it[key] = " ".join(t["w"] for t in new) + (f"#{hashn}" if hashn else "")
                        changed = True
        if changed:
            p.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")

    def restore(self, j: int):
        """Put a removed span back (j from cuts())."""
        c = next((c for c in self.cuts() if c["j"] == j), None)
        if c is None:
            raise ValueError(f"no cut #{j}")
        s = list(self.segs)
        if j == -1:
            s[0] = (0.0, s[0][1])
        elif j + 1 < len(s):
            s[j:j + 2] = [(s[j][0], s[j + 1][1])]
        else:
            s[j] = (s[j][0], c["b"])
        self._commit(f"رجّعت سكتة {c['len']:.1f}ث عند {c['at']:.1f}ث", segs=s)
        return c

    def word_span(self, k0: int, k1: int) -> tuple[float, float]:
        """Source span that removes words k0..k1 and the pause after them.
        Each cut point goes to the quietest spot between the neighbouring words."""
        w = self.words
        prev_e = w[k0 - 1]["e"] if k0 > 0 else 0.0
        next_s = w[k1 + 1]["s"] if k1 + 1 < len(w) else w[k1]["e"] + 0.3
        a = self._quiet(min(prev_e, w[k0]["s"]), w[k0]["s"])
        b = self._quiet(w[k1]["e"], max(next_s, w[k1]["e"]))
        a = min(a, w[k0]["s"] - 0.01)  # strictly before the first removed word...
        if k0 > 0 and prev_e <= w[k0]["s"]:
            a = max(a, prev_e)  # ...but never into the word before it
        return a, b

    def remove_words(self, k0: int, k1: int):
        a, b = self.word_span(k0, k1)
        self._commit("حذف «" + " ".join(x["w"] for x in self.words[k0:k1 + 1]) + "»", segs=_subtract(self.segs, a, b))
        return a, b

    def remove_spans(self, spans: list[tuple[float, float]], label: str):
        """Remove several source spans in one step (one recut, one undo)."""
        segs = self.segs
        for a, b in sorted(spans):
            segs = _subtract(segs, a, b)
        self._commit(label, segs=segs)

    def _quiet(self, lo, hi):
        """Quietest moment between lo and hi (falls back to the middle)."""
        wav = self.dir / "audio16k.wav"
        if hi - lo < 0.03 or not wav.exists():
            return round((lo + hi) / 2, 3)
        x, sr = media.read_wav(str(wav))
        seg = x[int(lo * sr):int(hi * sr)]
        n = int(0.01 * sr)
        m = len(seg) // n
        if m < 2:
            return round((lo + hi) / 2, 3)
        env = (seg[: m * n].reshape(m, n) ** 2).mean(axis=1)
        return round(lo + (int(env.argmin()) + 0.5) * 0.01, 3)

    def save(self, recut=False, label=""):
        fps = self.proj["fps"]
        self.segs = media.grid(self.segs, fps)
        if recut:  # cut first, into a temp file, so a failed cut changes nothing
            W, H = self.proj["size"]
            cut = self.dir / self.proj["cut"]
            tmp = cut.with_name("cut.tmp" + cut.suffix)
            sw, sh = self.proj.get("source_size", [0, 0])
            media.cut(self.proj["source"], self.segs, str(tmp), fps, max_h=media.cut_height(sw, sh, W, H))
            tmp.replace(cut)
            (self.dir / "cut_proxy.mp4").unlink(missing_ok=True)
        (self.dir / "source_words.json").write_text(json.dumps(self.words, ensure_ascii=False), encoding="utf-8")
        self.proj["segments"] = [list(x) for x in self.segs]
        self.proj["duration"] = round(sum(b - a for a, b in self.segs), 3)
        (self.dir / "project.json").write_text(json.dumps(self.proj, indent=1, ensure_ascii=False), encoding="utf-8")
        cw = [{"w": w["w"], "s": w["s"], "e": w["e"]} for w in self.cut_words()]
        (self.dir / "words.json").write_text(json.dumps(cw, ensure_ascii=False), encoding="utf-8")
        from .cli import transcript_text
        (self.dir / "transcript.txt").write_text(transcript_text(cw), encoding="utf-8")
        if label:
            with open(self.dir / "review_log.txt", "a", encoding="utf-8") as f:
                f.write(label + "\n")

    def visible(self, k0: int, k1: int) -> bool:
        """Are all words k0..k1 still in the video (none hidden inside a cut)?"""
        shown = {w["k"] for w in self.cut_words()}
        return all(k in shown for k in range(k0, k1 + 1))


def stamp(work: Path) -> str:
    """Changes whenever the transcript, cuts or plan change."""
    parts = []
    for n in ("source_words.json", "project.json", "plan.json"):
        p = Path(work) / n
        parts.append(str(p.stat().st_mtime_ns) if p.exists() else "0")
    return "-".join(parts)


def clear_history(work: Path):
    import shutil
    shutil.rmtree(Path(work) / HISTORY, ignore_errors=True)


def _subtract(segs, a, b):
    out = []
    for s, e in segs:
        if e <= a or s >= b:
            out.append((s, e))
            continue
        if s < a - 0.05:
            out.append((s, round(a, 3)))
        if e > b + 0.05:
            out.append((round(b, 3), e))
    return [x for x in out if x[1] - x[0] > 0.04]  # keep short real words between two cuts
