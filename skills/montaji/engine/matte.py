"""Person cut-out for video: what is the person and what is the background, frame by frame.

Used by everything that needs depth: an element behind the person ("behind": true), the depth camera moves
(rack, dolly, parallax, orbit, crane). Backends, best first:
  vision : macOS's own person segmentation (Apple Vision) through a tiny helper montaji compiles once
           (engine/matte.swift -> ~/.montaji/bin). No download, fast, soft hair edges.
  onnx   : a model file you put in ~/.montaji/models (or rembg's ~/.u2net): a person-matting model
           (any *modnet*.onnx), isnet-general-use.onnx or birefnet-portrait.onnx. Slower, works everywhere.
Masks are cached per frame in <work>/.matte/ so a second render is fast.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
BIN = Path("~/.montaji/bin").expanduser()
MODEL_DIRS = [Path("~/.montaji/models").expanduser(), Path("~/.u2net").expanduser()]
MODEL_NAMES = ["*modnet*.onnx", "isnet-general-use.onnx", "birefnet-portrait.onnx", "BiRefNet*.onnx"]
CACHE_VER = "1"


class Missing(RuntimeError):
    """No way to cut the person out on this machine."""


def _build_helper(src: Path, exe: Path, swiftc: str) -> Path | None:
    try:
        exe.parent.mkdir(parents=True, exist_ok=True)
        tmp = exe.with_name(exe.name + f".tmp{os.getpid()}")
        mc = Path(tempfile.gettempdir()) / "montaji-swift-cache"  # the compiler's own cache: somewhere writable
        r = subprocess.run([swiftc, "-O", "-module-cache-path", str(mc), str(src), "-o", str(tmp)], capture_output=True,
                           text=True, timeout=300, env={**os.environ, "CLANG_MODULE_CACHE_PATH": str(mc)})
    except (OSError, subprocess.SubprocessError) as e:
        print(f"matte: could not build the macOS cut-out helper in {exe.parent} ({e})", file=sys.stderr)
        return None
    if r.returncode != 0 or not tmp.exists():
        print(f"matte: could not build the macOS cut-out helper ({(r.stderr or '').strip().splitlines()[-1:] or ''})", file=sys.stderr)
        tmp.unlink(missing_ok=True)
        return None
    try:
        os.replace(tmp, exe)
    except OSError as e:
        print(f"matte: could not place the cut-out helper in {exe.parent} ({e})", file=sys.stderr)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    for old in exe.parent.glob("montaji-matte-*"):
        if old != exe and ".tmp" not in old.name:  # an older build of the helper
            try:
                old.unlink()
            except OSError:
                pass
    return exe


def _vision_bin() -> Path | None:
    """The compiled helper (built from matte.swift the first time; rebuilt when the source changes).
    Kept in ~/.montaji/bin; when that is not writable (an assistant's sandbox), in the temp folder."""
    if sys.platform != "darwin":
        return None
    src = ROOT / "matte.swift"
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    dirs = [BIN, Path(tempfile.gettempdir()) / "montaji-bin"]
    for d in dirs:
        if (d / f"montaji-matte-{tag}").exists():
            return d / f"montaji-matte-{tag}"
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None
    for d in dirs:
        exe = _build_helper(src, d / f"montaji-matte-{tag}", swiftc)
        if exe is not None:
            return exe
    return None


def _onnx_model() -> Path | None:
    env = os.environ.get("MONTAJI_MATTE")
    if env and Path(env).expanduser().is_file():
        return Path(env).expanduser()
    for pat in MODEL_NAMES:
        for d in MODEL_DIRS:
            hit = sorted(d.glob(pat)) if d.exists() else []
            if hit:
                return hit[0]
    return None


def _engine_id(kind: str) -> str:
    """Which exact cut-out made a cached mask: the helper's source, or the model file."""
    if kind == "vision":
        return hashlib.sha256((ROOT / "matte.swift").read_bytes()).hexdigest()[:12]
    m = _onnx_model()
    if m is None:
        return "none"
    st = m.stat()
    key = (str(m.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _SHA:  # the model's content, read once per run
        h = hashlib.sha256()
        with open(m, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        _SHA[key] = h.hexdigest()[:16]
    return _SHA[key]


_SHA: dict = {}


def available() -> str | None:
    """Which cut-out this machine has: 'vision', 'onnx' or None."""
    if sys.platform == "darwin" and (_vision_bin() is not None):
        return "vision"
    if _onnx_model() is not None:
        try:
            import onnxruntime  # noqa: F401
            return "onnx"
        except ImportError:
            return None
    return None


class _Vision:
    def __init__(self, W, H, quality):
        exe = _vision_bin()
        if exe is None:
            raise Missing("the macOS cut-out helper could not be built (needs Xcode command line tools: xcode-select --install)")
        self.W, self.H = W, H
        self.p = subprocess.Popen([str(exe), str(W), str(H), quality], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        self.p.stdin.write(np.ascontiguousarray(rgb, np.uint8).tobytes())
        self.p.stdin.flush()
        hd = self.p.stdout.read(8)
        if len(hd) < 8:
            raise RuntimeError("the cut-out helper stopped")
        w, h = int.from_bytes(hd[:4], "little"), int.from_bytes(hd[4:], "little")
        if h == 0:  # the helper could not read this frame: an error, never an empty (cacheable) mask
            raise RuntimeError("the macOS cut-out failed on a frame")
        m = np.frombuffer(self.p.stdout.read(w * h), np.uint8).reshape(h, w)
        return cv2.resize(m, (self.W, self.H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(5)
        except Exception:
            self.p.kill()


class _Onnx:
    def __init__(self, W, H):
        import onnxruntime as ort
        self.path = _onnx_model()
        if self.path is None:
            raise Missing("no cut-out model (put a person-matting .onnx in ~/.montaji/models)")
        self.W, self.H = W, H
        self.s = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
        i = self.s.get_inputs()[0]
        shp = [d if isinstance(d, int) else None for d in i.shape]
        self.size = (shp[3] or 512, shp[2] or 512) if len(shp) == 4 else (512, 512)
        self.name = i.name
        nm = self.path.name.lower()
        self.kind = "modnet" if "modnet" in nm else ("isnet" if "isnet" in nm else "birefnet")

    def __call__(self, rgb):
        x = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        if self.kind == "modnet":
            x = (x - 0.5) / 0.5
        elif self.kind == "isnet":
            x = x - 0.5
        else:
            x = (x - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        o = np.asarray(self.s.run(None, {self.name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0]).squeeze()
        if self.kind == "birefnet":
            o = 1 / (1 + np.exp(-o))
        elif self.kind == "isnet":
            o = (o - o.min()) / (o.max() - o.min() + 1e-6)
        return np.clip(cv2.resize(o.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR), 0, 1)

    def close(self):
        pass


class Matte:
    """mask(frame, key) -> float32 HxW (1 = person). key = a stable frame id for the cache (or None)."""

    def __init__(self, W: int, H: int, cache: Path | None = None, quality: str = "accurate", source_id: str = ""):
        kind = available()
        if kind is None:
            raise Missing("no person cut-out here: on a Mac install the Xcode command line tools "
                          "(xcode-select --install); elsewhere put a person-matting .onnx in ~/.montaji/models")
        self.kind, self.W, self.H = kind, W, H
        self.eng = None
        self.quality = quality
        self.lock = threading.Lock()
        self.prev, self.prev_key = None, None
        self.dir = None
        self.source_id = source_id
        if cache is not None:
            tag = hashlib.sha256(f"{CACHE_VER}|{kind}|{_engine_id(kind)}|{quality}|{W}x{H}|{source_id}".encode()).hexdigest()[:16]
            self.dir = cache / tag
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                print(f"matte: could not keep the masks ({e}); the cut-out goes on without saving them", file=sys.stderr)
                self.dir = None

    def _engine(self):
        if self.eng is None:
            self.eng = _Vision(self.W, self.H, self.quality) if self.kind == "vision" else _Onnx(self.W, self.H)
        return self.eng

    def mask(self, frame: np.ndarray, key: int | None = None) -> np.ndarray:
        with self.lock:
            f = self.dir / f"{key:07d}.png" if (self.dir is not None and key is not None) else None
            m = None
            if f is not None and f.exists():
                got = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if got is not None and got.shape == (self.H // 2, self.W // 2):
                    m = cv2.resize(got, (self.W, self.H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
            if m is None:
                m = self._run(frame)
                f = self.dir / f"{key:07d}.png" if (self.dir is not None and key is not None) else None
                # steady edges: a little of the previous frame's mask (only for the very next frame)
                if self.prev is not None and key is not None and self.prev_key == key - 1:
                    m = 0.7 * m + 0.3 * self.prev
                if f is not None:
                    small = cv2.resize((m * 255).astype(np.uint8), (self.W // 2, self.H // 2), interpolation=cv2.INTER_AREA)
                    tmp = f.with_name(f.stem + f".{os.getpid()}.png")
                    try:
                        if not cv2.imwrite(str(tmp), small):
                            raise OSError("write refused")
                        os.replace(tmp, f)
                    except (OSError, cv2.error) as e:
                        print(f"matte: could not keep the masks ({e}); the cut-out goes on without saving them", file=sys.stderr)
                        self.dir = None
            self.prev, self.prev_key = m, key
            return m

    def _run(self, frame):
        """One frame through the cut-out. If Apple Vision fails and a model file is set up, carry on with it."""
        try:
            return self._engine()(frame)
        except (RuntimeError, OSError):  # a failed frame, or the helper stopped
            if self.kind != "vision" or _onnx_model() is None:
                raise
            try:
                import onnxruntime  # noqa: F401
            except ImportError:
                raise RuntimeError("the macOS cut-out failed and onnxruntime is not installed for the model file")
            print("matte: Apple Vision failed; going on with the model file", file=sys.stderr)
            self.close()
            self.kind, self.prev, self.prev_key = "onnx", None, None
            if self.dir is not None:  # its own cache: masks from another engine never mix
                tag = hashlib.sha256(f"{CACHE_VER}|onnx|{_engine_id('onnx')}|{self.quality}|{self.W}x{self.H}|{self.source_id}".encode()).hexdigest()[:16]
                self.dir = self.dir.parent / tag
                try:
                    self.dir.mkdir(parents=True, exist_ok=True)
                except OSError:
                    self.dir = None
            return self._engine()(frame)

    def close(self):
        if self.eng is not None:
            self.eng.close()
            self.eng = None


def fill_background(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The frame with the person painted out (a soft guess of the wall behind), for camera moves that
    shift the background away from the person. Done small and blurred: it is only ever seen at the edges."""
    H, W = frame.shape[:2]
    k = 4
    small = cv2.resize(frame, (W // k, H // k), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, (W // k, H // k), interpolation=cv2.INTER_AREA)
    hole = (cv2.dilate((m > 0.15).astype(np.uint8), np.ones((7, 7), np.uint8)) * 255)
    filled = cv2.inpaint(small, hole, 5, cv2.INPAINT_TELEA)
    filled = cv2.GaussianBlur(filled, (0, 0), 3)
    big = cv2.resize(filled, (W, H), interpolation=cv2.INTER_LINEAR)
    a = cv2.resize(hole, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
    return (frame.astype(np.float32) * (1 - a) + big.astype(np.float32) * a).astype(np.uint8)
