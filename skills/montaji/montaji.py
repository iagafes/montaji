#!/usr/bin/env python3
"""Cross-platform launcher: python3 montaji.py <command> ...  (Windows: py montaji.py ...)"""
import os
import subprocess
import sys
from pathlib import Path

# Arabic file names, transcripts and console output need UTF-8 everywhere (Windows defaults to cp1252)
if not sys.flags.utf8_mode and os.environ.get("MONTAJI_UTF8") != "1":
    env = dict(os.environ, MONTAJI_UTF8="1", PYTHONUTF8="1")
    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv], env=env))

# montaji keeps its own Python libraries in ~/.montaji/venv (made by `montaji.py deps`), so a system
# Python that refuses pip installs (Homebrew, newer Linux) still works
HOME = Path(os.environ.get("MONTAJI_HOME") or Path.home() / ".montaji")
VENV = HOME / "venv"
VPY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
LIBS = ["numpy", "opencv-python", "uharfbuzz", "freetype-py", "openai-whisper", "yt-dlp"]


def deps():
    """Make ~/.montaji/venv and install the libraries montaji needs (ffmpeg is installed separately)."""
    if sys.version_info < (3, 10):
        sys.exit(f"montaji needs Python 3.10 or newer (this is {sys.version.split()[0]})")
    if not VPY.exists():
        print(f"making {VENV}")
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV)])
    subprocess.check_call([str(VPY), "-m", "pip", "install", "--upgrade", "pip"])
    subprocess.check_call([str(VPY), "-m", "pip", "install", "--upgrade", *LIBS])
    print("deps: ready (montaji now runs with " + str(VPY) + ")")
    print("ffmpeg: " + ("found" if __import__("shutil").which("ffmpeg") else
                        "MISSING (mac: brew install ffmpeg · windows: winget install ffmpeg · linux: apt install ffmpeg)"))


if len(sys.argv) > 1 and sys.argv[1] == "deps":
    deps()
    sys.exit(0)

# run inside montaji's own venv when it exists (and we're not already in it)
if VPY.exists() and Path(sys.prefix).resolve() != VENV.resolve() and os.environ.get("MONTAJI_NO_VENV") != "1":
    sys.exit(subprocess.call([str(VPY), "-X", "utf8", *sys.argv], env=dict(os.environ, MONTAJI_NO_VENV="1")))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "montaji"
    main()
