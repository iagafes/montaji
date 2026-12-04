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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "montaji"
    main()
