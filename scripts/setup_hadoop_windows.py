#!/usr/bin/env python
"""Best-effort: fetch winutils.exe + hadoop.dll so Spark can write its streaming checkpoints on Windows.
Never fails the build - if the download is blocked the pipeline falls back to the local engine."""
import os
import sys
import urllib.request
from pathlib import Path

if os.name != "nt":
    sys.exit(0)

BIN = Path(__file__).resolve().parents[1] / "hadoop" / "bin"
BASE = "https://raw.githubusercontent.com/cdarlint/winutils/master/hadoop-3.3.5/bin/"
BIN.mkdir(parents=True, exist_ok=True)
for name in ("winutils.exe", "hadoop.dll"):
    dst = BIN / name
    if dst.exists() and dst.stat().st_size > 0:
        continue
    try:
        req = urllib.request.Request(BASE + name, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
            f.write(r.read())
        print(f"  downloaded {name}")
    except Exception as exc:
        print(f"  [warn] could not download {name}: {exc}")
        if dst.exists():
            dst.unlink()
sys.exit(0)
