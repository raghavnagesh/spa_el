"""Locate Java (needed by Spark) and wire up HADOOP_HOME / Python for PySpark."""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from ..config import PROJECT_ROOT


def _java_major(java_exe: str) -> int | None:
    try:
        out = subprocess.run([java_exe, "-version"], capture_output=True, text=True, timeout=20)
    except Exception:
        return None
    m = re.search(r'version "(\d+)(?:\.(\d+))?', out.stderr + out.stdout)
    if not m:
        return None
    major = int(m.group(1))
    return int(m.group(2)) if major == 1 and m.group(2) else major


def _candidates():
    home = os.environ.get("JAVA_HOME")
    if home:
        yield Path(home)
    exe = shutil.which("java")
    if exe:
        yield Path(exe).resolve().parent.parent
    if os.name == "nt":
        for root in (r"C:\Program Files\Eclipse Adoptium", r"C:\Program Files\Microsoft",
                     r"C:\Program Files\Java", r"C:\Program Files\Zulu", r"C:\Program Files\Amazon Corretto"):
            for major in ("17", "11", "21", "8"):
                for p in sorted(glob.glob(os.path.join(root, f"*jdk*{major}*")), reverse=True):
                    yield Path(p)
    else:
        for p in glob.glob("/usr/lib/jvm/*"):
            yield Path(p)


def ensure_java() -> str | None:
    """Return a usable JAVA_HOME (and export it) or None if no Java >= 8 is found."""
    seen = set()
    for home in _candidates():
        exe = home / "bin" / ("java.exe" if os.name == "nt" else "java")
        if str(exe) in seen or not exe.exists():
            continue
        seen.add(str(exe))
        major = _java_major(str(exe))
        if major and major >= 8:
            os.environ["JAVA_HOME"] = str(home)
            os.environ["PATH"] = str(home / "bin") + os.pathsep + os.environ.get("PATH", "")
            if major > 21:
                print(f"  [spark] WARNING: Java {major} found; Spark 3.5 supports Java 8/11/17/21.")
            return str(home)
    return None


def setup_spark_env() -> None:
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    hadoop = PROJECT_ROOT / "hadoop"
    if os.name == "nt" and (hadoop / "bin" / "winutils.exe").exists():
        os.environ["HADOOP_HOME"] = str(hadoop)
        os.environ["PATH"] = str(hadoop / "bin") + os.pathsep + os.environ.get("PATH", "")
