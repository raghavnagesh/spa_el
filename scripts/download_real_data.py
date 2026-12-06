#!/usr/bin/env python
"""
Download real-world, drift-prone benchmark streams and dump them to  data/raw/*.csv

Every CSV has a final column called `target` (the class label) and keeps the
ORIGINAL ROW ORDER of the source, because row order *is* the time axis of a stream.

  name              source                                   rows      classes  why it is useful
  ----------------  ---------------------------------------  --------  -------  -----------------------------
  electricity       OpenML 151 (NSW Electricity / Elec2)      45,312    2        classic real concept drift
  airlines          OpenML 1169 (Airlines delay)              539,383   2        large, seasonal / recurring drift
  covertype         scikit-learn / UCI Forest CoverType       581,012   7        multiclass, spatial drift
  kddcup99          scikit-learn / KDD Cup 1999 (10 %)        494,021   5        intrusion detection, imbalance, bursts
  gas_sensor_drift  UCI #270 Gas Sensor Array Drift           13,910    6        real IoT sensor drift (10 batches / 36 months)

Usage
  python scripts/download_real_data.py                  # everything
  python scripts/download_real_data.py --only electricity gas_sensor_drift
  python scripts/download_real_data.py --max-rows 100000   # cap rows per dataset
  python scripts/download_real_data.py --force             # re-download
  python scripts/download_real_data.py --list

Needs: internet access, pandas, scikit-learn.  Each dataset is independent: a failure
in one does not stop the others.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = RAW / "_cache"          # sklearn download cache (can be deleted afterwards)

UCI_GAS_URL = "https://archive.ics.uci.edu/static/public/270/gas+sensor+array+drift+dataset.zip"

# KDD Cup 99 attack -> 5 standard categories
KDD_GROUPS = {
    "normal": "normal",
    **{a: "dos" for a in ("back", "land", "neptune", "pod", "smurf", "teardrop")},
    **{a: "probe" for a in ("ipsweep", "nmap", "portsweep", "satan")},
    **{a: "r2l" for a in ("ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
                          "warezclient", "warezmaster")},
    **{a: "u2r" for a in ("buffer_overflow", "loadmodule", "perl", "rootkit")},
}


# --------------------------------------------------------------------------- helpers
def _decode_bytes(df: pd.DataFrame) -> pd.DataFrame:
    """sklearn's KDD frame stores strings as bytes - decode them."""
    for c in df.columns:
        if df[c].dtype == object:
            sample = df[c].dropna().head(1)
            if len(sample) and isinstance(sample.iloc[0], (bytes, bytearray)):
                df[c] = df[c].map(lambda v: v.decode("utf-8", "ignore") if isinstance(v, (bytes, bytearray)) else v)
    return df


def _openml(data_id: int, target: str | None = None) -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    last = None
    for parser in ("auto", "liac-arff"):
        try:
            bunch = fetch_openml(data_id=data_id, as_frame=True, parser=parser, data_home=str(CACHE))
            df = bunch.frame.copy()
            tgt = target or (bunch.target_names[0] if bunch.target_names else df.columns[-1])
            cols = [c for c in df.columns if c != tgt] + [tgt]
            df = df[cols].rename(columns={tgt: "target"})
            for c in df.columns:                      # categoricals -> plain strings
                if str(df[c].dtype) == "category":
                    df[c] = df[c].astype(str)
            return df
        except Exception as exc:                      # try the next parser
            last = exc
    raise RuntimeError(f"OpenML id {data_id} failed: {last}")


# --------------------------------------------------------------------------- loaders
def get_electricity() -> pd.DataFrame:
    return _openml(151)                               # label: UP / DOWN


def get_airlines() -> pd.DataFrame:
    return _openml(1169, target="Delay")              # label: 0 / 1 (delayed)


def get_covertype() -> pd.DataFrame:
    from sklearn.datasets import fetch_covtype

    b = fetch_covtype(as_frame=True, shuffle=False, data_home=str(CACHE))
    df = b.frame.copy()
    return df.rename(columns={"Cover_Type": "target"})


def get_kddcup99() -> pd.DataFrame:
    from sklearn.datasets import fetch_kddcup99

    b = fetch_kddcup99(subset=None, percent10=True, shuffle=False, as_frame=True, data_home=str(CACHE))
    df = _decode_bytes(b.frame.copy())
    label_col = "labels" if "labels" in df.columns else df.columns[-1]
    lab = df[label_col].astype(str).str.strip().str.rstrip(".")
    df["target"] = lab.map(KDD_GROUPS).fillna("other")
    return df.drop(columns=[label_col])


def get_gas_sensor_drift() -> pd.DataFrame:
    """UCI Gas Sensor Array Drift: 13,910 measurements, 16 chemical sensors x 8 features,
    10 chronological batches collected over 36 months (genuine sensor drift)."""
    req = urllib.request.Request(UCI_GAS_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        blob = resp.read()
    zf = zipfile.ZipFile(io.BytesIO(blob))
    names = sorted((n for n in zf.namelist() if re.search(r"batch\d+\.dat$", n)),
                   key=lambda n: int(re.search(r"batch(\d+)\.dat$", n).group(1)))
    if not names:
        raise RuntimeError("batch*.dat not found in the UCI archive")
    rows = []
    for n in names:
        batch = int(re.search(r"batch(\d+)\.dat$", n).group(1))
        for line in zf.read(n).decode("utf-8", "ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            head, rest = line.split(";", 1)               # "<gas>;<concentration> 1:v 2:v ..."
            toks = rest.split()
            rec = {"batch_id": batch, "target": int(head)}  # concentration (toks[0]) is dropped
            for t in toks[1:]:
                k, v = t.split(":")
                rec[f"sensor_{int(k):03d}"] = float(v)
            rows.append(rec)
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c != "target"] + ["target"]
    return df[cols]


DATASETS = {
    "electricity": dict(fn=get_electricity, source="OpenML data_id=151 (Harries, 1999; NSW electricity market)"),
    "airlines": dict(fn=get_airlines, source="OpenML data_id=1169 (Airlines flight delay)"),
    "covertype": dict(fn=get_covertype, source="UCI Covertype via sklearn.datasets.fetch_covtype"),
    "kddcup99": dict(fn=get_kddcup99, source="KDD Cup 1999 (10%) via sklearn.datasets.fetch_kddcup99"),
    "gas_sensor_drift": dict(fn=get_gas_sensor_drift, source=UCI_GAS_URL),
}


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(DATASETS), help="download just these")
    ap.add_argument("--max-rows", type=int, default=None, help="keep only the first N rows per dataset")
    ap.add_argument("--force", action="store_true", help="re-download even if the CSV exists")
    ap.add_argument("--list", action="store_true", help="list datasets and exit")
    ap.add_argument("--keep-cache", action="store_true", help="keep data/raw/_cache")
    args = ap.parse_args()

    if args.list:
        for k, v in DATASETS.items():
            print(f"{k:<18} {v['source']}")
        return 0

    RAW.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    ok, failed = [], []
    for name in (args.only or list(DATASETS)):
        spec, out = DATASETS[name], RAW / f"{name}.csv"
        if out.exists() and not args.force:
            print(f"[skip] {name}: {out.name} already exists (use --force to re-download)")
            ok.append(name)
            continue
        print(f"[get ] {name}  <-  {spec['source']}")
        t0 = time.time()
        try:
            df = spec["fn"]()
            if args.max_rows:
                df = df.head(args.max_rows)
            df.to_csv(out, index=False)
            manifest[name] = {
                "file": out.name, "rows": int(len(df)), "columns": int(df.shape[1]) - 1,
                "classes": int(df["target"].nunique()), "source": spec["source"],
                "downloaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            print(f"       saved {out.relative_to(ROOT)}  rows={len(df):,}  features={df.shape[1]-1}  "
                  f"classes={df['target'].nunique()}  ({time.time()-t0:.0f}s)")
            ok.append(name)
        except Exception as exc:
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            failed.append(name)

    manifest_path.write_text(json.dumps(manifest, indent=2))
    if not args.keep_cache:
        import shutil
        shutil.rmtree(CACHE, ignore_errors=True)

    print(f"\nDone. ok={ok}  failed={failed}")
    print(f"Files are in: {RAW}")
    if failed:
        print("Some downloads failed (offline / proxy / site down?). Re-run later; successful ones are kept.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
