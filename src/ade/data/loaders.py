"""Load dummy / real streams and turn them into model-ready `Dataset` objects."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import path_of
from .preprocess import StreamPreprocessor
from .synthetic import generate_all


@dataclass
class Dataset:
    name: str
    df: pd.DataFrame          # columns: seq, f0..fN, target
    meta: dict
    feature_cols: list

    @property
    def n(self) -> int:
        return len(self.df)


def _prepare(name: str, raw: pd.DataFrame, meta: dict, cfg: dict, drop=()) -> Dataset:
    pp = cfg["preprocess"]
    prep = StreamPreprocessor(pp["warmup"], pp["onehot_max_cardinality"], pp["clip"])
    X, y, info = prep.fit_transform(raw, target="target", drop=drop)
    df = X.copy()
    df["target"] = y
    df.insert(0, "seq", range(len(df)))
    meta = dict(meta)
    meta.update(n=len(df), n_features=X.shape[1], n_classes=int(y.nunique()),
                class_distribution={str(k): int(v) for k, v in y.value_counts().sort_index().items()})
    out = path_of(cfg, "processed")
    df.to_csv(out / f"{name}.csv", index=False)
    with open(out / f"{name}.info.json", "w", encoding="utf-8") as fh:
        json.dump({**info, "meta": meta}, fh, indent=2)
    print(f"  [prep ] {name:<24} n={len(df):>6}  features={X.shape[1]:>3}  classes={meta['n_classes']}")
    return Dataset(name, df, meta, list(X.columns))


def load_dummy(cfg: dict, only=None) -> list[Dataset]:
    print("Generating dummy streams ...")
    datasets = []
    for name, raw, meta in generate_all(cfg):
        if only and name not in only:
            continue
        datasets.append(_prepare(name, raw, meta, cfg))
    return datasets


def load_real(cfg: dict, only=None) -> list[Dataset]:
    raw_dir = path_of(cfg, "raw")
    datasets = []
    print(f"Loading real streams from {raw_dir} ...")
    for name, spec in cfg["real"]["datasets"].items():
        if only and name not in only:
            continue
        fp = raw_dir / spec["file"]
        if not fp.exists():
            print(f"  [skip ] {name}: {fp.name} not found (run  run.bat data  /  python scripts/download_real_data.py)")
            continue
        cap = spec.get("max_instances", cfg["real"]["max_instances"])
        raw = pd.read_csv(fp, nrows=cap)
        meta = {"name": name, "drift_type": "unknown (real-world)", "drift_points": [],
                "synthetic": False, "description": f"Real data from {fp.name}, first {cap} rows."}
        datasets.append(_prepare(name, raw, meta, cfg, drop=spec.get("drop", ())))
    if not datasets:
        raise SystemExit("No real datasets found in data/raw. Run:  run.bat data")
    return datasets
