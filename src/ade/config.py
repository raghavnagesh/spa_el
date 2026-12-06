"""Configuration loading."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None, quick: bool = False) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if quick:
        _apply_quick(cfg)
    cfg["paths"] = {k: str((PROJECT_ROOT / v).resolve()) for k, v in cfg["paths"].items()}
    cfg["quick"] = quick
    return cfg


def _apply_quick(cfg: dict) -> None:
    """Small/fast settings for a smoke test."""
    cfg["dummy"]["n_instances"] = 3000
    cfg["dummy"]["datasets"] = ["sea_sudden", "blobs_imbalanced_drift"]
    cfg["stream"]["batch_size"] = 250
    cfg["real"]["max_instances"] = 3000
    for spec in cfg["real"]["datasets"].values():
        spec["max_instances"] = 3000
    cfg["evaluation"]["window"] = 250
    cfg["evaluation"]["detection_window"] = 600


def path_of(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    p.mkdir(parents=True, exist_ok=True)
    return p
