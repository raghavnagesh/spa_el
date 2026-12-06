"""Dummy (synthetic) non-stationary streams with known drift points.

Stationary / sudden / gradual / recurring drift on the SEA concepts, plus a
multi-class, class-imbalanced stream with sudden + incremental drift.
Every generator returns (DataFrame[f0..fN, target], meta).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# label = 1 if x[a] + x[b] <= theta.  Different (a, b) pairs make the drift "real"
# (p(y|x) changes), not just a shifted threshold.
SEA_CONCEPTS = [(0, 1, 8.0), (1, 2, 9.0), (0, 2, 7.0), (0, 1, 9.5)]
N_FEATURES_SEA = 5  # 3 SEA features + 2 irrelevant ones


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _switch_prob(t: np.ndarray, pos: int, width: int) -> np.ndarray:
    """P(new concept) at time t. width<=1 -> abrupt switch at `pos`."""
    if width <= 1:
        return (t >= pos).astype(float)
    p = _sigmoid(4.0 * (t - pos) / width)
    p = np.where(t >= pos + width, 1.0, p)
    p = np.where(t <= pos - width, 0.0, p)
    return p


def _sea_stream(n, rng, sequence, positions, width, noise):
    X = rng.uniform(0, 10, size=(n, N_FEATURES_SEA))
    t = np.arange(n)
    idx = np.zeros(n, dtype=int)
    for pos in positions:
        idx += (rng.random(n) < _switch_prob(t, pos, width)).astype(int)
    concept = np.asarray(sequence)[idx]
    y = np.zeros(n, dtype=int)
    for c in np.unique(concept):
        a, b, theta = SEA_CONCEPTS[c]
        m = concept == c
        y[m] = (X[m, a] + X[m, b] <= theta).astype(int)
    flip = rng.random(n) < noise
    y = np.where(flip, 1 - y, y)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(N_FEATURES_SEA)])
    df["target"] = y
    return df


def _meta(name, df, drift_type, positions, width, description):
    return {
        "name": name,
        "drift_type": drift_type,
        "drift_points": [{"pos": int(p), "width": int(width)} for p in positions],
        "n": int(len(df)),
        "n_features": int(df.shape[1] - 1),
        "n_classes": int(df["target"].nunique()),
        "description": description,
        "synthetic": True,
    }


def sea_stationary(n, seed, noise):
    rng = np.random.default_rng(seed)
    df = _sea_stream(n, rng, [0], [], 1, noise)
    return df, _meta("sea_stationary", df, "none", [], 1, "SEA concept 0 only (control stream).")


def sea_sudden(n, seed, noise):
    rng = np.random.default_rng(seed + 1)
    pos = [n // 4, n // 2, 3 * n // 4]
    df = _sea_stream(n, rng, [0, 1, 2, 3], pos, 1, noise)
    return df, _meta("sea_sudden", df, "sudden", pos, 1, "Concepts 0->1->2->3, abrupt switches.")


def sea_gradual(n, seed, noise):
    rng = np.random.default_rng(seed + 2)
    pos = [n // 4, n // 2, 3 * n // 4]
    width = max(2, n // 16)
    df = _sea_stream(n, rng, [0, 1, 2, 3], pos, width, noise)
    return df, _meta("sea_gradual", df, "gradual", pos, width,
                     "Concepts 0->1->2->3, sigmoid mixing over a transition zone.")


def sea_recurring(n, seed, noise):
    rng = np.random.default_rng(seed + 3)
    pos = [n // 4, n // 2, 3 * n // 4]
    df = _sea_stream(n, rng, [0, 1, 0, 1], pos, 1, noise)
    return df, _meta("sea_recurring", df, "recurring", pos, 1, "Concepts 0->1->0->1 (recurring).")


def blobs_imbalanced_drift(n, seed, noise):
    """4-class Gaussian blobs, imbalanced priors, sudden drift then incremental drift."""
    rng = np.random.default_rng(seed + 4)
    n_classes, n_feat = 4, 5
    M0 = rng.normal(0, 2.5, (n_classes, n_feat))
    M1 = np.roll(M0, 1, axis=0)             # classes swap places (sudden drift)
    M2 = rng.normal(0, 2.5, (n_classes, n_feat))  # new target for the incremental drift
    pri0 = np.array([0.60, 0.25, 0.10, 0.05])
    pri1 = np.array([0.10, 0.10, 0.30, 0.50])  # prior shift together with the sudden drift
    p1, p2, w = n // 3, 2 * n // 3, max(2, n // 6)
    t = np.arange(n)
    a2 = _switch_prob(t, p2, w)[:, None, None]
    cur = np.where(t[:, None, None] >= p1, M1[None], M0[None])
    mu = (1 - a2) * cur + a2 * M2[None]
    pri = np.where((t >= p1)[:, None], pri1[None], pri0[None])
    u = rng.random(n)[:, None]
    y = (u > np.cumsum(pri, axis=1)).sum(axis=1).clip(0, n_classes - 1)
    X = mu[np.arange(n), y] + rng.normal(0, 1.0, (n, n_feat))
    flip = rng.random(n) < noise / 2
    y = np.where(flip, rng.integers(0, n_classes, n), y)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_feat)])
    df["target"] = y
    meta = _meta("blobs_imbalanced_drift", df, "sudden+incremental", [p1, p2], 1,
                 "4 imbalanced classes; sudden drift at n/3, incremental drift around 2n/3.")
    meta["drift_points"] = [{"pos": int(p1), "width": 1}, {"pos": int(p2), "width": int(w)}]
    return df, meta


GENERATORS = {
    "sea_stationary": sea_stationary,
    "sea_sudden": sea_sudden,
    "sea_gradual": sea_gradual,
    "sea_recurring": sea_recurring,
    "blobs_imbalanced_drift": blobs_imbalanced_drift,
}


def generate_all(cfg: dict, out_dir: Path | None = None):
    """Generate the configured dummy streams; write CSV + meta JSON to data/dummy."""
    from ..config import path_of

    out_dir = Path(out_dir) if out_dir else path_of(cfg, "dummy")
    out_dir.mkdir(parents=True, exist_ok=True)
    n, noise, seed = cfg["dummy"]["n_instances"], cfg["dummy"]["noise"], cfg["seed"]
    outputs = []
    for name in cfg["dummy"]["datasets"]:
        if name not in GENERATORS:
            raise KeyError(f"Unknown dummy dataset '{name}'. Options: {list(GENERATORS)}")
        df, meta = GENERATORS[name](n, seed, noise)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        with open(out_dir / f"{name}.meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        outputs.append((name, df, meta))
        print(f"  [dummy] {name:<24} n={len(df):>6}  drift={meta['drift_type']}")
    return outputs
