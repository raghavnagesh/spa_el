"""Metrics: prequential accuracy, P/R/F1, kappa, drift-recovery time, detection delay,
throughput, latency and memory."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

from .runner import RunResult


def windowed_accuracy(correct: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(correct).rolling(window, min_periods=1).mean().to_numpy()


def recovery_times(correct: np.ndarray, drift_points: list, window: int, frac: float):
    """Instances needed after each drift (measured from its centre) until the windowed
    accuracy is back to >= frac * pre-drift accuracy.  Returns list of (time, recovered).
    0 = accuracy never fell below the threshold.  Unrecovered drifts are censored at the
    distance to the next drift / end of stream."""
    n = len(correct)
    acc = windowed_accuracy(correct, window)
    out = []
    for k, dp in enumerate(drift_points):
        pos, width = dp["pos"], dp["width"]
        pre_end = max(0, pos - width)
        pre_start = max(0, pre_end - window)
        if pre_end - pre_start < window // 2:
            continue
        base = correct[pre_start:pre_end].mean()
        target = frac * base
        horizon = (drift_points[k + 1]["pos"] - drift_points[k + 1]["width"]) if k + 1 < len(drift_points) else n
        horizon = min(max(horizon, pos + 1), n)
        seg = acc[pos:horizon]
        below = np.where(seg < target)[0]
        if len(below) == 0:
            out.append((0, True))
            continue
        d0 = below[0]
        back = np.where(seg[d0:] >= target)[0]
        if len(back):
            out.append((int(d0 + back[0]), True))
        else:
            out.append((int(horizon - pos), False))
    return out


def detection_stats(events: list, drift_points: list, window: int):
    """Detection delay of ensemble-level alarms + number of false alarms."""
    ens = sorted(e["t"] for e in events if e["kind"] == "ensemble")
    delays, hit = [], set()
    for dp in drift_points:
        lo, hi = dp["pos"] - dp["width"], dp["pos"] + window
        cand = [t for t in ens if lo <= t <= hi]
        if cand:
            delays.append(max(0, cand[0] - dp["pos"]))
            hit.update(cand)
    false_alarms = len([t for t in ens if t not in hit and not any(
        dp["pos"] - dp["width"] <= t <= dp["pos"] + window for dp in drift_points)])
    return delays, len(ens), false_alarms


def summarize(res: RunResult, cfg: dict) -> pd.DataFrame:
    ev = cfg["evaluation"]
    preds = res.predictions.sort_values("seq").reset_index(drop=True)
    y = preds["y_true"].to_numpy()
    drift_points = res.meta.get("drift_points", [])
    models = [c for c in preds.columns if c not in ("seq", "y_true")]
    rows = []
    for m in models:
        yp = preds[m].to_numpy()
        correct = (yp == y).astype(float)
        p, r, f1, _ = precision_recall_fscore_support(y, yp, average="macro", zero_division=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kappa = cohen_kappa_score(y, yp)
        bm = res.batch_metrics[res.batch_metrics["model"] == m]
        total_s, n_total = bm["process_seconds"].sum(), bm["n"].sum()
        row = {
            "dataset": res.dataset, "engine": res.engine, "model": m, "instances": int(n_total),
            "accuracy": correct.mean(), "precision_macro": p, "recall_macro": r, "f1_macro": f1,
            "kappa": kappa,
            "throughput_ips": n_total / total_s if total_s > 0 else np.nan,
            "latency_ms_mean": 1000.0 * total_s / n_total,
            "latency_ms_p95": bm["latency_ms_per_instance"].quantile(0.95),
            "model_size_mb_max": bm["model_size_mb"].max(),
        }
        # --- drift recovery (synthetic streams with known drift points)
        if drift_points:
            rec = recovery_times(correct, drift_points, ev["recovery_window"], ev["recovery_fraction"])
            row["recovery_time_mean"] = float(np.mean([t for t, _ in rec])) if rec else np.nan
            row["unrecovered_drifts"] = int(sum(1 for _, ok in rec if not ok)) if rec else np.nan
        else:
            row["recovery_time_mean"], row["unrecovered_drifts"] = np.nan, np.nan
        # --- detection (models that expose drift events)
        events = res.drift_events.get(m)
        if events is not None:
            delays, n_alarms, n_false = detection_stats(events, drift_points, ev["detection_window"])
            row["drift_alarms"] = n_alarms
            row["detection_delay_mean"] = float(np.mean(delays)) if delays else np.nan
            row["false_alarms"] = n_false if res.meta.get("synthetic") else np.nan
            row["member_resets"] = sum(1 for e in events if e["kind"] != "ensemble")
        rows.append(row)

    df = pd.DataFrame(rows)
    info = res.batch_info
    df["rss_mb_max"] = info["rss_mb"].max()
    df["pipeline_throughput_ips"] = info["n"].sum() / res.wall_seconds if res.wall_seconds else np.nan
    if "e2e_latency_s" in info.columns:
        df["e2e_latency_s_mean"] = info["e2e_latency_s"].mean()
        df["e2e_latency_s_p95"] = info["e2e_latency_s"].quantile(0.95)
    return df
