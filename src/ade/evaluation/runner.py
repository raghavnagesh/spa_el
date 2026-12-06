"""Prequential (test-then-train) micro-batch runner shared by the local and Spark engines."""
from __future__ import annotations

import json
import pickle
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import psutil


@dataclass
class RunResult:
    dataset: str
    engine: str
    predictions: pd.DataFrame      # seq, y_true, <one column per model>
    batch_metrics: pd.DataFrame    # one row per (model, batch)
    batch_info: pd.DataFrame       # one row per batch (all models together)
    drift_events: dict             # model -> list of events
    weight_logs: dict              # model -> list of {t, weights, scores}
    wall_seconds: float
    meta: dict


class StreamRunner:
    def __init__(self, dataset: str, engine: str, models: dict, feature_cols: list,
                 meta: dict | None = None, memory_every: int = 4):
        self.dataset, self.engine, self.models = dataset, engine, models
        self.feature_cols, self.meta, self.memory_every = feature_cols, meta or {}, memory_every
        self.rows: list[dict] = []
        self.info: list[dict] = []
        self._preds = {name: [] for name in models}
        self._y: list[int] = []
        self._seq: list[int] = []
        self.class_counts: Counter = Counter()
        self.majority = 0
        self._n_batches = 0
        self._proc = psutil.Process()
        self._proc.cpu_percent(None)
        self._t0 = time.perf_counter()

    # ------------------------------------------------------------------
    def process_batch(self, pdf: pd.DataFrame, batch_id: int, extra: dict | None = None) -> None:
        t_batch = time.perf_counter()
        feats = pdf[self.feature_cols].to_dict("records")
        y = pdf["target"].astype(int).tolist()
        seq = pdf["seq"].astype(int).tolist()
        n = len(y)
        y_arr = np.asarray(y)
        fallback = self.majority            # used while a model has not learned anything yet
        sample_mem = (self._n_batches % self.memory_every == 0)

        for name, model in self.models.items():
            preds = []
            t0 = time.perf_counter()
            for xi, yi in zip(feats, y):
                try:
                    p = model.predict_one(xi)
                except Exception:
                    p = None
                preds.append(fallback if p is None else int(p))
                model.learn_one(xi, yi)
            dt = time.perf_counter() - t0
            self._preds[name].extend(preds)
            row = {
                "dataset": self.dataset, "engine": self.engine, "model": name, "batch_id": batch_id,
                "n": n, "batch_accuracy": float((np.asarray(preds) == y_arr).mean()),
                "process_seconds": dt,
                "throughput_ips": n / dt if dt > 0 else np.nan,
                "latency_ms_per_instance": 1000.0 * dt / n,
                "model_size_mb": np.nan,
            }
            if sample_mem:
                try:  # serialized size = cheap, comparable proxy for model memory
                    row["model_size_mb"] = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / 1e6
                except Exception:
                    pass
            self.rows.append(row)

        self._seq.extend(seq)
        self._y.extend(y)
        self.class_counts.update(y)
        self.majority = self.class_counts.most_common(1)[0][0]
        info = {
            "dataset": self.dataset, "engine": self.engine, "batch_id": batch_id, "n": n,
            "batch_total_seconds": time.perf_counter() - t_batch,
            "rss_mb": self._proc.memory_info().rss / 1e6,
            "cpu_percent": self._proc.cpu_percent(None),
        }
        if extra:
            info.update(extra)
        self.info.append(info)
        self._n_batches += 1

    # ------------------------------------------------------------------
    def finalize(self) -> RunResult:
        pred_df = pd.DataFrame({"seq": self._seq, "y_true": self._y, **self._preds})
        pred_df = pred_df.sort_values("seq").reset_index(drop=True)
        events = {n: list(getattr(m, "drift_events", [])) for n, m in self.models.items()
                  if hasattr(m, "drift_events")}
        weights = {n: list(getattr(m, "weight_log", [])) for n, m in self.models.items()
                   if hasattr(m, "weight_log")}
        return RunResult(self.dataset, self.engine, pred_df, pd.DataFrame(self.rows),
                         pd.DataFrame(self.info), events, weights,
                         time.perf_counter() - self._t0, self.meta)


def save_result(res: RunResult, results_dir: Path) -> Path:
    out = Path(results_dir) / res.engine / res.dataset
    out.mkdir(parents=True, exist_ok=True)
    res.predictions.to_csv(out / "predictions.csv", index=False)
    res.batch_metrics.to_csv(out / "batch_metrics.csv", index=False)
    res.batch_info.to_csv(out / "batch_info.csv", index=False)
    with open(out / "drift_events.json", "w", encoding="utf-8") as fh:
        json.dump(res.drift_events, fh, indent=1)
    with open(out / "weights.json", "w", encoding="utf-8") as fh:
        json.dump(res.weight_logs, fh)
    return out
