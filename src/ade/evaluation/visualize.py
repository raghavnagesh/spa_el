"""Matplotlib figures (accuracy over time, summary bars, trade-offs, AES weights)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import windowed_accuracy  # noqa: E402

AES_NAME = "AES (proposed)"


def _colors(models):
    cmap = plt.get_cmap("tab10")
    out, i = {}, 0
    for m in models:
        if m == AES_NAME:
            out[m] = "#d62728"
        else:
            out[m] = cmap(i % 10 if i % 10 != 3 else 9)
            i += 1
    return out


def _mark_drifts(ax, meta):
    for dp in meta.get("drift_points", []):
        if dp["width"] > 1:
            ax.axvspan(dp["pos"] - dp["width"], dp["pos"] + dp["width"], color="grey", alpha=0.15)
        ax.axvline(dp["pos"], color="k", ls="--", lw=0.9, alpha=0.7)


def plot_accuracy_curves(res, window: int, out: Path) -> Path:
    preds = res.predictions.sort_values("seq")
    models = [c for c in preds.columns if c not in ("seq", "y_true")]
    col = _colors(models)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    lows = []
    for m in models:
        acc = windowed_accuracy((preds[m] == preds["y_true"]).to_numpy().astype(float), window)
        lows.append(acc[window:].min() if len(acc) > window else acc.min())
        ax.plot(preds["seq"], acc, label=m, color=col[m],
                lw=2.4 if m == AES_NAME else 1.1, alpha=1 if m == AES_NAME else 0.8,
                zorder=5 if m == AES_NAME else 2)
    _mark_drifts(ax, res.meta)
    ax.set_title(f"Prequential accuracy (window={window}) - {res.dataset} [{res.engine}]")
    ax.set_xlabel("instance"); ax.set_ylabel("accuracy"); ax.grid(alpha=0.3)
    ax.set_ylim(max(0.0, min(lows) - 0.05), 1.0)   # ignore the cold-start transient
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_aes_weights(res, out: Path) -> Path | None:
    log = res.weight_logs.get(AES_NAME)
    if not log:
        return None
    t = [r["t"] for r in log]
    names = list(log[0]["weights"].keys())
    W = np.array([[r["weights"][n] for n in names] for r in log]).T
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.stackplot(t, W, labels=names, alpha=0.9)
    for e in res.drift_events.get(AES_NAME, []):
        if e["kind"] == "ensemble":
            ax.axvline(e["t"], color="red", lw=1.0, alpha=0.8)
    _mark_drifts(ax, res.meta)
    ax.set_ylim(0, 1); ax.set_xlabel("instance"); ax.set_ylabel("voting weight")
    ax.set_title(f"AES - selected members over time (red = detected drift) - {res.dataset}")
    ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_summary_bars(summary: pd.DataFrame, out: Path, title: str) -> Path:
    order = list(dict.fromkeys(summary["model"]))
    piv_acc = summary.pivot(index="dataset", columns="model", values="accuracy")[order]
    piv_f1 = summary.pivot(index="dataset", columns="model", values="f1_macro")[order]
    models = order
    col = _colors(models)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=False)
    for ax, piv, name in ((axes[0], piv_acc, "Prequential accuracy"), (axes[1], piv_f1, "Macro F1")):
        x = np.arange(len(piv.index)); w = 0.8 / len(models)
        for i, m in enumerate(models):
            ax.bar(x + i * w - 0.4 + w / 2, piv[m].values, w, label=m, color=col[m])
        ax.set_xticks(x); ax.set_xticklabels(piv.index, rotation=15, ha="right", fontsize=8)
        ax.set_title(name); ax.grid(axis="y", alpha=0.3)
        lo = np.nanmin(piv.values)
        ax.set_ylim(max(0, lo - 0.1), 1.0)
    axes[0].legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(1.08, -0.2))
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_tradeoff(summary: pd.DataFrame, out: Path, title: str) -> Path:
    g = summary.groupby("model").agg(f1=("f1_macro", "mean"), tp=("throughput_ips", "mean"),
                                     size=("model_size_mb_max", "mean")).reset_index()
    col = _colors(list(g["model"]))
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for _, r in g.iterrows():
        s = 60 + 400 * (r["size"] / max(g["size"].max(), 1e-9)) if np.isfinite(r["size"]) else 80
        ax.scatter(r["tp"], r["f1"], s=s, color=col[r["model"]], alpha=0.85, edgecolor="k")
        ax.annotate(r["model"], (r["tp"], r["f1"]), fontsize=8, xytext=(5, 5), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("throughput (instances/s, log) - higher is better")
    ax.set_ylabel("mean macro-F1"); ax.grid(alpha=0.3)
    ax.set_title(title + "\n(bubble size = serialized model size)")
    fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_resources(summary: pd.DataFrame, out: Path, title: str) -> Path:
    g = summary.groupby("model").agg(lat=("latency_ms_mean", "mean"), p95=("latency_ms_p95", "mean"),
                                     size=("model_size_mb_max", "mean")).reset_index()
    col = _colors(list(g["model"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].barh(g["model"], g["lat"], color=[col[m] for m in g["model"]])
    axes[0].set_xlabel("mean latency per instance (ms)"); axes[0].set_title("Processing latency")
    axes[1].barh(g["model"], g["size"], color=[col[m] for m in g["model"]])
    axes[1].set_xlabel("serialized model size (MB)"); axes[1].set_title("Memory footprint (proxy)")
    for a in axes:
        a.grid(axis="x", alpha=0.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_recovery(summary: pd.DataFrame, out: Path, title: str) -> Path | None:
    s = summary.dropna(subset=["recovery_time_mean"])
    if s.empty:
        return None
    order = list(dict.fromkeys(s["model"]))
    piv = s.pivot(index="dataset", columns="model", values="recovery_time_mean")[order]
    models = order; col = _colors(models)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(piv.index)); w = 0.8 / len(models)
    for i, m in enumerate(models):
        ax.bar(x + i * w - 0.4 + w / 2, piv[m].values, w, label=m, color=col[m])
    ax.set_xticks(x); ax.set_xticklabels(piv.index, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("mean recovery time (instances, lower is better)"); ax.grid(axis="y", alpha=0.3)
    ax.set_title(title); ax.legend(fontsize=7, ncol=3)
    fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)
    return out
