"""Generate publication-ready PNG figures and a dashboard data snapshot."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "analysis" / "figures"
WEB_PUBLIC = ROOT / "frontend" / "public"
WEB_FIGURES = WEB_PUBLIC / "figures" / "analysis"
WEB_DATA = WEB_PUBLIC / "data"

INK = "#16202a"
MUTED = "#65717d"
GRID = "#e7ebef"
PALETTE = [
    "#5f7df4", "#00a98f", "#ee9b40", "#d65b78", "#8359c7",
    "#1596c4", "#75a843", "#d27037", "#263746", "#b58b00",
]
AES_COLOR = "#0e9f83"

METRICS = {
    "accuracy": ("Accuracy", "Fraction of predictions that match the true label."),
    "precision_macro": ("Macro precision", "Unweighted average of per-class precision."),
    "recall_macro": ("Macro recall", "Unweighted average of per-class recall."),
    "f1_macro": ("Macro F1", "Unweighted average of per-class F1."),
    "kappa": ("Cohen's kappa", "Agreement adjusted for chance agreement."),
    "throughput_ips": ("Model throughput", "Instances per second for model predict/update work."),
    "latency_ms_mean": ("Mean model latency", "Mean measured model processing milliseconds per instance."),
    "latency_ms_p95": ("P95 model latency", "95th percentile of per-batch model latency per instance."),
    "model_size_mb_max": ("Serialized model size", "Maximum sampled pickle size; a size proxy, not heap memory."),
    "recovery_time_mean": ("Mean recovery time", "Instances from a known synthetic drift until windowed accuracy recovers."),
    "unrecovered_drifts": ("Unrecovered drifts", "Known drifts not reaching the configured recovery threshold."),
    "drift_alarms": ("Ensemble drift alarms", "Count of ensemble-level detector alarms."),
    "detection_delay_mean": ("Mean detection delay", "Mean delay for alarms in the configured post-drift window."),
    "false_alarms": ("False alarms", "Alarms outside configured synthetic drift windows."),
    "member_resets": ("Member resets", "Member-level resets and worst-member replacements."),
    "rss_mb_max": ("Process RSS", "Maximum process-wide resident memory; shared across models."),
    "pipeline_throughput_ips": ("Pipeline throughput", "Instances per second across the whole runner pipeline."),
}

MODEL_DETAILS = {
    "HoeffdingTree": "Incremental Hoeffding decision tree.",
    "HoeffdingAdaptiveTree": "Incremental adaptive tree with drift response.",
    "GaussianNB": "Incremental Gaussian Naive Bayes classifier.",
    "OnlineBagging": "Online bagging ensemble of incremental trees.",
    "ADWINBagging": "Online bagging with ADWIN adaptation.",
    "LeveragingBagging": "Leveraging online bagging ensemble.",
    "AdaptiveRandomForest": "Online adaptive random forest.",
    "StaticEnsemble": "Same six-member pool as AES with equal voting weights and no adaptation.",
    "AES (proposed)": "Top-k fading-score selection, drift-triggered faster forgetting, and replay-based member refresh.",
}

DATASET_DETAILS = {
    "sea_stationary": "SEA concept 0 control; no intentional drift.",
    "sea_sudden": "Four SEA concepts with three abrupt transitions.",
    "sea_gradual": "Four SEA concepts with sigmoid-mixed transitions.",
    "sea_recurring": "Concept sequence A → B → A → B.",
    "blobs_imbalanced_drift": "Four imbalanced classes with a sudden transition and a gradual geometry change.",
}


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _style(ax, title: str, ylabel: str | None = None):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def _save(fig, name: str, title: str, category: str, description: str, manifest: list[dict]):
    fig.tight_layout()
    target = FIGURES / name
    fig.savefig(target, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(target, WEB_FIGURES / name)
    manifest.append({
        "file": f"/figures/analysis/{name}",
        "title": title,
        "category": category,
        "description": description,
    })


def _bar_values(summary: pd.DataFrame, metric: str, *, dataset_order: list[str] | None = None):
    pivot = summary.pivot(index="dataset", columns="model", values=metric)
    if dataset_order:
        pivot = pivot.reindex(dataset_order)
    return pivot


def _plot_metric_by_dataset(summary, metric, datasets, models, manifest):
    title, definition = METRICS[metric]
    table = _bar_values(summary, metric, dataset_order=datasets).reindex(columns=models)
    fig, ax = plt.subplots(figsize=(15, 5.2))
    x = np.arange(len(datasets))
    width = 0.82 / max(1, len(models))
    for i, model in enumerate(models):
        vals = table[model].to_numpy(dtype=float)
        ax.bar(
            x - 0.41 + width * (i + 0.5), vals, width,
            label=model, color=AES_COLOR if model == "AES (proposed)" else PALETTE[i % len(PALETTE)],
            edgecolor="white", linewidth=0.35,
        )
    ax.set_xticks(x, datasets, rotation=14, ha="right")
    _style(ax, f"{title} · model × stream", title)
    ax.legend(ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _save(fig, f"compare_{metric}.png", f"{title} by stream", "Model comparison",
          f"{definition} Each group compares all configured models on the same saved local stream.", manifest)


def _plot_dataset_timeline(pred_path, ds, meta, window, models, manifest):
    pred = pd.read_csv(pred_path).sort_values("seq")
    fig, ax = plt.subplots(figsize=(13, 4.7))
    for i, model in enumerate(models):
        correct = (pred[model].to_numpy() == pred["y_true"].to_numpy()).astype(float)
        smooth = pd.Series(correct).rolling(window, min_periods=1).mean()
        ax.plot(pred["seq"], smooth, lw=2.2 if model == "AES (proposed)" else 1.0,
                alpha=1 if model == "AES (proposed)" else 0.72,
                color=AES_COLOR if model == "AES (proposed)" else PALETTE[i % len(PALETTE)],
                label=model)
    for point in meta.get("drift_points", []):
        pos, width = point["pos"], point["width"]
        if width > 1:
            ax.axvspan(max(0, pos - width), pos + width, color="#aeb6bf", alpha=0.18)
        ax.axvline(pos, color="#263746", linestyle="--", linewidth=0.9, alpha=0.7)
    _style(ax, f"Prequential accuracy over time · {ds}", "Rolling accuracy")
    ax.set_xlabel("Stream instance")
    ax.set_ylim(0, 1)
    ax.legend(ncol=5, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    _save(fig, f"timeline_{ds}.png", f"Accuracy timeline: {ds}", "Drift behavior",
          f"{window}-instance rolling prequential accuracy for all models. Dashed lines mark configured drift centers.", manifest)


def _plot_confusion(pred_path, ds, models, manifest):
    pred = pd.read_csv(pred_path)
    labels = sorted(set(pred["y_true"].astype(int)) | set(pred["AES (proposed)"].astype(int)))
    matrix = confusion_matrix(pred["y_true"], pred["AES (proposed)"], labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    image = ax.imshow(matrix, cmap="GnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), [f"Class {x}" for x in labels], rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), [f"Class {x}" for x in labels])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    _style(ax, f"AES normalized confusion · {ds}")
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            ax.text(c, r, f"{matrix[r, c]:.2f}", ha="center", va="center",
                    color="white" if matrix[r, c] > 0.55 else INK, fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Recall fraction")
    _save(fig, f"confusion_aes_{ds}.png", f"AES confusion matrix: {ds}", "Class diagnostics",
          "Rows are true classes and columns are predicted classes; values are normalized within each true class.", manifest)


def _plot_aes_weights(path, ds, manifest):
    payload = json.loads(path.read_text(encoding="utf-8"))
    log = payload.get("AES (proposed)", [])
    if not log:
        return
    names = list(log[0]["weights"])
    x = [row["t"] for row in log]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.stackplot(x, *[[row["weights"][name] for row in log] for name in names],
                 labels=names, alpha=0.88, colors=PALETTE[:len(names)])
    _style(ax, f"AES selected-member weights · {ds}", "Voting weight")
    ax.set_xlabel("Stream instance")
    ax.set_ylim(0, 1)
    ax.legend(ncol=6, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _save(fig, f"aes_weights_{ds}.png", f"AES voting weights: {ds}", "Drift behavior",
          "Logged voting weights show which members receive prediction influence; zero-weight members do not vote.", manifest)


def _plot_batch_accuracy(path, ds, models, manifest):
    frame = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for i, model in enumerate(models):
        rows = frame[frame["model"] == model]
        ax.plot(rows["batch_id"], rows["batch_accuracy"], marker=".", markersize=3,
                lw=2.0 if model == "AES (proposed)" else 0.9,
                color=AES_COLOR if model == "AES (proposed)" else PALETTE[i % len(PALETTE)],
                alpha=1 if model == "AES (proposed)" else 0.72, label=model)
    _style(ax, f"Per-batch accuracy · {ds}", "Accuracy")
    ax.set_xlabel("Micro-batch index")
    ax.set_ylim(0, 1)
    ax.legend(ncol=5, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _save(fig, f"batch_accuracy_{ds}.png", f"Batch accuracy: {ds}", "Stability",
          "Accuracy is computed independently within each configured batch; it is not the rolling accuracy curve.", manifest)


def build_figures(summary: pd.DataFrame, models: list[str], datasets: list[str], manifest: list[dict]):
    perf = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "kappa"]
    for metric in perf:
        _plot_metric_by_dataset(summary, metric, datasets, models, manifest)

    avg = summary.groupby("model", sort=False)[perf].mean().reindex(models)
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(models))
    width = 0.15
    for i, metric in enumerate(perf):
        ax.bar(x + (i - 2) * width, avg[metric], width, label=METRICS[metric][0],
               color=PALETTE[i], edgecolor="white")
    ax.set_xticks(x, models, rotation=22, ha="right")
    ax.set_ylim(0, 1)
    _style(ax, "Average predictive quality · five synthetic streams", "Mean metric")
    ax.legend(ncol=5, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    _save(fig, "predictive_quality_overview.png", "Predictive quality overview", "Model comparison",
          "Unweighted mean across the five saved local datasets; all five scores use a 0–1 scale.", manifest)

    pivot = summary.pivot(index="dataset", columns="model", values="f1_macro").reindex(index=datasets, columns=models)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    image = ax.imshow(pivot.to_numpy(), cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(models)), models, rotation=25, ha="right")
    ax.set_yticks(range(len(datasets)), datasets)
    for r in range(len(datasets)):
        for c in range(len(models)):
            ax.text(c, r, f"{pivot.iloc[r, c]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if pivot.iloc[r, c] > 0.72 else INK)
    ax.set_title("Macro-F1 heatmap · model × stream", loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.colorbar(image, ax=ax, fraction=0.02, pad=0.02)
    _save(fig, "macro_f1_heatmap.png", "Macro-F1 heatmap", "Model comparison",
          "Cell values are macro-F1 scores from the current single-seed local run.", manifest)

    rank_metrics = ["accuracy", "f1_macro", "throughput_ips"]
    ranks = summary.groupby("model")[rank_metrics].mean().reindex(models)
    ranks["accuracy_rank"] = ranks["accuracy"].rank(ascending=False)
    ranks["f1_rank"] = ranks["f1_macro"].rank(ascending=False)
    ranks["speed_rank"] = ranks["throughput_ips"].rank(ascending=False)
    rank_values = ranks[["accuracy_rank", "f1_rank", "speed_rank"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(rank_values.to_numpy(), cmap="RdYlGn_r", vmin=1, vmax=len(models), aspect="auto")
    ax.set_xticks(range(3), ["Accuracy", "Macro-F1", "Throughput"])
    ax.set_yticks(range(len(models)), models)
    for r in range(len(models)):
        for c in range(3):
            ax.text(c, r, f"#{int(rank_values.iloc[r, c])}", ha="center", va="center", fontsize=8, color=INK)
    ax.set_title("Average rank · lower is better", loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.04, label="Rank")
    _save(fig, "model_rank_heatmap.png", "Model rank heatmap", "Model comparison",
          "Ranks use mean accuracy, macro-F1, and model throughput across the five datasets; rank is descriptive, not statistical.", manifest)

    for metric, sort_ascending in [
        ("throughput_ips", False), ("latency_ms_mean", True), ("latency_ms_p95", True),
        ("model_size_mb_max", True), ("recovery_time_mean", True), ("unrecovered_drifts", True),
        ("drift_alarms", False), ("detection_delay_mean", True), ("false_alarms", True),
        ("member_resets", False),
    ]:
        series = summary.groupby("model", sort=False)[metric].mean().reindex(models).dropna()
        if series.empty:
            continue
        series = series.sort_values(ascending=sort_ascending)
        fig, ax = plt.subplots(figsize=(10.5, max(4.0, len(series) * 0.42)))
        colors = [AES_COLOR if name == "AES (proposed)" else PALETTE[models.index(name) % len(PALETTE)]
                  for name in series.index]
        ax.barh(series.index, series.values, color=colors, edgecolor="white")
        ax.invert_yaxis()
        title, definition = METRICS[metric]
        _style(ax, f"{title} · model average", title)
        _save(fig, f"model_{metric}.png", title, "Efficiency" if metric in
              ("throughput_ips", "latency_ms_mean", "latency_ms_p95", "model_size_mb_max")
              else "Drift behavior", definition, manifest)

    for metric, title, x_label in [
        ("rss_mb_max", "Process RSS by dataset", "Peak resident memory (MB)"),
        ("pipeline_throughput_ips", "Local pipeline throughput by dataset", "Instances / second"),
    ]:
        rows = summary.groupby("dataset", sort=False)[metric].mean().reindex(datasets).dropna()
        fig, ax = plt.subplots(figsize=(10.5, 4.4))
        ax.bar(rows.index, rows.values, color=PALETTE[:len(rows)], edgecolor="white")
        ax.set_xticks(range(len(rows)), rows.index, rotation=15, ha="right")
        _style(ax, title, x_label)
        _save(fig, f"dataset_{metric}.png", title, "Efficiency", METRICS[metric][1], manifest)

    fig, ax = plt.subplots(figsize=(9, 6))
    for model in models:
        rows = summary[summary["model"] == model]
        ax.scatter(rows["throughput_ips"], rows["f1_macro"], s=42 if model != "AES (proposed)" else 76,
                   color=AES_COLOR if model == "AES (proposed)" else PALETTE[models.index(model) % len(PALETTE)],
                   edgecolor="white", linewidth=0.6, alpha=0.86, label=model)
        row = rows.mean(numeric_only=True)
        ax.annotate(model, (row["throughput_ips"], row["f1_macro"]), xytext=(5, 3),
                    textcoords="offset points", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Per-model throughput (instances/s, log scale)")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1)
    _style(ax, "Quality–throughput trade-off · each point is one dataset")
    ax.legend(ncol=2, fontsize=7, frameon=False, loc="lower right")
    _save(fig, "quality_throughput_tradeoff.png", "Quality / throughput trade-off", "Efficiency",
          "Each marker is one model–dataset result. Higher macro-F1 and higher throughput are preferable; measurements are from one machine/run.", manifest)

    fig, ax = plt.subplots(figsize=(9, 6))
    for model in models:
        rows = summary[summary["model"] == model]
        ax.scatter(rows["latency_ms_mean"], rows["f1_macro"], s=42 if model != "AES (proposed)" else 76,
                   color=AES_COLOR if model == "AES (proposed)" else PALETTE[models.index(model) % len(PALETTE)],
                   edgecolor="white", linewidth=0.6, alpha=0.86, label=model)
        row = rows.mean(numeric_only=True)
        ax.annotate(model, (row["latency_ms_mean"], row["f1_macro"]), xytext=(5, 3),
                    textcoords="offset points", fontsize=7, color=INK)
    ax.set_xlabel("Mean model latency (ms / instance)")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1)
    _style(ax, "Quality–latency trade-off · each point is one dataset")
    ax.legend(ncol=2, fontsize=7, frameon=False, loc="lower right")
    _save(fig, "quality_latency_tradeoff.png", "Quality / latency trade-off", "Efficiency",
          "Each marker is one model–dataset result. Latency uses model processing timing, not end-to-end Spark delay.", manifest)

    for ds in datasets:
        folder = RESULTS / "local" / ds
        meta_path = ROOT / "data" / "dummy" / f"{ds}.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        _plot_dataset_timeline(folder / "predictions.csv", ds, meta, 500, models, manifest)
        _plot_confusion(folder / "predictions.csv", ds, models, manifest)
        _plot_batch_accuracy(folder / "batch_metrics.csv", ds, models, manifest)
        _plot_aes_weights(folder / "weights.json", ds, manifest)

    blob = RESULTS / "local" / "blobs_imbalanced_drift" / "predictions.csv"
    pred = pd.read_csv(blob)
    labels = sorted(pred["y_true"].unique().tolist())
    class_rows = []
    for model in models:
        _, recall, f1, support = precision_recall_fscore_support(
            pred["y_true"], pred[model], labels=labels, zero_division=0
        )
        for label, rec, score, n in zip(labels, recall, f1, support):
            class_rows.append({"model": model, "class": int(label), "recall": float(rec),
                               "f1": float(score), "support": int(n)})
    class_df = pd.DataFrame(class_rows)
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.82 / len(models)
    x = np.arange(len(labels))
    for i, model in enumerate(models):
        rows = class_df[class_df["model"] == model].set_index("class").reindex(labels)
        ax.bar(x - 0.41 + width * (i + 0.5), rows["recall"], width, label=model,
               color=AES_COLOR if model == "AES (proposed)" else PALETTE[i % len(PALETTE)],
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(x, [f"Class {label}" for label in labels])
    ax.set_ylim(0, 1)
    _style(ax, "Per-class recall · imbalanced stream", "Recall")
    ax.legend(ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _save(fig, "per_class_recall_blobs.png", "Per-class recall on imbalanced stream", "Class diagnostics",
          "Class-wise recall for each model on blobs_imbalanced_drift; support counts are available in the dashboard data.", manifest)
    return class_df


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    WEB_FIGURES.mkdir(parents=True, exist_ok=True)
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(RESULTS / "summary_all.csv")
    summary = summary[summary["engine"] == "local"].copy()
    if summary.empty:
        raise RuntimeError("No local results found in results/summary_all.csv.")

    models = list(dict.fromkeys(summary["model"].tolist()))
    datasets = list(dict.fromkeys(summary["dataset"].tolist()))
    manifest: list[dict] = []
    class_df = build_figures(summary, models, datasets, manifest)
    rows = summary.replace({np.nan: None}).to_dict(orient="records")
    details = []
    for name in datasets:
        meta_path = ROOT / "data" / "dummy" / f"{name}.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        details.append({
            "id": name,
            "description": DATASET_DETAILS.get(name, meta.get("description", "Stream metadata unavailable.")),
            "driftType": meta.get("drift_type", "unknown"),
            "driftPoints": meta.get("drift_points", []),
            "instances": int(summary.loc[summary["dataset"] == name, "instances"].iloc[0]),
            "classes": int(meta.get("n_classes", 0)),
            "features": int(meta.get("n_features", 0)),
        })

    spark_path = RESULTS / "spark" / "sea_sudden" / "predictions.csv"
    spark_info_path = RESULTS / "spark" / "sea_sudden" / "batch_info.csv"
    spark_pilot = None
    if spark_path.exists() and spark_info_path.exists():
        spark_pred = pd.read_csv(spark_path)
        spark_info = pd.read_csv(spark_info_path)
        if "AES (proposed)" in spark_pred:
            actual = spark_pred["y_true"].to_numpy()
            predicted = spark_pred["AES (proposed)"].to_numpy()
            spark_pilot = {
                "dataset": "sea_sudden",
                "instances": int(len(spark_pred)),
                "batches": int(len(spark_info)),
                "accuracy": float(np.mean(actual == predicted)),
                "macroF1": float(precision_recall_fscore_support(
                    actual, predicted, average="macro", zero_division=0
                )[2]),
                "note": "Separate quick Spark pilot; 3,000 rows and 12 batches. Not paired with the 8,000-row local full run.",
            }

    aes = summary[summary["model"] == "AES (proposed)"]
    static = summary[summary["model"] == "StaticEnsemble"]
    best_non_aes = summary[summary["model"] != "AES (proposed)"].groupby("model")["f1_macro"].mean().max()
    best_f1_by_dataset = summary.groupby("dataset")["f1_macro"].max()
    model_payload = []
    for model in models:
        model_rows = summary[summary["model"] == model]
        model_payload.append({
            "name": model,
            "description": MODEL_DETAILS.get(model, "Online classifier baseline."),
            "metrics": _clean(model_rows.mean(numeric_only=True).to_dict()),
            "wins": int((model_rows.set_index("dataset")["f1_macro"].reindex(datasets)
                         == best_f1_by_dataset.reindex(datasets)).sum()),
        })

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "source": "results/summary_all.csv and results/local/*",
        "run": {
            "engine": "local",
            "seed": 42,
            "instancesPerDataset": int(summary["instances"].min()),
            "datasets": len(datasets),
            "models": len(models),
            "summaryRows": len(summary),
            "sparkSummaryIncluded": False,
            "interpretation": "Descriptive, single-seed results from the saved local experiment; not statistical evidence of general superiority.",
        },
        "headline": {
            "aesMeanMacroF1": float(aes["f1_macro"].mean()),
            "staticMeanMacroF1": float(static["f1_macro"].mean()),
            "bestNonAesMeanMacroF1": float(best_non_aes),
            "aesStreamWins": int((aes.set_index("dataset")["f1_macro"].reindex(datasets) > summary[
                summary["model"] != "AES (proposed)"
            ].groupby("dataset")["f1_macro"].max().reindex(datasets)).sum()),
            "aesMeanThroughput": float(aes["throughput_ips"].mean()),
            "fastestModel": str(summary.groupby("model")["throughput_ips"].mean().idxmax()),
        },
        "metrics": [{"key": key, "label": label, "description": description}
                    for key, (label, description) in METRICS.items()],
        "models": model_payload,
        "datasets": details,
        "results": _clean(rows),
        "classDiagnostics": _clean(class_df.to_dict(orient="records")),
        "sparkPilot": spark_pilot,
        "figures": manifest,
        "method": {
            "pool": ["HT-mc", "HT-nba", "HAT", "EFDT", "GNB", "LR"],
            "defaults": {"topK": 3, "fading": 0.995, "alertFading": 0.95,
                         "alertLength": 300, "weightTemperature": 20,
                         "priorCount": 20, "replaySize": 200,
                         "memberMinAge": 150, "replaceWorst": 2},
            "steps": [
                {"title": "Predict", "text": "Each pool member predicts the current labeled instance before training on it."},
                {"title": "Score", "text": "Update fading prequential correctness and shrink early scores toward 0.5."},
                {"title": "Select", "text": "Rank members and softmax-weight only the top three for the ensemble vote."},
                {"title": "Detect", "text": "Feed member and ensemble error streams to separate drift detectors."},
                {"title": "Adapt", "text": "After alarms, forget scores faster and refresh weak/mature members from a recent replay buffer."},
            ],
        },
        "limitations": [
            "One saved seed/run; no confidence intervals or significance tests.",
            "The saved full comparison contains synthetic streams only; real-data files are not included.",
            "Spark artifacts are a separate short pilot, not a paired full-run comparison.",
            "Spark uses local[*] and stateful learners on the driver; distributed model training is not implemented.",
            "RSS is process-wide and serialized pickle size is a proxy, not per-model heap memory.",
            "Preprocessing derives label/category vocabularies from the full frame.",
            "Prediction fallbacks can keep runs alive; failures should be surfaced alongside accuracy.",
            "The provided results do not prove production readiness, generalization, or universal AES superiority.",
        ],
    }
    data_target = WEB_DATA / "analysis.json"
    data_target.write_text(json.dumps(_clean(payload), indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} figures in {FIGURES}")
    print(f"Dashboard data: {data_target}")
    print(f"Summary coverage: {len(summary)} local model/stream rows")


if __name__ == "__main__":
    main()
