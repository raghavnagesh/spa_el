"""End-to-end orchestration: data -> stream -> models -> evaluation -> plots -> report."""
from __future__ import annotations

import shutil
import time
import traceback

import pandas as pd

from .config import path_of
from .data.loaders import Dataset, load_dummy, load_real
from .evaluation import visualize as viz
from .evaluation.metrics import summarize
from .evaluation.report import build_report
from .evaluation.runner import RunResult, StreamRunner, save_result
from .models.zoo import build_models


def run_local(ds: Dataset, cfg: dict) -> RunResult:
    models = build_models(cfg)
    runner = StreamRunner(ds.name, "local", models, ds.feature_cols, meta=ds.meta,
                          memory_every=cfg["evaluation"]["memory_every_batches"])
    bs = cfg["stream"]["batch_size"]
    n_batches = (ds.n + bs - 1) // bs
    t0 = time.time()
    for b, start in enumerate(range(0, ds.n, bs)):
        runner.process_batch(ds.df.iloc[start:start + bs], b)
        done = b + 1
        if done == 1 or done % max(1, n_batches // 5) == 0 or done == n_batches:
            print(f"  [local] {ds.name}: batch {done}/{n_batches}  ({time.time() - t0:.0f}s)")
    return runner.finalize()


def _figures(res: RunResult, summary: pd.DataFrame, cfg: dict, fig_dir) -> list[str]:
    tag = f"{res.engine}_{res.dataset}"
    out = []
    p = viz.plot_accuracy_curves(res, cfg["evaluation"]["window"], fig_dir / f"{tag}_accuracy.png")
    out.append(f"figures/{p.name}")
    p = viz.plot_aes_weights(res, fig_dir / f"{tag}_aes_weights.png")
    if p:
        out.append(f"figures/{p.name}")
    return out


def run_pipeline(cfg: dict, source: str, use_spark: bool = True, only=None) -> None:
    results_dir = path_of(cfg, "results")
    fig_dir = results_dir / "figures"
    shutil.rmtree(fig_dir, ignore_errors=True)       # drop stale figures from earlier runs
    fig_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_dummy(cfg, only) if source == "dummy" else load_real(cfg, only)
    summaries, figures, notes = [], {}, []

    print("\n=== Local streaming engine (all datasets, all models) ===")
    for ds in datasets:
        res = run_local(ds, cfg)
        save_result(res, results_dir)
        s = summarize(res, cfg)
        summaries.append(s)
        figures[(res.engine, res.dataset)] = _figures(res, s, cfg, fig_dir)
        best = s.sort_values("accuracy", ascending=False).iloc[0]
        print(f"  -> {ds.name}: best accuracy {best['model']} ({best['accuracy']:.3f})")

    if use_spark and cfg["spark"]["enabled"]:
        wanted = cfg["spark"]["datasets"] if source == "dummy" else cfg["spark"]["real_datasets"]
        print("\n=== Apache Spark Structured Streaming engine ===")
        from .streaming.spark_engine import SparkUnavailable, run_spark
        for ds in [d for d in datasets if d.name in wanted]:
            try:
                res = run_spark(ds, build_models(cfg), cfg)
                save_result(res, results_dir)
                s = summarize(res, cfg)
                summaries.append(s)
                figures[(res.engine, res.dataset)] = _figures(res, s, cfg, fig_dir)
                print(f"  -> spark {ds.name}: {s['pipeline_throughput_ips'].iloc[0]:,.0f} inst/s end-to-end")
            except SparkUnavailable as exc:
                notes.append(f"Spark stage skipped for {ds.name}: {exc}")
                print(f"  [spark] SKIPPED: {exc}")
            except Exception as exc:  # keep the rest of the pipeline alive
                notes.append(f"Spark stage failed for {ds.name}: {type(exc).__name__}: {exc}")
                print(f"  [spark] FAILED ({type(exc).__name__}): {exc}")
                traceback.print_exc(limit=3)
    else:
        notes.append("Spark stage disabled for this run (local engine only).")

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(results_dir / "summary_all.csv", index=False)

    overall = []
    for engine, g in summary.groupby("engine"):
        t = f"All datasets [{engine}]"
        overall.append("figures/" + viz.plot_summary_bars(g, fig_dir / f"{engine}_summary_bars.png", t).name)
        overall.append("figures/" + viz.plot_tradeoff(g, fig_dir / f"{engine}_tradeoff.png",
                                                      f"Accuracy vs throughput [{engine}]").name)
        overall.append("figures/" + viz.plot_resources(g, fig_dir / f"{engine}_resources.png", t).name)
        rec = viz.plot_recovery(g, fig_dir / f"{engine}_recovery.png", f"Drift recovery time [{engine}]")
        if rec:
            overall.append("figures/" + rec.name)
    figures["overall"] = overall

    report = build_report(results_dir, summary, figures, source, notes)

    print("\n=== Mean over datasets (local engine) ===")
    loc = summary[summary["engine"] == "local"]
    cols = ["accuracy", "f1_macro", "throughput_ips", "latency_ms_mean"]
    print(loc.groupby("model")[cols].mean().sort_values("f1_macro", ascending=False).round(3).to_string())
    print(f"\nSummary CSV : {results_dir / 'summary_all.csv'}")
    print(f"HTML report : {report}")
