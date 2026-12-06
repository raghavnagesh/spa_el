"""Apache Spark Structured Streaming engine.

Layers (see the architecture slide):
  Data ingestion  : a producer thread drops one CSV micro-batch file at a time into
                    data/stream/<dataset>/incoming (written to a temp dir, then atomically renamed).
  Stream process. : Spark Structured Streaming `readStream` (file source, maxFilesPerTrigger=1)
                    + `foreachBatch`; Spark parses/orders the micro-batch and computes the
                    class distribution of every batch.
  Adaptive learn. : inside `foreachBatch` every model does prequential test-then-train on the
                    ordered micro-batch (stateful online learners live on the driver).
  Monitoring      : per-batch accuracy, latency, throughput, end-to-end latency, memory.
"""
from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path

from ..config import path_of
from ..evaluation.runner import RunResult, StreamRunner
from .env import ensure_java, setup_spark_env


class SparkUnavailable(RuntimeError):
    pass


def _producer(df, incoming: Path, tmp: Path, batch_size: int, interval: float, arrival: dict):
    t0 = time.time()
    for b, start in enumerate(range(0, len(df), batch_size)):
        name = f"batch_{b:06d}.csv"
        tmp_file = tmp / name
        df.iloc[start:start + batch_size].to_csv(tmp_file, index=False)
        os.utime(tmp_file, (t0 + b, t0 + b))       # strictly increasing mtimes => Spark keeps file order
        os.replace(tmp_file, incoming / name)      # atomic publish
        arrival[b] = time.time()
        time.sleep(interval)


def run_spark(ds, models: dict, cfg: dict) -> RunResult:
    java = ensure_java()
    if java is None:
        raise SparkUnavailable("Java (JDK 8/11/17) not found. Install e.g. Temurin 17 "
                               "(winget install EclipseAdoptium.Temurin.17.JDK) and re-run.")
    setup_spark_env()
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import types as T
    except ImportError as exc:  # pragma: no cover
        raise SparkUnavailable(f"pyspark not installed: {exc}")

    sp = cfg["spark"]
    bs = cfg["stream"]["batch_size"]
    base = path_of(cfg, "stream") / ds.name
    incoming, tmp, ckpt = base / "incoming", base / "_tmp", base / "_checkpoint"
    for d in (incoming, tmp, ckpt):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    spark = (SparkSession.builder.master("local[*]").appName(f"AES-{ds.name}")
             .config("spark.driver.memory", sp["driver_memory"])
             .config("spark.sql.shuffle.partitions", str(sp["shuffle_partitions"]))
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false")
             .config("spark.driver.host", "127.0.0.1")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    schema = T.StructType(
        [T.StructField("seq", T.LongType())]
        + [T.StructField(c, T.DoubleType()) for c in ds.feature_cols]
        + [T.StructField("target", T.IntegerType())])

    stream = (spark.readStream.schema(schema).option("header", "true")
              .option("maxFilesPerTrigger", 1).csv(incoming.resolve().as_posix()))

    runner = StreamRunner(ds.name, "spark", models, ds.feature_cols, meta=ds.meta,
                          memory_every=cfg["evaluation"]["memory_every_batches"])
    arrival: dict[int, float] = {}
    n_batches = (ds.n + bs - 1) // bs
    state = {"done": 0}

    def handle(batch_df, batch_id):
        batch_df = batch_df.cache()
        dist = {int(r["target"]): int(r["count"]) for r in batch_df.groupBy("target").count().collect()}
        pdf = batch_df.orderBy("seq").toPandas()
        batch_df.unpersist()
        if pdf.empty:
            return
        file_idx = int(pdf["seq"].min()) // bs
        runner.process_batch(pdf, batch_id, extra={
            "spark_batch_id": int(batch_id),
            "class_distribution": str(dist),
            "e2e_latency_s": None,
        })
        runner.info[-1]["e2e_latency_s"] = time.time() - arrival.get(file_idx, time.time())
        state["done"] += 1
        print(f"  [spark] {ds.name}: micro-batch {state['done']}/{n_batches} "
              f"({len(pdf)} rows, {runner.info[-1]['batch_total_seconds']:.1f}s)")

    query = (stream.writeStream.foreachBatch(handle)
             .option("checkpointLocation", ckpt.resolve().as_posix())
             .trigger(processingTime="0 seconds").start())
    try:
        prod = threading.Thread(target=_producer, daemon=True, args=(
            ds.df, incoming, tmp, bs, sp["producer_interval_seconds"], arrival))
        prod.start()
        prod.join()
        query.processAllAvailable()
    finally:
        try:
            query.stop()
        finally:
            spark.stop()
    if state["done"] == 0:
        raise SparkUnavailable("Spark processed 0 micro-batches.")
    return runner.finalize()
