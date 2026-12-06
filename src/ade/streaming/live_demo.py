"""Optional interactive SEA stream demo; the regular pipeline is unchanged."""
from __future__ import annotations

import math
import os
import queue
import shutil
import threading
import time
import uuid

import numpy as np
import pandas as pd

from ..config import path_of
from ..data.synthetic import SEA_CONCEPTS
from ..evaluation import visualize
from ..evaluation.metrics import summarize
from ..evaluation.report import build_report
from ..evaluation.runner import RunResult, StreamRunner, save_result
from ..models.zoo import build_models
from .env import ensure_java, setup_spark_env
from .spark_engine import SparkUnavailable

DATASET_NAME = "live_sea"
AES_NAME = "AES (proposed)"
FEATURES = [f"f{i}" for i in range(5)]


class _LiveSEAStream:
    def __init__(self, seed: int, noise: float):
        self._rng = np.random.default_rng(seed)
        self.noise = noise
        self.next_seq = 0
        self.concept = 0
        self._transition_from: int | None = None
        self._transition_to: int | None = None
        self._transition_length = 0
        self._transition_position = 0
        self.drift_points: list[dict] = []
        self.changes: list[dict] = []

    def change_concept(self, target: int, gradual_rows: int | None = None) -> None:
        if not 0 <= target < len(SEA_CONCEPTS):
            raise ValueError(f"concept must be between 0 and {len(SEA_CONCEPTS) - 1}")
        if target == self.concept and self._transition_to is None:
            print(f"[live] concept {target} is already active; no change made.")
            return
        if gradual_rows is not None:
            if gradual_rows < 2:
                raise ValueError("gradual transition length must be at least 2 rows")
            if self._transition_to is not None:
                raise ValueError("wait for the current gradual transition to finish first")
            self._transition_from = self.concept
            self._transition_to = target
            self._transition_length = gradual_rows
            self._transition_position = 0
            width = gradual_rows
            change_type = "gradual_concept"
        else:
            self.concept = target
            self._transition_from = None
            self._transition_to = None
            self._transition_length = 0
            self._transition_position = 0
            width = 1
            change_type = "sudden_concept"
        self._record_change(change_type, width)
        print(f"[live] scheduled {change_type.replace('_', ' ')} to concept {target} "
              f"at row {self.next_seq}.")

    def change_noise(self, noise: float) -> None:
        if not math.isfinite(noise) or not 0.0 <= noise <= 0.5:
            raise ValueError("noise must be between 0.0 and 0.5")
        if noise == self.noise:
            print(f"[live] noise is already {noise:.3f}; no change made.")
            return
        self.noise = noise
        self._record_change("noise", 1)
        print(f"[live] noise changed to {noise:.3f} at row {self.next_seq}.")

    def _record_change(self, change_type: str, width: int) -> None:
        event = {"pos": self.next_seq, "width": width, "kind": change_type}
        self.drift_points.append(event)
        self.changes.append(dict(event))

    def status(self) -> dict:
        if self._transition_to is None:
            concept = str(self.concept)
        else:
            concept = (f"{self._transition_from}->{self._transition_to} "
                       f"({self._transition_position}/{self._transition_length} rows)")
        return {
            "rows_emitted": self.next_seq,
            "concept": concept,
            "noise": self.noise,
        }

    def generate_batch(self, batch_size: int) -> pd.DataFrame:
        start = self.next_seq
        features = self._rng.uniform(0.0, 10.0, size=(batch_size, len(FEATURES)))
        labels = np.zeros(batch_size, dtype=int)
        for i in range(batch_size):
            if self._transition_to is None:
                concept = self.concept
            else:
                transition_from = self._transition_from
                transition_to = self._transition_to
                if transition_from is None or transition_to is None:
                    raise RuntimeError("incomplete gradual-transition state")
                self._transition_position += 1
                probability = min(1.0, self._transition_position / self._transition_length)
                concept = transition_to if self._rng.random() < probability else transition_from
                if self._transition_position >= self._transition_length:
                    self.concept = transition_to
                    self._transition_from = None
                    self._transition_to = None
                    self._transition_length = 0
                    self._transition_position = 0
            a, b, threshold = SEA_CONCEPTS[concept]
            labels[i] = int(features[i, a] + features[i, b] <= threshold)

        flips = self._rng.random(batch_size) < self.noise
        labels = np.where(flips, 1 - labels, labels)
        frame = pd.DataFrame(features, columns=FEATURES)
        frame["target"] = labels
        frame.insert(0, "seq", range(start, start + batch_size))
        self.next_seq += batch_size
        return frame

    def metadata(self) -> dict:
        return {
            "name": DATASET_NAME,
            "synthetic": True,
            "drift_type": "interactive",
            "drift_points": [dict(event) for event in self.drift_points],
            "changes": [dict(event) for event in self.changes],
            "n": self.next_seq,
            "n_features": len(FEATURES),
            "n_classes": 2,
            "description": "Interactive SEA stream; control changes are applied at batch boundaries.",
        }


def _print_help() -> None:
    print(
        "\nInteractive controls (applied at the next batch boundary):\n"
        "  sudden <0-3>             switch immediately to a SEA concept\n"
        "  gradual <0-3> <rows>     blend toward a concept over the given rows\n"
        "  noise <0.0-0.5>          change the label-noise probability\n"
        "  status                   show emitted rows and current stream settings\n"
        "  help                     show these controls\n"
        "  quit                     stop after the current batch and save results\n"
    )


def _read_console(commands: queue.Queue, active: threading.Event) -> None:
    _print_help()
    while active.is_set():
        try:
            command = input("live> ")
        except EOFError:
            print("[live] input closed; continuing with the configured stream.")
            return
        commands.put(command)
        if command.strip().lower() == "quit":
            return


def _apply_pending_commands(
    commands: queue.Queue,
    stream: _LiveSEAStream,
    stop_requested: threading.Event,
) -> bool:
    while True:
        try:
            raw = commands.get_nowait()
        except queue.Empty:
            return stop_requested.is_set()

        parts = raw.strip().split()
        if not parts:
            continue
        command = parts[0].lower()
        try:
            if command == "help" and len(parts) == 1:
                _print_help()
            elif command == "status" and len(parts) == 1:
                state = stream.status()
                print(f"[live] rows={state['rows_emitted']} concept={state['concept']} "
                      f"noise={state['noise']:.3f}")
            elif command == "sudden" and len(parts) == 2:
                stream.change_concept(int(parts[1]))
            elif command == "gradual" and len(parts) == 3:
                stream.change_concept(int(parts[1]), gradual_rows=int(parts[2]))
            elif command == "noise" and len(parts) == 2:
                stream.change_noise(float(parts[1]))
            elif command == "quit" and len(parts) == 1:
                stop_requested.set()
                return True
            else:
                print("[live] unrecognized command or arguments; enter 'help'.")
        except ValueError as exc:
            print(f"[live] invalid control: {exc}")


def _print_batch_update(runner: StreamRunner, batch_id: int, state: dict,
                        event_counts: dict[str, int]) -> None:
    aes = runner.models.get(AES_NAME)
    row = next(
        (item for item in reversed(runner.rows)
         if item["model"] == AES_NAME and item["batch_id"] == batch_id),
        None,
    )
    accuracy = f"{row['batch_accuracy']:.3f}" if row else "n/a"
    latest_weights = getattr(aes, "weight_log", []) if aes is not None else []
    active = []
    if latest_weights:
        active = [
            f"{name}:{weight:.2f}"
            for name, weight in latest_weights[-1]["weights"].items()
            if weight > 0
        ]

    events = getattr(aes, "drift_events", []) if aes is not None else []
    previous_count = event_counts.get("count", 0)
    new_events = events[previous_count:]
    event_counts["count"] = len(events)
    event_text = ", ".join(
        f"{event['kind']}@{event['t']}" for event in new_events
    ) or "none"
    print(
        f"[live] batch {batch_id + 1}: concept={state['concept']} "
        f"noise={state['noise']:.3f} AES batch accuracy={accuracy} "
        f"voters=[{', '.join(active)}] new drift events={event_text}"
    )


def _finish_live_run(runner: StreamRunner, stream: _LiveSEAStream, cfg: dict) -> RunResult:
    if not runner.info:
        raise RuntimeError("The live demo ended before any stream batches were processed.")
    runner.meta.update(stream.metadata())
    result = runner.finalize()

    output_dir = path_of(cfg, "results") / "live_demo"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_result(result, output_dir)
    summary = summarize(result, cfg)
    summary.to_csv(output_dir / "summary.csv", index=False)

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{result.engine}_{result.dataset}"
    accuracy_path = visualize.plot_accuracy_curves(
        result, cfg["evaluation"]["window"], figure_dir / f"{tag}_accuracy.png"
    )
    figures = {(result.engine, result.dataset): [f"figures/{accuracy_path.name}"]}
    weights_path = visualize.plot_aes_weights(result, figure_dir / f"{tag}_aes_weights.png")
    if weights_path is not None:
        figures[(result.engine, result.dataset)].append(f"figures/{weights_path.name}")

    report_path = build_report(
        output_dir,
        summary,
        figures,
        "interactive synthetic SEA stream",
        ["Optional live demo; run metrics are descriptive and are not part of the saved full-run comparison."],
    )
    aes_result = summary.loc[summary["model"] == AES_NAME].iloc[0]
    print(f"\n[live] AES accuracy={aes_result['accuracy']:.3f} "
          f"macro-F1={aes_result['f1_macro']:.3f}")
    print(f"[live] Summary CSV: {output_dir / 'summary.csv'}")
    print(f"[live] HTML report: {report_path}")
    return result


def _run_local(
    cfg: dict, stream: _LiveSEAStream, batches: int, batch_size: int, interval: float
) -> RunResult:
    runner = StreamRunner(
        DATASET_NAME,
        "local-live",
        build_models(cfg),
        FEATURES,
        meta=stream.metadata(),
        memory_every=cfg["evaluation"]["memory_every_batches"],
    )
    commands: queue.Queue = queue.Queue()
    active = threading.Event()
    active.set()
    stop_requested = threading.Event()
    event_counts: dict[str, int] = {}
    console = threading.Thread(target=_read_console, args=(commands, active), daemon=True)
    console.start()

    try:
        for batch_id in range(batches):
            stop = _apply_pending_commands(commands, stream, stop_requested)
            if stop and batch_id > 0:
                break
            frame = stream.generate_batch(batch_size)
            state = stream.status()
            runner.process_batch(frame, batch_id)
            _print_batch_update(runner, batch_id, state, event_counts)
            if stop_requested.is_set():
                break
            stop_requested.wait(interval)
    finally:
        active.clear()
    return _finish_live_run(runner, stream, cfg)


def _run_spark(
    cfg: dict, stream: _LiveSEAStream, batches: int, batch_size: int, interval: float
) -> RunResult:
    if ensure_java() is None:
        raise SparkUnavailable("Java was not found. Use run_live.bat nospark for local live mode.")
    setup_spark_env()
    try:
        from pyspark.sql import SparkSession, types as T
    except ImportError as exc:
        raise SparkUnavailable(
            f"PySpark is unavailable: {exc}. Use run_live.bat nospark for local live mode."
        ) from exc

    spark_cfg = cfg["spark"]
    stream_root = path_of(cfg, "stream")
    base = stream_root / f"live_demo_{uuid.uuid4().hex}"
    incoming, temporary, checkpoint = base / "incoming", base / "_tmp", base / "_checkpoint"
    for folder in (incoming, temporary, checkpoint):
        folder.mkdir(parents=True, exist_ok=True)

    spark = None
    query = None
    active = threading.Event()
    active.set()
    producer_errors: list[Exception] = []
    try:
        spark = (
            SparkSession.builder.master("local[*]")
            .appName("AES-live-demo")
            .config("spark.driver.memory", spark_cfg["driver_memory"])
            .config("spark.sql.shuffle.partitions", str(spark_cfg["shuffle_partitions"]))
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")

        schema = T.StructType(
            [T.StructField("seq", T.LongType())]
            + [T.StructField(name, T.DoubleType()) for name in FEATURES]
            + [T.StructField("target", T.IntegerType())]
        )
        source = (
            spark.readStream.schema(schema).option("header", "true")
            .option("maxFilesPerTrigger", 1)
            .csv(incoming.resolve().as_posix())
        )
        runner = StreamRunner(
            DATASET_NAME,
            "spark-live",
            build_models(cfg),
            FEATURES,
            meta=stream.metadata(),
            memory_every=cfg["evaluation"]["memory_every_batches"],
        )
        commands: queue.Queue = queue.Queue()
        stop_requested = threading.Event()
        console = threading.Thread(target=_read_console, args=(commands, active), daemon=True)
        event_counts: dict[str, int] = {}
        arrivals: dict[int, float] = {}
        batch_states: dict[int, dict] = {}
        console.start()

        def produce() -> None:
            try:
                for file_index in range(batches):
                    stop = _apply_pending_commands(commands, stream, stop_requested)
                    if stop and file_index > 0:
                        break
                    frame = stream.generate_batch(batch_size)
                    batch_states[file_index] = stream.status()
                    tmp_file = temporary / f"batch_{file_index:06d}.csv.tmp"
                    final_file = incoming / f"batch_{file_index:06d}.csv"
                    frame.to_csv(tmp_file, index=False)
                    arrivals[file_index] = time.time()
                    os.replace(tmp_file, final_file)
                    print(f"[live] queued batch {file_index + 1}/{batches} "
                          f"({len(frame)} rows) for Spark.")
                    if stop_requested.is_set():
                        break
                    stop_requested.wait(interval)
            except Exception as exc:
                producer_errors.append(exc)
                stop_requested.set()

        def handle(batch_df, batch_id: int) -> None:
            batch_df.cache()
            try:
                frame = batch_df.orderBy("seq").toPandas()
            finally:
                batch_df.unpersist()
            if frame.empty:
                return
            file_index = int(frame["seq"].min()) // batch_size
            state = batch_states.get(file_index, stream.status())
            runner.process_batch(
                frame,
                int(batch_id),
                extra={
                    "live_file_index": file_index,
                    "e2e_latency_s": time.time() - arrivals.get(file_index, time.time()),
                },
            )
            _print_batch_update(runner, int(batch_id), state, event_counts)

        query = (
            source.writeStream.foreachBatch(handle)
            .option("checkpointLocation", checkpoint.resolve().as_posix())
            .trigger(processingTime="0 seconds")
            .start()
        )
        producer = threading.Thread(target=produce, daemon=True)
        producer.start()
        producer.join()
        active.clear()
        if producer_errors:
            raise RuntimeError(f"Live producer failed: {producer_errors[0]}") from producer_errors[0]
        query.processAllAvailable()
        return _finish_live_run(runner, stream, cfg)
    finally:
        active.clear()
        try:
            if query is not None:
                query.stop()
        finally:
            try:
                if spark is not None:
                    spark.stop()
            finally:
                shutil.rmtree(base, ignore_errors=True)


def run_live_demo(
    cfg: dict,
    *,
    batches: int = 40,
    batch_size: int = 100,
    interval: float = 0.75,
    use_spark: bool = True,
) -> RunResult:
    """Run an isolated interactive demo without replacing the regular run outputs."""
    if batches < 1:
        raise ValueError("batches must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not math.isfinite(interval) or interval < 0:
        raise ValueError("interval must be a finite, non-negative number")

    stream = _LiveSEAStream(cfg["seed"], cfg["dummy"]["noise"])
    if use_spark and cfg["spark"]["enabled"]:
        return _run_spark(cfg, stream, batches, batch_size, interval)
    return _run_local(cfg, stream, batches, batch_size, interval)
