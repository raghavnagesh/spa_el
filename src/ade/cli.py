"""Command line interface for the offline and interactive stream demos."""
from __future__ import annotations

import argparse
import sys

from .config import load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ade", description="Adaptive Ensemble Selection under concept drift")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate-dummy", help="write synthetic drift streams to data/dummy")
    g.add_argument("--quick", action="store_true")

    r = sub.add_parser("run", help="run the whole pipeline")
    r.add_argument("--source", choices=["dummy", "real"], default="dummy")
    r.add_argument("--quick", action="store_true", help="small smoke-test run")
    r.add_argument("--no-spark", action="store_true", help="skip the Spark Structured Streaming stage")
    r.add_argument("--datasets", nargs="*", default=None, help="restrict to these dataset names")

    live = sub.add_parser("live", help="run an interactive SEA stream demo")
    live.add_argument("--batches", type=int, default=40, help="maximum number of micro-batches")
    live.add_argument("--batch-size", type=int, default=100, help="instances per micro-batch")
    live.add_argument("--interval", type=float, default=0.75, help="seconds between produced batches")
    live.add_argument("--no-spark", action="store_true", help="use the local live engine")

    a = ap.parse_args(argv)
    cfg = load_config(a.config, quick=getattr(a, "quick", False))

    if a.cmd == "generate-dummy":
        from .data.synthetic import generate_all
        generate_all(cfg)
        return 0

    if a.cmd == "live":
        from .streaming.live_demo import run_live_demo
        run_live_demo(
            cfg,
            batches=a.batches,
            batch_size=a.batch_size,
            interval=a.interval,
            use_spark=not a.no_spark,
        )
        return 0

    from .pipeline import run_pipeline
    run_pipeline(cfg, a.source, use_spark=not a.no_spark, only=a.datasets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
