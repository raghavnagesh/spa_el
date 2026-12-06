# Adaptive Ensemble Selection for Non-Stationary Data Streams under Concept Drift

RV College of Engineering - Stream Processing and Analytics (AI372IA).
Raghav N (1RV23CD040), Vishal S (1RV23CD060) - Faculty: Dr. Jyothi Shetty.

## Run it (Windows)

```bat
run.bat              :: setup + run on dummy (synthetic) data   <- default
run_spark.bat        :: same full run with Spark enabled
run_no_spark.bat     :: same full run without Spark
run_live.bat         :: interactive stream demo; add "nospark" for local fallback
run.bat quick        :: tiny smoke test
run.bat data         :: ONLY download the real datasets into data\raw
run.bat real         :: download real data (if missing) + run on it
run.bat quick nospark   :: any mode + "nospark" skips the Spark stage
run.bat clean        :: remove venv/results/processed data
```

Double-click `run_spark.bat` or `run_no_spark.bat` to launch the corresponding full dummy-data run.
Both launchers keep the command window open when the run finishes.

For a live demonstration, run `run_live.bat`. While it is running, enter `sudden 1` to switch
concepts immediately, `gradual 2 500` to blend to concept 2 over 500 rows, `noise 0.2` to change
label noise, `status` to inspect the stream, or `quit` to save a partial run. Controls take effect
at the next batch boundary. If Spark is unavailable, use `run_live.bat nospark` for the interactive
local engine. This optional mode saves separate files under `results\live_demo`; it does not replace
the standard run outputs. The existing `run_spark.bat` and `run_no_spark.bat` remain the fallback
for the original fixed-stream experiment.

`run.bat` finds Python 3.10-3.12 (installs 3.11 through winget if missing), creates `.venv`, installs
`requirements.txt`, looks for Java (tries `winget` Temurin 17), fetches `winutils.exe` for Spark on
Windows, runs the pipeline and opens `results\report.html`.

Real data: `python scripts/download_real_data.py` (or `run.bat data`) dumps
`electricity`, `airlines`, `covertype`, `kddcup99`, `gas_sensor_drift` as CSV into `data/raw/`
(last column = `target`, original row order kept, plus `manifest.json`). Options: `--only`, `--max-rows`, `--force`, `--list`.

## Research dashboard and comparative figures

The Next.js dashboard explains the project methodology, data scenarios, saved
results, efficiency trade-offs, Spark topology, and study limitations. It includes
sortable/filterable comparisons across the available model metrics and a gallery
of **43 PNG analysis figures**.

```bat
run_dashboard.bat
```

Open `http://localhost:3000` after the development server starts. To regenerate
the charts and dashboard data after a new experiment:

```bat
.venv\Scripts\python.exe scripts\generate_analysis_assets.py
```

The generated figures are stored in `results\analysis\figures\` and mirrored to
`frontend\public\figures\analysis\`. The current dashboard snapshot is based on
the saved single-seed local summary; its shorter Spark pilot is clearly labeled
as separate and unpaired.

## How the project maps to the slides

| Slide layer | Code |
|---|---|
| Data ingestion (benchmarks + synthetic drift streams) | `scripts/download_real_data.py`, `src/ade/data/synthetic.py` (stationary, sudden, gradual, recurring, imbalanced multiclass) |
| Preprocessing | `src/ade/data/preprocess.py` (impute, one-hot/ordinal, scale from warm-up window, sequential batches) |
| Stream processing (Spark) | `src/ade/streaming/spark_engine.py` - producer drops micro-batch files, `readStream` + `foreachBatch`, one file per trigger |
| Baselines | `src/ade/models/zoo.py` - HoeffdingTree, HoeffdingAdaptiveTree, GaussianNB, OnlineBagging, ADWINBagging, LeveragingBagging, AdaptiveRandomForest (River) + StaticEnsemble |
| Drift detection + adaptive ensemble selection | `src/ade/models/adaptive_ensemble.py` (AES) |
| Evaluation + monitoring | `src/ade/evaluation/` - prequential accuracy, P/R/F1, kappa, drift recovery time, detection delay, throughput, latency, model size, RSS, e2e latency |
| Comparative visualisation | `results/report.html`, `results/figures/*.png`, `results/summary_all.csv` |

### AES in one paragraph
A pool of six heterogeneous online learners (2 Hoeffding trees, HAT, EFDT, Gaussian NB, logistic regression)
is trained on every instance. Only the top-k members by fading prequential accuracy vote (softmax weights).
Member-level ADWIN replaces a drifting member with a fresh one warm-started from a replay buffer; ensemble-level
ADWIN triggers faster score forgetting and replaces the worst members. `StaticEnsemble` = same pool, equal weights, no adaptation.

### Where Spark sits
Online learners are stateful and sequential, so Spark handles ingestion, micro-batching, parsing/ordering
and per-batch monitoring, and the learners run inside `foreachBatch` on the driver (test-then-train).
Two engines share the same `StreamRunner`: *local* (all datasets) and *Spark* (datasets listed in `config.yaml -> spark`).
Memory is reported as serialized model size plus process RSS (a proxy, not a heap profile).

## Configuration
Everything is in `config.yaml` (instances per stream, batch size, window sizes, which models run, AES
hyper-parameters, which datasets go through Spark, per-dataset caps for real data).
Pure-Python online learners are slow: lower `dummy.n_instances` / `real.max_instances` if a run takes too long.

## Layout
```
run.bat  config.yaml  requirements.txt
scripts/   download_real_data.py  setup_hadoop_windows.py
src/ade/   config.py cli.py pipeline.py
           data/ models/ streaming/ evaluation/
data/      raw/ (real)  dummy/  processed/  stream/ (Spark micro-batch files)
results/   summary_all.csv  report.html  figures/  local/<ds>/  spark/<ds>/
```

## Troubleshooting
* **Spark stage skipped / failed**: the report says why and the local results are still produced.
  Install JDK 11/17 (`winget install EclipseAdoptium.Temurin.17.JDK`), re-run. `run.bat nospark` bypasses Spark.
* **`winutils` download blocked**: place `winutils.exe` + `hadoop.dll` (Hadoop 3.3.x) in `hadoop\bin`.
* Harmless "Exception while deleting Spark temp dir" lines can appear when Spark exits on Windows.
* `pip install river` needs Python 3.10-3.12 wheels; other versions may try to compile.
