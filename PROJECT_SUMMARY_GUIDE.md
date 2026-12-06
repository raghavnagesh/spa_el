# Project Summary and Research Communication Guide

This guide is a source document for preparing a project poster, presentation, technical report, or research-paper draft. It describes the implementation as it exists in this repository and interprets the results currently in `results/summary_all.csv`. It is not a substitute for a literature review, final experimental protocol, or independent verification of citations.

## 1. Project at a glance

**Project title:** Adaptive Ensemble Selection for Non-Stationary Data Streams under Concept Drift

**Short description:** This project builds and evaluates a pool-based online classifier for data streams whose input-to-label relationship can change over time. Its proposed Adaptive Ensemble Selection (AES) method tracks each member's recent prequential performance, selects a small set of current top performers to vote, and uses drift alarms to forget scores more quickly and refresh weak or drifting members. It compares AES with online classifiers and ensembles on controlled synthetic streams and provides an Apache Spark Structured Streaming ingestion path.

**Problem domain:** Online supervised classification, concept drift, evolving data streams, ensemble learning, and stream-processing integration.

**Intended use:** Educational and experimental evaluation. The supplied results do not establish production readiness or superiority on all real-world streams.

**One-sentence contribution statement (appropriately bounded):**

> The project implements a reproducible prototype that combines fading-accuracy member selection, detector-triggered score adaptation, and replay-based member replacement, then evaluates predictive quality, drift response, and resource proxies on synthetic evolving streams.

**Core result from the currently saved run:** AES has the highest unweighted mean macro-F1 of the nine evaluated models over the five configured synthetic streams (**0.8559**). It is best on four streams; Gaussian Naive Bayes is marginally better on the stationary control. The current summary contains local-engine results only, not Spark results.

## 2. Suggested titles

- **Technical/project title:** Adaptive Ensemble Selection for Non-Stationary Data Streams under Concept Drift
- **Paper-style title:** Online Adaptive Ensemble Selection with Drift-Triggered Member Refresh for Evolving Data Streams
- **Poster-style title:** Can an Online Ensemble Select Better Learners as Data Drifts?

Use the first title unless the final experimental work supports a narrower, stronger claim. Avoid words such as “novel,” “state-of-the-art,” or “scalable” unless a literature review and suitable experiments substantiate them.

## 3. Problem background

### 3.1 What is a data stream?

A data stream is a potentially continuous sequence of observations arriving over time. In online classification, an instance is represented by features \(x_t\) and a label \(y_t\). A learner predicts \(y_t\) from \(x_t\), then receives the true label and updates its model. Unlike conventional batch learning, a stream learner typically processes observations sequentially, may have limited memory, and cannot assume that one model trained once will remain suitable indefinitely.

### 3.2 What is concept drift?

Concept drift is a change over time in the distribution that governs the classification problem. A useful shorthand is a change in \(P_t(X,Y)\), especially a change in \(P_t(Y\mid X)\), the relationship between features and labels. A change only in \(P(X)\) is often called covariate or virtual drift; a change in \(P(Y\mid X)\) is a change in the predictive concept.

Common patterns include:

- **Sudden (abrupt):** a concept changes over a short interval.
- **Gradual:** old and new concepts coexist for a transition period.
- **Recurring:** a previously observed concept returns.
- **Incremental:** the concept moves progressively rather than switching between fixed states.

These are not interchangeable. A method that adapts to abrupt drift may be slow or unstable during gradual transitions, and a method that discards old knowledge can lose useful expertise when a concept recurs.

### 3.3 Why adaptation matters

A fixed classifier can become stale after drift. A single adaptive classifier may also be insufficient if different learners respond differently to different concepts. An ensemble can preserve model diversity, but a static ensemble may spend computation on weak members or dilute strong members' votes. Drift detectors can signal that an error distribution changed, but a detector alone does not determine which models should be trusted or how to rebuild them.

The project explores the intersection of these concerns: maintain a heterogeneous online pool, estimate current member usefulness, select a subset to vote, and use detected drift as a trigger for faster adaptation and member refresh.

## 4. Research motivation, candidate gap, and scope of claims

### 4.1 Candidate research gap

The implementation motivates the following **candidate** gap for a literature review:

> There is practical value in evaluating not only whether an online ensemble detects drift, but how member-level performance selection, ensemble-level drift response, and member replacement interact across different drift patterns and class imbalance, while also reporting predictive quality and operational costs.

The repository is a prototype addressing that combined evaluation question. It is **not evidence** that these ingredients have never appeared in prior work. Online ensembles, drift detection, adaptive windows, and model selection are established areas. The literature review must identify exactly what prior systems already do and narrow the gap accordingly.

### 4.2 What this implementation contributes

1. A heterogeneous six-member pool used by both AES and a static equal-weight ensemble.
2. Fading prequential accuracy for member ranking, with top-\(k\) soft voting.
3. Separate member-level and ensemble-level drift detectors.
4. Replay-based refresh of a member, plus faster score forgetting after an ensemble alarm.
5. A common test-then-train runner and nine-model comparison.
6. Synthetic streams with known drift points and a configurable path for real benchmark streams.
7. Local processing and an optional Spark Structured Streaming ingestion/micro-batch engine.
8. Evaluation outputs for classification quality, drift response, latency, throughput, and resource proxies.

These are implementation features, not necessarily independently novel algorithmic contributions.

### 4.3 Research questions to consider

- **RQ1:** Does adaptive top-\(k\) selection improve prequential macro-F1 over the same static member pool and standard online-learning baselines under the tested drift regimes?
- **RQ2:** How do ensemble alarms, member resets, detection delay, and recovery time vary between sudden, gradual, recurring, and imbalanced streams?
- **RQ3:** What predictive-quality/processing-cost trade-off does AES make relative to the fastest single learners and the stronger online ensembles?
- **RQ4 (only after additional experiments):** Does Spark-based ingestion preserve the local learner results while adding measurable end-to-end processing cost, and does it provide any benefit at larger batch or stream sizes?

### 4.4 Hypotheses that can be tested

- **H1:** AES will achieve higher macro-F1 than the static equal-weight ensemble on streams with concept drift.
- **H2:** AES will recover from synthetic drift faster than at least some non-adaptive baselines.
- **H3:** AES will incur more per-instance computation than a single simple learner, creating a measurable quality-throughput trade-off.

These are hypotheses, not conclusions. Use repeated runs and statistical analysis before accepting them.

## 5. System design and data flow

The implementation's main stages are:

1. **Configuration:** Load stream sizes, datasets, model list, preprocessing, evaluation, and AES/Spark parameters from [`config.yaml`](./config.yaml).
2. **Data creation/loading:** Generate deterministic synthetic streams or load downloaded benchmark CSV files.
3. **Preprocessing:** Drop requested fields, remove rows without targets, encode labels/categoricals, impute missing values, scale features, and assign sequential IDs.
4. **Online prediction and update:** For each instance, every model predicts first and learns from that instance second (prequential/test-then-train evaluation).
5. **Drift/adaptation:** AES maintains member scores and detectors, adjusts weights, and refreshes members when drift logic fires.
6. **Measurement:** Save predictions, batch metrics, batch information, drift events, and voting-weight logs.
7. **Summary and reporting:** Calculate aggregate metrics, create figures, write `results/summary_all.csv`, and generate `results/report.html`.

Relevant implementation:

- Data generation: [`synthetic.py`](./src/ade/data/synthetic.py)
- Preprocessing: [`preprocess.py`](./src/ade/data/preprocess.py)
- Loading: [`loaders.py`](./src/ade/data/loaders.py)
- AES: [`adaptive_ensemble.py`](./src/ade/models/adaptive_ensemble.py)
- Drift adapters: [`detectors.py`](./src/ade/models/detectors.py)
- Baselines: [`zoo.py`](./src/ade/models/zoo.py)
- Shared online evaluation: [`runner.py`](./src/ade/evaluation/runner.py)
- Metric calculations: [`metrics.py`](./src/ade/evaluation/metrics.py)
- Orchestration: [`pipeline.py`](./src/ade/pipeline.py)
- Spark engine: [`spark_engine.py`](./src/ade/streaming/spark_engine.py)

### 5.1 Evaluation protocol

The runner uses **prequential evaluation**: for each instance, it predicts from the current model, records the prediction, then trains on the true label. The prediction is therefore not made by a model already trained on that instance. Before any model can predict, a missing prediction is replaced by the majority class observed so far; it does not use future labels for this fallback.

All models receive the same ordered instances and are evaluated by the same runner. The local engine processes sequential batches directly. The Spark engine writes CSV micro-batches and consumes them through Structured Streaming, but online learners remain stateful and are run on the driver inside `foreachBatch`; this is not distributed model training.

## 6. Proposed AES method

### 6.1 Member pool

AES uses six heterogeneous River learners:

1. Hoeffding Tree with majority-class leaves (HT-mc)
2. Hoeffding Tree with Naive Bayes adaptive leaves (HT-nba)
3. Hoeffding Adaptive Tree (HAT)
4. Extremely Fast Decision Tree (EFDT)
5. Gaussian Naive Bayes (GNB)
6. One-vs-rest logistic regression with stochastic gradient descent (LR)

Each member is trained on each arriving labeled instance. The method is adaptive at **prediction/voting and member replacement** time; it does not stop training the currently unselected members.

### 6.2 Fading member score

For member \(i\), let \(c_i(t)\) be its fading correct-prediction sum and \(n_i(t)\) its fading count. With decay \(\lambda\):

\[
c_i(t)=\lambda c_i(t-1)+\mathbf{1}[\hat y_i(t)=y_t]
\]
\[
n_i(t)=\lambda n_i(t-1)+1
\]

The implementation uses a prior-shrunk score:

\[
s_i(t)=\frac{c_i(t)+0.5\,p}{n_i(t)+p}
\]

where \(p\) is `prior_count` (20 in the default configuration). This pulls the early score of a new or little-tested member toward 0.5 rather than immediately treating a short lucky run as reliable.

At prediction time, AES selects at most the highest-scoring \(k\) members (`top_k=3`). It assigns them softmax weights:

\[
w_i(t)=\frac{\exp(\tau(s_i-s_{\max}))}
{\sum_{j\in\mathrm{TopK}}\exp(\tau(s_j-s_{\max}))}
\]

where \(\tau\) is `weight_temp` (20 by default). Unselected members receive weight zero. The selected learners' class-probability vectors are combined with these weights and normalized.

### 6.3 Two adaptation levels

- **Member-level detector:** Each member's binary prequential error is sent to its own detector (ADWIN by default). A member is eligible for reset only after `min_member_age` (150 instances). This aims to refresh a learner that is individually degrading.
- **Ensemble-level detector:** The combined ensemble error is sent to a separate detector. An ensemble alarm enables faster fading (`alert_fading=0.95` rather than `fading=0.995`) for up to `alert_length=300` instances, helping recent performance affect selection more quickly. It also selects up to `replace_worst=2` sufficiently mature low-scoring members for replacement.
- **Replay-based refresh:** A fresh learner of the same type is created. The recent replay buffer (up to 200 labeled examples) is split: its first half trains the fresh member; the second half is processed sequentially for scoring and training. This warm-starts the replacement without retaining the old model state.

Default ADWIN parameters are `member_delta=0.002` and `ensemble_delta=0.002`. The detector module also exposes DDM, EDDM, HDDM-W, and Page-Hinkley choices, but their behavior is not compared in the current saved experiment.

### 6.4 Static ensemble control

`StaticEnsemble` uses the same six-member pool and trains all members, but assigns equal vote weights and disables AES drift adaptation. This is an important ablation/control because it helps isolate the value of selection/adaptation from simply having a heterogeneous ensemble. The other seven baselines are standard online learners and online ensembles.

## 7. Data used and available

### 7.1 Synthetic streams in the full configuration

The full configuration creates five streams of **8,000 instances each**, with seed 42 and configured label noise 0.10:

| Stream | Design | Known drift schedule at 8,000 instances |
|---|---|---|
| `sea_stationary` | SEA concept 0 throughout; negative/control case | No drift |
| `sea_sudden` | Four SEA concepts, abrupt transitions | 2,000; 4,000; 6,000 |
| `sea_gradual` | Same concept sequence with sigmoid stochastic mixing | Centers 2,000; 4,000; 6,000; width 500 |
| `sea_recurring` | Concepts alternate 0 → 1 → 0 → 1 | 2,000; 4,000; 6,000 |
| `blobs_imbalanced_drift` | Four Gaussian classes with class-prior imbalance and geometry changes | Abrupt change near 2,666; gradual mean transition centered near 5,333, width about 1,333 |

The SEA streams use five numeric features: three features participate in concept definitions and two are irrelevant. Different concepts change which feature pair defines the binary label. The class label is flipped with the configured noise probability.

The imbalanced blob stream has four classes. Before its abrupt transition, class priors are `[0.60, 0.25, 0.10, 0.05]`; afterward they become `[0.10, 0.10, 0.30, 0.50]`. It changes class geometry and includes random label perturbations. This design makes class imbalance and changing class relationships part of the task.

### 7.2 Optional real-world datasets

The downloader [`download_real_data.py`](./scripts/download_real_data.py) can prepare:

| Dataset | Source noted by the project | Full source size documented in downloader | Labels / use |
|---|---|---:|---|
| Electricity | OpenML data ID 151 | 45,312 | Binary; electricity market |
| Airlines | OpenML data ID 1169 | 539,383 | Binary; flight delay |
| Covertype | UCI dataset through scikit-learn | 581,012 | Seven classes |
| KDD Cup 99 (10%) | scikit-learn dataset fetcher | 494,021 | Attack labels grouped into five categories |
| Gas Sensor Drift | UCI dataset 270 | 13,910 | Six gas classes; chronological batches |

The project preserves source row order as the stream order and caps rows per dataset in `config.yaml` (normally 10,000, gas sensor 8,000). Row order is treated as a time axis; that assumption and any source-specific temporal structure must be checked before interpreting these as strictly time-stamped streams. The current saved results are from **synthetic data only**. Do not report the real datasets as evaluated unless they were downloaded and actually included in a run.

### 7.3 Preprocessing and information boundaries

The current preprocessor:

- drops requested fields (for example `batch_id` for gas sensor data);
- removes rows with missing targets;
- maps labels to integer IDs;
- one-hot encodes low-cardinality categorical features (at most 10 levels) and factorizes higher-cardinality categoricals;
- imputes numeric missing values with medians from the first 1,000 instances;
- standardizes features with mean and standard deviation from that warm-up window, replacing zero standard deviations with one;
- clips standardized values to ±10 and attaches a sequential `seq` index.

The numeric imputation/scaling statistics come from the warm-up window. However, the current implementation builds category/label encodings by inspecting the dataset before the stream is evaluated. This is an offline convenience that reveals the available vocabulary, although it does not use future labels to train predictive parameters. A strict deployment or streaming study should use online/known-schema encoding and explicitly handle unseen categories/classes.

## 8. Models compared

The default model list contains nine entries:

| Model label | Type |
|---|---|
| HoeffdingTree | Single incremental decision tree |
| HoeffdingAdaptiveTree | Adaptive incremental tree |
| GaussianNB | Incremental Gaussian Naive Bayes |
| OnlineBagging | Online bagging ensemble |
| ADWINBagging | Bagging with ADWIN-based adaptation |
| LeveragingBagging | Leveraging online bagging |
| AdaptiveRandomForest | Online adaptive random forest |
| StaticEnsemble | Same AES pool, equal weights, no selection/adaptation |
| AES (proposed) | Top-k fading-score selection plus drift response and member refresh |

The ensemble size for bagging baselines is five in the default configuration. All baselines are supplied by River; package requirements constrain River to `>=0.21,<0.23`.

## 9. Metrics and how to interpret them

- **Accuracy:** fraction of all prequential predictions that match the true label.
- **Macro precision / recall / F1:** compute the class metric per class and average classes equally; useful when class frequencies differ.
- **Cohen's kappa:** agreement adjusted for chance, based on the observed label distribution.
- **Windowed accuracy:** rolling mean of correctness (default 500 instances; quick mode 250) for drift plots.
- **Recovery time:** number of instances from a known synthetic drift center until windowed accuracy returns to at least 95% of the pre-drift baseline. A zero can mean it did not cross below the threshold; unrecovered cases are censored at the next drift/end.
- **Detection delay:** for ensemble-level alarms, first alarm delay from each known drift point within the configured search window; the default detection window is 1,000 instances. This is not a guarantee of causal detection.
- **False alarms:** alarms outside the expected windows around known synthetic drifts.
- **Member resets:** counts non-ensemble drift events, including member drift resets and worst-member replacements; it is not the same as the number of detected ground-truth drifts.
- **Per-model throughput (`throughput_ips`):** number of instances divided by that model's measured predict/update processing time. It excludes much of the surrounding file/Spark pipeline overhead.
- **Per-model latency:** mean and 95th-percentile of per-instance processing latency derived from batches.
- **Serialized model size:** maximum sampled pickle size; a storage-size proxy, not the model's true in-memory footprint.
- **RSS:** maximum resident memory for the whole Python process, shared across models; not attributable to a single model.
- **Pipeline throughput:** total instances divided by runner wall time. It includes a different set of overheads than per-model throughput.
- **Spark end-to-end latency:** approximates elapsed time from micro-batch file publication to processing completion.

Do not compare `throughput_ips` and `pipeline_throughput_ips` as if they were the same measurement. Resource values depend on machine, runtime, batch size, logging, and instrumentation.

## 10. Current experimental results

### 10.1 What the saved result file represents

At the time this guide was prepared, `results/summary_all.csv` had **45 rows**: nine models × five synthetic datasets, all on the **local** engine, with 8,000 instances per dataset. This corresponds to 40,000 total stream instances presented to each model across five independent streams. It does **not** contain Spark rows. The CSV does not record a complete machine specification, software lockfile, run timestamp, or repeated-seed confidence intervals.

The figures below are unweighted means over the five datasets from that file. Treat them as descriptive results for one configured run, not as population estimates.

### 10.2 Average model results

| Model | Mean accuracy | Mean macro-F1 | Mean per-model throughput (instances/s) |
|---|---:|---:|---:|
| AES (proposed) | **0.8679** | **0.8559** | 685 |
| LeveragingBagging | 0.8363 | 0.8209 | 468 |
| HoeffdingAdaptiveTree | 0.8147 | 0.7967 | 5,363 |
| ADWINBagging | 0.8172 | 0.7962 | 1,496 |
| StaticEnsemble | 0.8162 | 0.7949 | 737 |
| AdaptiveRandomForest | 0.8128 | 0.7937 | 1,342 |
| HoeffdingTree | 0.7977 | 0.7776 | 10,984 |
| OnlineBagging | 0.7935 | 0.7727 | 2,096 |
| GaussianNB | 0.7630 | 0.7417 | 6,175 |

AES has the best average macro-F1 in this run. It is not the fastest: the single Hoeffding Tree and several other baselines process more instances per second. The evidence therefore suggests a quality/computation trade-off, not an unconditional win.

### 10.3 AES versus the best non-AES macro-F1 on each stream

| Dataset | AES accuracy | AES macro-F1 | Best non-AES model | Baseline macro-F1 | AES minus baseline macro-F1 |
|---|---:|---:|---|---:|---:|
| `sea_stationary` | 0.8688 | 0.8514 | GaussianNB | 0.8543 | -0.0029 |
| `sea_sudden` | 0.8493 | 0.8367 | LeveragingBagging | 0.8112 | +0.0255 |
| `sea_gradual` | 0.8326 | 0.8184 | LeveragingBagging | 0.7920 | +0.0264 |
| `sea_recurring` | 0.8521 | 0.8393 | LeveragingBagging | 0.8034 | +0.0359 |
| `blobs_imbalanced_drift` | 0.9369 | 0.9336 | AdaptiveRandomForest | 0.9168 | +0.0168 |

Interpretation: AES leads on four of the five streams, including all four streams with configured drift. GaussianNB is 0.0029 macro-F1 higher on the stationary control. This supports a qualified claim that AES performed well under the tested synthetic drift conditions, not that it dominates every model or stream.

### 10.4 AES drift metrics in the saved run

| Dataset | Mean recovery time (instances) | Unrecovered drifts | Ensemble alarms | Mean detected delay (instances) | Member resets |
|---|---:|---:|---:|---:|---:|
| `sea_sudden` | 448.3 | 0 | 3 | 105.7 | 16 |
| `sea_gradual` | 711.3 | 0 | 3 | 169.7 | 18 |
| `sea_recurring` | 293.3 | 0 | 1 | 175.0 | 16 |
| `blobs_imbalanced_drift` | 428.5 | 0 | 3 | 10.5 | 40 |

The stationary stream has no known drift and therefore no recovery-time value; AES recorded no ensemble alarms there. Alarm counts do not necessarily equal drift counts, and the recurring stream's single alarm should be discussed rather than hidden. Recovery is an accuracy-threshold metric and should not be interpreted as proof that the detector correctly identified every underlying change.

### 10.5 Spark status

The project has a Spark Structured Streaming path. A previous quick-mode run successfully processed the configured `sea_sudden` stream through 12 micro-batches, but the currently saved summary is from a later local-only full run. Therefore, do not combine that earlier quick Spark run with the current full-run table. For a paper or poster that compares engines, rerun and archive the same datasets, model settings, and run metadata for both engines.

## 11. Limitations and threats to validity

1. **One seed and one run:** the saved results use seed 42. There are no confidence intervals, repeated-seed averages, or significance tests.
2. **Synthetic emphasis:** the current saved run evaluates synthetic streams only. The available real-data downloaders are not evidence of real-world validation.
3. **Small/capped streams:** 8,000 instances per synthetic stream are useful for a prototype, but do not establish behavior over long-running production streams.
4. **Limited tuning study:** the current results use one chosen AES configuration. There is no systematic hyperparameter search or sensitivity analysis.
5. **No ablation table:** the static ensemble is a useful control, but there are no separate runs disabling only replay, member detectors, ensemble detectors, or top-\(k\) selection.
6. **Single class of detector configuration:** ADWIN is used by default. Other exposed detectors are not benchmarked in the saved result.
7. **Preprocessing vocabulary is known in advance:** categorical and label mappings are created from the full input frame. A strict online setting should avoid relying on future schema/category knowledge.
8. **Synthetic-to-real gap:** synthetic generators have known, controlled transitions but cannot represent all real-world drift, noise, seasonality, delayed labels, or missingness.
9. **Real-data time axis:** the downloader preserves row order, but the assumption that row order is an appropriate temporal order must be validated dataset by dataset.
10. **Detector metric interpretation:** detection delay is based on alarms inside configured windows; alarm-window choice affects results. Drift labels are known for synthetic streams, not for the real datasets.
11. **Fallback/error handling:** prediction exceptions can be converted to a majority-class fallback in the runner, and AES probability prediction also handles exceptions. These behaviors can keep a run alive but may conceal model-specific failures unless separately logged.
12. **Resource proxies:** pickled model size is not heap size, RSS is process-wide, and benchmark throughput is machine-dependent. Do not present these as deployment-grade memory or latency guarantees.
13. **Spark topology:** Spark handles ingestion, parsing, ordering, and micro-batch dispatch. The stateful online model loop runs in `foreachBatch` on the driver. This validates an integration path; it does not demonstrate distributed model scaling or fault-tolerant model-state recovery.
14. **Spark comparison not paired in current file:** the current `summary_all.csv` has local rows only. A fair engine comparison needs paired repeated runs and clearly defined throughput/latency boundaries.

## 12. Recommended follow-up experiments

Prioritize these before making a strong research-paper claim:

1. **Repeated seeds:** run at least 10 independent seeds for every synthetic scenario; report mean, standard deviation or confidence intervals, and paired comparisons.
2. **Ablations:** compare full AES with (a) no top-\(k\) selection, (b) no ensemble detector, (c) no member detector, (d) no replay warm-start, and (e) static equal-weight pool.
3. **Detector comparison:** compare ADWIN, DDM, EDDM, HDDM-W, and Page-Hinkley with the same model pool and protocol.
4. **Sensitivity analysis:** vary top-k, fading rates, alarm fading duration, replay size, minimum age, and detector delta.
5. **Real datasets:** download and evaluate selected real streams, preserve order and source identifiers, document preprocessing, and state clearly where true drift timestamps are unknown.
6. **Class imbalance:** report per-class recall/F1 and confusion matrices, and compare with balanced accuracy or other suitable metrics.
7. **Statistical testing:** use paired tests on per-seed/per-dataset outcomes and correct for multiple comparisons when appropriate. Do not treat individual stream instances as independent replicates.
8. **Efficiency protocol:** fix hardware, software versions, thread limits, batch size, warm-up, and measurement boundaries; separate model update time from end-to-end Spark latency.
9. **Spark scale experiment:** increase input size and batch count; compare local vs Spark under matched settings; report startup cost and steady-state cost separately.
10. **Online-safe preprocessing:** use fixed schema or online encoders, handle unseen categories explicitly, and audit all preprocessing for future-data access.

## 13. Poster-ready content

### Suggested poster headline

**Adaptive Ensemble Selection for Drifting Data Streams**

### Suggested subtitle

**Selecting recent top-performing online learners and refreshing members when drift is detected**

### Suggested poster layout

1. **Problem (top-left):** Data streams change; static classifiers and static voting can lose accuracy.
2. **Research question (top-left):** Can performance-based member selection plus drift-triggered refresh improve online classification across different drift types?
3. **Method (center):** Show the stream → six-model pool → fading scores/top-3 weighted vote → ensemble/member detectors → replay refresh diagram.
4. **Experimental setup (top-right):** Five synthetic streams, 8,000 instances each, nine online models, test-then-train, seed 42; clearly label current experiment as one run.
5. **Main result (bottom-left):** AES mean macro-F1 0.8559 versus best non-AES mean macro-F1 0.8209 (LeveragingBagging), computed as unweighted means across five streams. Add the per-stream AES-versus-best-baseline chart.
6. **Trade-off (bottom-center):** AES mean per-model throughput 685 instances/s; Hoeffding Tree 10,984 instances/s. Explain measurement boundaries.
7. **Drift behavior (bottom-right):** Show known drift timelines, windowed accuracy, event marks, and AES recovery/detection table.
8. **Limitations / next steps (footer):** Single seed, synthetic-only current results, ablations and real-world paired experiments still needed.

Use existing figures in `results/figures/`, especially the local accuracy curves, summary bars, trade-off, resource, and recovery plots. Check that the figures match the run represented by the CSV before using them.

## 14. Presentation outline (10–12 slides)

1. **Title and motivation** — project title, authors, affiliation, one-sentence problem.
2. **Concept drift** — definition and sudden/gradual/recurring/incremental examples.
3. **Problem statement and research questions** — what static and adaptive methods may miss.
4. **System overview** — data, preprocessing, prequential evaluation, local/Spark paths.
5. **AES pool and selection** — six learners, fading score, top-k soft voting.
6. **Drift response** — member detector, ensemble detector, faster forgetting, replay refresh.
7. **Datasets and experimental protocol** — synthetic designs, 8,000 instances, seed, batch size, models.
8. **Predictive results** — average results and per-stream comparison; include stationary control.
9. **Drift and efficiency results** — recovery/detection and speed/resource trade-offs.
10. **Spark integration** — explain the driver-side stateful model loop; avoid implying distributed training.
11. **Limitations and future work** — repeated runs, ablations, real streams, strict online preprocessing.
12. **Conclusion and questions** — restrained summary of what the evidence supports.

## 15. Research-paper/report structure

### Possible abstract draft

> Data streams may exhibit concept drift, causing the predictive relationship between features and labels to change over time. This project implements Adaptive Ensemble Selection (AES), an online classification prototype that maintains a heterogeneous pool of six incremental learners, ranks members using fading prequential accuracy, combines the current top members through weighted voting, and uses drift detectors to trigger faster score adaptation and replay-based member replacement. AES is compared with eight online-learning baselines using test-then-train evaluation on five synthetic streams representing stationary, sudden, gradual, recurring, and imbalanced drift conditions. In the currently saved single-seed local run, AES achieved an unweighted mean macro-F1 of 0.8559 and ranked first on four of five streams; Gaussian Naive Bayes slightly exceeded it on the stationary control. AES was slower than several single-model baselines, indicating a quality-throughput trade-off. These results are preliminary: repeated seeds, ablations, and real-data evaluation are required before drawing general conclusions. The implementation also includes a Spark Structured Streaming ingestion path, with stateful online learning executed on the driver.

Update the abstract after final paired Spark and repeated-seed experiments. The reported numbers correspond to the current local-only CSV; do not imply that they are Spark or multi-seed results.

### Recommended sections

1. **Introduction:** streaming classification, drift, the problem, research questions, bounded contributions.
2. **Background and related work:** concept drift, online evaluation, incremental trees, online ensembles, detectors, replay, stream engines.
3. **Problem definition:** stream notation, drift scenarios, resource assumptions, known/unknown drift points.
4. **Method:** pool, score equations, voting, detector signals, replacement, replay protocol, complexity considerations.
5. **Implementation:** preprocessing, River models, Spark engine, reproducibility/configuration.
6. **Experimental methodology:** datasets, seeds, baselines, parameter settings, metrics, hardware/software, timing boundaries.
7. **Results:** accuracy and macro-F1, per-stream breakdown, drift response, efficiency, paired local/Spark comparison if rerun.
8. **Discussion:** why AES may help, why it is slower, stationary result, missed/late alarms, practical meaning.
9. **Threats to validity and limitations:** include the points in Section 11.
10. **Conclusion and future work:** only claims supported by measured evidence.
11. **References and appendices:** verified citations, configuration, per-seed tables, and extra plots.

### Related-work themes to research

- Concept-drift definitions, taxonomy, and evaluation methodology.
- Prequential evaluation and evolving data stream classification.
- Adaptive windowing and statistical drift detectors.
- Online bagging, adaptive ensembles, dynamic ensemble selection, and member pruning/replacement.
- Replay/rehearsal approaches for online adaptation and recurring concepts.
- Structured streaming architectures and the distinction between ingestion scaling and stateful learner scaling.

Use a systematic search and compare the closest methods by what they adapt (weights, model structure, members, or data window), what detector they use, whether they support recurrence, and what evaluation protocol they report. The following foundational publications are starting points, not a complete or verified related-work section. Verify exact bibliographic details and relevance through your library before submission:

- Hulten, G., Spencer, L., and Domingos, P. “Mining Time-Changing Data Streams.” KDD, 2001.
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. “A Survey on Concept Drift Adaptation.” *ACM Computing Surveys*, 2014.
- Bifet, A. and Gavaldà, R. “Learning from Time-Changing Data with Adaptive Windowing.” SIAM International Conference on Data Mining, 2007.
- Bifet, A. et al. “MOA: Massive Online Analysis.” *Journal of Machine Learning Research*, 2010.
- Armbrust, M. et al. “Structured Streaming: A Declarative API for Real-Time Applications in Apache Spark.” SIGMOD, 2018.

## 16. Suggested diagrams and figures

- **Architecture diagram:** raw/synthetic stream → preprocess → ordered instances → model zoo/AES → metrics/results; show Spark ingestion as a parallel engine feeding the same runner.
- **AES block diagram:** six members → fading score update → top-k softmax selector → class probability aggregation → prediction; prediction errors feed member and ensemble ADWIN detectors → replay-based reset.
- **Drift timelines:** ground-truth vertical lines and gradual shaded intervals, overlaid with AES windowed accuracy and alarm markers.
- **Comparative chart:** macro-F1 by dataset and model; preserve the stationary control.
- **Trade-off chart:** macro-F1 vs per-model throughput, with serialized size clearly labeled as a proxy.
- **Drift response chart:** recovery time and detection delay on separate axes/panels; define each metric in the caption.
- **Spark topology diagram:** file producer → Spark file stream / `foreachBatch` → driver-side online learner; explicitly mark learner execution on driver.

Captions should include stream name, number of instances, seed, engine, evaluation window, and whether values are from a single run or multiple runs.

## 17. Reproducibility checklist

- [ ] Record the exact configuration and Git commit (if version control is initialized).
- [ ] Record Python, River, NumPy, pandas, scikit-learn, PySpark, Spark, Java, OS, CPU, and memory.
- [ ] Preserve every random seed and repeat over multiple seeds.
- [ ] State the exact stream order, per-dataset cap, and preprocessing settings.
- [ ] Confirm each model predicts before learning each instance.
- [ ] Report model and dataset names exactly; do not omit the stationary control.
- [ ] Distinguish model throughput, end-to-end pipeline throughput, and Spark micro-batch latency.
- [ ] Archive raw result CSVs, config, event logs, and plots for every run.
- [ ] For engine comparisons, use identical data, models, seeds, and metric boundaries.
- [ ] Verify all benchmark dataset licensing/terms and cite original dataset sources.
- [ ] Verify bibliography metadata and cite the sources used to define the research gap.
- [ ] Describe failures, skipped datasets, and excluded runs.

## 18. Quick answers for a defense or Q&A

**What does AES adapt?**  
It adapts voting weights through fading member scores and refreshes selected members after detector alarms. All members continue to be trained on each incoming example.

**Why use a heterogeneous pool?**  
Different incremental learners may respond differently to changing concepts; diversity provides alternatives for selection. The present results do not prove that this pool is optimal.

**Why top-k instead of all members?**  
The design focuses votes on currently better-scoring members. This can reduce the influence of weak members, but all members are still updated, so it does not eliminate training cost.

**What is the role of ADWIN?**  
It monitors a stream of binary prequential errors and signals a statistically meaningful change according to its adaptive-window mechanism. In AES it is used separately for member errors and ensemble errors.

**Does Spark distribute model training?**  
No. Spark handles file ingestion, parsing, ordering, and micro-batch execution. The stateful River learner objects run in `foreachBatch` on the Spark driver.

**Is AES always best?**  
No. In the saved run AES has the highest macro-F1 on four streams, while GaussianNB is slightly better on the stationary stream. Some baselines are much faster.

**Are the current results statistically conclusive?**  
No. They represent one configured seed/run. Repeated seeds, uncertainty estimates, ablations, and real-data evaluation are needed.

**What is the strongest defensible conclusion now?**  
On the current five synthetic streams and single saved local run, AES achieved the highest unweighted mean macro-F1 among the nine compared models and outperformed the static ensemble on all four drift streams, while requiring more processing time than several single learners. This is preliminary evidence for the tested setup, not a general guarantee.

## 19. Project files and commands

- Configuration: [`config.yaml`](./config.yaml)
- Full pipeline entry point: [`cli.py`](./src/ade/cli.py)
- Run guide and Windows launchers: [`README.md`](./README.md), [`run_spark.bat`](./run_spark.bat), [`run_no_spark.bat`](./run_no_spark.bat), [`run_live.bat`](./run_live.bat)
- Results summary: [`results/summary_all.csv`](./results/summary_all.csv)
- HTML report: [`results/report.html`](./results/report.html)
- Figures: [`results/figures/`](./results/figures/)
- Real-data downloader: [`download_real_data.py`](./scripts/download_real_data.py)

### Optional interactive live demo

The separate `live` CLI mode generates a SEA stream incrementally instead of pre-generating the
whole dataset. With Spark enabled, the producer writes one micro-batch at a time and Structured
Streaming passes it to the same test-then-train runner. AES selection and drift response update as
labels arrive. At the console, `sudden <concept>`, `gradual <concept> <rows>`, and `noise <value>`
change the upcoming stream at the next batch boundary; `status`, `help`, and `quit` are also
available. The local interactive engine can be selected with `run_live.bat nospark`.

Live-demo outputs are isolated under `results/live_demo/` so they do not overwrite the standard
full-run summary or report. The regular fixed-stream experiment remains available through the
existing Spark and no-Spark launchers. Interactive-demo results should be reported separately
from the saved full-run results and should not be used as evidence of repeated-seed performance.

From Command Prompt:

```bat
cd /d C:\college_projects\adaptive_ensemble_drift
run_no_spark.bat
```

For Spark, run `run_spark.bat`. For the live interactive demo, run `run_live.bat`; add `nospark`
for local mode. For a fast smoke test, use `run.bat quick` or `run.bat quick nospark`. The quick run
is useful for checking the software path; it should not be substituted for the full experimental
protocol in a paper.
