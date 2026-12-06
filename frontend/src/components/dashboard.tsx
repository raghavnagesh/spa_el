"use client";

import Image from "next/image";
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  BarChart3,
  BookOpenText,
  ChevronDown,
  CircleDot,
  Download,
  Gauge,
  Layers3,
  Microscope,
  Network,
  Sparkles,
  Target,
  TimerReset,
  Waves,
  Zap,
} from "lucide-react";
import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import report from "../../public/data/analysis.json";

type MetricKey =
  | "accuracy"
  | "precision_macro"
  | "recall_macro"
  | "f1_macro"
  | "kappa"
  | "throughput_ips"
  | "latency_ms_mean"
  | "latency_ms_p95"
  | "model_size_mb_max"
  | "recovery_time_mean"
  | "unrecovered_drifts"
  | "drift_alarms"
  | "detection_delay_mean"
  | "false_alarms"
  | "member_resets"
  | "rss_mb_max"
  | "pipeline_throughput_ips";

type ResultRow = {
  dataset: string;
  engine: string;
  model: string;
  instances: number;
  [key: string]: string | number | null;
};
type ModelMetric = { [key: string]: string | number | null };

type AnalysisData = {
  generatedAt: string;
  run: {
    engine: string;
    seed: number;
    instancesPerDataset: number;
    datasets: number;
    models: number;
    summaryRows: number;
    sparkSummaryIncluded: boolean;
    interpretation: string;
  };
  headline: {
    aesMeanMacroF1: number;
    staticMeanMacroF1: number;
    bestNonAesMeanMacroF1: number;
    aesStreamWins: number;
    aesMeanThroughput: number;
    fastestModel: string;
  };
  metrics: { key: MetricKey; label: string; description: string }[];
  models: {
    name: string;
    description: string;
    metrics: Record<string, number | null>;
    wins: number;
  }[];
  datasets: {
    id: string;
    description: string;
    driftType: string;
    driftPoints: { pos: number; width: number }[];
    instances: number;
    classes: number;
    features: number;
  }[];
  results: ResultRow[];
  classDiagnostics: {
    model: string;
    class: number;
    recall: number;
    f1: number;
    support: number;
  }[];
  sparkPilot: null | {
    dataset: string;
    instances: number;
    batches: number;
    accuracy: number;
    macroF1: number;
    note: string;
  };
  figures: { file: string; title: string; category: string; description: string }[];
  method: {
    pool: string[];
    defaults: Record<string, number>;
    steps: { title: string; text: string }[];
  };
  limitations: string[];
};

const DATA = report as AnalysisData;
const AES = "AES (proposed)";
const MODEL_COLORS = [
  "#7189f6",
  "#27ae91",
  "#e99b46",
  "#d56578",
  "#9268d2",
  "#26a0c4",
  "#83a84d",
  "#d47742",
  "#263746",
];
const METRIC_GROUPS = [
  {
    name: "Predictive quality",
    keys: ["accuracy", "precision_macro", "recall_macro", "f1_macro", "kappa"],
  },
  {
    name: "Efficiency",
    keys: ["throughput_ips", "latency_ms_mean", "latency_ms_p95", "model_size_mb_max", "rss_mb_max", "pipeline_throughput_ips"],
  },
  {
    name: "Drift response",
    keys: ["recovery_time_mean", "unrecovered_drifts", "drift_alarms", "detection_delay_mean", "false_alarms", "member_resets"],
  },
] as const;
const TABLE_METRICS: MetricKey[] = [
  "accuracy",
  "precision_macro",
  "recall_macro",
  "f1_macro",
  "kappa",
  "throughput_ips",
  "latency_ms_mean",
  "latency_ms_p95",
  "model_size_mb_max",
  "recovery_time_mean",
  "unrecovered_drifts",
  "drift_alarms",
  "detection_delay_mean",
  "false_alarms",
  "member_resets",
  "rss_mb_max",
  "pipeline_throughput_ips",
];

const metricMap = new Map(DATA.metrics.map((metric) => [metric.key, metric]));
const sectionLinks = [
  { label: "Overview", href: "#overview", icon: Activity },
  { label: "Research gap", href: "#research", icon: Microscope },
  { label: "Compare models", href: "#compare", icon: BarChart3 },
  { label: "Drift behavior", href: "#drift", icon: Waves },
  { label: "How it works", href: "#method", icon: Network },
  { label: "Datasets", href: "#datasets", icon: Layers3 },
  { label: "Figures", href: "#figures", icon: Microscope },
  { label: "Limitations", href: "#limits", icon: BookOpenText },
];

function average(values: (number | null | undefined)[]) {
  const valid = values.filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  return valid.length ? valid.reduce((total, value) => total + value, 0) / valid.length : null;
}

function metricValue(rows: ResultRow[], key: MetricKey) {
  return average(rows.map((row) => {
    const value = row[key];
    return typeof value === "number" ? value : null;
  }));
}

function formatMetric(value: number | null | undefined, key: MetricKey) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (["accuracy", "precision_macro", "recall_macro", "f1_macro", "kappa"].includes(key)) {
    return value.toFixed(3);
  }
  if (key === "throughput_ips" || key === "pipeline_throughput_ips") {
    return Math.round(value).toLocaleString();
  }
  if (key === "model_size_mb_max" || key === "rss_mb_max") return `${value.toFixed(1)} MB`;
  if (key.includes("latency")) return `${value.toFixed(3)} ms`;
  return value.toFixed(1);
}

function prettyMetric(key: MetricKey) {
  return metricMap.get(key)?.label ?? key.replaceAll("_", " ");
}

function SectionHeading({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="section-heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h2>{title}</h2>
        <p>{description}</p>
      </div>
      {action}
    </div>
  );
}

function Dashboard() {
  const [selectedDataset, setSelectedDataset] = useState("all");
  const [selectedMetric, setSelectedMetric] = useState<MetricKey>("f1_macro");
  const [search, setSearch] = useState("");
  const [sortKey, setSortKey] = useState<MetricKey>("f1_macro");
  const [sortDirection, setSortDirection] = useState<"asc" | "desc">("desc");
  const [figureCategory, setFigureCategory] = useState("All figures");

  const selectedRows = useMemo(
    () => DATA.results.filter((row) => selectedDataset === "all" || row.dataset === selectedDataset),
    [selectedDataset],
  );

  const modelMetrics = useMemo<ModelMetric[]>(
    () =>
      DATA.models.map((model, index) => {
        const rows = selectedRows.filter((row) => row.model === model.name);
        const values: Record<string, string | number | null> = { model: model.name };
        DATA.metrics.forEach(({ key }) => {
          values[key] = metricValue(rows, key);
        });
        return { ...values, color: model.name === AES ? "#12a486" : MODEL_COLORS[index % MODEL_COLORS.length] };
      }),
    [selectedRows],
  );

  const filteredTable = useMemo(() => {
    const query = search.trim().toLowerCase();
    return modelMetrics
      .filter((row) => String(row.model).toLowerCase().includes(query))
      .sort((a, b) => {
        const aValue = a[sortKey];
        const bValue = b[sortKey];
        if (typeof aValue !== "number" || typeof bValue !== "number") return 0;
        return sortDirection === "desc" ? bValue - aValue : aValue - bValue;
      });
  }, [modelMetrics, search, sortDirection, sortKey]);

  const scatterData = selectedRows
    .filter((row) => typeof row.f1_macro === "number" && typeof row.throughput_ips === "number")
    .map((row) => ({
      model: row.model,
      dataset: row.dataset,
      f1_macro: row.f1_macro as number,
      throughput_ips: row.throughput_ips as number,
      color: DATA.models.find((item) => item.name === row.model)?.name === AES
        ? "#12a486"
        : MODEL_COLORS[DATA.models.findIndex((item) => item.name === row.model) % MODEL_COLORS.length],
    }));

  const shownFigures = DATA.figures.filter((figure) =>
    figureCategory === "All figures" || figure.category === figureCategory,
  );
  const figureCategories = ["All figures", ...Array.from(new Set(DATA.figures.map((figure) => figure.category)))];

  function setMetricSort(key: MetricKey) {
    if (sortKey === key) setSortDirection((current) => current === "desc" ? "asc" : "desc");
    else {
      setSortKey(key);
      setSortDirection("desc");
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" aria-label="Adaptive Stream Lab home">
          <div className="brand-mark"><Waves size={21} strokeWidth={2.2} /></div>
          <div className="brand-text"><strong>ADAPTIVE</strong><span>STREAM LAB</span></div>
        </a>
        <div className="sidebar-label">RESEARCH WORKSPACE</div>
        <nav className="side-nav" aria-label="Dashboard sections">
          {sectionLinks.map(({ label, href, icon: Icon }, index) => (
            <a className={index === 0 ? "nav-link nav-link-active" : "nav-link"} href={href} key={href}>
              <Icon size={17} strokeWidth={1.8} /><span>{label}</span>
              {index === 0 && <span className="nav-indicator" />}
            </a>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="sidebar-project">
            <div className="sidebar-project-icon"><Sparkles size={16} /></div>
            <div><strong>Research prototype</strong><span>Experiment 01 · seed 42</span></div>
          </div>
          <span className="sidebar-footnote">RV College of Engineering<br />Stream Processing &amp; Analytics</span>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb"><span>Workspace</span><span className="crumb-slash">/</span><strong>Project overview</strong></div>
          <div className="topbar-right">
            <span className="saved-badge"><span /> Saved experiment</span>
            <a className="topbar-link" href="#method">Project notes <ArrowUpRight size={14} /></a>
          </div>
        </header>

        <section className="hero-panel" id="overview">
          <div className="hero-content">
            <div className="hero-kicker"><span className="live-dot" /> ONLINE LEARNING · CONCEPT DRIFT</div>
            <h1>Learning when<br /><em>concepts move.</em></h1>
            <p className="hero-description">
              Adaptive Ensemble Selection for non-stationary data streams.
              Explore the method, five evolving synthetic streams, and what the saved experiment actually shows.
            </p>
            <div className="hero-actions">
              <a className="button button-primary" href="#compare">Explore results <ArrowUpRight size={16} /></a>
              <a className="button button-quiet" href="#method"><BookOpenText size={16} /> Read the method</a>
            </div>
          </div>
          <div className="hero-graphic" aria-hidden="true">
            <div className="graphic-orbit orbit-one" /><div className="graphic-orbit orbit-two" />
            <div className="graphic-core"><Waves size={30} /></div>
            <span className="graph-tag graph-tag-top">P(X, Y) shifts</span>
            <span className="graph-tag graph-tag-bottom">select · adapt · learn</span>
            <svg className="signal-line" viewBox="0 0 310 120" fill="none">
              <path d="M4 73h43l13-27 21 55 20-76 21 48 18-21 17 21h41l14-17 16 31 16-43 18 29h44" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          <div className="hero-meta"><span><CircleDot size={13} /> SYNTHETIC STREAM STUDY</span><span>5 streams <b>·</b> 9 models <b>·</b> 1 seed</span></div>
        </section>

        <div className="evidence-banner">
          <div className="evidence-icon"><Target size={19} /></div>
          <div><strong>Evidence, with context.</strong><span>{DATA.run.interpretation}</span></div>
          <span className="evidence-tag">LOCAL FULL RUN</span>
        </div>

        <section className="stats-grid" aria-label="Key results">
          <article className="stat-card stat-card-highlight">
            <div className="stat-top"><span>AVERAGE MACRO-F1</span><span className="stat-icon mint"><Target size={16} /></span></div>
            <div className="stat-value">{(DATA.headline.aesMeanMacroF1 * 100).toFixed(1)}<small>%</small></div>
            <div className="stat-foot"><span className="positive">AES · proposed</span><span>across 5 streams</span></div>
            <div className="stat-accent-line" />
          </article>
          <article className="stat-card">
            <div className="stat-top"><span>STREAMS LED</span><span className="stat-icon blue"><Waves size={16} /></span></div>
            <div className="stat-value">{DATA.headline.aesStreamWins}<small className="muted-suffix"> / {DATA.run.datasets}</small></div>
            <div className="stat-foot"><span>AES top macro-F1</span><span>stationary: GNB</span></div>
          </article>
          <article className="stat-card">
            <div className="stat-top"><span>MODEL POOL</span><span className="stat-icon amber"><Layers3 size={16} /></span></div>
            <div className="stat-value">{DATA.run.models}<small className="muted-suffix"> models</small></div>
            <div className="stat-foot"><span>8 baselines + AES</span><span>single run</span></div>
          </article>
          <article className="stat-card">
            <div className="stat-top"><span>STREAM INSTANCES</span><span className="stat-icon violet"><Activity size={16} /></span></div>
            <div className="stat-value">{(DATA.run.instancesPerDataset / 1000).toFixed(0)}<small>k</small></div>
            <div className="stat-foot"><span>per synthetic stream</span><span>{DATA.run.seed} · seed</span></div>
          </article>
        </section>

        <section className="content-section research-section" id="research">
          <SectionHeading
            eyebrow="RESEARCH MOTIVATION"
            title="Why adapt a model while the stream is moving?"
            description="A static classifier learns from yesterday’s pattern. When the feature-to-label relationship changes, its old decision boundary can become unreliable."
          />
          <div className="research-grid">
            <article className="panel research-card problem-card">
              <span className="research-card-index">THE PROBLEM</span>
              <div className="research-card-icon"><Waves size={18} /></div>
              <h3>Data does not stand still</h3>
              <p>In a supervised stream, observations arrive over time. Concept drift means the data-generating relationship changes—often a change in <i>P(Y | X)</i>—so a once-useful model can lose accuracy.</p>
              <div className="drift-taxonomy"><span><i /> Sudden</span><span><i /> Gradual</span><span><i /> Recurring</span><span><i /> Incremental</span></div>
            </article>
            <article className="panel research-card gap-card">
              <span className="research-card-index">CANDIDATE RESEARCH GAP</span>
              <div className="research-card-icon gap-icon"><Microscope size={18} /></div>
              <h3>Adaptation meets evaluation cost</h3>
              <p>Evaluate how member-level performance selection, separate drift alarms, and replay-based replacement interact across drift scenarios—while reporting prediction quality and processing costs together.</p>
              <div className="gap-disclaimer"><CircleDot size={13} /> A motivation to test, not proof that prior work lacks these techniques.</div>
            </article>
            <article className="panel research-card objective-card">
              <span className="research-card-index">PROJECT OBJECTIVES</span>
              <div className="research-card-icon objective-icon"><Target size={18} /></div>
              <h3>What this prototype sets out to do</h3>
              <ul>
                <li>Combine incremental learners with concept-drift detectors.</li>
                <li>Explore sudden, gradual, recurring, and imbalanced drift.</li>
                <li>Integrate a Structured Streaming ingestion path.</li>
                <li>Compare predictive quality, recovery, latency, throughput, and resource proxies.</li>
              </ul>
            </article>
          </div>
          <div className="research-question">
            <div><span className="panel-overline">GUIDING QUESTION</span><strong>Does selecting recent top performers and refreshing members help under drift—and what does it cost?</strong></div>
            <span>Tested here on synthetic streams · one saved seed</span>
          </div>
        </section>

        <section className="content-section" id="compare">
          <SectionHeading
            eyebrow="01 / MODEL BENCHMARK"
            title="Compare the learners"
            description="Inspect each evaluation metric across models. Filter by stream or switch the metric to see a different view."
            action={<label className="select-control"><span>STREAM</span><select value={selectedDataset} onChange={(event) => setSelectedDataset(event.target.value)}><option value="all">All streams · mean</option>{DATA.datasets.map((dataset) => <option value={dataset.id} key={dataset.id}>{dataset.id}</option>)}</select><ChevronDown size={14} /></label>}
          />
          <div className="comparison-grid">
            <article className="panel chart-panel">
              <div className="panel-heading">
                <div><span className="panel-overline">PERFORMANCE COMPARISON</span><h3>{prettyMetric(selectedMetric)} by model</h3></div>
                <label className="metric-select"><select value={selectedMetric} onChange={(event) => setSelectedMetric(event.target.value as MetricKey)}>{METRIC_GROUPS.map((group) => <optgroup label={group.name} key={group.name}>{group.keys.map((key) => <option value={key} key={key}>{prettyMetric(key as MetricKey)}</option>)}</optgroup>)}</select><ChevronDown size={14} /></label>
              </div>
              <p className="chart-caption">{metricMap.get(selectedMetric)?.description} {selectedDataset === "all" ? "Bars show the unweighted mean across streams." : `Showing ${selectedDataset}.`}</p>
              <div className="main-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={modelMetrics} margin={{ top: 10, right: 12, left: -12, bottom: 8 }}>
                    <CartesianGrid vertical={false} stroke="#edf0f2" />
                    <XAxis dataKey="model" tickLine={false} axisLine={false} tick={{ fill: "#7b8791", fontSize: 10 }} angle={-24} textAnchor="end" height={66} interval={0} />
                    <YAxis tickLine={false} axisLine={false} tick={{ fill: "#7b8791", fontSize: 10 }} tickFormatter={(value: number) => value >= 1000 ? `${(value / 1000).toFixed(0)}k` : value.toFixed(1)} />
                    <Tooltip cursor={{ fill: "#f4f6f7" }} contentStyle={{ borderRadius: 12, border: "1px solid #e8edef", boxShadow: "0 8px 24px #1a28320f", fontSize: 12 }} />
                    <Bar dataKey={selectedMetric} name={prettyMetric(selectedMetric)} radius={[5, 5, 0, 0]} maxBarSize={42}>
                      {modelMetrics.map((entry, index) => <Cell key={String(entry.model)} fill={String(entry.color)} opacity={index === DATA.models.findIndex((model) => model.name === AES) ? 1 : 0.76} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="chart-note"><span className="legend-dot" /> AES (proposed) <span className="chart-note-separator">·</span> pale bars: comparative baselines</div>
            </article>
            <article className="panel ranking-panel">
              <div className="panel-heading"><div><span className="panel-overline">MACRO-F1 LEADERBOARD</span><h3>{selectedDataset === "all" ? "Average across streams" : "Selected stream"}</h3></div><span className="small-chip">HIGHER IS BETTER</span></div>
              <div className="ranking-list">
                {[...modelMetrics].sort((a, b) => Number(b.f1_macro ?? -1) - Number(a.f1_macro ?? -1)).map((row, index) => {
                  const score = typeof row.f1_macro === "number" ? row.f1_macro : 0;
                  return <div className={`ranking-row ${row.model === AES ? "ranking-row-aes" : ""}`} key={String(row.model)}>
                    <span className="rank-number">{String(index + 1).padStart(2, "0")}</span>
                    <div className="ranking-name"><div><span>{String(row.model)}</span><b>{(score * 100).toFixed(1)}</b></div><div className="rank-track"><i style={{ width: `${Math.min(100, score * 100)}%`, background: String(row.color) }} /></div></div>
                    {index === 0 ? <span className="leader-tag">LEADER</span> : null}
                  </div>;
                })}
              </div>
              <div className="ranking-insight"><Sparkles size={15} /><span>AES averages <b>{((DATA.headline.aesMeanMacroF1 - DATA.headline.bestNonAesMeanMacroF1) * 100).toFixed(1)} pp</b> above the best mean baseline. One run only; no significance test.</span></div>
            </article>
          </div>

          <div className="panel table-panel">
            <div className="table-toolbar">
              <div><span className="panel-overline">COMPLETE METRIC PROFILE</span><h3>Every model, every measure</h3><p>Click a column to sort. “—” means the metric is not defined for that baseline.</p></div>
              <div className="table-actions"><label className="search-field"><span className="sr-only">Search model</span><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Find a model…" /></label><a className="outline-button" href={`/api/export?dataset=${encodeURIComponent(selectedDataset)}&search=${encodeURIComponent(search)}`}><Download size={15} /> Export CSV</a></div>
            </div>
            <div className="table-scroll"><table><thead><tr>
              <th className="model-th">MODEL</th>
              {TABLE_METRICS.map((key) =>
                <th key={key} title={metricMap.get(key)?.description}><button onClick={() => setMetricSort(key)}>{prettyMetric(key)}{sortKey === key && <span>{sortDirection === "desc" ? " ↓" : " ↑"}</span>}</button></th>)}
            </tr></thead><tbody>
              {filteredTable.map((row, index) => <tr key={String(row.model)} className={row.model === AES ? "aes-table-row" : ""}>
                <td><span className="table-rank">{String(index + 1).padStart(2, "0")}</span><strong>{String(row.model)}</strong>{row.model === AES && <span className="proposed-pill">AES</span>}</td>
                {TABLE_METRICS.map((key) => <td key={key} title={metricMap.get(key)?.description} className={key === "f1_macro" ? "strong-cell" : ""}>{formatMetric(typeof row[key] === "number" ? row[key] as number : null, key)}</td>)}
              </tr>)}
              {filteredTable.length === 0 && <tr><td className="empty-cell" colSpan={TABLE_METRICS.length + 1}>No models match your search.</td></tr>}
            </tbody></table></div>
            <div className="table-footnote"><span><CircleDot size={12} /> Source: saved local experiment</span><span>{selectedRows.length} model × stream observations · unweighted model averages shown</span></div>
          </div>

          <div className="tradeoff-grid">
            <article className="panel chart-panel">
              <div className="panel-heading"><div><span className="panel-overline">EFFICIENCY vs QUALITY</span><h3>Quality has a compute cost</h3></div><span className="small-chip">LOG X-AXIS</span></div>
              <p className="chart-caption">Each dot is one model on one stream. Higher and further right means stronger quality and throughput.</p>
              <div className="tradeoff-chart"><ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 12, right: 18, bottom: 10, left: 0 }}>
                  <CartesianGrid stroke="#edf0f2" />
                  <XAxis type="number" dataKey="throughput_ips" name="Throughput" scale="log" domain={["auto", "auto"]} tickLine={false} axisLine={false} tick={{ fill: "#7b8791", fontSize: 10 }} tickFormatter={(v: number) => v >= 1000 ? `${(v / 1000).toFixed(0)}k` : String(Math.round(v))} />
                  <YAxis type="number" dataKey="f1_macro" name="Macro-F1" domain={[0.4, 1]} tickLine={false} axisLine={false} tick={{ fill: "#7b8791", fontSize: 10 }} />
                  <ZAxis range={[50, 50]} />
                  <Tooltip cursor={{ strokeDasharray: "3 3" }} contentStyle={{ borderRadius: 12, border: "1px solid #e8edef", fontSize: 12 }} />
                  <Scatter data={scatterData} name="Model × stream">{scatterData.map((item, index) => <Cell key={`${item.model}-${item.dataset}-${index}`} fill={item.color} fillOpacity={item.model === AES ? 0.96 : 0.68} stroke="#fff" strokeWidth={1} />)}</Scatter>
                </ScatterChart>
              </ResponsiveContainer></div>
              <div className="inline-caveat"><ArrowDownRight size={14} /> AES is not the fastest learner; model throughput excludes much of the surrounding pipeline overhead.</div>
            </article>
            <article className="panel spark-panel">
              <div className="spark-panel-top"><div className="spark-icon"><Zap size={18} /></div><span className="small-chip amber-chip">SEPARATE PILOT</span></div>
              <span className="panel-overline">SPARK STRUCTURED STREAMING</span>
              <h3>Ingestion tested.<br /><em>Distributed learning? Not yet.</em></h3>
              <p>The prototype reads CSV files as micro-batches with Spark. Stateful River learners execute sequentially inside <code>foreachBatch</code> on the driver.</p>
              {DATA.sparkPilot ? <div className="spark-pilot-stats">
                <div><strong>{DATA.sparkPilot.instances.toLocaleString()}</strong><span>pilot instances</span></div>
                <div><strong>{DATA.sparkPilot.batches}</strong><span>micro-batches</span></div>
                <div><strong>{(DATA.sparkPilot.macroF1 * 100).toFixed(1)}%</strong><span>AES macro-F1</span></div>
              </div> : <div className="spark-pilot-empty">No saved Spark pilot result found.</div>}
              <div className="spark-warning"><CircleDot size={14} /><span>{DATA.sparkPilot?.note ?? "No Spark result in the current saved artifacts."}</span></div>
            </article>
          </div>
        </section>

        <section className="content-section" id="drift">
          <SectionHeading eyebrow="02 / ADAPTATION UNDER CHANGE" title="Watch the stream evolve" description="Known drift points are marked on the accuracy timelines. Compare post-change behavior with member voting dynamics and detector events." />
          <div className="drift-summary-grid">
            <article className="drift-summary-card"><div className="drift-summary-icon"><TimerReset size={17} /></div><div><span>RECOVERY · AES</span><strong>{formatMetric(average(DATA.results.filter((row) => row.model === AES).map((row) => typeof row.recovery_time_mean === "number" ? row.recovery_time_mean : null)), "recovery_time_mean")}</strong><p>mean instances to recover after known drift</p></div></article>
            <article className="drift-summary-card"><div className="drift-summary-icon icon-orange"><Activity size={17} /></div><div><span>DETECTION DELAY · AES</span><strong>{formatMetric(average(DATA.results.filter((row) => row.model === AES).map((row) => typeof row.detection_delay_mean === "number" ? row.detection_delay_mean : null)), "detection_delay_mean")}</strong><p>averaged over detected drift windows</p></div></article>
            <article className="drift-summary-card"><div className="drift-summary-icon icon-blue"><Gauge size={17} /></div><div><span>STATIC CONTROL</span><strong>{(DATA.headline.staticMeanMacroF1 * 100).toFixed(1)}%</strong><p>same six members, equal voting weights</p></div></article>
          </div>
          <div className="dataset-drift-grid">
            {DATA.datasets.map((dataset, index) => {
              const figure = DATA.figures.find((item) => item.file.endsWith(`timeline_${dataset.id}.png`));
              const aesRow = DATA.results.find((row) => row.dataset === dataset.id && row.model === AES);
              return <article className="panel drift-card" key={dataset.id}>
                <div className="drift-card-heading"><div><span className="dataset-index">0{index + 1}</span><h3>{dataset.id.replaceAll("_", " ")}</h3></div><span className={`dataset-type ${dataset.driftType === "none" ? "stationary-tag" : ""}`}>{dataset.driftType}</span></div>
                <p>{dataset.description}</p>
                {figure && <a className="timeline-preview" href={figure.file} target="_blank" rel="noreferrer" aria-label={`Open full timeline for ${dataset.id}`}><Image src={figure.file} alt={`Prequential accuracy over time for ${dataset.id}`} fill sizes="(max-width: 800px) 100vw, 45vw" /></a>}
                <div className="drift-card-footer"><span>{dataset.instances.toLocaleString()} instances</span><span>{dataset.driftPoints.length ? `${dataset.driftPoints.length} known drift point${dataset.driftPoints.length > 1 ? "s" : ""}` : "control stream"}</span><b>AES F1 {typeof aesRow?.f1_macro === "number" ? (aesRow.f1_macro * 100).toFixed(1) : "—"}%</b></div>
                {dataset.driftPoints.length > 0 && <div className="drift-points">{dataset.driftPoints.map((point, pointIndex) => <span key={`${point.pos}-${pointIndex}`}><i />{point.pos.toLocaleString()}{point.width > 1 ? ` ± ${point.width.toLocaleString()}` : ""}</span>)}</div>}
              </article>;
            })}
          </div>
          <div className="note-strip"><CircleDot size={14} /><p><b>How to read recovery:</b> the metric uses a configured accuracy threshold against a pre-drift baseline. Zero can mean accuracy never crossed below that threshold; a recovered score is not proof of correct causal detection. The recurring stream recorded only one ensemble alarm in the saved run.</p></div>
        </section>

        <section className="content-section" id="method">
          <SectionHeading eyebrow="03 / SYSTEM & METHOD" title="A small pool, continuously re-ranked" description="The prediction path is test-then-train: every member predicts first, then receives the true label for an online update." />
          <div className="method-flow">
            {DATA.method.steps.map((step, index) => {
              const StepIcon = [Target, BarChart3, Layers3, Activity, TimerReset][index];
              return <article className="method-step" key={step.title}>
                <div className="step-count">0{index + 1}</div><div className="step-icon">{StepIcon && <StepIcon size={18} />}</div>
                <h3>{step.title}</h3><p>{step.text}</p>
                {index < DATA.method.steps.length - 1 && <div className="step-connector"><ArrowUpRight size={15} /></div>}
              </article>;
            })}
          </div>
          <div className="method-detail-grid">
            <article className="panel method-detail">
              <div className="panel-overline">THE AES MODEL POOL</div><h3>Six incremental learners, different biases</h3>
              <div className="pool-chips">{DATA.method.pool.map((name, index) => <span key={name}><i style={{ background: MODEL_COLORS[index] }} />{name}</span>)}</div>
              <p>The full pool keeps learning every example—even members that are not voting. Top-k selection reduces weak members’ prediction influence; it does not eliminate the cost of updating the pool.</p>
            </article>
            <article className="panel method-detail parameter-card">
              <div className="panel-overline">CONFIGURED DEFAULTS</div><h3>Selection &amp; adaptation</h3>
              <div className="parameter-grid">
                <div><span>Top-k voters</span><b>{DATA.method.defaults.topK} / 6</b></div>
                <div><span>Score fading</span><b>{DATA.method.defaults.fading}</b></div>
                <div><span>Prior count</span><b>{DATA.method.defaults.priorCount}</b></div>
                <div><span>Replay buffer</span><b>{DATA.method.defaults.replaySize}</b></div>
                <div><span>Minimum member age</span><b>{DATA.method.defaults.memberMinAge}</b></div>
                <div><span>Replace worst</span><b>{DATA.method.defaults.replaceWorst}</b></div>
              </div>
            </article>
            <article className="panel architecture-card">
              <div className="architecture-top"><div><span className="panel-overline">END-TO-END ARCHITECTURE</span><h3>From stream to evidence</h3></div><Network size={20} /></div>
              <div className="architecture-flow">
                {[
                  ["01", "Data source", "Synthetic or benchmark CSV"],
                  ["02", "Preprocess", "Encode · impute · scale"],
                  ["03", "Engine", "Local or Spark micro-batches"],
                  ["04", "Online models", "Predict → measure → learn"],
                  ["05", "Analyze", "Metrics · figures · report"],
                ].map((item) => <div className="architecture-node" key={item[0]}><span>{item[0]}</span><div><b>{item[1]}</b><small>{item[2]}</small></div><ArrowUpRight size={14} /></div>)}
              </div>
              <div className="architecture-caveat">Spark path: Spark handles file ingestion and batch dispatch; the online learner loop runs on the driver.</div>
            </article>
          </div>
        </section>

        <section className="content-section" id="datasets">
          <SectionHeading eyebrow="04 / EXPERIMENT DESIGN" title="Five controlled stream scenarios" description="Four types of changing synthetic concept plus a stationary control. The saved full-run summary does not contain real-world benchmark evaluation." />
          <div className="dataset-table-wrap panel">
            <table className="dataset-table"><thead><tr><th>STREAM</th><th>DRIFT DESIGN</th><th>INSTANCES</th><th>FEATURES</th><th>CLASSES</th><th>ROLE</th></tr></thead><tbody>
              {DATA.datasets.map((dataset) => <tr key={dataset.id}><td><strong>{dataset.id}</strong></td><td><span className={`dataset-type ${dataset.driftType === "none" ? "stationary-tag" : ""}`}>{dataset.driftType}</span></td><td>{dataset.instances.toLocaleString()}</td><td>{dataset.features}</td><td>{dataset.classes}</td><td>{dataset.driftType === "none" ? "Negative control" : "Drift scenario"}</td></tr>)}
            </tbody></table>
          </div>
          <div className="prep-grid">
            <article className="panel prep-card"><div className="prep-number">01</div><div><h3>Preprocessing</h3><p>Warm-up statistics for numeric imputation and scaling; categorical and label vocabularies are currently known from the full frame.</p></div></article>
            <article className="panel prep-card"><div className="prep-number">02</div><div><h3>Prequential evaluation</h3><p>Predict first, score the prediction, then train on the current label. Shared runner and stream order across models.</p></div></article>
            <article className="panel prep-card"><div className="prep-number">03</div><div><h3>Comparative baselines</h3><p>Seven River single learners/ensembles plus a static equal-weight control and the proposed adaptive selector.</p></div></article>
          </div>
        </section>

        <section className="content-section" id="figures">
          <SectionHeading eyebrow="05 / FIGURE LIBRARY" title="Export-ready analysis" description={`${DATA.figures.length} PNGs generated from the saved result files. Open or download a full-resolution figure for your poster or report.`} action={<label className="select-control"><span>FIGURE TYPE</span><select value={figureCategory} onChange={(event) => setFigureCategory(event.target.value)}>{figureCategories.map((category) => <option key={category}>{category}</option>)}</select><ChevronDown size={14} /></label>} />
          <div className="figure-grid">
            {shownFigures.map((figure) => <article className="figure-card panel" key={figure.file}>
              <a className="figure-image" href={figure.file} target="_blank" rel="noreferrer"><Image src={figure.file} alt={figure.title} fill sizes="(max-width: 700px) 100vw, (max-width: 1250px) 50vw, 33vw" /></a>
              <div className="figure-copy"><div><span className="figure-category">{figure.category}</span><h3>{figure.title}</h3><p>{figure.description}</p></div><a className="download-icon" href={figure.file} download aria-label={`Download ${figure.title}`}><Download size={15} /></a></div>
            </article>)}
          </div>
        </section>

        <section className="content-section" id="limits">
          <SectionHeading eyebrow="06 / INTERPRETATION" title="What this evidence can—and can’t—say" description="The dashboard intentionally separates implemented functionality from what the saved experiment can substantiate." />
          <div className="findings-grid">
            <article className="panel findings-panel">
              <div className="findings-title"><div className="findings-icon"><Sparkles size={17} /></div><div><span className="panel-overline">SUPPORTED BY THIS RUN</span><h3>Useful preliminary signal</h3></div></div>
              <ul>
                <li>AES has the highest mean macro-F1 in the saved five-stream local run.</li>
                <li>AES leads four streams by macro-F1; GaussianNB slightly leads on the stationary control.</li>
                <li>The static ensemble provides a useful same-pool comparison for the selection/adaptation design.</li>
                <li>Prediction quality and throughput show a trade-off; AES is not the fastest learner.</li>
              </ul>
            </article>
            <article className="panel findings-panel limits-panel">
              <div className="findings-title"><div className="findings-icon warn-icon"><CircleDot size={17} /></div><div><span className="panel-overline">LIMITS / THREATS TO VALIDITY</span><h3>Before stronger claims</h3></div></div>
              <ul>{DATA.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul>
            </article>
          </div>
          <div className="next-work">
            <div><span className="panel-overline">NEXT EXPERIMENTS</span><strong>Turn a prototype into a defensible study.</strong></div>
            <div className="next-work-tags"><span>10+ seeds</span><span>Component ablations</span><span>Real streams</span><span>Paired Spark runs</span><span>Online-safe encoders</span></div>
          </div>
        </section>

        <footer className="footer">
          <a className="footer-brand" href="#overview"><span className="brand-mark small"><Waves size={16} /></span><b>ADAPTIVE STREAM LAB</b></a>
          <span>Research prototype · RV College of Engineering · AI372IA</span>
          <a href="#overview">Back to top ↑</a>
        </footer>
      </main>
    </div>
  );
}

export default Dashboard;
