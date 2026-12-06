import { NextResponse } from "next/server";
import report from "../../../../public/data/analysis.json";

const METRICS = [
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
] as const;

const LABELS: Record<(typeof METRICS)[number], string> = {
  accuracy: "Accuracy",
  precision_macro: "Macro precision",
  recall_macro: "Macro recall",
  f1_macro: "Macro F1",
  kappa: "Cohen's kappa",
  throughput_ips: "Model throughput (instances/s)",
  latency_ms_mean: "Mean model latency (ms)",
  latency_ms_p95: "P95 model latency (ms)",
  model_size_mb_max: "Serialized model size (MB)",
  recovery_time_mean: "Mean recovery time (instances)",
  unrecovered_drifts: "Unrecovered drifts",
  drift_alarms: "Ensemble drift alarms",
  detection_delay_mean: "Mean detection delay (instances)",
  false_alarms: "False alarms",
  member_resets: "Member resets",
  rss_mb_max: "Process RSS (MB)",
  pipeline_throughput_ips: "Pipeline throughput (instances/s)",
};

function csvCell(value: string | number | null) {
  const text = value === null ? "" : String(value);
  return `"${text.replaceAll('"', '""')}"`;
}

export function GET(request: Request) {
  const url = new URL(request.url);
  const dataset = url.searchParams.get("dataset") ?? "all";
  const search = (url.searchParams.get("search") ?? "").trim().toLowerCase();
  const isKnownDataset = dataset === "all" || report.datasets.some((item) => item.id === dataset);
  if (!isKnownDataset || search.length > 100) {
    return NextResponse.json({ error: "Invalid dataset or search query." }, { status: 400 });
  }

  const matchingResults = report.results.filter((row) =>
    (dataset === "all" || row.dataset === dataset)
    && row.model.toLowerCase().includes(search),
  );
  const rows = report.models
    .filter((model) => model.name.toLowerCase().includes(search))
    .map((model) => {
      const modelRows = matchingResults.filter((row) => row.model === model.name);
      const values = METRICS.map((metric) => {
        const valid = modelRows
          .map((row) => row[metric])
          .filter((value): value is number => typeof value === "number" && Number.isFinite(value));
        return valid.length ? Number((valid.reduce((sum, value) => sum + value, 0) / valid.length).toPrecision(8)) : null;
      });
      return [model.name, ...values];
    })
    .filter((row) => row.length > 1 && matchingResults.some((result) => result.model === row[0]));

  const content = [
    ["Model", ...METRICS.map((metric) => LABELS[metric])],
    ...rows,
  ].map((row) => row.map(csvCell).join(",")).join("\r\n");
  return new NextResponse(content, {
    headers: {
      "Content-Type": "text/csv; charset=utf-8",
      "Content-Disposition": `attachment; filename="adaptive-ensemble-${dataset}-metrics.csv"`,
      "Cache-Control": "no-store",
    },
  });
}
