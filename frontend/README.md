# Adaptive Stream Lab dashboard

An interactive Next.js, React, TypeScript, and Tailwind dashboard for explaining the
Adaptive Ensemble Selection project and exploring its saved experimental results.

## Run locally (Windows)

From the project root:

```bat
run_dashboard.bat
```

Or run the development server directly:

```bat
cd /d C:\college_projects\adaptive_ensemble_drift\frontend
npm run dev
```

Open `http://localhost:3000`. To make a production build, use `npm run build`
followed by `npm start`.

## Refresh the charts and dashboard data

After running a new experiment that updates `results/summary_all.csv` and
`results/local/`, regenerate all derived assets from the project root:

```bat
.venv\Scripts\python.exe scripts\generate_analysis_assets.py
```

This writes **43 PNG figures** to `results/analysis/figures/`, copies the same
figures to `frontend/public/figures/analysis/`, and refreshes the static dashboard
snapshot at `frontend/public/data/analysis.json`. Run the generator before
building or starting the frontend after changing the experiment outputs.

The saved local summary is a single-seed synthetic experiment. The separate short
Spark pilot is shown with an explicit caveat; it is not presented as a paired
comparison or distributed-learning benchmark.
