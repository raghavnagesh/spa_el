"""HTML report generation for pipeline results."""
from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd


def build_report(results_dir: Path, summary: pd.DataFrame, figures: dict, source: str,
                 notes: list[str]) -> Path:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    sections = []
    for key, paths in figures.items():
        if not paths:
            continue
        title = "Overall" if key == "overall" else f"{key[0]} / {key[1]}"
        cards = []
        for relative_path in paths:
            image_path = results_dir / relative_path
            if image_path.exists():
                cards.append(
                    f'<figure><img src="{escape(relative_path)}" alt="{escape(Path(relative_path).stem)}">'
                    f"<figcaption>{escape(Path(relative_path).stem)}</figcaption></figure>"
                )
        if cards:
            sections.append(f"<section><h2>{escape(str(title))}</h2>"
                            f"<div class=\"gallery\">{''.join(cards)}</div></section>")

    note_html = ""
    if notes:
        note_html = "<ul>" + "".join(f"<li>{escape(note)}</li>" for note in notes) + "</ul>"

    table_html = summary.to_html(index=False, classes="summary", border=0,
                                 float_format=lambda value: f"{value:.4f}")
    report = results_dir / "report.html"
    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Adaptive Ensemble Drift Results</title>
  <style>
    body { font-family: Segoe UI, Arial, sans-serif; margin: 24px; color: #202124; }
    h1, h2 { color: #2f3e46; }
    section { margin: 28px 0; }
    .gallery { display: flex; flex-wrap: wrap; gap: 18px; }
    figure { margin: 0; max-width: 520px; }
    figure img { max-width: 520px; width: 100%; border: 1px solid #ddd; }
    figcaption { text-align: center; color: #666; }
    .summary { border-collapse: collapse; width: 100%; font-size: 13px; }
    .summary th, .summary td { border: 1px solid #ddd; padding: 6px; text-align: left; }
    .summary th { background: #f1f3f4; }
  </style>
</head>
<body>
  <h1>Adaptive Ensemble Selection under Concept Drift</h1>
  <p>Source: __SOURCE__</p>
  __NOTES__
  <section><h2>Summary</h2>__TABLE__</section>
  __SECTIONS__
</body>
</html>
"""
    html = html.replace("__SOURCE__", escape(source))
    html = html.replace("__NOTES__", note_html)
    html = html.replace("__TABLE__", table_html)
    html = html.replace("__SECTIONS__", "".join(sections))
    report.write_text(html, encoding="utf-8")
    return report
