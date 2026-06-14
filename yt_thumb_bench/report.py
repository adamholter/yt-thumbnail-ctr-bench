from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from jinja2 import Template

from .utils import read_jsonl


HTML_TEMPLATE = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>YouTube Thumbnail CTR Benchmark</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 32px; color: #111; }
    table { border-collapse: collapse; width: 100%; margin: 16px 0 32px; }
    th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
    th { background: #f3f3f3; }
    img { max-width: 960px; width: 100%; border: 1px solid #ddd; }
    .metric { display: inline-block; margin: 8px 18px 8px 0; padding: 10px; background: #f7f7f7; }
    .task { margin-top: 36px; padding-top: 20px; border-top: 2px solid #ddd; }
    .bad { color: #9b1c1c; }
  </style>
</head>
<body>
<h1>YouTube Thumbnail CTR Benchmark</h1>
<div>
  <span class="metric"><b>Best ranking:</b> {{ best_ranking }}</span>
  <span class="metric"><b>Best CTR MAE:</b> {{ best_ctr }}</span>
  <span class="metric"><b>Mean valid rate:</b> {{ valid_rate }}</span>
</div>
<h2>Model Scores</h2>
{{ model_table }}
<h2>Task Inspection</h2>
{% for task in tasks %}
<div class="task">
  <h3>{{ task.task_id }}</h3>
  <img src="{{ task.contact_sheet_rel }}" alt="{{ task.task_id }} contact sheet">
  <h4>Actual Ranking</h4>
  {{ task.actual_table }}
  <h4>Predictions</h4>
  {{ task.pred_table }}
</div>
{% endfor %}
</body>
</html>
"""


def generate_report(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    model_scores_path = run_dir / "model_scores.csv"
    task_scores_path = run_dir / "task_scores.csv"
    if not model_scores_path.exists() or not task_scores_path.exists():
        raise ValueError("Run score first so model_scores.csv and task_scores.csv exist")
    model_scores = pd.read_csv(model_scores_path)
    predictions = read_jsonl(run_dir / "predictions.jsonl")
    valid_preds = [p for p in predictions if p.get("valid") and p.get("items")]
    best_ranking = model_scores.iloc[0]["model"] if not model_scores.empty else "n/a"
    best_ctr = model_scores.sort_values("ctr_mae", na_position="last").iloc[0]["model"] if not model_scores.empty else "n/a"
    valid_rate = f"{model_scores['valid_rate'].mean():.1%}" if not model_scores.empty else "n/a"

    tasks = []
    for pred in valid_preds[:20]:
        items = pred["items"]
        actual = pd.DataFrame(sorted(items, key=lambda x: x["actual_rank"]))[
            ["actual_rank", "label", "actual_ctr_percent", "actual_impressions", "video_id"]
        ]
        pred_rows = []
        for p in [x for x in valid_preds if x["task_id"] == pred["task_id"]]:
            ordered = sorted(p["items"], key=lambda x: x["predicted_rank"])
            pred_rows.append(
                {
                    "model": p["model"],
                    "predicted_order": " > ".join(x["label"] for x in ordered),
                    "estimated_ctrs": ", ".join(f"{x['label']}={x['estimated_ctr_percent']:.2f}" for x in ordered),
                }
            )
        sheet = Path(pred.get("contact_sheet_path", ""))
        rel = os.path.relpath(sheet, run_dir) if sheet.exists() else str(sheet)
        tasks.append(
            {
                "task_id": pred["task_id"],
                "contact_sheet_rel": rel,
                "actual_table": actual.to_html(index=False, escape=True),
                "pred_table": pd.DataFrame(pred_rows).drop_duplicates().to_html(index=False, escape=True),
            }
        )
        if len(tasks) >= 10:
            break

    html = Template(HTML_TEMPLATE).render(
        best_ranking=best_ranking,
        best_ctr=best_ctr,
        valid_rate=valid_rate,
        model_table=model_scores.to_html(index=False, escape=True),
        tasks=tasks,
    )
    out = run_dir / "report.html"
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out}")
    return out
