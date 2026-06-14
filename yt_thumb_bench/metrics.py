from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr


def actual_ranks(items: list[dict]) -> dict[str, int]:
    ordered = sorted(items, key=lambda x: (-float(x["ctr_percent"]), x["label"]))
    return {item["label"]: rank for rank, item in enumerate(ordered, start=1)}


def pairwise_accuracy(items: list[dict], predicted_ranks: dict[str, int], tie_epsilon: float = 0.10) -> tuple[int, int, float | None]:
    correct = 0
    total = 0
    for i, a in enumerate(items):
        for b in items[i + 1 :]:
            a_ctr = float(a["ctr_percent"])
            b_ctr = float(b["ctr_percent"])
            if abs(a_ctr - b_ctr) <= tie_epsilon:
                continue
            total += 1
            higher, lower = (a, b) if a_ctr > b_ctr else (b, a)
            if predicted_ranks[higher["label"]] < predicted_ranks[lower["label"]]:
                correct += 1
    return correct, total, (correct / total if total else None)


def ndcg(items: list[dict], predicted_ranks: dict[str, int]) -> float:
    predicted = sorted(items, key=lambda x: predicted_ranks[x["label"]])
    ideal = sorted(items, key=lambda x: -float(x["ctr_percent"]))

    def dcg(rows: list[dict]) -> float:
        return sum(float(row["ctr_percent"]) / math.log2(idx + 2) for idx, row in enumerate(rows))

    ideal_dcg = dcg(ideal)
    return dcg(predicted) / ideal_dcg if ideal_dcg else 0.0


def score_run(run_dir: str | Path, tie_epsilon: float = 0.10) -> tuple[Path, Path]:
    run_dir = Path(run_dir)
    predictions = pd.read_json(run_dir / "predictions.jsonl", lines=True)
    if predictions.empty:
        raise ValueError("No predictions found")

    task_rows: list[dict] = []
    flat_rows: list[dict] = []
    for _, pred in predictions.iterrows():
        model = pred["model"]
        task_id = pred["task_id"]
        valid = bool(pred["valid"])
        items = pred["items"] if isinstance(pred["items"], list) else []
        if not valid or not items:
            task_rows.append({"model": model, "task_id": task_id, "valid": False})
            continue
        pred_ranks = {item["label"]: int(item["predicted_rank"]) for item in items}
        actual_rank_map = {item["label"]: int(item["actual_rank"]) for item in items}
        actual_rank_values = np.array([actual_rank_map[item["label"]] for item in items], dtype=float)
        pred_rank_values = np.array([pred_ranks[item["label"]] for item in items], dtype=float)
        ctr_values = np.array([float(item["actual_ctr_percent"]) for item in items], dtype=float)
        est_values = np.array([float(item["estimated_ctr_percent"]) for item in items], dtype=float)
        metric_items = [{"label": item["label"], "ctr_percent": item["actual_ctr_percent"]} for item in items]
        correct, total, pair_acc = pairwise_accuracy(metric_items, pred_ranks, tie_epsilon)
        task_rows.append(
            {
                "model": model,
                "task_id": task_id,
                "valid": True,
                "pairwise_correct": correct,
                "pairwise_total": total,
                "pairwise_accuracy": pair_acc,
                "spearman_rank": spearmanr(actual_rank_values, pred_rank_values).statistic,
                "kendall_tau": kendalltau(actual_rank_values, pred_rank_values).statistic,
                "top1_correct": int(min(items, key=lambda x: x["predicted_rank"])["actual_rank"] == 1),
                "mean_abs_rank_error": float(np.mean(np.abs(actual_rank_values - pred_rank_values))),
                "ndcg": ndcg(metric_items, pred_ranks),
                "ctr_mae": float(np.mean(np.abs(est_values - ctr_values))),
                "ctr_rmse": float(np.sqrt(np.mean((est_values - ctr_values) ** 2))),
                "ctr_bias": float(np.mean(est_values - ctr_values)),
                "latency_seconds": pred.get("latency_seconds"),
            }
        )
        for item in items:
            flat_rows.append({"model": model, "task_id": task_id, **item})

    task_scores = pd.DataFrame(task_rows)
    flat = pd.DataFrame(flat_rows)
    model_rows: list[dict] = []
    for model, group in predictions.groupby("model"):
        model_task = task_scores[task_scores["model"] == model]
        valid_task = model_task[model_task["valid"] == True]
        flat_model = flat[flat["model"] == model]
        total_pairs = valid_task["pairwise_total"].sum() if not valid_task.empty else 0
        correct_pairs = valid_task["pairwise_correct"].sum() if not valid_task.empty else 0
        row = {
            "model": model,
            "num_tasks": len(group),
            "num_valid_tasks": int(group["valid"].sum()),
            "valid_rate": float(group["valid"].mean()),
            "pairwise_accuracy": float(correct_pairs / total_pairs) if total_pairs else np.nan,
            "spearman_rank_mean": valid_task["spearman_rank"].mean(),
            "kendall_tau_mean": valid_task["kendall_tau"].mean(),
            "top1_accuracy": valid_task["top1_correct"].mean(),
            "mean_abs_rank_error": valid_task["mean_abs_rank_error"].mean(),
            "ndcg_mean": valid_task["ndcg"].mean(),
            "ctr_mae": valid_task["ctr_mae"].mean(),
            "ctr_rmse": valid_task["ctr_rmse"].mean(),
            "ctr_bias": valid_task["ctr_bias"].mean(),
            "avg_latency_seconds": pd.to_numeric(group["latency_seconds"], errors="coerce").mean(),
        }
        if len(flat_model) >= 2:
            row["ctr_pearson"] = pearsonr(flat_model["estimated_ctr_percent"], flat_model["actual_ctr_percent"]).statistic
            row["ctr_spearman"] = spearmanr(flat_model["estimated_ctr_percent"], flat_model["actual_ctr_percent"]).statistic
        else:
            row["ctr_pearson"] = np.nan
            row["ctr_spearman"] = np.nan
        usage_rows = [u for u in group.get("usage", []) if isinstance(u, dict)]
        for key in ["prompt_tokens", "completion_tokens", "total_tokens"]:
            vals = [u.get(key) for u in usage_rows if u.get(key) is not None]
            row[key] = sum(vals) if vals else np.nan
        model_rows.append(row)

    model_scores = pd.DataFrame(model_rows).sort_values("pairwise_accuracy", ascending=False, na_position="last")
    task_path = run_dir / "task_scores.csv"
    model_path = run_dir / "model_scores.csv"
    task_scores.to_csv(task_path, index=False)
    model_scores.to_csv(model_path, index=False)
    print(f"Wrote {task_path}")
    print(f"Wrote {model_path}")
    return task_path, model_path
