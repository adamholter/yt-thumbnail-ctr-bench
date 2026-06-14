from __future__ import annotations

import json
import random
import string
from pathlib import Path

import pandas as pd

from .images import create_contact_sheet
from .utils import ensure_dir, parse_bool


def _stratified_sample(df: pd.DataFrame, set_size: int, rng: random.Random) -> list[dict]:
    ranked = df.sort_values("ctr_percent").reset_index(drop=True)
    buckets = pd.qcut(ranked.index, q=set_size, duplicates="drop")
    grouped = ranked.groupby(buckets, observed=True)
    if len(grouped) < set_size:
        raise ValueError(f"Not enough unique CTR buckets for set_size={set_size}")
    chosen = []
    for _, bucket in grouped:
        records = bucket.to_dict("records")
        chosen.append(rng.choice(records))
    return chosen[:set_size]


def make_tasks(
    benchmark_csv: str | Path = "data/processed/benchmark.csv",
    out: str | Path = "data/tasks/tasks_seed42_k6_n50.jsonl",
    set_size: int = 6,
    num_tasks: int = 50,
    seed: int = 42,
    min_impressions: int = 1000,
    strategy: str = "stratified",
    include_title: bool | str = False,
    contact_sheets_dir: str | Path = "data/contact_sheets",
) -> Path:
    include_title = parse_bool(include_title)
    rng = random.Random(seed)
    df = pd.read_csv(benchmark_csv)
    df = df[pd.to_numeric(df["impressions"], errors="coerce") >= min_impressions].copy()
    df["ctr_percent"] = pd.to_numeric(df["ctr_percent"], errors="coerce")
    df = df.dropna(subset=["ctr_percent", "thumbnail_path"])
    if len(df) < set_size:
        raise ValueError(f"Need at least {set_size} eligible rows, found {len(df)}")
    if strategy != "stratified":
        raise ValueError("Only strategy='stratified' is currently implemented")

    out = Path(out)
    contact_sheets_dir = ensure_dir(contact_sheets_dir)
    ensure_dir(out.parent)
    labels = list(string.ascii_uppercase[:set_size])
    tasks: list[dict] = []
    used_task_keys: set[tuple[str, ...]] = set()

    attempts = 0
    while len(tasks) < num_tasks and attempts < num_tasks * 20:
        attempts += 1
        sampled = _stratified_sample(df, set_size, rng)
        key = tuple(sorted(str(x["video_id"]) for x in sampled))
        if key in used_task_keys and len(df) >= num_tasks * set_size:
            continue
        used_task_keys.add(key)
        rng.shuffle(sampled)
        task_id = f"seed{seed}_k{set_size}_{len(tasks):04d}"
        items = []
        for label, row in zip(labels, sampled, strict=True):
            item = {
                "label": label,
                "video_id": str(row["video_id"]),
                "title": str(row.get("title", "")),
                "thumbnail_path": str(row["thumbnail_path"]),
                "thumbnail_sha256": str(row["thumbnail_sha256"]),
                "impressions": int(row["impressions"]),
                "ctr_percent": float(row["ctr_percent"]),
            }
            items.append(item)
        sheet_path = contact_sheets_dir / f"{task_id}.jpg"
        create_contact_sheet(items, sheet_path)
        tasks.append(
            {
                "task_id": task_id,
                "seed": seed,
                "set_size": set_size,
                "include_title": include_title,
                "contact_sheet_path": str(sheet_path),
                "items": items,
            }
        )

    if len(tasks) != num_tasks:
        raise ValueError(f"Could only create {len(tasks)} tasks after {attempts} attempts")
    with out.open("w", encoding="utf-8") as f:
        for task in tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")
    print(f"Wrote {out} with {len(tasks)} tasks")
    return out
