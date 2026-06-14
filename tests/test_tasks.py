from pathlib import Path

import pandas as pd
from PIL import Image

from yt_thumb_bench.images import sha256_file
from yt_thumb_bench.tasks import make_tasks
from yt_thumb_bench.utils import read_jsonl


def _fixture_benchmark(tmp_path: Path) -> Path:
    thumb = tmp_path / "thumb.jpg"
    Image.new("RGB", (640, 360), "white").save(thumb)
    rows = []
    for i in range(24):
        rows.append(
            {
                "video_id": f"v{i}",
                "title": f"title {i}",
                "published_at": "2024-01-01",
                "thumbnail_url": "https://example.com/t.jpg",
                "thumbnail_path": str(thumb),
                "thumbnail_sha256": sha256_file(thumb),
                "thumbnail_width": 640,
                "thumbnail_height": 360,
                "impressions": 2000,
                "ctr_percent": float(i + 1),
                "views": 100,
                "avg_percentage_viewed": 50,
                "avg_view_duration": "00:01:00",
            }
        )
    csv = tmp_path / "benchmark.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv


def test_task_generation_is_deterministic(tmp_path):
    csv = _fixture_benchmark(tmp_path)
    out1 = tmp_path / "tasks1.jsonl"
    out2 = tmp_path / "tasks2.jsonl"
    make_tasks(csv, out1, set_size=6, num_tasks=3, seed=42, contact_sheets_dir=tmp_path / "sheets1")
    make_tasks(csv, out2, set_size=6, num_tasks=3, seed=42, contact_sheets_dir=tmp_path / "sheets2")
    tasks1 = read_jsonl(out1)
    tasks2 = read_jsonl(out2)
    normalized1 = [[item["video_id"] for item in task["items"]] for task in tasks1]
    normalized2 = [[item["video_id"] for item in task["items"]] for task in tasks2]
    assert normalized1 == normalized2
    assert all(Path(task["contact_sheet_path"]).exists() for task in tasks1)
