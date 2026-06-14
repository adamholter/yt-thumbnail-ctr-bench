from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .images import download_file, image_size, safe_image_extension, sha256_file
from .utils import ensure_dir

VIDEO_CSV_URL = "https://raw.githubusercontent.com/PlayingNumbers/YT_Dashboard_st/main/Aggregated_Metrics_By_Video.csv"
THUMB_CSV_URL = "https://raw.githubusercontent.com/PlayingNumbers/YT_Dashboard_st/main/Aggregated_Metrics_By_Country_And_Subscriber_Status.csv"


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).replace("\u00ad", "").replace("\ufeff", "").strip() for c in df.columns]
    return df


def require_columns(df: pd.DataFrame, cols: list[str], source: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{source} missing expected columns: {missing}. Found: {list(df.columns)}")


def download_raw_csvs(data_dir: str | Path, force_download: bool = False) -> tuple[Path, Path]:
    raw_dir = ensure_dir(Path(data_dir) / "raw")
    video_path = raw_dir / "Aggregated_Metrics_By_Video.csv"
    thumb_path = raw_dir / "Aggregated_Metrics_By_Country_And_Subscriber_Status.csv"
    if force_download or not video_path.exists():
        print(f"Downloading {VIDEO_CSV_URL}")
        download_file(VIDEO_CSV_URL, video_path)
    if force_download or not thumb_path.exists():
        print(f"Downloading {THUMB_CSV_URL}")
        download_file(THUMB_CSV_URL, thumb_path)
    return video_path, thumb_path


def prepare_data(data_dir: str | Path = "data", force_download: bool = False, min_impressions: int = 0) -> Path:
    data_dir = Path(data_dir)
    video_path, thumb_path = download_raw_csvs(data_dir, force_download)
    videos = clean_columns(pd.read_csv(video_path))
    thumbs = clean_columns(pd.read_csv(thumb_path))

    video_cols = [
        "Video",
        "Video title",
        "Video publish time",
        "Impressions",
        "Impressions click-through rate (%)",
        "Views",
        "Average percentage viewed (%)",
        "Average view duration",
    ]
    thumb_cols = ["External Video ID", "Thumbnail link"]
    require_columns(videos, video_cols, str(video_path))
    require_columns(thumbs, thumb_cols, str(thumb_path))

    videos = videos[videos["Video"].astype(str).str.strip() != "Total"].copy()
    thumbs = thumbs.dropna(subset=["External Video ID", "Thumbnail link"]).drop_duplicates("External Video ID")
    merged = videos.merge(thumbs[thumb_cols], left_on="Video", right_on="External Video ID", how="left")
    merged = merged.rename(
        columns={
            "Video": "video_id",
            "Video title": "title",
            "Video publish time": "published_at",
            "Thumbnail link": "thumbnail_url",
            "Impressions": "impressions",
            "Impressions click-through rate (%)": "ctr_percent",
            "Views": "views",
            "Average percentage viewed (%)": "avg_percentage_viewed",
            "Average view duration": "avg_view_duration",
        }
    )
    for col in ["impressions", "ctr_percent", "views", "avg_percentage_viewed"]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    merged = merged.dropna(subset=["thumbnail_url", "ctr_percent", "impressions"])
    merged = merged[merged["impressions"] >= min_impressions].copy()

    thumb_dir = ensure_dir(data_dir / "thumbnails")
    rows: list[dict] = []
    for _, row in tqdm(merged.iterrows(), total=len(merged), desc="thumbnails"):
        video_id = str(row["video_id"]).strip()
        url = str(row["thumbnail_url"]).strip()
        img_path = thumb_dir / f"{video_id}{safe_image_extension(url)}"
        if not img_path.exists():
            try:
                download_file(url, img_path)
            except Exception as exc:
                print(f"Skipping thumbnail download failure for {video_id}: {exc}")
                continue
        try:
            width, height = image_size(img_path)
            digest = sha256_file(img_path)
        except Exception as exc:
            print(f"Skipping unreadable thumbnail for {video_id}: {exc}")
            continue
        rows.append(
            {
                "video_id": video_id,
                "title": row["title"],
                "published_at": row["published_at"],
                "thumbnail_url": url,
                "thumbnail_path": str(img_path),
                "thumbnail_sha256": digest,
                "thumbnail_width": width,
                "thumbnail_height": height,
                "impressions": int(row["impressions"]),
                "ctr_percent": float(row["ctr_percent"]),
                "views": int(row["views"]) if pd.notna(row["views"]) else None,
                "avg_percentage_viewed": float(row["avg_percentage_viewed"]) if pd.notna(row["avg_percentage_viewed"]) else None,
                "avg_view_duration": row["avg_view_duration"],
            }
        )

    out = data_dir / "processed" / "benchmark.csv"
    ensure_dir(out.parent)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out} with {len(rows)} rows")
    return out
