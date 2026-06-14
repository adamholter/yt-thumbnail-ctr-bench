from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import requests
from PIL import Image, ImageDraw, ImageFont
from tenacity import retry, stop_after_attempt, wait_exponential

from .utils import ensure_dir


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def download_file(url: str, path: str | Path, timeout: int = 30) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def image_size(path: str | Path) -> tuple[int, int]:
    with Image.open(path) as img:
        return img.size


def safe_image_extension(url: str) -> str:
    suffix = Path(url.split("?")[0]).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        return suffix
    return ".jpg"


def create_contact_sheet(
    items: Iterable[dict],
    out_path: str | Path,
    thumb_width: int = 320,
    padding: int = 24,
    label_height: int = 44,
    columns: int = 3,
) -> Path:
    out_path = Path(out_path)
    items = list(items)
    ensure_dir(out_path.parent)
    font = ImageFont.load_default()
    rows = (len(items) + columns - 1) // columns
    cell_w = thumb_width + padding * 2
    cell_h = int(thumb_width * 9 / 16) + label_height + padding * 2
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)

    for idx, item in enumerate(items):
        col = idx % columns
        row = idx // columns
        x0 = col * cell_w + padding
        y0 = row * cell_h + padding
        label = str(item["label"])
        draw.text((x0, y0), label, fill="black", font=font)
        img_y = y0 + label_height
        with Image.open(item["thumbnail_path"]) as img:
            img = img.convert("RGB")
            ratio = thumb_width / img.width
            resized = img.resize((thumb_width, max(1, int(img.height * ratio))))
            max_h = cell_h - label_height - padding * 2
            if resized.height > max_h:
                ratio = max_h / resized.height
                resized = resized.resize((max(1, int(resized.width * ratio)), max_h))
            sheet.paste(resized, (x0, img_y))
        draw.rectangle([x0, img_y, x0 + thumb_width, img_y + int(thumb_width * 9 / 16)], outline="black", width=1)

    sheet.save(out_path, quality=92)
    return out_path
