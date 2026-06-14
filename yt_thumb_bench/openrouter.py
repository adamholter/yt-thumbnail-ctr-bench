from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

from .metrics import actual_ranks
from .schemas import response_json_schema, validate_or_repair_response
from .utils import append_jsonl, ensure_dir, read_jsonl, read_models_file, write_json

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SYSTEM_PROMPT = (
    "You are evaluating YouTube thumbnails. Your job is to predict which thumbnails would get higher "
    "YouTube impressions click-through rate. Use only the thumbnail visuals unless the prompt explicitly "
    "includes titles. Return structured JSON only. Rank 1 means highest predicted CTR."
)


def image_data_url(path: str | Path) -> str:
    raw = Path(path).read_bytes()
    suffix = Path(path).suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def build_user_prompt(task: dict) -> str:
    labels = [item["label"] for item in task["items"]]
    lines = [
        "Predict which YouTube thumbnails would have the highest impressions click-through rate.",
        f"There are exactly {len(labels)} items labeled: {', '.join(labels)}.",
        "Rank every item exactly once from highest expected CTR to lowest expected CTR.",
        "Estimate CTR as a percentage, not a decimal. Use plausible YouTube CTR values.",
        "Do not use outside knowledge. Do not include markdown. Return JSON only.",
    ]
    if task.get("include_title"):
        lines.append("Titles:")
        for item in task["items"]:
            lines.append(f"{item['label']}: {item['title']}")
    return "\n".join(lines)


def build_messages(task: dict, image_mode: str) -> list[dict[str, Any]]:
    if image_mode == "base64":
        image_url = image_data_url(task["contact_sheet_path"])
    elif image_mode == "url":
        image_url = task["contact_sheet_path"]
    else:
        raise ValueError("--image-mode must be base64 or url")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": build_user_prompt(task)},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        },
    ]


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=20))
def _post(payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


def _extract_content(response: dict[str, Any]) -> str:
    return response["choices"][0]["message"]["content"]


def _parse_json_content(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    return json.loads(text)


def call_openrouter(
    model: str,
    task: dict,
    temperature: float,
    max_tokens: int,
    image_mode: str,
    retries: int,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if os.getenv("OPENROUTER_SITE_URL"):
        headers["HTTP-Referer"] = os.getenv("OPENROUTER_SITE_URL", "")
    if os.getenv("OPENROUTER_APP_NAME"):
        headers["X-OpenRouter-Title"] = os.getenv("OPENROUTER_APP_NAME", "")

    schema = response_json_schema(task["set_size"])
    base_payload = {
        "model": model,
        "messages": build_messages(task, image_mode),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    formats: list[dict[str, Any] | None] = [
        {"type": "json_schema", "json_schema": {"name": "thumbnail_ctr_ranking", "strict": True, "schema": schema}},
        {"type": "json_object"},
        None,
    ]
    last_error: Exception | None = None
    for response_format in formats:
        payload = dict(base_payload)
        if response_format is not None:
            payload["response_format"] = response_format
        started = time.time()
        try:
            response = _post.retry_with(stop=stop_after_attempt(retries), wait=wait_exponential(multiplier=1, min=1, max=20))(payload, headers)
            return response, time.time() - started, payload
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"OpenRouter request failed after fallbacks: {last_error}")


def run_benchmark(
    tasks_path: str | Path,
    models_file: str | Path,
    out_dir: str | Path,
    temperature: float = 0,
    max_tokens: int = 1500,
    concurrency: int = 1,
    retries: int = 3,
    image_mode: str = "base64",
    resume: bool = False,
) -> Path:
    if concurrency != 1:
        print("Concurrency >1 requested; this implementation runs sequentially for predictable cost control.")
    tasks = read_jsonl(tasks_path)
    models = read_models_file(models_file)
    out_dir = ensure_dir(out_dir)
    run_id = out_dir.name
    config = {
        "run_id": run_id,
        "tasks": str(tasks_path),
        "models": models,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "retries": retries,
        "image_mode": image_mode,
    }
    write_json(out_dir / "config.json", config)

    pred_path = out_dir / "predictions.jsonl"
    raw_path = out_dir / "raw_responses.jsonl"
    fail_path = out_dir / "failures.jsonl"
    done = set()
    if resume and pred_path.exists():
        done = {(row["model"], row["task_id"]) for row in read_jsonl(pred_path)}

    for model in models:
        for task in tasks:
            key = (model, task["task_id"])
            if key in done:
                print(f"Skipping existing {model} {task['task_id']}")
                continue
            expected_labels = [item["label"] for item in task["items"]]
            actual_rank_map = actual_ranks(task["items"])
            started_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            try:
                response, latency, request_payload = call_openrouter(model, task, temperature, max_tokens, image_mode, retries)
                content = _extract_content(response)
                raw = {
                    "run_id": run_id,
                    "task_id": task["task_id"],
                    "model": model,
                    "created_at": started_iso,
                    "request": {"model": model, "response_format": request_payload.get("response_format")},
                    "response": response,
                }
                append_jsonl(raw_path, [raw])
                payload = _parse_json_content(content)
                validated, repaired, error = validate_or_repair_response(payload, expected_labels)
                items = []
                if validated:
                    by_label = {item["label"]: item for item in task["items"]}
                    for item in validated.items:
                        actual = by_label[item.label]
                        items.append(
                            {
                                "label": item.label,
                                "predicted_rank": item.predicted_rank,
                                "estimated_ctr_percent": item.estimated_ctr_percent,
                                "confidence": item.confidence,
                                "actual_rank": actual_rank_map[item.label],
                                "actual_ctr_percent": float(actual["ctr_percent"]),
                                "actual_impressions": int(actual["impressions"]),
                                "video_id": actual["video_id"],
                            }
                        )
                pred = {
                    "run_id": run_id,
                    "task_id": task["task_id"],
                    "model": model,
                    "provider_response_id": response.get("id"),
                    "created_at": started_iso,
                    "latency_seconds": latency,
                    "usage": response.get("usage"),
                    "valid": validated is not None,
                    "repair_applied": repaired,
                    "error": error,
                    "contact_sheet_path": task["contact_sheet_path"],
                    "items": items,
                }
                append_jsonl(pred_path, [pred])
                if error:
                    append_jsonl(fail_path, [{**pred, "raw_content": content}])
            except Exception as exc:
                failure = {
                    "run_id": run_id,
                    "task_id": task["task_id"],
                    "model": model,
                    "created_at": started_iso,
                    "valid": False,
                    "repair_applied": False,
                    "error": str(exc),
                    "items": [],
                }
                append_jsonl(pred_path, [failure])
                append_jsonl(fail_path, [failure])
                print(f"Failed {model} {task['task_id']}: {exc}")
    return out_dir
