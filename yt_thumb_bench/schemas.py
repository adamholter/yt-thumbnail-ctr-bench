from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ModelItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    predicted_rank: int = Field(ge=1)
    estimated_ctr_percent: float = Field(ge=0, le=100)
    confidence: float = Field(ge=0, le=1)


class ModelResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[ModelItem]


def validate_or_repair_response(payload: dict, expected_labels: list[str]) -> tuple[ModelResponse | None, bool, str | None]:
    try:
        response = ModelResponse.model_validate(payload)
    except ValidationError as exc:
        return None, False, str(exc)

    labels = [item.label for item in response.items]
    if sorted(labels) != sorted(expected_labels) or len(set(labels)) != len(expected_labels):
        return None, False, f"Labels must appear exactly once. Expected {expected_labels}, got {labels}"
    if len(response.items) != len(expected_labels):
        return None, False, f"Expected {len(expected_labels)} items, got {len(response.items)}"

    ranks = [item.predicted_rank for item in response.items]
    expected_ranks = list(range(1, len(expected_labels) + 1))
    if sorted(ranks) == expected_ranks:
        return response, False, None

    # If labels and CTR estimates are usable, derive ranks from estimated CTR descending.
    sorted_items = sorted(response.items, key=lambda item: (-item.estimated_ctr_percent, item.label))
    repaired_ranks = {item.label: rank for rank, item in enumerate(sorted_items, start=1)}
    repaired = ModelResponse(
        items=[
            ModelItem(
                label=item.label,
                predicted_rank=repaired_ranks[item.label],
                estimated_ctr_percent=item.estimated_ctr_percent,
                confidence=item.confidence,
            )
            for item in response.items
        ]
    )
    return repaired, True, None


def response_json_schema(set_size: int) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "minItems": set_size,
                "maxItems": set_size,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["label", "predicted_rank", "estimated_ctr_percent", "confidence"],
                    "properties": {
                        "label": {"type": "string"},
                        "predicted_rank": {"type": "integer", "minimum": 1, "maximum": set_size},
                        "estimated_ctr_percent": {"type": "number", "minimum": 0, "maximum": 100},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                },
            }
        },
    }
