from yt_thumb_bench.schemas import validate_or_repair_response


def test_invalid_missing_labels_rejected():
    payload = {
        "items": [
            {"label": "A", "predicted_rank": 1, "estimated_ctr_percent": 5, "confidence": 0.5},
            {"label": "A", "predicted_rank": 2, "estimated_ctr_percent": 4, "confidence": 0.5},
        ]
    }
    response, repaired, error = validate_or_repair_response(payload, ["A", "B"])
    assert response is None
    assert repaired is False
    assert error


def test_rank_repair_from_estimated_ctr():
    payload = {
        "items": [
            {"label": "A", "predicted_rank": 1, "estimated_ctr_percent": 2, "confidence": 0.5},
            {"label": "B", "predicted_rank": 1, "estimated_ctr_percent": 8, "confidence": 0.5},
            {"label": "C", "predicted_rank": 1, "estimated_ctr_percent": 5, "confidence": 0.5},
        ]
    }
    response, repaired, error = validate_or_repair_response(payload, ["A", "B", "C"])
    assert error is None
    assert repaired is True
    assert {item.label: item.predicted_rank for item in response.items} == {"B": 1, "C": 2, "A": 3}
