from yt_thumb_bench.metrics import pairwise_accuracy


def test_pairwise_accuracy_known_example():
    items = [
        {"label": "A", "ctr_percent": 10},
        {"label": "B", "ctr_percent": 5},
        {"label": "C", "ctr_percent": 1},
    ]
    correct, total, acc = pairwise_accuracy(items, {"A": 1, "B": 2, "C": 3})
    assert correct == 3
    assert total == 3
    assert acc == 1


def test_pairwise_accuracy_direction_wrong():
    items = [
        {"label": "A", "ctr_percent": 10},
        {"label": "B", "ctr_percent": 5},
        {"label": "C", "ctr_percent": 1},
    ]
    correct, total, acc = pairwise_accuracy(items, {"A": 3, "B": 2, "C": 1})
    assert correct == 0
    assert total == 3
    assert acc == 0


def test_tie_epsilon_excludes_close_pairs():
    items = [
        {"label": "A", "ctr_percent": 10.0},
        {"label": "B", "ctr_percent": 9.95},
        {"label": "C", "ctr_percent": 1.0},
    ]
    correct, total, acc = pairwise_accuracy(items, {"A": 1, "B": 2, "C": 3}, tie_epsilon=0.10)
    assert correct == 2
    assert total == 2
    assert acc == 1
