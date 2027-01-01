import pytest

from fable.data import validation_group
from fable.metrics import classification_metrics, ranking_metrics


def test_metrics():
    metrics = classification_metrics([0, 1], [[0.9, 0.1], [0.1, 0.9]], ["no", "yes"])
    assert metrics["macro_f1"] == 1
    assert metrics["brier"] == pytest.approx(0.02)
    assert metrics["confusion_matrix"] == [[1, 0], [0, 1]]


def test_ranking():
    metrics = ranking_metrics({"a", "b"}, ["x", "a", "b"], 2)
    assert metrics["precision_at_k"] == 0.5
    assert metrics["recall_at_k"] == 0.5
    assert metrics["mrr"] == 0.5


def test_group_deterministic():
    assert validation_group("a", 42) == validation_group("a", 42)
