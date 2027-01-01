import json

import pytest

from fable.comparison import compare
from fable.data import write_rows


def test_comparison_reuses_matching_predictions(tmp_path):
    root = tmp_path / "data"
    rows = [
        {"id": "a", "premise": "water freezes", "hypothesis": "water freezes", "label": 1},
        {"id": "b", "premise": "water freezes", "hypothesis": "birds fly", "label": 0},
    ]
    write_rows(root / "relevance" / "train.jsonl", rows)
    write_rows(root / "relevance" / "test.jsonl", rows)
    model = tmp_path / "model"
    cached = tmp_path / "predictions.json"
    payload = {
        "model": str(model),
        "data": str(root / "relevance" / "test.jsonl"),
        "task": "relevance",
        "rows": [
            {"id": "a", "probabilities": {"irrelevant": 0.1, "relevant": 0.9}},
            {"id": "b", "probabilities": {"irrelevant": 0.9, "relevant": 0.1}},
        ],
    }
    cached.write_text(json.dumps(payload), encoding="utf-8")
    assert compare("relevance", model, root, cached)["neural"]["macro_f1"] == 1.0
    payload["rows"].reverse()
    cached.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="IDs"):
        compare("relevance", model, root, cached)
