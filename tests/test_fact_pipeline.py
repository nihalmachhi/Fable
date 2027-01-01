import pytest

from fable.data import write_rows
from fable.fact_pipeline import evaluate_fact_pipeline, tune_fact_pipeline


def test_pipeline_measures_supplied_evidence(monkeypatch, tmp_path):
    class Predictor:
        def __init__(self, path):
            self.relevance = str(path) == "relevance"

        def predict(self, pairs):
            if self.relevance:
                return [{"relevant": 0.95, "irrelevant": 0.05} for _ in pairs]
            return [{"entailment": 0.95, "neutral": 0.03, "contradiction": 0.02} for _ in pairs]

    monkeypatch.setattr("fable.fact_pipeline.TransformerPairs", Predictor)
    data = tmp_path / "validation.jsonl"
    write_rows(
        data,
        [
            {
                "group": "1",
                "premise": "The lake froze.",
                "hypothesis": "The lake froze.",
                "label": 0,
            },
            {"group": "2", "premise": "It snowed.", "hypothesis": "It snowed.", "label": 0},
        ],
    )
    result = evaluate_fact_pipeline("support", "relevance", data, 2)
    assert result["counts"]["cases"] == 2
    assert result["counts"]["gold_supported"] == 2
    tuned = tune_fact_pipeline("support", "relevance", data, 2)
    assert len(tuned["trials"]) == 18
    with pytest.raises(ValueError, match="validation"):
        tune_fact_pipeline("support", "relevance", tmp_path / "test.jsonl", 2)
