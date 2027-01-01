from fable import fact_data
from fable.data import read_rows


def test_prepare_fact_preserves_labels_and_skips_missing_evidence(tmp_path, monkeypatch):
    records = [
        {
            "id": 1,
            "label": "SUPPORTS",
            "claim": "The lake froze.",
            "evidence": [["Lake", 2, "The lake froze."]],
        },
        {"id": 2, "label": "REFUTES", "claim": "It snowed.", "evidence": []},
        {
            "id": 3,
            "label": "NOT ENOUGH INFO",
            "claim": "It snowed.",
            "evidence": [["Weather", 1, "It was cold."]],
        },
    ]
    monkeypatch.setattr(
        fact_data,
        "load_dataset",
        lambda *args, **kwargs: dict.fromkeys(("train", "validation", "test"), records),
    )
    fact_data.prepare_fact(tmp_path)
    rows = read_rows(tmp_path / "support" / "train.jsonl")
    assert [r["label"] for r in rows] == [0, 1]
    assert rows[0]["premise"] == "The lake froze."


def test_fact_relevance_uses_distinct_weak_negatives(tmp_path):
    records = [
        {"id": "a", "group": "a", "premise": "Ice formed.", "hypothesis": "It froze.", "label": 0},
        {"id": "b", "group": "b", "premise": "Rain fell.", "hypothesis": "It rained.", "label": 2},
    ]
    for split in ("train", "validation", "test"):
        fact_data.write_rows(tmp_path / "support" / f"{split}.jsonl", records)
    fact_data.prepare_fact_relevance(tmp_path)
    rows = read_rows(tmp_path / "relevance" / "train.jsonl")
    assert sorted(r["label"] for r in rows) == [0, 0, 1, 1]
    assert rows[0]["hypothesis"] != rows[1]["hypothesis"]
