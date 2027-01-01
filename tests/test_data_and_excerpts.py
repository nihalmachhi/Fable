import json

from fable import Document
from fable.fever import prepare_fever
from fable.pipeline_metrics import aggregate
from fable.sentences import select_sentences
from tests.test_engine import Relevance


def test_fever_complete_evidence(tmp_path):
    claims = tmp_path / "claims.jsonl"
    wiki = tmp_path / "wiki.jsonl"
    output = tmp_path / "pairs.jsonl"
    claims.write_text(
        json.dumps(
            {
                "id": 1,
                "claim": "A is B",
                "label": "SUPPORTS",
                "evidence": [[[1, 1, "Page", 0], [1, 2, "Page", 1]]],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    wiki.write_text(
        json.dumps({"id": "Page", "lines": "0\tA is B.\n1\tMore context."}) + "\n", encoding="utf-8"
    )
    assert prepare_fever(claims, wiki, output)["evidence_sets"] == 1
    assert json.loads(output.read_text(encoding="utf-8"))["label"] == 0


def test_excerpt_offsets():
    doc = Document(id="x", text="First sentence. Second sentence.")
    excerpts = select_sentences("Question", doc, Relevance(), 1)
    assert len(excerpts) == 1
    item = excerpts[0]
    assert doc.text[item.start : item.end] == item.text


def test_annotated_metrics(tmp_path):
    data = tmp_path / "answers.jsonl"
    data.write_text(
        json.dumps(
            {
                "claims": [
                    {"supported": True, "attribution_correct": True, "citation_correct": True}
                ],
                "input_words": 100,
                "selected_words": 40,
            }
        ),
        encoding="utf-8",
    )
    result = aggregate(data)
    assert result["unsupported_claim_rate"] == 0
    assert result["context_reduction"] == 0.6
