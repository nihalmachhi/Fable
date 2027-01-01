import json

import httpx
from fastapi.testclient import TestClient

from fable import Document, Fable
from fable.api import app, checker
from fable.generation import groq_answer
from fable.quality import SourceQuality, features, train_quality
from tests.test_engine import Relevance, Support


def test_quality_training(tmp_path):
    rows = [
        {
            "document": {"id": "a", "text": "Text", "source_id": "one", "reviewed": True},
            "label": 1,
            "split": "train",
        },
        {
            "document": {"id": "b", "text": "Text", "source_id": "two", "reviewed": False},
            "label": 0,
            "split": "train",
        },
    ]
    data = tmp_path / "labels.jsonl"
    data.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    model = tmp_path / "quality.joblib"
    train_quality(data, model)
    doc = Document.model_validate(rows[0]["document"])
    assert features(doc)["reviewed"] == 1
    assert 0 <= SourceQuality(model).score(doc) <= 1


def test_api(monkeypatch):
    monkeypatch.setattr("fable.api.checker", lambda: Fable(Relevance(), Support()))
    client = TestClient(app)
    response = client.post(
        "/evaluate",
        json={"question": "Q", "documents": [{"id": "a", "text": "Text", "claim": "Claim"}]},
    )
    assert response.status_code == 200
    assert response.json()["selected_evidence"] == ["a"]
    assert client.post("/evaluate", json={"question": "", "documents": []}).status_code == 422
    checker.cache_clear()


def test_provider_timeout(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")

    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("timeout")

    monkeypatch.setattr(httpx, "post", timeout)
    docs = [Document(id="a", text="Text", claim="Claim")]
    report = Fable(Relevance(), Support()).evaluate("Q", docs)
    assert groq_answer("Q", report, docs) == "[a] Text"
