from datetime import date

import pytest
from pydantic import ValidationError

from fable import Document, Fable
from fable.agent import Action, Controller, decide
from fable.generation import extractive, groq_answer
from fable.scoring import freshness, metadata_quality, utility
from fable.settings import ScoringConfig


class Relevance:
    def predict(self, pairs):
        return [{"relevant": 0.95, "irrelevant": 0.05} for _ in pairs]


class Support:
    def predict(self, pairs):
        return [{"entailment": 0.95, "neutral": 0.03, "contradiction": 0.02} for _ in pairs]


def test_local_selection_and_duplicate():
    checker = Fable(Relevance(), Support())
    docs = [
        Document(id="a", text="Water freezes at zero Celsius.", claim="Water freezes."),
        Document(id="b", text="Water freezes at zero Celsius.", claim="Water freezes."),
    ]
    report = checker.evaluate("When does water freeze?", docs)
    assert report.selected_evidence == ["a"]
    assert report.evidence[1].classification == "redundant"
    assert decide(report, 0).action == Action.FILTER
    assert "[a]" in extractive(report, docs)


def test_missing_claim_and_metadata():
    report = Fable(Relevance(), Support()).evaluate("Question", [{"id": "a", "text": "Text"}])
    assert report.overall_status == "insufficient_evidence"
    assert report.evidence[0].support_score is None
    assert report.evidence[0].freshness_score is None
    assert decide(report, 5).action == Action.STOP


def test_validation():
    with pytest.raises(ValidationError):
        Document(id="a", text=" ")
    with pytest.raises(ValueError):
        Fable(Relevance(), Support()).evaluate(" ", [])
    with pytest.raises(ValueError):
        Fable(Relevance(), Support()).evaluate("Q", [{"id": "a", "text": "x"}] * 2)


def test_freshness_and_metadata():
    doc = Document(id="a", text="text", published_at=date(2024, 1, 1), author="A")
    assert freshness(doc, date(2024, 12, 31), 365, False) == pytest.approx(0.5)
    assert freshness(doc, date(2025, 1, 1), 365, True) == 1
    assert freshness(doc, date(2023, 1, 1), 365, False) is None
    assert metadata_quality(doc) == 0.2
    assert utility(1, None, 1, 1, 1, ScoringConfig()) is None


def test_groq_fallback(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    docs = [Document(id="a", text="Evidence", claim="Claim")]
    report = Fable(Relevance(), Support()).evaluate("Q", docs)
    assert groq_answer("Q", report, docs) == "[a] Evidence"


def test_conflicts_preserved():
    class Contradict:
        def predict(self, pairs):
            return [{"entailment": 0.01, "contradiction": 0.98, "neutral": 0.01} for _ in pairs]

    docs = [
        {"id": "a", "text": "First", "claim": "The door is open"},
        {"id": "b", "text": "Second", "claim": "The door is closed"},
    ]
    report = Fable(Relevance(), Contradict()).evaluate("Q", docs)
    assert report.conflicts
    assert report.overall_status == "conflicting_evidence"
    assert not report.selected_evidence


def test_controller_limits_search():
    checker = Fable(Relevance(), Support())
    calls = []

    def search(question, timeout):
        calls.append(timeout)
        return []

    result = Controller(checker, max_steps=5, max_retries=2).run("Q", [], search)
    assert len(calls) == 2
    assert result.decisions[-1].action == Action.ASK_USER
