"""Aggregate independent annotations for end to end evidence reports."""

from pathlib import Path

from pydantic import BaseModel, Field

from fable.data import read_rows


class ClaimAnnotation(BaseModel):
    supported: bool
    attribution_correct: bool
    citation_correct: bool


class AnswerAnnotation(BaseModel):
    claims: list[ClaimAnnotation]
    answer_relevance: float | None = Field(default=None, ge=0, le=1)
    answer_completeness: float | None = Field(default=None, ge=0, le=1)
    input_words: int = Field(ge=0)
    selected_words: int = Field(ge=0)
    conflict_expected: bool | None = None
    conflict_detected: bool | None = None


def aggregate(path: Path) -> dict:
    """Compute metrics from human annotations without inferring missing labels."""
    rows = [AnswerAnnotation.model_validate(r) for r in read_rows(path)]
    claims = [c for row in rows for c in row.claims]
    if not rows or not claims:
        raise ValueError("answer and claim annotations are required")
    total = sum(row.input_words for row in rows)
    selected = sum(row.selected_words for row in rows)
    conflicts = [
        (r.conflict_expected, r.conflict_detected)
        for r in rows
        if r.conflict_expected is not None and r.conflict_detected is not None
    ]

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    tp = sum(a is True and b is True for a, b in conflicts)
    fp = sum(a is False and b is True for a, b in conflicts)
    fn = sum(a is True and b is False for a, b in conflicts)
    return {
        "answers": len(rows),
        "claims": len(claims),
        "unsupported_claim_rate": sum(not c.supported for c in claims) / len(claims),
        "attribution_correctness": sum(c.attribution_correct for c in claims) / len(claims),
        "citation_correctness": sum(c.citation_correct for c in claims) / len(claims),
        "context_reduction": 1 - selected / total if total else None,
        "answer_relevance": mean(
            [r.answer_relevance for r in rows if r.answer_relevance is not None]
        ),
        "answer_completeness": mean(
            [r.answer_completeness for r in rows if r.answer_completeness is not None]
        ),
        "conflict_f1": 2 * tp / (2 * tp + fp + fn) if conflicts and 2 * tp + fp + fn else None,
    }
