"""Compare utility weights using independently annotated validation examples."""

from pathlib import Path

from pydantic import BaseModel, Field
from sklearn.metrics import roc_auc_score

from fable.data import read_rows
from fable.scoring import utility
from fable.settings import ScoringConfig


class UtilityAnnotation(BaseModel):
    split: str
    relevance: float = Field(ge=0, le=1)
    support: float = Field(ge=0, le=1)
    quality: float | None = Field(default=None, ge=0, le=1)
    freshness: float | None = Field(default=None, ge=0, le=1)
    usefulness: float = Field(ge=0, le=1)
    label: int = Field(ge=0, le=1)


def compare_weights(path: Path) -> list[dict]:
    """Evaluate predefined weight choices on validation labels only."""
    rows = [UtilityAnnotation.model_validate(r) for r in read_rows(path)]
    if not rows or any(r.split != "validation" for r in rows):
        raise ValueError("weight comparison requires validation annotations only")
    labels = [r.label for r in rows]
    if set(labels) != {0, 1}:
        raise ValueError("both labels are required")
    strategies = [
        ScoringConfig(),
        ScoringConfig(relevance=0.2, support=0.5, quality=0.1, freshness=0.1, usefulness=0.1),
        ScoringConfig(relevance=0.3, support=0.4, quality=0.1, freshness=0.1, usefulness=0.1),
    ]
    results = []
    for config in strategies:
        scores = [
            utility(r.relevance, r.support, r.quality, r.freshness, r.usefulness, config) or 0
            for r in rows
        ]
        results.append(
            {
                "weights": {
                    k: getattr(config, k)
                    for k in ("relevance", "support", "quality", "freshness", "usefulness")
                },
                "validation_roc_auc": float(roc_auc_score(labels, scores)),
            }
        )
    return sorted(results, key=lambda r: -r["validation_roc_auc"])
