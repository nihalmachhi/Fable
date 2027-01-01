"""Evaluate evidence selection on labelled FEVER pairs with sampled distractors."""

import random
from collections import Counter
from pathlib import Path

from fable.data import read_rows
from fable.engine import Fable
from fable.models import TransformerPairs
from fable.schemas import Document
from fable.settings import ScoringConfig


class CachedPairs:
    """Reuse batch predictions while exercising the ordinary evidence engine."""

    def __init__(self, pairs: list[tuple[str, str]], predictions: list[dict[str, float]]):
        self.values = dict(zip(pairs, predictions, strict=True))

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        return [self.values[p] for p in pairs]


def prepare_cases(support: Path, relevance: Path, data: Path, count: int):
    """Sample cases and batch model predictions for repeatable scoring."""
    if count < 1:
        raise ValueError("count must be positive")
    rows = read_rows(data)
    if len(rows) < 2:
        raise ValueError("at least two examples are required")
    rng = random.Random(42)
    chosen = rng.sample(rows, min(count, len(rows)))
    cases = []
    for row in chosen:
        distractor = rng.choice(rows)
        for _ in range(20):
            if distractor["group"] != row["group"] and distractor["premise"] != row["premise"]:
                break
            distractor = rng.choice(rows)
        else:
            continue
        cases.append((row, distractor))
    if not cases:
        raise ValueError("no distinct distractors found")
    relevance_pairs = [
        (row["hypothesis"], doc["premise"]) for row, other in cases for doc in (row, other)
    ]
    support_pairs = [(text, claim) for claim, text in relevance_pairs]
    rel = CachedPairs(relevance_pairs, TransformerPairs(relevance).predict(relevance_pairs))
    sup = CachedPairs(support_pairs, TransformerPairs(support).predict(support_pairs))
    return cases, rel, sup


def score_cases(cases, rel: CachedPairs, sup: CachedPairs, config: ScoringConfig) -> dict:
    """Score cases through the same gates used by the SDK."""
    checker = Fable(rel, sup, config)
    counts: Counter[str] = Counter()
    for row, other in cases:
        claim = row["hypothesis"]
        docs = [
            Document(id="supplied", text=row["premise"], claim=claim),
            Document(id="distractor", text=other["premise"], claim=claim),
        ]
        report = checker.evaluate(claim, docs)
        selected = set(report.selected_evidence)
        counts["cases"] += 1
        counts["gold_supported"] += row["label"] == 0
        counts["selected"] += len(selected)
        counts["correct_selected"] += "supplied" in selected and row["label"] == 0
        counts["abstained"] += not selected
        counts["conflict_reports"] += bool(report.conflicts)
    tp = counts["correct_selected"]
    precision = tp / counts["selected"] if counts["selected"] else 0.0
    recall = tp / counts["gold_supported"] if counts["gold_supported"] else 0.0
    return {
        "seed": 42,
        "counts": dict(counts),
        "selection_precision": precision,
        "supported_selection_recall": recall,
        "selection_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
        "abstention_rate": counts["abstained"] / counts["cases"],
        "limitations": "Distractors are assumed non-supporting and may be relevant. "
        "Source quality, freshness, retrieval and generated answers are not evaluated.",
    }


def evaluate_fact_pipeline(
    support: Path, relevance: Path, data: Path, count: int, config: ScoringConfig | None = None
) -> dict:
    """Measure selection with one supplied evidence passage and one weak distractor."""
    cases, rel, sup = prepare_cases(support, relevance, data, count)
    return {"split": str(data), **score_cases(cases, rel, sup, config or ScoringConfig())}


def tune_fact_pipeline(support: Path, relevance: Path, data: Path, count: int) -> dict:
    """Select thresholds using validation cases only."""
    if data.name != "validation.jsonl":
        raise ValueError("threshold tuning requires validation.jsonl")
    cases, rel, sup = prepare_cases(support, relevance, data, count)
    trials = []
    for r in (0.3, 0.5, 0.7):
        for s in (0.5, 0.65, 0.8):
            for c in (0.6, 0.75):
                config = ScoringConfig(
                    relevance_threshold=r, support_threshold=s, contradiction_threshold=c
                )
                result = score_cases(cases, rel, sup, config)
                trials.append(
                    {"config": config.model_dump(), "selection_f1": result["selection_f1"]}
                )
    best = max(trials, key=lambda trial: trial["selection_f1"])
    return {"split": str(data), "seed": 42, "count": len(cases), "best": best, "trials": trials}
