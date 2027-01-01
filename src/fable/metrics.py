"""Classification, calibration and retrieval metrics."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def classification_metrics(
    labels: list[int], probabilities: list[list[float]], names: list[str]
) -> dict:
    """Compute class metrics and multiclass calibration diagnostics."""
    if not labels:
        raise ValueError("metrics require examples")
    probs = np.asarray(probabilities)
    truth = np.asarray(labels)
    pred = probs.argmax(axis=1)
    indices = list(range(len(names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=indices, average=None, zero_division=0
    )
    confidence = probs.max(axis=1)
    correct = pred == truth
    ece = 0.0
    for low in np.arange(0, 1, 0.1):
        mask = (confidence > low) & (confidence <= low + 0.1 + 1e-9)
        if mask.any():
            ece += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1.mean()),
        "micro_f1": float(correct.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "precision": float(np.average(precision, weights=support)),
        "recall": float(np.average(recall, weights=support)),
        "ece": ece,
        "brier": float(((probs - np.eye(len(names))[truth]) ** 2).sum(axis=1).mean()),
        "per_class": {
            n: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, n in enumerate(names)
        },
        "confusion_matrix": confusion_matrix(truth, pred, labels=indices).tolist(),
    }


def ranking_metrics(relevant: set[str], ranked: list[str], k: int) -> dict:
    """Compute binary ranking metrics for one query."""
    if k < 1:
        raise ValueError("k must be positive")
    hits = [int(doc in relevant) for doc in ranked[:k]]
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "precision_at_k": sum(hits) / k,
        "recall_at_k": sum(hits) / max(1, len(relevant)),
        "mrr": next((1 / (i + 1) for i, h in enumerate(hits) if h), 0),
        "ndcg_at_k": float(dcg / ideal) if ideal else 0,
    }
