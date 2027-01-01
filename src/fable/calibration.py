"""Fit a scalar temperature using validation labels only."""

import json
import random
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from fable.data import LABELS, read_rows
from fable.metrics import classification_metrics
from fable.models import TransformerPairs


def calibrate(task: str, model: Path, validation: Path, limit: int | None = None) -> dict:
    """Save a temperature and validation diagnostics for a checkpoint."""
    if validation.name != "validation.jsonl":
        raise ValueError("calibration requires validation.jsonl")
    if (model / "calibration.json").exists():
        raise ValueError("checkpoint is already calibrated")
    rows = read_rows(validation)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows = random.Random(42).sample(rows, min(limit, len(rows)))
    predictor = TransformerPairs(model)
    names = LABELS[task]
    probabilities = predictor.predict([(r["premise"], r["hypothesis"]) for r in rows])
    logits = np.log(np.maximum([[p[n] for n in names] for p in probabilities], 1e-12))
    labels = np.asarray([r["label"] for r in rows])

    def scaled(temperature: float) -> np.ndarray:
        values = logits / temperature
        values -= values.max(axis=1, keepdims=True)
        exp = np.exp(values)
        return exp / exp.sum(axis=1, keepdims=True)

    def loss(temperature: float) -> float:
        return float(
            -np.log(np.maximum(scaled(temperature)[np.arange(len(labels)), labels], 1e-12)).mean()
        )

    result = minimize_scalar(loss, bounds=(0.1, 10), method="bounded")
    if not result.success:
        raise RuntimeError("temperature optimization failed")
    temperature = float(result.x)
    report = {
        "temperature": temperature,
        "split": str(validation),
        "count": len(rows),
        "before": classification_metrics(
            labels.tolist(), probabilities_to_rows(np.exp(logits)), names
        ),
        "after": classification_metrics(labels.tolist(), scaled(temperature).tolist(), names),
    }
    (model / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def probabilities_to_rows(values: np.ndarray) -> list[list[float]]:
    """Convert a probability matrix to ordinary lists."""
    return values.tolist()
