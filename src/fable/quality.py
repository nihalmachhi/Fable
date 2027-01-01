"""Optional source quality classifier trained on human annotations."""

import json
from pathlib import Path

import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from fable.data import read_rows
from fable.metrics import classification_metrics
from fable.schemas import Document


def features(doc: Document) -> dict[str, float]:
    """Extract observable provenance features without using domain identity."""
    return {
        "has_source": float(bool(doc.source_id)),
        "has_author": float(bool(doc.author)),
        "has_provenance": float(bool(doc.provenance)),
        "primary": float(doc.primary is True),
        "primary_known": float(doc.primary is not None),
        "reviewed": float(doc.reviewed is True),
        "reviewed_known": float(doc.reviewed is not None),
        "has_date": float(doc.updated_at is not None or doc.published_at is not None),
    }


class SourceQuality:
    """Load a locally trained quality classifier."""

    def __init__(self, path: Path):
        self.model = joblib.load(path)

    def score(self, doc: Document) -> float:
        index = list(self.model.classes_).index(1)
        return float(self.model.predict_proba([features(doc)])[0, index])


def train_quality(data: Path, output: Path) -> None:
    """Train from human reviewed records with explicit split and quality labels."""
    rows = read_rows(data)
    train = [r for r in rows if r["split"] == "train"]
    if {r["label"] for r in train} != {0, 1}:
        raise ValueError("training requires both human quality labels")
    groups: dict[str, str] = {}
    for row in rows:
        source = Document.model_validate(row["document"]).source_id
        if not source or row["split"] not in {"train", "validation", "test"}:
            raise ValueError("each annotation needs a source ID and valid split")
        if groups.setdefault(source, row["split"]) != row["split"]:
            raise ValueError("source appears in multiple splits")
    model = make_pipeline(DictVectorizer(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(
        [features(Document.model_validate(r["document"])) for r in train],
        [r["label"] for r in train],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    validation = [r for r in rows if r["split"] == "validation"]
    if validation:
        probabilities = model.predict_proba(
            [features(Document.model_validate(r["document"])) for r in validation]
        )
        metrics = classification_metrics(
            [r["label"] for r in validation], probabilities.tolist(), ["inadequate", "adequate"]
        )
        output.with_suffix(".validation.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )


def evaluate_quality(model_path: Path, data: Path) -> dict:
    """Evaluate a trained source classifier on a separate annotated test split."""
    rows = [r for r in read_rows(data) if r["split"] == "test"]
    if not rows:
        raise ValueError("test annotations are required")
    model = joblib.load(model_path)
    probabilities = model.predict_proba(
        [features(Document.model_validate(r["document"])) for r in rows]
    )
    return classification_metrics(
        [r["label"] for r in rows], probabilities.tolist(), ["inadequate", "adequate"]
    )
