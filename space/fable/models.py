"""Local Transformer pair classifiers and embedding baselines."""

import json
import logging
from pathlib import Path
from typing import Protocol

import torch
from transformers import AutoModelForSequenceClassification

from fable.tokenization import load_tokenizer

logger = logging.getLogger(__name__)


class PairPredictor(Protocol):
    """Return probabilities in the order recorded by the model labels."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


class TransformerPairs:
    """Load a locally fine tuned sequence classifier."""

    def __init__(self, path: str | Path, device: str = "auto", max_length: int = 256):
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        self.tokenizer = load_tokenizer(str(path), local_files_only=True)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)
            .to(self.device)
            .eval()
        )
        self.max_length = max_length
        calibration = Path(path) / "calibration.json"
        self.temperature = (
            float(json.loads(calibration.read_text(encoding="utf-8"))["temperature"])
            if calibration.exists()
            else 1.0
        )
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        self.labels = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        if any(label.startswith("label_") for label in self.labels.values()):
            raise ValueError("Model must contain meaningful id2label mappings")

    @torch.inference_mode()
    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        results: list[dict[str, float]] = []
        for start in range(0, len(pairs), 32):
            batch = pairs[start : start + 32]
            inputs = self.tokenizer(
                [p[0] for p in batch],
                [p[1] for p in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            probs = (self.model(**inputs).logits / self.temperature).softmax(dim=-1).cpu().tolist()
            results.extend({self.labels[i]: p for i, p in enumerate(row)} for row in probs)
            if len(pairs) > 1024 and len(results) % 1024 == 0:
                logger.info("predicted=%d/%d", len(results), len(pairs))
        return results


class EmbeddingBaseline:
    """Cosine similarity using a locally available sentence encoder."""

    def __init__(self, path: str):
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(path, local_files_only=True)

    def similarity(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        left = self.encoder.encode([p[0] for p in pairs], normalize_embeddings=True)
        right = self.encoder.encode([p[1] for p in pairs], normalize_embeddings=True)
        return [float(a @ b) for a, b in zip(left, right, strict=True)]

    def matrix(self, texts: list[str]) -> list[list[float]]:
        """Compute pairwise cosine similarity for redundancy selection."""
        if not texts:
            return []
        vectors = self.encoder.encode(texts, normalize_embeddings=True)
        return (vectors @ vectors.T).clip(0, 1).tolist()
