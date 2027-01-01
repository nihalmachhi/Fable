"""Configuration for scoring and training."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator


class ScoringConfig(BaseModel):
    relevance: float = Field(default=0.25, ge=0, le=1)
    support: float = Field(default=0.30, ge=0, le=1)
    quality: float = Field(default=0.20, ge=0, le=1)
    freshness: float = Field(default=0.10, ge=0, le=1)
    usefulness: float = Field(default=0.15, ge=0, le=1)
    support_threshold: float = Field(default=0.7, ge=0, le=1)
    contradiction_threshold: float = Field(default=0.7, ge=0, le=1)
    relevance_threshold: float = Field(default=0.5, ge=0, le=1)
    duplicate_threshold: float = Field(default=0.92, ge=0, le=1)
    half_life_days: float = Field(default=365, gt=0)
    topic_half_lives: dict[str, float] = Field(
        default_factory=lambda: {"market": 1.0, "software": 30.0}
    )

    @model_validator(mode="after")
    def weights_sum(self) -> "ScoringConfig":
        if any(days <= 0 for days in self.topic_half_lives.values()):
            raise ValueError("topic half lives must be positive")
        if (
            abs(
                sum((self.relevance, self.support, self.quality, self.freshness, self.usefulness))
                - 1
            )
            > 1e-6
        ):
            raise ValueError("scoring weights must sum to one")
        return self

    @classmethod
    def from_file(cls, path: str | Path) -> "ScoringConfig":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class TrainingConfig(BaseModel):
    """Validated hyperparameters for a training run."""

    model_name: str = Field(min_length=1)
    seed: int = 42
    max_length: int = Field(default=256, ge=8, le=512)
    epochs: int = Field(default=3, ge=1)
    learning_rate: float = Field(default=0.00002, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    batch_size: int = Field(default=16, ge=1)
    eval_batch_size: int = Field(default=32, ge=1)
    patience: int = Field(default=2, ge=1)
    gradient_clip: float = Field(default=1, gt=0)
    validation_limit: int | None = Field(default=None, ge=1)


def model_settings() -> tuple[str, int]:
    load_dotenv()
    return os.getenv("MODEL_DEVICE", "auto"), int(os.getenv("MAX_SEQUENCE_LENGTH", "256"))


def read_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
