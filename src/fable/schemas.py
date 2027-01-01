"""Validated inputs and outputs for evidence evaluation."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

EvidenceLabel = Literal["supported", "conflicting", "insufficient", "irrelevant", "redundant"]


class Document(BaseModel):
    """A passage with optional provenance and an explicit claim to verify."""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    claim: str | None = None
    source_id: str | None = None
    published_at: date | None = None
    updated_at: date | None = None
    author: str | None = None
    provenance: str | None = None
    primary: bool | None = None
    reviewed: bool | None = None

    @field_validator("id", "text", "claim")
    @classmethod
    def nonblank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must contain non-whitespace text")
        return value


class EvidenceResult(BaseModel):
    document_id: str
    source_id: str | None
    claim: str | None
    relevance_score: float = Field(ge=0, le=1)
    support_score: float | None = Field(default=None, ge=0, le=1)
    contradiction_score: float | None = Field(default=None, ge=0, le=1)
    source_quality_score: float | None = Field(default=None, ge=0, le=1)
    metadata_completeness: float | None = Field(default=None, ge=0, le=1)
    usefulness_score: float = Field(default=0, ge=0, le=1)
    freshness_score: float | None = Field(default=None, ge=0, le=1)
    utility_score: float | None = Field(default=None, ge=0, le=1)
    classification: EvidenceLabel
    warnings: list[str] = Field(default_factory=list)


class Conflict(BaseModel):
    document_ids: tuple[str, str]
    claims: tuple[str, str]


class EvidenceReport(BaseModel):
    status: Literal["success"] = "success"
    evidence: list[EvidenceResult]
    conflicts: list[Conflict]
    selected_evidence: list[str]
    rejected_evidence: list[str]
    overall_status: Literal["sufficient_evidence", "conflicting_evidence", "insufficient_evidence"]
