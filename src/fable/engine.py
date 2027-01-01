"""Evidence evaluation over locally supplied documents."""

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Protocol

from fable.models import PairPredictor
from fable.schemas import Conflict, Document, EvidenceLabel, EvidenceReport, EvidenceResult
from fable.scoring import freshness, metadata_quality, mmr_order, similarity_matrix, utility
from fable.settings import ScoringConfig, model_settings


class QualityScorer(Protocol):
    """Score provenance using a separately trained classifier."""

    def score(self, doc: Document) -> float: ...


class SimilarityScorer(Protocol):
    """Compute pairwise passage similarity."""

    def matrix(self, texts: list[str]) -> list[list[float]]: ...


class Fable:
    """Evaluate passages with separately trained relevance and support models."""

    def __init__(
        self,
        relevance: PairPredictor,
        support: PairPredictor,
        config: ScoringConfig | None = None,
        quality: QualityScorer | None = None,
        similarity: SimilarityScorer | None = None,
    ):
        self.relevance = relevance
        self.support = support
        self.config = config or ScoringConfig()
        self.quality = quality
        self.similarity = similarity

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        relevance_path: str | Path | None = None,
        config: ScoringConfig | None = None,
        quality_path: str | Path | None = None,
        embedding_path: str | Path | None = None,
    ) -> "Fable":
        """Load support and relevance checkpoints from local directories."""
        from fable.models import TransformerPairs

        device, length = model_settings()
        support_path = Path(path)
        rel_path = Path(relevance_path) if relevance_path else support_path.parent / "relevance"
        quality = None
        similarity = None
        if embedding_path:
            from fable.models import EmbeddingBaseline

            similarity = EmbeddingBaseline(str(embedding_path))
        if quality_path:
            from fable.quality import SourceQuality

            quality = SourceQuality(Path(quality_path))
        return cls(
            TransformerPairs(rel_path, device, length),
            TransformerPairs(support_path, device, length),
            config,
            quality,
            similarity,
        )

    def evaluate(
        self,
        question: str,
        documents: Sequence[Document | dict],
        today: date | None = None,
        historical: bool = False,
        topic: str | None = None,
    ) -> EvidenceReport:
        """Assess passages against explicit claims and rank supported evidence."""
        if not question.strip():
            raise ValueError("question must not be blank")
        docs = [Document.model_validate(d) for d in documents]
        if len({d.id for d in docs}) != len(docs):
            raise ValueError("document IDs must be unique")
        rel = self.relevance.predict([(question, d.text) for d in docs]) if docs else []
        claim_indices = [i for i, d in enumerate(docs) if d.claim]
        support = self.support.predict([(docs[i].text, docs[i].claim or "") for i in claim_indices])
        support_by_id = dict(zip(claim_indices, support, strict=True))
        texts = [d.text for d in docs]
        similarities = (
            self.similarity.matrix(texts) if self.similarity else similarity_matrix(texts)
        )
        results = []
        for i, doc in enumerate(docs):
            relevance = rel[i].get("relevant", 0.0)
            nli = support_by_id.get(i, {})
            entailment = nli.get("entailment")
            contradiction = nli.get("contradiction")
            completeness = metadata_quality(doc)
            quality = self.quality.score(doc) if self.quality else None
            usefulness = 1.0 - max(
                (similarities[i][j] for j in range(len(docs)) if j != i), default=0.0
            )
            usefulness = max(0.0, min(1.0, usefulness))
            half_life = self.config.topic_half_lives.get(topic or "", self.config.half_life_days)
            fresh = freshness(doc, today or date.today(), half_life, historical)
            warnings = []
            if not doc.claim:
                warnings.append("No explicit claim supplied")
            if fresh is None:
                warnings.append("Freshness unknown")
            if completeness is None:
                warnings.append("Provenance unknown")
            label: EvidenceLabel
            if relevance < self.config.relevance_threshold:
                label = "irrelevant"
            elif contradiction is not None and contradiction >= self.config.contradiction_threshold:
                label = "conflicting"
            elif entailment is not None and entailment >= self.config.support_threshold:
                label = "supported"
            else:
                label = "insufficient"
            results.append(
                EvidenceResult(
                    document_id=doc.id,
                    source_id=doc.source_id,
                    claim=doc.claim,
                    relevance_score=relevance,
                    support_score=entailment,
                    contradiction_score=contradiction,
                    source_quality_score=quality,
                    metadata_completeness=completeness,
                    usefulness_score=usefulness,
                    freshness_score=fresh,
                    utility_score=utility(
                        relevance, entailment, quality, fresh, usefulness, self.config
                    ),
                    classification=label,
                    warnings=warnings,
                )
            )
        conflicts = []
        for i, left in enumerate(docs):
            for j in range(i + 1, len(docs)):
                right = docs[j]
                if not left.claim or not right.claim:
                    continue
                if left.claim.casefold() == right.claim.casefold():
                    labels = {results[i].classification, results[j].classification}
                    if labels == {"supported", "conflicting"}:
                        conflicts.append(
                            Conflict(
                                document_ids=(left.id, right.id), claims=(left.claim, right.claim)
                            )
                        )
                else:
                    pair = self.support.predict([(left.claim, right.claim)])[0]
                    if pair.get("contradiction", 0) >= self.config.contradiction_threshold:
                        conflicts.append(
                            Conflict(
                                document_ids=(left.id, right.id), claims=(left.claim, right.claim)
                            )
                        )
        conflicted = {ident for conflict in conflicts for ident in conflict.document_ids}
        candidates = [
            i
            for i, r in enumerate(results)
            if r.classification == "supported" and r.document_id not in conflicted
        ]
        scores = [results[i].utility_score or 0 for i in candidates]
        submatrix = [[similarities[i][j] for j in candidates] for i in candidates]
        selected: list[int] = []
        for local in mmr_order(scores, submatrix):
            i = candidates[local]
            if any(similarities[i][j] >= self.config.duplicate_threshold for j in selected):
                results[i].classification = "redundant"
            else:
                selected.append(i)
        return EvidenceReport(
            evidence=results,
            conflicts=conflicts,
            selected_evidence=[docs[i].id for i in selected],
            rejected_evidence=[d.id for i, d in enumerate(docs) if i not in selected],
            overall_status=(
                "conflicting_evidence"
                if conflicts
                else "sufficient_evidence"
                if selected
                else "insufficient_evidence"
            ),
        )
