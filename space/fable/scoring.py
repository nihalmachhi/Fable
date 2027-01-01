"""Transparent metadata, freshness, selection and ranking signals."""

from datetime import date

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from fable.schemas import Document
from fable.settings import ScoringConfig


def freshness(doc: Document, today: date, half_life: float, historical: bool) -> float | None:
    """Decay dated evidence for time sensitive questions only."""
    stamp = doc.updated_at or doc.published_at
    if stamp is None or stamp > today:
        return None
    if historical:
        return 1.0
    return 2 ** (-(today - stamp).days / half_life)


def metadata_quality(doc: Document) -> float | None:
    """Measure availability of provenance signals, without asserting truth."""
    fields = [doc.source_id, doc.author, doc.provenance, doc.primary, doc.reviewed]
    if all(v is None for v in fields):
        return None
    return sum(v is not None for v in fields) / len(fields)


def similarity_matrix(texts: list[str]):
    """Compute lexical similarity for duplicate screening."""
    if not texts:
        return []
    try:
        vectors = TfidfVectorizer().fit_transform(texts)
    except ValueError:
        return [[float(a == b) for b in texts] for a in texts]
    return cosine_similarity(vectors).tolist()


def utility(
    r: float, e: float | None, c: float | None, f: float | None, i: float, config: ScoringConfig
) -> float | None:
    """Return weighted utility only when support is known."""
    if e is None:
        return None
    values = [
        (r, config.relevance),
        (e, config.support),
        (c, config.quality),
        (f, config.freshness),
        (i, config.usefulness),
    ]
    available = [(v, w) for v, w in values if v is not None]
    weight = sum(w for _, w in available)
    return sum(v * w for v, w in available) / weight if weight else None


def mmr_order(
    scores: list[float], similarities: list[list[float]], diversity: float = 0.3
) -> list[int]:
    """Rank candidates by utility and diversity using maximal marginal relevance."""
    remaining = set(range(len(scores)))
    selected: list[int] = []
    while remaining:
        best = max(
            remaining,
            key=lambda i: (
                (1 - diversity) * scores[i]
                - diversity * max((similarities[i][j] for j in selected), default=0),
                -i,
            ),
        )
        selected.append(best)
        remaining.remove(best)
    return selected
