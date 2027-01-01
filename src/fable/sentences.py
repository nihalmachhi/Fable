"""Optional passage excerpts with offsets into the original text."""

import re

from pydantic import BaseModel

from fable.models import PairPredictor
from fable.schemas import Document


class Excerpt(BaseModel):
    document_id: str
    start: int
    end: int
    text: str
    relevance: float


def select_sentences(
    question: str, doc: Document, relevance: PairPredictor, limit: int = 3
) -> list[Excerpt]:
    """Rank sentence spans and preserve their original order and offsets."""
    if limit < 1 or not question.strip():
        raise ValueError("a question and positive limit are required")
    spans = []
    for match in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", doc.text, re.DOTALL):
        spans.append((match.start(), match.end(), match.group()))
    predictions = relevance.predict([(question, text) for _, _, text in spans])
    ranked = sorted(
        zip(spans, predictions, strict=True), key=lambda item: -item[1].get("relevant", 0)
    )[:limit]
    return [
        Excerpt(
            document_id=doc.id, start=start, end=end, text=text, relevance=score.get("relevant", 0)
        )
        for (start, end, text), score in sorted(ranked, key=lambda item: item[0][0])
    ]
