"""FastAPI application for a locally configured Fable checkpoint."""

import os
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fable.engine import Fable
from fable.schemas import Document, EvidenceReport
from fable.settings import ScoringConfig

app = FastAPI(title="Fable", version="0.1.0")


class EvaluationRequest(BaseModel):
    question: str = Field(min_length=1)
    documents: list[Document]
    historical: bool = False
    topic: str | None = None


@lru_cache(maxsize=1)
def checker() -> Fable:
    load_dotenv()
    scoring = os.getenv("SCORING_PATH", "./config/fact_scoring.json")
    return Fable.from_pretrained(
        os.getenv("MODEL_PATH", "./artifacts/models/support_fever"),
        relevance_path=os.getenv("RELEVANCE_PATH", "./artifacts/models/relevance_fever"),
        config=ScoringConfig.from_file(scoring) if scoring else None,
    )


@app.post("/evaluate", response_model=EvidenceReport)
def evaluate(request: EvaluationRequest) -> EvidenceReport:
    """Evaluate supplied passages using local model files."""
    try:
        return checker().evaluate(
            request.question, request.documents, historical=request.historical, topic=request.topic
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
