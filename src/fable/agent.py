"""Bounded decision interface for an external retrieval controller."""

import logging
import time
from collections.abc import Callable
from enum import StrEnum

from pydantic import BaseModel

from fable.engine import Fable
from fable.schemas import Document, EvidenceReport

logger = logging.getLogger(__name__)


class Action(StrEnum):
    SEARCH = "SEARCH"
    VERIFY = "VERIFY"
    COMPARE = "COMPARE"
    FILTER = "FILTER"
    SUMMARIZE = "SUMMARIZE"
    ASK_USER = "ASK_USER"
    STOP = "STOP"


class Decision(BaseModel):
    action: Action
    reason: str


def decide(
    report: EvidenceReport,
    step: int,
    max_steps: int = 5,
    search_retries: int = 0,
    max_search_retries: int = 2,
) -> Decision:
    """Recommend one action without executing external operations."""
    if step >= max_steps:
        return Decision(action=Action.STOP, reason="Step limit reached")
    if report.conflicts:
        return Decision(action=Action.COMPARE, reason="Evidence conflicts")
    if not report.selected_evidence:
        if search_retries >= max_search_retries:
            return Decision(action=Action.ASK_USER, reason="Evidence remains insufficient")
        return Decision(action=Action.SEARCH, reason="No supported evidence selected")
    if any(e.classification == "insufficient" for e in report.evidence):
        return Decision(action=Action.VERIFY, reason="Some claims lack support")
    if any(e.classification in {"irrelevant", "redundant"} for e in report.evidence):
        return Decision(action=Action.FILTER, reason="Some evidence can be omitted")
    return Decision(action=Action.SUMMARIZE, reason="Supported evidence available")


class ControllerResult(BaseModel):
    report: EvidenceReport
    decisions: list[Decision]


class Controller:
    """Run bounded searches through a caller supplied search function."""

    def __init__(
        self, checker: Fable, max_steps: int = 5, max_retries: int = 2, timeout: float = 30
    ):
        if max_steps < 1 or max_retries < 0 or timeout <= 0:
            raise ValueError("invalid controller limits")
        self.checker = checker
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.timeout = timeout

    def run(
        self,
        question: str,
        documents: list[Document],
        search: Callable[[str, float], list[Document]],
    ) -> ControllerResult:
        """Request additional documents when needed. Search must honor its timeout."""
        deadline = time.monotonic() + self.timeout
        decisions: list[Decision] = []
        retries = 0
        report = self.checker.evaluate(question, documents)
        for step in range(self.max_steps):
            decision = decide(report, step, self.max_steps, retries, self.max_retries)
            decisions.append(decision)
            logger.info("step=%d action=%s", step, decision.action)
            if decision.action != Action.SEARCH:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                decisions.append(Decision(action=Action.STOP, reason="Time budget reached"))
                break
            retries += 1
            try:
                found = search(question, remaining)
            except TimeoutError:
                decisions.append(Decision(action=Action.STOP, reason="Search timed out"))
                break
            by_id = {doc.id: doc for doc in documents}
            by_id.update({doc.id: doc for doc in found})
            documents = list(by_id.values())
            report = self.checker.evaluate(question, documents)
        else:
            decisions.append(Decision(action=Action.STOP, reason="Step limit reached"))
        return ControllerResult(report=report, decisions=decisions)
