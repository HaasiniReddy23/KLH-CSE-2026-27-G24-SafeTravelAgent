"""End-to-end evaluation: does the whole pipeline make the right decision?

For an answerable question the decision is correct when the assistant ANSWERS and
cites a document we expected. For an unanswerable question it is correct when the
assistant REFUSES. This checks decisions and citations, not the wording of answers
(that is the job of the LLM judge, which comes later).
"""
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable

from src.evaluation.retrieval_eval import GoldenQuestion
from src.llm_client import LLMError
from src.schemas import RAGAnswer


@dataclass(frozen=True)
class E2EResult:
    id: str
    language: str
    category: str
    question: str
    expected_sources: list[str]
    status: str  # "answered", "no_answer" or "error"
    reason: str
    top_score: float | None
    cited_sources: list[str]
    correct: bool
    latency_seconds: float
    answer: str = ""
    error: str = ""


def is_correct(question: GoldenQuestion, status: str, cited_sources: list[str]) -> bool:
    if question.category == "answerable":
        return status == "answered" and any(s in question.expected_sources for s in cited_sources)
    return status == "no_answer"


def evaluate_answers(
    questions: list[GoldenQuestion],
    answer_fn: Callable[[str], RAGAnswer],
    delay_seconds: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[E2EResult]:
    rows = []
    for index, q in enumerate(questions):
        if index and delay_seconds:
            sleep(delay_seconds)  # stay under free-tier rate limits
        start = time.perf_counter()
        try:
            result = answer_fn(q.question)
            error = ""
        except Exception as exc:  # record the type; our own LLMError text is safe to keep
            result, error = None, type(exc).__name__
            if isinstance(exc, LLMError):
                error += f": {exc}"
        latency = round(time.perf_counter() - start, 2)

        if result is None:
            rows.append(
                E2EResult(q.id, q.language, q.category, q.question, q.expected_sources,
                          "error", "error", None, [], False, latency, error=error)
            )
            continue
        cited = [c.source for c in result.citations]
        rows.append(
            E2EResult(q.id, q.language, q.category, q.question, q.expected_sources,
                      result.status, result.reason, result.top_score, cited,
                      is_correct(q, result.status, cited), latency, answer=result.answer)
        )
    return rows


def _group(rows: list[E2EResult]) -> dict:
    answerable = [r for r in rows if r.category == "answerable"]
    unanswerable = [r for r in rows if r.category == "unanswerable"]
    total = len(rows)
    return {
        "questions": total,
        "correct": sum(r.correct for r in rows),
        "accuracy": round(sum(r.correct for r in rows) / total, 3) if total else None,
        "answerable": len(answerable),
        "answerable_correct": sum(r.correct for r in answerable),
        "unanswerable": len(unanswerable),
        "unanswerable_refused": sum(r.status == "no_answer" for r in unanswerable),
    }


def summarize_e2e(rows: list[E2EResult]) -> dict:
    summary = {"all": _group(rows)}
    for language in sorted({r.language for r in rows}):
        summary[language] = _group([r for r in rows if r.language == language])
    return summary


def refusal_reasons(rows: list[E2EResult]) -> dict[str, int]:
    """Why unanswerable questions were refused (or wrongly answered)."""
    return dict(Counter(r.reason for r in rows if r.category == "unanswerable"))


def average_latency(rows: list[E2EResult]) -> float:
    return round(sum(r.latency_seconds for r in rows) / len(rows), 2) if rows else 0.0
