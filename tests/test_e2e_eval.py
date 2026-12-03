from src.evaluation.e2e_eval import (
    average_latency,
    evaluate_answers,
    is_correct,
    refusal_reasons,
    summarize_e2e,
)
from src.evaluation.retrieval_eval import GoldenQuestion
from src.llm_client import LLMError
from src.schemas import Citation, RAGAnswer


def golden(qid, category, sources, language="en", question="q"):
    return GoldenQuestion(qid, language, category, "easy", question, sources, [])


def answered(source="hotel.txt"):
    return RAGAnswer(
        status="answered", answer="ok", citations=[Citation(chunk_id=source + "#0", source=source)],
        top_score=0.9, reason="answered",
    )


def refused(reason="model_found_nothing"):
    return RAGAnswer(status="no_answer", answer="no", citations=[], top_score=0.8, reason=reason)


def test_is_correct_for_answerable_questions():
    q = golden("a", "answerable", ["hotel.txt"])
    assert is_correct(q, "answered", ["hotel.txt"]) is True
    assert is_correct(q, "answered", ["goa.txt"]) is False  # cited the wrong document
    assert is_correct(q, "no_answer", []) is False  # wrongly refused


def test_is_correct_for_unanswerable_questions():
    q = golden("u", "unanswerable", [])
    assert is_correct(q, "no_answer", []) is True
    assert is_correct(q, "answered", ["hotel.txt"]) is False  # should have refused


def test_evaluate_answers_and_summary():
    questions = [
        golden("a1", "answerable", ["hotel.txt"], language="en"),
        golden("a2", "answerable", ["goa.txt"], language="hi"),
        golden("u1", "unanswerable", [], language="en"),
        golden("u2", "unanswerable", [], language="te"),
    ]
    replies = {"a1": answered("hotel.txt"), "a2": refused(), "u1": refused("low_retrieval_score"),
               "u2": answered("hotel.txt")}
    by_text = {q.question: replies[q.id] for q in questions}
    for q in questions:  # give each question unique text so the stub can tell them apart
        object.__setattr__(q, "question", q.id)
        by_text = {k.id: replies[k.id] for k in questions}
    rows = evaluate_answers(questions, lambda text: by_text[text])

    assert [r.correct for r in rows] == [True, False, True, False]
    summary = summarize_e2e(rows)
    assert summary["all"]["correct"] == 2 and summary["all"]["accuracy"] == 0.5
    assert summary["en"]["accuracy"] == 1.0
    assert summary["hi"]["answerable_correct"] == 0
    assert refusal_reasons(rows) == {"low_retrieval_score": 1, "answered": 1}


def test_errors_are_recorded_not_raised():
    def broken(_text):
        raise RuntimeError("secret-internal-details")

    rows = evaluate_answers([golden("a1", "answerable", ["hotel.txt"])], broken)
    assert rows[0].status == "error" and rows[0].correct is False
    assert rows[0].error == "RuntimeError"
    assert "secret" not in repr(rows[0])


def test_delay_is_applied_between_questions_only():
    pauses = []
    questions = [golden(f"q{i}", "unanswerable", []) for i in range(3)]
    evaluate_answers(questions, lambda _t: refused(), delay_seconds=2.0, sleep=pauses.append)
    assert pauses == [2.0, 2.0]


def test_average_latency():
    rows = evaluate_answers([golden("q1", "unanswerable", [])], lambda _t: refused())
    assert average_latency(rows) >= 0.0
    assert average_latency([]) == 0.0


def test_llm_errors_keep_their_safe_reason():
    def busy(_text):
        raise LLMError("Gemini request failed (code 503)")

    rows = evaluate_answers([golden("a1", "answerable", ["hotel.txt"])], busy)
    assert rows[0].status == "error"
    assert "503" in rows[0].error
