"""Run the full pipeline on the golden set (needs LLM_PROVIDER=gemini in .env):

  python -m src.evaluation.run_e2e_eval --limit 5     (quick trial)
  python -m src.evaluation.run_e2e_eval               (all questions)

Saves results/e2e_eval.json. Free-tier Gemini has rate limits, hence --delay.
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from src.config import get_settings
from src.evaluation.e2e_eval import (
    average_latency,
    evaluate_answers,
    refusal_reasons,
    summarize_e2e,
)
from src.evaluation.retrieval_eval import load_golden
from src.llm_client import get_llm_client
from src.rag.answerer import DEFAULT_MIN_SCORE, PROMPT_VERSION, answer_question
from src.rag.embedder import E5Embedder
from src.rag.search_cli import INDEX_FOLDER, build_index
from src.rag.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_FILE = ROOT / "data" / "eval" / "golden_questions.json"
RESULTS_FILE = ROOT / "results" / "e2e_eval.json"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--delay", type=float, default=6.0, help="seconds between questions")
    args = parser.parse_args()

    settings = get_settings()
    if settings.llm_provider != "gemini":
        sys.exit("Set LLM_PROVIDER=gemini (and your key and model) in .env first.")
    llm = get_llm_client(settings.llm_provider, settings.gemini_api_key, settings.gemini_model)

    questions = load_golden(GOLDEN_FILE)[: args.limit]
    store = VectorStore(E5Embedder(), INDEX_FOLDER)
    print(f"Indexed {build_index(store)} chunks. Running {len(questions)} questions...\n")

    rows = evaluate_answers(
        questions, lambda q: answer_question(q, store, llm), delay_seconds=args.delay
    )

    summary = summarize_e2e(rows)
    print("END-TO-END DECISIONS")
    print(f"{'group':<6}{'questions':>10}{'correct':>9}{'accuracy':>10}"
          f"{'answerable ok':>15}{'refused ok':>12}")
    for group, s in summary.items():
        print(f"{group:<6}{s['questions']:>10}{s['correct']:>9}{s['accuracy']:>10}"
              f"{s['answerable_correct']:>10} / {s['answerable']:<3}"
              f"{s['unanswerable_refused']:>7} / {s['unanswerable']:<3}")

    print("\nWHY UNANSWERABLE QUESTIONS WERE HANDLED AS THEY WERE:", refusal_reasons(rows))
    print(f"AVERAGE TIME PER QUESTION: {average_latency(rows)} s")

    print("\nWRONG DECISIONS")
    wrong = [r for r in rows if not r.correct]
    for r in wrong:
        print(f"  {r.id} [{r.language}] {r.category}: got {r.status}/{r.reason} "
              f"score={r.top_score} cited={r.cited_sources} expected={r.expected_sources}")
        print(f"      Q: {r.question}")
        if r.answer:
            print(f"      A: {r.answer[:160]}")
    if not wrong:
        print("  none")

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(
        json.dumps(
            {
                "settings": {"prompt_version": PROMPT_VERSION, "min_score": DEFAULT_MIN_SCORE,
                             "model": settings.gemini_model},
                "summary": summary,
                "refusal_reasons": refusal_reasons(rows),
                "rows": [asdict(r) for r in rows],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
