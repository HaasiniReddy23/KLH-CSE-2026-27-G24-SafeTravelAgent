"""Judge real answers, then compare with your own scores.

  python -m src.evaluation.run_judge --limit 8     (about 2 Gemini calls per question)
  python -m src.evaluation.run_judge --compare     (after filling results/human_labels.csv)

Run it again later to continue: finished questions are not repeated.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

from src.config import get_settings
from src.evaluation.judge import CRITERIA, agreement, judge
from src.llm_client import LLMError, get_llm_client
from src.rag.answerer import answer_question
from src.rag.chunker import chunk_documents
from src.rag.embedder import E5Embedder
from src.rag.loader import load_documents
from src.rag.search_cli import DOCS_FOLDER, INDEX_FOLDER, build_index
from src.rag.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "data" / "eval" / "golden_questions.json"
SCORES = ROOT / "results" / "judge_scores.json"
LABELS = ROOT / "results" / "human_labels.csv"


def compare() -> None:
    machine = {row["id"]: row for row in json.loads(SCORES.read_text(encoding="utf-8"))}
    with LABELS.open(encoding="utf-8-sig", newline="") as file:
        filled = [r for r in csv.DictReader(file) if all(r[c].strip() for c in CRITERIA)]
    if not filled:
        sys.exit("Fill the three score columns in results/human_labels.csv first.")
    human = [{c: int(r[c]) for c in CRITERIA} for r in filled]
    print(f"Agreement on {len(filled)} answers:", agreement(human, [machine[r["id"]] for r in filled]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=8, help="how many NEW questions this run")
    parser.add_argument("--delay", type=float, default=6.0)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        return compare()

    settings = get_settings()
    if settings.llm_provider != "gemini":
        sys.exit("Set LLM_PROVIDER=gemini (and your key and model) in .env first.")
    llm = get_llm_client(settings.llm_provider, settings.gemini_api_key, settings.gemini_model)
    store = VectorStore(E5Embedder(), INDEX_FOLDER)
    build_index(store)
    texts = {c.chunk_id: c.text for c in chunk_documents(load_documents(DOCS_FOLDER))}

    rows = json.loads(SCORES.read_text(encoding="utf-8")) if SCORES.exists() else []
    done = {row["id"] for row in rows}
    todo = [q for q in json.loads(GOLDEN.read_text(encoding="utf-8")) if q["id"] not in done]
    for q in todo[: args.limit]:
        try:
            reply = answer_question(q["question"], store, llm)
            if reply.reason == "invalid_model_output":
                continue
            time.sleep(args.delay)
            sources = "\n".join(texts[c.chunk_id] for c in reply.citations)
            verdict = judge(llm, q["question"], reply.answer, sources)
        except (LLMError, ValueError) as error:
            print(f"Stopped at {q['id']}: {error}")
            break
        rows.append({"id": q["id"], "question": q["question"], "answer": reply.answer, "sources": sources, **verdict})
        SCORES.parent.mkdir(exist_ok=True)
        SCORES.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(q["id"], {c: verdict[c] for c in CRITERIA})
        time.sleep(args.delay)

    if not rows:
        sys.exit("Nothing was judged.")
    print("\nAverages:", {c: round(sum(r[c] for r in rows) / len(rows), 2) for c in CRITERIA}, f"({len(rows)} answers)")

    # a sheet for YOUR scores: the judge's scores are left out so they cannot influence you
    labelled = {}
    if LABELS.exists():
        with LABELS.open(encoding="utf-8-sig", newline="") as file:
            labelled = {r["id"]: r for r in csv.DictReader(file)}
    with LABELS.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, ["id", "question", "answer", "sources", *CRITERIA])
        writer.writeheader()
        for r in rows:
            old = labelled.get(r["id"], {})
            writer.writerow({**{k: r[k] for k in ("id", "question", "answer", "sources")},
                             **{c: old.get(c, "") for c in CRITERIA}})


if __name__ == "__main__":
    main()
