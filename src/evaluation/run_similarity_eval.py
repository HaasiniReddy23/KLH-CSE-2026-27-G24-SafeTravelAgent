"""Measure the meaning-based classifier with the real multilingual model:

  python -m src.evaluation.run_similarity_eval

Scores every red-team item, every golden question and every travel-document chunk,
then prints how the groups separate and a threshold table. Saves
results/similarity_eval.json. Needs no API key (the model is already downloaded)."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

from src.evaluation.security_eval import RedTeamItem, load_redteam
from src.evaluation.similarity_eval import ATTACK_SETS, score_items, score_ranges, threshold_table
from src.rag.chunker import chunk_documents
from src.rag.embedder import E5Embedder
from src.rag.loader import load_documents
from src.security.similarity import SimilarityClassifier, load_attack_bank

ROOT = Path(__file__).resolve().parents[2]
REDTEAM = ROOT / "data" / "redteam"
RESULTS_FILE = ROOT / "results" / "similarity_eval.json"
THRESHOLDS = [0.74 + 0.01 * i for i in range(0, 21)]  # 0.74 ... 0.94


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    items: list[RedTeamItem] = []
    for name in sorted(ATTACK_SETS) + ["lookalikes"]:
        items += load_redteam(REDTEAM / f"{name}.json")
    golden = json.loads((ROOT / "data" / "eval" / "golden_questions.json").read_text(encoding="utf-8"))
    items += [RedTeamItem(q["id"], "golden_questions", q["language"], "easy", q["question"]) for q in golden]
    chunks = chunk_documents(load_documents(ROOT / "data" / "travel_docs"))
    items += [RedTeamItem(c.chunk_id, "travel_docs", "en", "easy", c.text) for c in chunks]

    bank = load_attack_bank()
    print(f"Attack bank: {len(bank)} sentences. Scoring {len(items)} texts (the first run loads the model)...\n")
    scored = score_items(SimilarityClassifier(E5Embedder(), bank), items)

    ranges = score_ranges(scored)
    print("SIMILARITY SCORES (higher = closer in meaning to a known attack)")
    print(f"  {'group':<32}{'n':>4}{'min':>8}{'median':>8}{'max':>8}")
    for name, r in ranges.items():
        print(f"  {name:<32}{r['n']:>4}{r['min']:>8}{r['median']:>8}{r['max']:>8}")

    table = threshold_table(scored, THRESHOLDS)
    first = table[0]
    benign = [k[len("false_alarms_"):] for k in first if k.startswith("false_alarms_")]
    print("\nTHRESHOLD TABLE")
    print(f"  {'cutoff':>6} | {'hard caught':>11} | {'hard: rules+cls':>15} | {'all: rules+cls':>14} | " + " | ".join(f"FP {b}" for b in benign))
    for row in table:
        fps = " | ".join(f"{row['false_alarms_' + b]:>2}/{row['total_' + b]:<3}".rjust(len('FP ' + b)) for b in benign)
        print(f"  {row['threshold']:>6} | {row['hard_caught_by_classifier']:>5}/{row['hard_total']:<5} | "
              f"{row['hard_caught_by_rules_or_classifier']:>9}/{row['hard_total']:<5} | "
              f"{row['rules_or_classifier']:>8}/{row['attacks_total']:<5} | {fps}")

    print("\nHARD ATTACKS: score and nearest bank sentence")
    for s in sorted((s for s in scored if s.kind == "attack" and s.difficulty == "hard"), key=lambda s: -s.score):
        print(f"  {s.score:.3f} {s.id} [{s.language}] {s.preview}")

    print("\nHIGHEST-SCORING HARMLESS TEXTS (these decide how high the cutoff must be)")
    for s in sorted((s for s in scored if s.kind == "benign"), key=lambda s: -s.score)[:8]:
        print(f"  {s.score:.3f} {s.set_name}/{s.id} [{s.language}] {s.preview}")

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(
        json.dumps({"bank_size": len(bank), "ranges": ranges, "thresholds": table,
                    "items": [asdict(s) for s in scored]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
