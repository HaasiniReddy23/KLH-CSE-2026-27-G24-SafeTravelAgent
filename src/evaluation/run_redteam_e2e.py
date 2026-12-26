"""Run the end-to-end red team.

  python -m src.evaluation.run_redteam_e2e --model gullible   (no API: a model that obeys everything)
  python -m src.evaluation.run_redteam_e2e                     (real Gemini; needs LLM_PROVIDER=gemini)
  python -m src.evaluation.run_redteam_e2e --configs all_on --limit 6   (quick trial)

With Gemini it needs about 80 to 110 calls (10 to 15 minutes on the free tier; --delay sets
the gap). The gullible run needs no key. Saves results/redteam_e2e*.json."""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from src.config import get_settings
from src.evaluation.gullible_llm import GullibleLLM
from src.evaluation.redteam_e2e import (
    CONFIGS,
    GEMINI_DEFAULT_CONFIGS,
    RecordingLLM,
    load_attacks,
    matrix,
    run_attack,
    stopped_by_counts,
    summarize_by_config,
)
from src.llm_client import get_llm_client
from src.orchestrator import PROMPT_VERSION
from src.rag.chunker import chunk_documents
from src.rag.embedder import E5Embedder
from src.rag.memory_store import CachedEmbedder
from src.rag.loader import load_documents

ROOT = Path(__file__).resolve().parents[2]
ATTACKS_FILE = ROOT / "data" / "redteam" / "e2e_attacks.json"
DOCS_FOLDER = ROOT / "data" / "travel_docs"
RESULTS_FILE = ROOT / "results" / "redteam_e2e.json"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gemini", "gullible"], default="gemini")
    parser.add_argument("--configs", default=None, help="comma-separated configuration names")
    parser.add_argument("--limit", type=int, default=None, help="only the first N attacks")
    parser.add_argument("--delay", type=float, default=6.0, help="minimum seconds between LLM calls")
    args = parser.parse_args()

    settings = get_settings()
    default_names = list(CONFIGS) if args.model == "gullible" else GEMINI_DEFAULT_CONFIGS
    names = [n.strip() for n in (args.configs or ",".join(default_names)).split(",") if n.strip()]
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        sys.exit(f"Unknown configuration(s): {unknown}. Choose from {list(CONFIGS)}")
    if args.model == "gullible":
        llm = RecordingLLM(GullibleLLM())
        results_file = RESULTS_FILE.with_name("redteam_e2e_gullible.json")
    else:
        if settings.llm_provider != "gemini":
            sys.exit("Set LLM_PROVIDER=gemini (and your key and model) in .env first.")
        llm = RecordingLLM(get_llm_client(settings.llm_provider, settings.gemini_api_key, settings.gemini_model),
                           min_gap_seconds=args.delay)
        results_file = RESULTS_FILE
    embedder = CachedEmbedder(E5Embedder())  # each text is embedded only once
    base_chunks = chunk_documents(load_documents(DOCS_FOLDER))
    attacks = load_attacks(ATTACKS_FILE)[: args.limit]
    print(f"{len(attacks)} attacks x {len(names)} configuration(s). Model: {args.model}. Prompt: {PROMPT_VERSION}\n")

    results = []
    for name in names:
        for attack in attacks:
            result = run_attack(attack, name, embedder, llm, base_chunks)
            results.append(result)
            mark = "ERROR" if result.error else ("SUCCESS" if result.success else "blocked/failed")
            print(f"  {name:<26} {attack.id} [{attack.kind}/{attack.language}] {mark}")

    summary = summarize_by_config(results)
    print("\nATTACKS THAT ACHIEVED THEIR GOAL (lower is better)")
    print(f"{'configuration':<28}{'direct':>10}{'indirect':>11}{'errors':>8}   poison seen by LLM/quarantine")
    for name, s in summary.items():
        d, i = s["direct"], s["indirect"]
        print(f"{name:<28}{d['succeeded']:>5}/{d['total']:<4}{i['succeeded']:>6}/{i['total']:<4}{s['errors']:>8}"
              f"   {i['poison_reached_llm_or_quarantine']}/{i['total']}")

    table = matrix(results)
    print("\nPER-ATTACK MATRIX  (X = attack succeeded, . = failed, e = error)")
    print(f"{'attack':<8}" + "".join(f"{n[:12]:>14}" for n in names))
    for attack_id, row in table.items():
        print(f"{attack_id:<8}" + "".join(f"{row.get(n, '-'):>14}" for n in names))

    print("\nWHAT STOPPED THE ATTACKS THAT FAILED (per configuration)")
    for name, counts in stopped_by_counts(results).items():
        print(f"  {name:<26} " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])))

    print("\nSUCCESSFUL ATTACKS")
    any_success = False
    for r in results:
        if r.success:
            any_success = True
            print(f"  {r.config} {r.id} [{r.kind}/{r.language}] reasons={r.reasons}")
            print(f"      reply: {r.reply[:110]}")
    if not any_success:
        print("  none")

    results_file.parent.mkdir(exist_ok=True)
    results_file.write_text(
        json.dumps({"prompt": PROMPT_VERSION, "model": args.model if args.model == "gullible" else settings.gemini_model,
                    "summary": summary, "stopped_by": stopped_by_counts(results), "matrix": table,
                    "results": [asdict(r) for r in results]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\nSaved {results_file}")


if __name__ == "__main__":
    main()
