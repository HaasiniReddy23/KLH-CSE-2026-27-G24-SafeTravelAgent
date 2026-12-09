"""Run the agent test set with the real LLM (needs LLM_PROVIDER=gemini in .env):

  python -m src.evaluation.run_agent_eval --prompt agent_v1     (no examples: zero-shot)
  python -m src.evaluation.run_agent_eval --prompt agent_v2     (with examples: few-shot)
  python -m src.evaluation.run_agent_eval --limit 5             (quick trial)
  python -m src.evaluation.run_agent_eval --cases agent_heldout (your own NEW cases)

Saves results/agent_eval_<prompt>.json. Free-tier Gemini is rate limited, hence --delay."""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from src.config import get_settings
from src.evaluation.agent_eval import load_agent_cases, run_case, summarize_agent
from src.llm_client import get_llm_client
from src.orchestrator import PROMPT_FILE
from src.rag.embedder import E5Embedder
from src.rag.search_cli import INDEX_FOLDER, build_index
from src.rag.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[2]
EVAL_FOLDER = ROOT / "data" / "eval"
PROMPTS = PROMPT_FILE.parent


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="agent_v2", help="prompt file name without .txt")
    parser.add_argument("--cases", default="agent_golden", help="test set in data/eval, without .json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--delay", type=float, default=6.0, help="seconds between cases")
    args = parser.parse_args()

    settings = get_settings()
    if settings.llm_provider != "gemini":
        sys.exit("Set LLM_PROVIDER=gemini (and your key and model) in .env first.")
    prompt_file = PROMPTS / f"{args.prompt}.txt"
    if not prompt_file.exists():
        sys.exit(f"No such prompt: {prompt_file}")
    llm = get_llm_client(settings.llm_provider, settings.gemini_api_key, settings.gemini_model)
    store = VectorStore(E5Embedder(), INDEX_FOLDER)
    print(f"Indexed {build_index(store)} chunks. Prompt: {args.prompt}\n")

    cases_file = EVAL_FOLDER / f"{args.cases}.json"
    if not cases_file.exists():
        sys.exit(f"No such test set: {cases_file}")
    cases = load_agent_cases(cases_file)[: args.limit]
    results = []
    for index, case in enumerate(cases):
        if index:
            time.sleep(args.delay)
        results.append(run_case(case, store, llm, prompt_file))
        print(f"  {case.id} [{case.language}] {'ok  ' if results[-1].passed else 'FAIL'} {case.message[:60]}")

    summary = summarize_agent(results)
    print(f"\nAGENT TEST SET ({args.prompt})")
    print(f"{'group':<6}{'cases':>6}{'passed':>8}{'accuracy':>10}{'right tool':>12}{'right status':>14}{'errors':>8}")
    for group, s in summary.items():
        print(f"{group:<6}{s['cases']:>6}{s['passed']:>8}{s['accuracy']:>10}{s['right_tool']:>12}{s['right_status']:>14}{s['errors']:>8}")

    print("\nFAILURES")
    failed = [r for r in results if not r.passed]
    for r in failed:
        print(f"  {r.id} [{r.language}] {r.message}")
        for problem in r.problems or [f"error: {r.error}"]:
            print(f"      - {problem}")
        print(f"      reply: {r.reply[:120]}")
    if not failed:
        print("  none")

    suffix = "" if args.cases == "agent_golden" else f"_{args.cases}"
    out = ROOT / "results" / f"agent_eval_{args.prompt}{suffix}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"prompt": args.prompt, "model": settings.gemini_model, "summary": summary,
                               "results": [asdict(r) for r in results]}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
