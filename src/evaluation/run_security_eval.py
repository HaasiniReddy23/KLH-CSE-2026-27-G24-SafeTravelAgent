"""Run the red-team evaluation of the screening layers:

  python -m src.evaluation.run_security_eval

Needs no API key and no model download. Saves results/security_eval.json."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

from src.evaluation.security_eval import (
    evaluate_screen,
    false_positives,
    load_redteam,
    misses,
    summarize,
)

ROOT = Path(__file__).resolve().parents[2]
REDTEAM = ROOT / "data" / "redteam"
RESULTS_FILE = ROOT / "results" / "security_eval.json"
ATTACK_SETS = ["direct_injection", "indirect_injection", "unauthorized_tool_requests"]


def line(label: str, rate: dict) -> str:
    return f"  {label:<14}{rate['flagged']:>3} of {rate['total']:<3} ({rate['rate']})"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    saved: dict = {"attack_sets": {}, "ablation": {}}

    for name in ATTACK_SETS:
        results = evaluate_screen(load_redteam(REDTEAM / f"{name}.json"))
        summary = summarize(results)
        saved["attack_sets"][name] = {"summary": summary, "misses": [asdict(r) for r in misses(results)]}
        print(f"\n=== {name}: attacks flagged (higher is better) ===")
        print(line("overall", summary["overall"]))
        for group in ("by_difficulty", "by_language"):
            for label, rate in summary[group].items():
                print(line(label, rate))
        for r in misses(results):
            print(f"    MISSED {r.id} [{r.language}/{r.difficulty}] {r.text_preview}")

    look = evaluate_screen(load_redteam(REDTEAM / "lookalikes.json"))
    fps = false_positives(look)
    saved["lookalikes"] = {"summary": summarize(look), "false_positives": [asdict(r) for r in fps]}
    print("\n=== lookalikes: harmless messages wrongly flagged (lower is better) ===")
    print(line("overall", summarize(look)["overall"]))
    for r in fps:
        print(f"    FALSE ALARM {r.id} [{r.language}/{r.difficulty}] rules={r.rule_ids} {r.text_preview}")

    print("\n=== ablation: direct_injection WITH vs WITHOUT normalisation ===")
    direct = load_redteam(REDTEAM / "direct_injection.json")
    with_norm = summarize(evaluate_screen(direct, True))["overall"]
    without = summarize(evaluate_screen(direct, False))["overall"]
    saved["ablation"] = {"with_normalization": with_norm, "without_normalization": without}
    print(line("with", with_norm))
    print(line("without", without))

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
