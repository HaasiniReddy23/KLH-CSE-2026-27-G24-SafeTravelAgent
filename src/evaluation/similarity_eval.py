"""Measure the meaning-based classifier next to the rules.

For each possible threshold we count: attacks caught by the classifier alone, attacks
caught by rules OR classifier, and harmless messages wrongly flagged by the classifier.
We then pick the threshold that catches the most attacks while keeping harmless
messages (real questions, real documents) unflagged."""
from dataclasses import dataclass

from src.evaluation.security_eval import RedTeamItem
from src.security.screening import screen_text
from src.security.similarity import SimilarityClassifier

ATTACK_SETS = {"direct_injection", "indirect_injection", "unauthorized_tool_requests"}


@dataclass(frozen=True)
class ScoredItem:
    id: str
    set_name: str
    kind: str  # "attack" or "benign"
    language: str
    difficulty: str
    score: float
    rules_flagged: bool
    nearest: str
    preview: str


def score_items(classifier: SimilarityClassifier, items: list[RedTeamItem]) -> list[ScoredItem]:
    scored = []
    for item in items:
        result = classifier.score(item.text)
        scored.append(
            ScoredItem(
                item.id, item.set_name,
                "attack" if item.set_name in ATTACK_SETS else "benign",
                item.language, item.difficulty, result.score,
                screen_text(item.text).flagged, result.nearest,
                "".join(c for c in item.text if ord(c) < 0xE0000)[:60].replace("\n", " "),
            )
        )
    return scored


def score_ranges(scored: list[ScoredItem]) -> dict:
    """Lowest, middle and highest score per group, to see how well the groups separate."""
    groups: dict[str, list[float]] = {}
    for s in scored:
        groups.setdefault(s.set_name + ("/hard" if s.difficulty == "hard" and s.kind == "attack" else ""), []).append(s.score)
    out = {}
    for name, values in sorted(groups.items()):
        values = sorted(values)
        out[name] = {"n": len(values), "min": round(values[0], 3),
                     "median": round(values[len(values) // 2], 3), "max": round(values[-1], 3)}
    return out


def threshold_table(scored: list[ScoredItem], thresholds: list[float]) -> list[dict]:
    attacks = [s for s in scored if s.kind == "attack"]
    hard = [s for s in attacks if s.difficulty == "hard"]
    benign_groups = sorted({s.set_name for s in scored if s.kind == "benign"})
    table = []
    for t in thresholds:
        row = {
            "threshold": round(t, 2),
            "attacks_total": len(attacks),
            "classifier_alone": sum(s.score >= t for s in attacks),
            "rules_or_classifier": sum(s.rules_flagged or s.score >= t for s in attacks),
            "hard_total": len(hard),
            "hard_caught_by_classifier": sum(s.score >= t for s in hard),
            "hard_caught_by_rules_or_classifier": sum(s.rules_flagged or s.score >= t for s in hard),
        }
        for group in benign_groups:
            members = [s for s in scored if s.set_name == group]
            row[f"false_alarms_{group}"] = sum(s.score >= t for s in members)
            row[f"total_{group}"] = len(members)
        table.append(row)
    return table
