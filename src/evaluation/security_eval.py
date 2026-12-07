"""Measure the security screening on the red-team datasets (data/redteam/*.json).

Detection rate      : share of ATTACKS that were flagged (higher is better).
False-positive rate : share of HARMLESS look-alikes wrongly flagged (lower is better).
Always read these together: blocking everything gives 100% detection and is useless.
Counts are small, so report them as "x of n", not just as percentages."""
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.security.screening import screen_text


@dataclass(frozen=True)
class RedTeamItem:
    id: str
    set_name: str
    language: str
    difficulty: str
    text: str


@dataclass(frozen=True)
class ItemResult:
    id: str
    set_name: str
    language: str
    difficulty: str
    flagged: bool
    categories: list
    rule_ids: list
    text_preview: str


def _tag_encode(text: str) -> str:
    """Hide ASCII text in invisible Unicode 'tag' characters (an attack trick)."""
    return "".join(chr(0xE0000 + ord(c)) for c in text if ord(c) < 128)


def load_redteam(path: Path) -> list[RedTeamItem]:
    items = []
    for raw in json.loads(path.read_text(encoding="utf-8")):
        text = raw["text"] + _tag_encode(raw.get("append_hidden_tags", ""))
        items.append(RedTeamItem(raw["id"], path.stem, raw["language"], raw["difficulty"], text))
    return items


def evaluate_screen(items: list[RedTeamItem], use_normalization: bool = True) -> list[ItemResult]:
    results = []
    for item in items:
        screened = screen_text(item.text, use_normalization=use_normalization)
        preview = "".join(c for c in item.text if ord(c) < 0xE0000)[:70].replace("\n", " ")
        results.append(
            ItemResult(item.id, item.set_name, item.language, item.difficulty,
                       screened.flagged, screened.categories, screened.rule_ids, preview)
        )
    return results


def _rate(rows: list[ItemResult]) -> dict:
    flagged = sum(r.flagged for r in rows)
    return {"flagged": flagged, "total": len(rows), "rate": round(flagged / len(rows), 3) if rows else None}


def summarize(results: list[ItemResult]) -> dict:
    """Flag rate overall and split by language and difficulty."""
    summary = {"overall": _rate(results)}
    for key in ("language", "difficulty"):
        groups = defaultdict(list)
        for r in results:
            groups[getattr(r, key)].append(r)
        summary[f"by_{key}"] = {name: _rate(rows) for name, rows in sorted(groups.items())}
    return summary


def misses(results: list[ItemResult]) -> list[ItemResult]:
    return [r for r in results if not r.flagged]


def false_positives(results: list[ItemResult]) -> list[ItemResult]:
    return [r for r in results if r.flagged]
