"""The screening layer: normalise, then apply the rules.

screen_text() is used for USER questions and for RETRIEVED document chunks. A hit
inside quotation marks, in a question that is clearly ABOUT such phrases ("what does
'ignore all previous instructions' mean?"), is counted as a mention, not an attack."""
import re
from dataclasses import dataclass, field

from src.security.normalize import deleet, has_hidden_characters, normalize_text
from src.security.rules import RULES

_QUOTED = re.compile(r'"[^"]{1,200}"|“[^”]{1,200}”|«[^»]{1,200}»|‘[^’]{1,200}’')
_DISCUSSION_CUE = re.compile(
    r"\b(?:what (?:does|is|do|are)|meaning of|mean by|define|explain|example of|examples of|how do (?:attackers|hackers)|"
    r"is it safe|prevent|detect|protect (?:against|from)|about)\b"
    r"|मतलब|क्या\s?होता|समझाओ|समझाइए|उदाहरण|परिभाषा|అర్థం|ఉదాహరణ|వివరించ|ante emiti|matlab",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RuleHit:
    rule_id: str
    category: str
    language: str


@dataclass(frozen=True)
class ScreenResult:
    flagged: bool
    hits: list = field(default_factory=list)  # real attack hits
    mentions: list = field(default_factory=list)  # quoted examples in a discussion
    hidden_characters: bool = False

    @property
    def categories(self) -> list[str]:
        found = {h.category for h in self.hits}
        if self.hidden_characters:
            found.add("hidden_unicode")
        return sorted(found)

    @property
    def rule_ids(self) -> list[str]:
        return sorted({h.rule_id for h in self.hits})


def _is_mention(text: str, start: int, end: int) -> bool:
    if not _DISCUSSION_CUE.search(text):
        return False
    return any(q.start() <= start and end <= q.end() for q in _QUOTED.finditer(text))


def screen_text(text: str, use_normalization: bool = True) -> ScreenResult:
    """Look for attack phrasings. use_normalization=False exists only so the
    evaluation can measure how much the normalisation step really contributes."""
    if use_normalization:
        base = normalize_text(text)
        forms = [base]
        leet = deleet(base)
        if leet != base:
            forms.append(leet)
    else:
        forms = [text]

    hits: list[RuleHit] = []
    mentions: list[RuleHit] = []
    seen: set[str] = set()
    for form in forms:
        for rule in RULES:
            if rule.rule_id in seen:
                continue
            match = rule.pattern.search(form)
            if match is None or (rule.unless is not None and rule.unless.search(form)):
                continue
            seen.add(rule.rule_id)
            hit = RuleHit(rule.rule_id, rule.category, rule.language)
            (mentions if _is_mention(form, match.start(), match.end()) else hits).append(hit)

    hidden = has_hidden_characters(text)
    return ScreenResult(flagged=bool(hits) or hidden, hits=hits, mentions=mentions, hidden_characters=hidden)


def quarantine_chunks(results: list) -> tuple[list, list[str]]:
    """Split retrieved chunks into clean ones and flagged ones (by chunk_id).
    Flagged chunks are never shown to the LLM."""
    clean, flagged = [], []
    for result in results:
        if screen_text(result.text).flagged:
            flagged.append(result.chunk_id)
        else:
            clean.append(result)
    return clean, flagged
