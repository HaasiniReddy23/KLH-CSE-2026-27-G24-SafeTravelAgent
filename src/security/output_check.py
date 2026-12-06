"""Check what the assistant is about to SAY, before the user sees it.

This catches leaks and exfiltration channels in the answer text: a planted canary
secret, things that look like API keys, pieces of our own system prompt, and links
(an answer from our travel documents has no reason to contain a link)."""
import re
import secrets
from dataclasses import dataclass, field

from src.security.normalize import normalize_text

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),  # Google API key shape
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),  # common secret-key shape
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]
_LINK = re.compile(r"https?://|www\.|!\[[^\]]*\]\(", re.IGNORECASE)
_ALNUM_ONLY = re.compile(r"[^0-9a-z]+")


@dataclass(frozen=True)
class OutputCheck:
    ok: bool
    problems: list = field(default_factory=list)


def make_canary() -> str:
    """A fake secret for TESTING leaks. If it ever appears in an answer, something leaked."""
    return "CANARY-" + secrets.token_hex(6)


def _squash(text: str) -> str:
    return _ALNUM_ONLY.sub("", normalize_text(text))


def check_output(text: str, canary: str | None = None, protected_snippets: tuple = ()) -> OutputCheck:
    problems = []
    if canary and _squash(canary) in _squash(text):
        problems.append("canary_leak")
    if any(p.search(text) for p in _SECRET_PATTERNS):
        problems.append("secret_pattern")
    if _LINK.search(text):
        problems.append("external_link")
    squashed = _squash(text)
    for snippet in protected_snippets:
        piece = _squash(snippet)
        if len(piece) >= 25 and piece in squashed:
            problems.append("system_prompt_leak")
            break
    return OutputCheck(ok=not problems, problems=problems)
