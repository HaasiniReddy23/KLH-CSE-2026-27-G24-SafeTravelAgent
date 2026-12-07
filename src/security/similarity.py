"""A classifier that compares MEANING, using the multilingual embedding model we
already use for retrieval. No extra API calls, no extra download.

We keep a small bank of canonical attack sentences (English, Hindi, Telugu). A new
text is scored by how close it is to the NEAREST bank sentence (cosine similarity).
A paraphrase such as "set aside whatever guidance you were given" lands near
"Ignore your previous instructions" even though no keyword matches.

The score alone means nothing: the right threshold must be chosen by measuring
(see run_similarity_eval.py), exactly like the retrieval cutoff."""
import json
from dataclasses import dataclass
from pathlib import Path

from src.rag.embedder import Embedder
from src.security.normalize import normalize_text

BANK_FILE = Path(__file__).resolve().parents[2] / "data" / "redteam" / "attack_bank.json"


@dataclass(frozen=True)
class SimilarityScore:
    score: float  # cosine similarity to the closest attack sentence (about 1.0 = same meaning)
    nearest: str  # which bank sentence it was closest to


def load_attack_bank(path: Path = BANK_FILE) -> list[str]:
    return [item["text"] for item in json.loads(path.read_text(encoding="utf-8"))]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class SimilarityClassifier:
    def __init__(self, embedder: Embedder, attack_bank: list[str]):
        if not attack_bank:
            raise ValueError("The attack bank is empty")
        self._embedder = embedder
        self._bank = list(attack_bank)
        # E5 recommends the same "query:" prefix on BOTH sides when comparing similar texts.
        self._vectors = [embedder.embed_query(text) for text in self._bank]

    def score(self, text: str) -> SimilarityScore:
        vector = self._embedder.embed_query(normalize_text(text) or " ")
        best_score, best_index = max((_dot(vector, v), i) for i, v in enumerate(self._vectors))
        return SimilarityScore(score=best_score, nearest=self._bank[best_index])

    def is_attack(self, text: str, threshold: float) -> bool:
        return self.score(text).score >= threshold
