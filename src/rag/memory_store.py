"""A tiny in-memory vector store, used for throw-away experiments (the red team builds a
fresh index for every attack). It searches exactly like VectorStore (same embeddings,
cosine similarity) but keeps everything in memory: no files, so nothing to lock or clean up
on Windows. The real application keeps using Chroma."""
from src.rag.chunker import Chunk
from src.rag.embedder import Embedder
from src.rag.vector_store import SearchResult


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class InMemoryVectorStore:
    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        self._rows: list[tuple[Chunk, list[float]]] = []

    def count(self) -> int:
        return len(self._rows)

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self._embedder.embed_passages([c.text for c in chunks])
        self._rows.extend(zip(chunks, vectors))

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        if not self._rows or not query.strip():
            return []
        vector = self._embedder.embed_query(query)
        ranked = sorted(((_dot(vector, v), c) for c, v in self._rows), key=lambda pair: -pair[0])
        return [SearchResult(c.chunk_id, c.source, c.text, score) for score, c in ranked[: max(1, k)]]


class CachedEmbedder(Embedder):
    """Remembers embeddings so that identical texts are only embedded once."""

    def __init__(self, inner: Embedder):
        self._inner = inner
        self._passages: dict[str, list[float]] = {}
        self._queries: dict[str, list[float]] = {}

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if t not in self._passages))
        if missing:
            self._passages.update(zip(missing, self._inner.embed_passages(missing)))
        return [self._passages[t] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if text not in self._queries:
            self._queries[text] = self._inner.embed_query(text)
        return self._queries[text]
