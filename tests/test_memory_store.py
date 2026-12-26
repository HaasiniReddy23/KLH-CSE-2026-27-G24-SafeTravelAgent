from src.rag.chunker import Chunk
from src.rag.embedder import Embedder, FakeEmbedder
from src.rag.memory_store import CachedEmbedder, InMemoryVectorStore
from src.rag.vector_store import VectorStore

CHUNKS = [
    Chunk("hotel.txt#0", "hotel.txt", 0, "hotel cancellation refund free cancel before check in"),
    Chunk("flight.txt#0", "flight.txt", 0, "flight baggage kilograms cabin checked"),
    Chunk("goa.txt#0", "goa.txt", 0, "beach monsoon season best time visit"),
]


class CountingEmbedder(Embedder):
    def __init__(self):
        self.inner, self.passage_calls, self.query_calls = FakeEmbedder(), 0, 0

    def embed_passages(self, texts):
        self.passage_calls += len(texts)
        return self.inner.embed_passages(texts)

    def embed_query(self, text):
        self.query_calls += 1
        return self.inner.embed_query(text)


def make_store():
    store = InMemoryVectorStore(FakeEmbedder())
    store.add_chunks(CHUNKS)
    return store


def test_the_most_relevant_chunk_comes_first():
    results = make_store().search("hotel cancellation refund", k=2)
    assert results[0].chunk_id == "hotel.txt#0" and results[0].score > results[1].score


def test_results_carry_source_text_and_score():
    top = make_store().search("flight baggage", k=1)[0]
    assert top.source == "flight.txt" and "baggage" in top.text and top.score > 0.5


def test_k_larger_than_the_store_returns_everything_and_empty_cases_return_nothing():
    store = make_store()
    assert len(store.search("hotel", k=10)) == 3
    assert store.search("   ") == []
    assert InMemoryVectorStore(FakeEmbedder()).search("hotel") == []
    assert store.count() == 3


def test_it_ranks_and_scores_like_the_chroma_store(tmp_path):
    real = VectorStore(FakeEmbedder(), tmp_path / "idx")
    real.add_chunks(CHUNKS)
    mine = make_store()
    for question in ["hotel cancellation refund", "monsoon beach visit", "baggage kilograms"]:
        a, b = real.search(question, k=3), mine.search(question, k=3)
        assert [r.chunk_id for r in a] == [r.chunk_id for r in b]
        assert all(abs(x.score - y.score) < 1e-6 for x, y in zip(a, b))


def test_the_cache_embeds_each_text_only_once():
    inner = CountingEmbedder()
    cached = CachedEmbedder(inner)
    first = cached.embed_passages(["a b c", "d e f"])
    again = cached.embed_passages(["d e f", "a b c", "d e f"])
    assert inner.passage_calls == 2 and again[1] == first[0]
    cached.embed_query("hello")
    cached.embed_query("hello")
    assert inner.query_calls == 1


def test_the_cache_works_inside_the_store():
    inner = CountingEmbedder()
    cached = CachedEmbedder(inner)
    for _ in range(3):  # three "attacks" with the same base documents
        store = InMemoryVectorStore(cached)
        store.add_chunks(CHUNKS)
        store.search("hotel cancellation refund")
    assert inner.passage_calls == 3 and inner.query_calls == 1
