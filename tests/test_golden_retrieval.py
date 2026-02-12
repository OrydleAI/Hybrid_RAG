"""
Golden Retrieval Tests — Phase 5 Test Suite.
Validates that the retrieval pipeline returns correct results for known queries
against a controlled code corpus. Tests cover vector search, hybrid search,
intent classification, and the reranking pipeline.
"""
import pytest
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.storage.vector_store import (
    InMemoryVectorStore,
    VectorStoreConfig,
    SearchResult,
    BM25SparseIndex,
    HybridVectorStore,
    FAISSVectorStore,
    FAISSConfig,
    BidirectionalEntityIndex,
)
from src.models.symbols import Chunk
from src.embeddings.embedding_generator import EmbeddingResult
from src.graph.query_intelligence import (
    IntentClassifier,
    ContextReranker,
    RetrievalPolicyEngine,
    QueryIntent,
    QueryScope,
    ClassifiedQuery,
)
from src.core.observability import QueryTracer, MetricsCollector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunk(cid: str, code: str, file: str = "main.py", ctype: str = "function"):
    return Chunk(id=cid, code=code, metadata={"type": ctype, "file": file})


def _make_embedding(cid: str, vec: list, dim: int = 4):
    return EmbeddingResult(
        chunk_id=cid, embedding=vec, model="mock", dimensions=dim, token_count=10
    )


SAMPLE_CHUNKS = [
    _make_chunk("c1", "def authenticate(user, password): ..."),
    _make_chunk("c2", "class DatabaseConnection:\n    def connect(self): ..."),
    _make_chunk("c3", "def calculate_tax(amount, rate): return amount * rate"),
    _make_chunk("c4", "async def fetch_api_data(url): ..."),
    _make_chunk("c5", "class Logger:\n    def log(self, message): ..."),
]
SAMPLE_EMBEDDINGS = [
    _make_embedding("c1", [1.0, 0.0, 0.0, 0.0]),
    _make_embedding("c2", [0.0, 1.0, 0.0, 0.0]),
    _make_embedding("c3", [0.0, 0.0, 1.0, 0.0]),
    _make_embedding("c4", [0.7, 0.0, 0.0, 0.7]),
    _make_embedding("c5", [0.0, 0.5, 0.5, 0.0]),
]


# ====================================================================
# 1. In-Memory Vector Store golden tests
# ====================================================================


class TestGoldenInMemoryVectorStore:
    @pytest.fixture
    def store(self):
        return InMemoryVectorStore(VectorStoreConfig(dimensions=4))

    @pytest.mark.asyncio
    async def test_exact_match_returns_top(self, store):
        """An exact embedding query should return the matching chunk first."""
        await store.initialize()
        await store.store_embeddings(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)

        results = await store.search([1.0, 0.0, 0.0, 0.0], limit=1)
        assert len(results) == 1
        assert results[0].chunk_id == "c1"
        assert results[0].score > 0.99

    @pytest.mark.asyncio
    async def test_nearest_neighbour_ranking(self, store):
        """Similar embeddings should rank above dissimilar ones."""
        await store.initialize()
        await store.store_embeddings(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)

        results = await store.search([0.9, 0.0, 0.0, 0.1], limit=3)
        ids = [r.chunk_id for r in results]
        # c1 (1,0,0,0) should be closest to (0.9,0,0,0.1); c4 second
        assert ids[0] == "c1"

    @pytest.mark.asyncio
    async def test_filter_by_file(self, store):
        """Filters should restrict results to matching metadata."""
        chunks = SAMPLE_CHUNKS[:2] + [
            _make_chunk("c_other", "def other(): ...", file="other.py")
        ]
        embeddings = SAMPLE_EMBEDDINGS[:2] + [
            _make_embedding("c_other", [0.5, 0.5, 0.0, 0.0])
        ]
        await store.initialize()
        await store.store_embeddings(chunks, embeddings)

        results = await store.search([0.5, 0.5, 0.0, 0.0], filters={"file": "other.py"})
        assert all(r.chunk_id == "c_other" for r in results)

    @pytest.mark.asyncio
    async def test_delete_removes_from_results(self, store):
        """Deleted chunks must not appear in future searches."""
        await store.initialize()
        await store.store_embeddings(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)
        await store.delete(["c1"])

        results = await store.search([1.0, 0.0, 0.0, 0.0], limit=5)
        ids = [r.chunk_id for r in results]
        assert "c1" not in ids

    @pytest.mark.asyncio
    async def test_empty_store_returns_empty(self, store):
        """Search on an empty store should return an empty list."""
        await store.initialize()
        results = await store.search([1.0, 0.0, 0.0, 0.0])
        assert results == []


# ====================================================================
# 2. BM25 Sparse Index golden tests
# ====================================================================


class TestGoldenBM25:

    def test_exact_term_match(self):
        """A query for 'authenticate' should rank the auth chunk highest."""
        idx = BM25SparseIndex()
        docs = {
            "c1": "def authenticate user password login",
            "c2": "class database connection pool",
            "c3": "def calculate tax amount rate financial",
        }
        for cid, text in docs.items():
            idx.add_document(cid, text)

        results = idx.search("authenticate login")
        assert len(results) > 0
        assert results[0].chunk_id == "c1"

    def test_no_match_returns_empty(self):
        """Searching for a term absent from all docs should return nothing."""
        idx = BM25SparseIndex()
        idx.add_document("c1", "hello world python")

        results = idx.search("kubernetes orchestration")
        assert results == []

    def test_multiple_documents_ranked(self):
        """Documents sharing query terms should both appear, top first."""
        idx = BM25SparseIndex()
        idx.add_document("c1", "python async await coroutine")
        idx.add_document("c2", "python sync blocking thread")
        idx.add_document("c3", "java spring boot")

        results = idx.search("python async")
        ids = [r.chunk_id for r in results]
        assert "c1" in ids
        assert "c3" not in ids  # java — no overlap


# ====================================================================
# 3. Intent Classification golden tests
# ====================================================================


class TestGoldenIntentClassifier:

    @pytest.fixture
    def classifier(self):
        return IntentClassifier()

    def test_code_lookup_intent(self, classifier):
        query = "find the authenticate function"
        result = classifier.classify(query)
        assert result.intent == QueryIntent.CODE_LOOKUP

    def test_debugging_intent(self, classifier):
        query = "fix the NullPointerError in the login function"
        result = classifier.classify(query)
        assert result.intent == QueryIntent.DEBUGGING

    def test_architecture_intent(self, classifier):
        query = "show the payment system architecture"
        result = classifier.classify(query)
        assert result.intent == QueryIntent.ARCHITECTURE

    def test_explanation_intent(self, classifier):
        query = "what is the purpose of the caching layer"
        result = classifier.classify(query)
        assert result.intent == QueryIntent.EXPLANATION

    def test_entity_extraction(self, classifier):
        query = "find the DatabaseConnection class in pool.py"
        result = classifier.classify(query)
        assert "DatabaseConnection" in result.entities

    def test_scope_detection(self, classifier):
        query = "show me all classes in the repository"
        result = classifier.classify(query)
        assert result.scope in (QueryScope.REPOSITORY, QueryScope.GLOBAL)


# ====================================================================
# 4. Reranker golden tests
# ====================================================================


class TestGoldenContextReranker:

    @pytest.fixture
    def reranker(self):
        return ContextReranker()

    def test_rerank_boosts_relevant(self, reranker):
        """Chunks containing query terms should be boosted."""
        results = [
            {"content": "def authenticate(user, pw): ...", "score": 0.5, "metadata": {}},
            {"content": "class Logger: pass", "score": 0.6, "metadata": {}},
        ]
        ranked = reranker.rerank(results=results, query="authenticate")
        # The auth chunk should score higher after reranking despite lower original score
        assert ranked[0].content == "def authenticate(user, pw): ..."

    def test_rerank_respects_max_results(self, reranker):
        """max_results should truncate output."""
        results = [
            {"content": f"chunk {i}", "score": 0.5, "metadata": {}}
            for i in range(10)
        ]
        ranked = reranker.rerank(results=results, query="chunk", max_results=3)
        assert len(ranked) == 3

    def test_rerank_empty_input(self, reranker):
        """Empty input list should return empty output."""
        ranked = reranker.rerank(results=[], query="test")
        assert ranked == []


# ====================================================================
# 5. Retrieval Policy Engine golden tests
# ====================================================================


class TestGoldenRetrievalPolicy:

    @pytest.fixture
    def engine(self):
        return RetrievalPolicyEngine()

    def test_code_lookup_policy(self, engine):
        cq = ClassifiedQuery(
            original="find function foo",
            intent=QueryIntent.CODE_LOOKUP,
            scope=QueryScope.FUNCTION,
            confidence=0.9,
        )
        policy = engine.get_policy(cq)
        assert policy.vector_weight >= 0.3
        assert policy.rerank is True

    def test_debugging_uses_graph(self, engine):
        cq = ClassifiedQuery(
            original="why does this crash?",
            intent=QueryIntent.DEBUGGING,
            scope=QueryScope.FILE,
            confidence=0.8,
        )
        policy = engine.get_policy(cq)
        assert policy.graph_weight > 0

    def test_architecture_community_context(self, engine):
        cq = ClassifiedQuery(
            original="how is the system structured?",
            intent=QueryIntent.ARCHITECTURE,
            scope=QueryScope.REPOSITORY,
            confidence=0.9,
        )
        policy = engine.get_policy(cq)
        assert policy.use_community_context is True


# ====================================================================
# 6. Bidirectional Entity Index golden tests
# ====================================================================


class TestGoldenBidirectionalEntityIndex:

    def test_add_and_lookup(self):
        idx = BidirectionalEntityIndex()
        idx.add_mapping("entity_UserService", "chunk_1")
        idx.add_mapping("entity_UserService", "chunk_2")
        idx.add_mapping("entity_AuthService", "chunk_2")

        chunks = idx.get_chunks_for_entity("entity_UserService")
        assert set(chunks) == {"chunk_1", "chunk_2"}
        entities = idx.get_entities_for_chunk("chunk_2")
        assert set(entities) == {"entity_UserService", "entity_AuthService"}

    def test_empty_lookup_returns_empty(self):
        idx = BidirectionalEntityIndex()
        assert idx.get_chunks_for_entity("nonexistent") == []
        assert idx.get_entities_for_chunk("nonexistent") == []


# ====================================================================
# 7. QueryTracer & MetricsCollector golden tests
# ====================================================================


class TestGoldenObservability:

    def test_tracer_round_trip(self):
        tracer = QueryTracer()
        trace = tracer.start_trace("test query")
        assert trace.query == "test query"

        from src.core.observability import SpanKind
        span = trace.create_span("retrieval", kind=SpanKind.RETRIEVAL)
        span.finish()

        result = tracer.finish_trace(trace.trace_id)
        assert result is not None
        assert result["span_count"] == 1

    def test_metrics_counter_and_histogram(self):
        m = MetricsCollector()
        m.increment("queries.total")
        m.increment("queries.total")
        m.record("latency", 50.0)
        m.record("latency", 100.0)

        assert m.get_counter("queries.total") == 2
        stats = m.get_histogram_stats("latency")
        assert stats["count"] == 2
        assert stats["mean"] == 75.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
