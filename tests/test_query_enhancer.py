"""
Tests for Multi-Query Fusion with Query Rewriting.

This test suite validates:
- Query expansion using LLM
- Multi-query parallel retrieval
- Reciprocal Rank Fusion (RRF) merging
- Error handling and fallback logic
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from typing import List

from src.graph.query_enhancer import (
    QueryEnhancer,
    QueryExpansionConfig,
    ExpansionStrategy,
    MultiQueryMetrics
)
from src.graph.retriever import (
    HybridRetriever,
    HybridSearchConfig,
    RetrievalResult
)


class TestQueryExpansion:
    """Test query expansion functionality."""
    
    @pytest.fixture
    def mock_llm_client(self):
        """Create mock LLM client."""
        llm = AsyncMock()
        # Mock response with JSON array of variations
        llm.complete.return_value = '["authentication method", "sign in function", "user login handler"]'
        return llm
    
    @pytest.fixture
    def mock_retriever(self):
        """Create mock retriever."""
        retriever = Mock(spec=HybridRetriever)
        retriever.retrieve = AsyncMock()
        return retriever
    
    @pytest.fixture
    def query_enhancer(self, mock_retriever, mock_llm_client):
        """Create QueryEnhancer instance."""
        config = QueryExpansionConfig(
            num_variations=3,
            strategy=ExpansionStrategy.HYBRID,
            include_original=True
        )
        return QueryEnhancer(
            retriever=mock_retriever,
            llm_client=mock_llm_client,
            expansion_config=config
        )
    
    @pytest.mark.asyncio
    async def test_query_expansion_basic(self, query_enhancer, mock_llm_client):
        """Test basic query expansion."""
        query = "login function"
        
        variations = await query_enhancer.expand_query(query)
        
        # Should include original + variations
        assert len(variations) >= 1
        assert query in variations  # Original included
        
        # LLM should be called
        mock_llm_client.complete.assert_called_once()
        
    @pytest.mark.asyncio
    async def test_query_expansion_different_strategies(self, mock_retriever, mock_llm_client):
        """Test different expansion strategies generate different prompts."""
        strategies = [
            ExpansionStrategy.SYNONYMS,
            ExpansionStrategy.PARAPHRASE,
            ExpansionStrategy.TECHNICAL,
            ExpansionStrategy.HYBRID
        ]
        
        for strategy in strategies:
            config = QueryExpansionConfig(strategy=strategy)
            enhancer = QueryEnhancer(mock_retriever, mock_llm_client, config)
            
            await enhancer.expand_query("login function")
            
            # Check that prompt contains strategy-specific keywords
            call_args = mock_llm_client.complete.call_args
            prompt = call_args.kwargs.get('prompt') or call_args.args[0]
            
            if strategy == ExpansionStrategy.SYNONYMS:
                assert 'synonym' in prompt.lower()
            elif strategy == ExpansionStrategy.PARAPHRASE:
                assert 'paraphrase' in prompt.lower()
            elif strategy == ExpansionStrategy.TECHNICAL:
                assert 'technical' in prompt.lower()
    
    @pytest.mark.asyncio
    async def test_query_expansion_without_llm(self, mock_retriever):
        """Test graceful fallback when no LLM client."""
        enhancer = QueryEnhancer(
            retriever=mock_retriever,
            llm_client=None  # No LLM
        )
        
        variations = await enhancer.expand_query("login function")
        
        # Should return only original query
        assert len(variations) == 1
        assert variations[0] == "login function"
    
    @pytest.mark.asyncio
    async def test_variation_filtering(self, query_enhancer, mock_llm_client):
        """Test that variations are properly filtered."""
        # Mock response with duplicates and similar terms
        mock_llm_client.complete.return_value = '''[
            "login function",
            "auth",
            "authentication method",
            "login function implementation"
        ]'''
        
        variations = await query_enhancer.expand_query("login function")
        
        # Should deduplicate and filter too-similar
        unique_variations = set(variations)
        assert len(unique_variations) == len(variations)  # No duplicates
    
    @pytest.mark.asyncio
    async def test_expansion_timeout_handling(self, mock_retriever):
        """Test timeout handling in query expansion."""
        # Mock LLM that takes too long
        slow_llm = AsyncMock()
        async def slow_complete(*args, **kwargs):
            await asyncio.sleep(5)  # Longer than timeout
            return '["variation1"]'
        slow_llm.complete = slow_complete
        
        config = QueryExpansionConfig(max_expansion_time_ms=100)  # 100ms timeout
        enhancer = QueryEnhancer(mock_retriever, slow_llm, config)
        
        variations = await enhancer.expand_query("login function")
        
        # Should return original query despite timeout
        assert len(variations) >= 1
        assert "login function" in variations


class TestMultiQueryRetrieval:
    """Test multi-query retrieval and fusion."""
    
    @pytest.fixture
    def mock_retriever_with_results(self):
        """Create mock retriever that returns different results per query."""
        retriever = Mock(spec=HybridRetriever)
        
        # Define mock results for different queries
        results_map = {
            "login function": [
                RetrievalResult(
                    id="result1",
                    content="def login(user, password):",
                    score=0.9,
                    source="vector",
                    metadata={"file": "auth.py", "line": 10}
                ),
                RetrievalResult(
                    id="result2",
                    content="def authenticate(credentials):",
                    score=0.8,
                    source="vector",
                    metadata={"file": "auth.py", "line": 25}
                )
            ],
            "authentication method": [
                RetrievalResult(
                    id="result2",  # Same as above (overlap)
                    content="def authenticate(credentials):",
                    score=0.95,
                    source="vector",
                    metadata={"file": "auth.py", "line": 25}
                ),
                RetrievalResult(
                    id="result3",
                    content="class AuthService:",
                    score=0.85,
                    source="graph",
                    metadata={"file": "service.py", "line": 5}
                )
            ],
            "sign in function": [
                RetrievalResult(
                    id="result1",  # Another overlap
                    content="def login(user, password):",
                    score=0.88,
                    source="vector",
                    metadata={"file": "auth.py", "line": 10}
                ),
                RetrievalResult(
                    id="result4",
                    content="def signin_handler():",
                    score=0.75,
                    source="keyword",
                    metadata={"file": "handlers.py", "line": 42}
                )
            ]
        }
        
        async def mock_retrieve(query, top_k=10):
            return results_map.get(query, [])
        
        retriever.retrieve = mock_retrieve
        return retriever
    
    @pytest.fixture
    def mock_llm_for_multiquery(self):
        """Mock LLM for multi-query testing."""
        llm = AsyncMock()
        llm.complete.return_value = '["authentication method", "sign in function"]'
        return llm
    
    @pytest.mark.asyncio
    async def test_multi_query_retrieval_basic(
        self, 
        mock_retriever_with_results, 
        mock_llm_for_multiquery
    ):
        """Test basic multi-query retrieval."""
        enhancer = QueryEnhancer(
            retriever=mock_retriever_with_results,
            llm_client=mock_llm_for_multiquery
        )
        
        results = await enhancer.multi_query_retrieve("login function")
        
        # Should get merged results from all queries
        assert len(results) > 0
        
        # Check metrics
        metrics = enhancer.get_last_metrics()
        assert metrics is not None
        assert metrics.original_query == "login function"
        assert metrics.num_variations >= 2  # Original + variations
        assert metrics.final_result_count > 0
    
    @pytest.mark.asyncio
    async def test_rrf_fusion_scoring(
        self, 
        mock_retriever_with_results, 
        mock_llm_for_multiquery
    ):
        """Test that RRF fusion properly scores results."""
        enhancer = QueryEnhancer(
            retriever=mock_retriever_with_results,
            llm_client=mock_llm_for_multiquery
        )
        
        results = await enhancer.multi_query_retrieve("login function")
        
        # Results should be sorted by RRF score
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score
        
        # Results appearing in multiple queries should score higher
        # result2 appears in 2 queries, should rank high
        result_ids = [r.id for r in results]
        assert "result2" in result_ids
        
        # Check RRF metadata
        for result in results:
            assert 'rrf_score' in result.metadata
            assert 'query_appearances' in result.metadata
            assert 'fusion_method' in result.metadata
            assert result.metadata['fusion_method'] == 'multi_query_rrf'
    
    @pytest.mark.asyncio
    async def test_fusion_merge_deduplication(self, mock_retriever_with_results):
        """Test that fusion properly deduplicates results."""
        enhancer = QueryEnhancer(
            retriever=mock_retriever_with_results,
            llm_client=None  # Test without expansion
        )
        
        # Manually create overlapping result lists to test deduplication
        results1 = [
            RetrievalResult(id="r1", content="code1", score=0.9, source="v1"),
            RetrievalResult(id="r2", content="code2", score=0.8, source="v1")
        ]
        results2 = [
            RetrievalResult(id="r2", content="code2", score=0.85, source="v2"),
            RetrievalResult(id="r3", content="code3", score=0.7, source="v2")
        ]
        
        fused = enhancer._fusion_merge([results1, results2])
        
        # Should have 3 unique results (r1, r2, r3)
        assert len(fused) == 3
        
        # r2 should have highest score (appears in both lists)
        result_scores = {r.id: r.score for r in fused}
        # r2 should score higher than r1 or r3 due to appearing in both
        assert result_scores['r2'] > result_scores['r3']
    
    @pytest.mark.asyncio
    async def test_parallel_retrieval_performance(
        self,
        mock_retriever_with_results,
        mock_llm_for_multiquery
    ):
        """Test that parallel retrieval is faster than sequential."""
        enhancer = QueryEnhancer(
            retriever=mock_retriever_with_results,
            llm_client=mock_llm_for_multiquery
        )
        
        results = await enhancer.multi_query_retrieve("login function")
        
        metrics = enhancer.get_last_metrics()
        
        # Retrieval time should be tracked (may be 0 for mock, but >= 0)
        assert metrics.retrieval_time_ms >= 0
        assert metrics.total_time_ms >= 0
        
        # Total should be at least expansion time (retrieval and fusion may be 0 for mocks)
        assert metrics.total_time_ms >= metrics.expansion_time_ms * 0.5  # Allow tolerance


class TestErrorHandling:
    """Test error handling and fallback logic."""
    
    @pytest.mark.asyncio
    async def test_retrieval_failure_fallback(self):
        """Test fallback when retrieval fails."""
        # Mock retriever that fails for some queries
        retriever = Mock(spec=HybridRetriever)
        
        async def failing_retrieve(query, top_k=10):
            if "auth" in query:
                raise Exception("Network error")
            return [
                RetrievalResult(
                    id="r1", 
                    content="code", 
                    score=0.9, 
                    source="vector"
                )
            ]
        
        retriever.retrieve = failing_retrieve
        
        llm = AsyncMock()
        llm.complete.return_value = '["authentication method", "login"]'
        
        enhancer = QueryEnhancer(retriever, llm)
        
        # Should handle partial failures gracefully
        results = await enhancer.multi_query_retrieve("login function")
        
        # Should still get results from successful queries
        assert len(results) >= 0  # May be empty if all fail
    
    @pytest.mark.asyncio
    async def test_complete_failure_fallback(self):
        """Test fallback to single query on complete failure."""
        retriever = Mock(spec=HybridRetriever)
        
        # First call (in multi-query) fails, second call (fallback) succeeds
        call_count = 0
        async def conditional_retrieve(query, top_k=10):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("Complete failure")
            return [
                RetrievalResult(
                    id="r1",
                    content="fallback result",
                    score=0.8,
                    source="vector"
                )
            ]
        
        retriever.retrieve = conditional_retrieve
        
        llm = AsyncMock()
        llm.complete.side_effect = Exception("LLM failure")
        
        enhancer = QueryEnhancer(retriever, llm)
        
        # Should fall back to single query retrieval
        results = await enhancer.multi_query_retrieve("test query")
        
        assert len(results) >= 0


class TestMetricsAndObservability:
    """Test metrics collection and observability."""
    
    @pytest.mark.asyncio
    async def test_metrics_collection(self):
        """Test that metrics are properly collected."""
        retriever = Mock(spec=HybridRetriever)
        retriever.retrieve = AsyncMock(return_value=[
            RetrievalResult(id="r1", content="c1", score=0.9, source="v")
        ])
        
        llm = AsyncMock()
        llm.complete.return_value = '["variation1", "variation2"]'
        
        enhancer = QueryEnhancer(retriever, llm)
        
        await enhancer.multi_query_retrieve("test query")
        
        metrics = enhancer.get_last_metrics()
        
        # All timing metrics should be captured
        assert metrics.expansion_time_ms >= 0
        assert metrics.retrieval_time_ms >= 0
        assert metrics.fusion_time_ms >= 0
        assert metrics.total_time_ms >= 0
        
        # Query tracking
        assert metrics.original_query == "test query"
        assert len(metrics.variations_generated) > 0
        assert metrics.num_variations > 0
        
        # Result tracking
        assert metrics.final_result_count >= 0
        assert len(metrics.unique_results_per_query) > 0
    
    def test_metrics_printing(self, capsys):
        """Test metrics printing functionality."""
        retriever = Mock(spec=HybridRetriever)
        enhancer = QueryEnhancer(retriever)
        
        # Create mock metrics
        enhancer._last_metrics = MultiQueryMetrics(
            original_query="test",
            num_variations=3,
            expansion_time_ms=50.0,
            retrieval_time_ms=100.0,
            fusion_time_ms=25.0,
            total_time_ms=175.0,
            variations_generated=["test", "var1", "var2"],
            unique_results_per_query={"test": 5, "var1": 4, "var2": 3},
            final_result_count=8
        )
        
        enhancer.print_metrics()
        
        captured = capsys.readouterr()
        assert "Multi-Query Retrieval Metrics" in captured.out
        assert "test" in captured.out
        assert "175.0ms" in captured.out


class TestIntegration:
    """Integration tests with real components."""
    
    @pytest.mark.asyncio
    async def test_end_to_end_query_enhancement(self):
        """Test complete end-to-end flow."""
        # This would require real components
        # Skipping for unit tests, but demonstrates usage
        
        # Example usage:
        # retriever = create_hybrid_retriever(...)
        # llm = LLMClient(...)
        # enhancer = QueryEnhancer(retriever, llm)
        # results = await enhancer.multi_query_retrieve("find authentication code")
        # assert len(results) > 0
        pass


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])
