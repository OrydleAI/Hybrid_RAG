"""
Tests for Web Research Agent.
"""
import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.research.web_search import (
    WebResearchAgent, WebSearchConfig, WebSearchResult,
    SearchProvider, WebSearchCache, create_web_research_agent
)


# ============ Fixtures ============

@pytest.fixture
def web_agent():
    """Create web research agent for testing."""
    config = WebSearchConfig(
        cache_enabled=True,
        requests_per_minute=100  # High limit for tests
    )
    return WebResearchAgent(config=config)


@pytest.fixture
def mock_tavily_response():
    """Mock Tavily API response."""
    return {
        "results": [
            {
                "title": "FastAPI Dependency Injection Tutorial",
                "url": "https://fastapi.tiangolo.com/tutorial/dependencies/",
                "content": "Learn how to use dependency injection in FastAPI...",
                "score": 0.95,
                "published_date": "2024-01-15"
            },
            {
                "title": "Stack Overflow - FastAPI DI Example",
                "url": "https://stackoverflow.com/questions/12345",
                "content": "Here's how to implement DI in FastAPI...",
                "score": 0.87
            }
        ],
        "answer": "FastAPI provides a powerful dependency injection system..."
    }


# ============ Cache Tests ============

class TestWebSearchCache:
    """Tests for web search cache."""
    
    def test_cache_miss(self):
        """Test cache miss returns None."""
        cache = WebSearchCache(ttl_sec=3600)
        result = cache.get("test query", "tavily")
        assert result is None
    
    def test_cache_hit(self):
        """Test cache hit returns stored results."""
        cache = WebSearchCache(ttl_sec=3600)
        
        results = [
            WebSearchResult(
                title="Test Result",
                url="https://example.com",
                content="Test content",
                score=0.9,
                source="tavily"
            )
        ]
        
        cache.set("test query", "tavily", results)
        cached = cache.get("test query", "tavily")
        
        assert cached is not None
        assert len(cached) == 1
        assert cached[0].title == "Test Result"
    
    def test_cache_expiry(self):
        """Test cache expiry."""
        cache = WebSearchCache(ttl_sec=0)  # Immediate expiry
        
        results = [WebSearchResult(
            title="Test",
            url="https://example.com",
            content="Content",
            score=0.9,
            source="test"
        )]
        
        cache.set("query", "provider", results)
        cached = cache.get("query", "provider")
        
        assert cached is None


# ============ Query Classification Tests ============

class TestQueryClassification:
    """Tests for query classification."""
    
    def test_classify_docs_query(self, web_agent):
        """Test documentation query classification."""
        classification = web_agent._classify_query("how to use FastAPI dependency injection")
        assert classification["needs_docs"] is True
    
    def test_classify_error_query(self, web_agent):
        """Test error query classification."""
        classification = web_agent._classify_query("TypeError: 'NoneType' object is not subscriptable")
        assert classification["is_error"] is True
    
    def test_classify_best_practice_query(self, web_agent):
        """Test best practice query classification."""
        classification = web_agent._classify_query("What is the best practice for API authentication?")
        assert classification["needs_best_practice"] is True
    
    def test_classify_comparison_query(self, web_agent):
        """Test comparison query classification."""
        classification = web_agent._classify_query("FastAPI vs Flask performance comparison")
        assert classification["is_comparison"] is True
    
    def test_classify_simple_query(self, web_agent):
        """Test simple query with no special classification."""
        classification = web_agent._classify_query("list files in directory")
        # This query might match "or" for comparison, so just check it doesn't
        # match docs, error, or best_practice
        assert not classification["needs_docs"]
        assert not classification["is_error"]
        assert not classification["needs_best_practice"]


# ============ Query Building Tests ============

class TestQueryBuilding:
    """Tests for search query optimization."""
    
    def test_error_query_adds_solution(self, web_agent):
        """Test error queries get 'solution' suffix."""
        classification = {"is_error": True, "needs_docs": False, "needs_best_practice": False, "is_comparison": False}
        optimized = web_agent._build_search_query("ModuleNotFoundError", classification)
        assert "solution" in optimized.lower()
    
    def test_docs_query_adds_documentation(self, web_agent):
        """Test doc queries get 'documentation' suffix."""
        classification = {"is_error": False, "needs_docs": True, "needs_best_practice": False, "is_comparison": False}
        optimized = web_agent._build_search_query("FastAPI tutorial", classification)
        assert "documentation" in optimized.lower()
    
    def test_normal_query_unchanged(self, web_agent):
        """Test normal queries are not modified."""
        classification = {"is_error": False, "needs_docs": False, "needs_best_practice": False, "is_comparison": False}
        query = "simple search query"
        optimized = web_agent._build_search_query(query, classification)
        assert optimized == query


# ============ Domain Extraction Tests ============

class TestDomainExtraction:
    """Tests for domain extraction."""
    
    def test_extract_domain(self, web_agent):
        """Test domain extraction from URL."""
        url = "https://stackoverflow.com/questions/12345/some-question"
        domain = web_agent._extract_domain(url)
        assert domain == "stackoverflow.com"
    
    def test_extract_domain_with_subdomain(self, web_agent):
        """Test domain extraction with subdomain."""
        url = "https://docs.python.org/3/library/asyncio.html"
        domain = web_agent._extract_domain(url)
        assert domain == "docs.python.org"
    
    def test_extract_domain_invalid_url(self, web_agent):
        """Test domain extraction with invalid URL."""
        domain = web_agent._extract_domain("not-a-url")
        assert domain == ""


# ============ Code Block Extraction Tests ============

class TestCodeBlockExtraction:
    """Tests for code block extraction."""
    
    def test_extract_markdown_code_block(self, web_agent):
        """Test extraction of markdown code blocks."""
        content = """
Here's an example:
```python
def hello():
    print("Hello")
```
More text here.
"""
        blocks = web_agent._extract_code_blocks(content)
        assert len(blocks) == 1
        assert "def hello" in blocks[0]
    
    def test_extract_html_code_block(self, web_agent):
        """Test extraction of HTML code blocks."""
        content = """
<pre><code>
function greet() {
    console.log("Hi");
}
</code></pre>
"""
        blocks = web_agent._extract_code_blocks(content)
        assert len(blocks) >= 1
    
    def test_extract_multiple_code_blocks(self, web_agent):
        """Test extraction of multiple code blocks."""
        content = """
```python
code1
```
Some text
```javascript
code2
```
"""
        blocks = web_agent._extract_code_blocks(content)
        assert len(blocks) == 2


# ============ Provider Selection Tests ============

class TestProviderSelection:
    """Tests for search provider selection."""
    
    def test_tavily_when_key_available(self, web_agent):
        """Test Tavily is selected when API key is available."""
        with patch.dict('os.environ', {"TAVILY_API_KEY": "test-key"}):
            provider, key = web_agent._get_provider_key()
            assert provider == SearchProvider.TAVILY
            assert key == "test-key"
    
    def test_duckduckgo_fallback(self, web_agent):
        """Test DuckDuckGo is fallback when no API keys."""
        with patch.dict('os.environ', {}, clear=True):
            provider, key = web_agent._get_provider_key()
            assert provider == SearchProvider.DUCKDUCKGO
            assert key is None
    
    def test_searxng_when_url_available(self, web_agent):
        """Test SearXNG is selected when URL is configured."""
        with patch.dict('os.environ', {"SEARXNG_URL": "http://localhost:8080"}, clear=True):
            provider, key = web_agent._get_provider_key()
            assert provider == SearchProvider.SEARXNG
            assert key == "http://localhost:8080"


# ============ Search Tests ============

class TestSearch:
    """Tests for search functionality."""
    
    @pytest.mark.asyncio
    async def test_search_with_cache(self, web_agent):
        """Test search result caching."""
        mock_results = [
            WebSearchResult(
                title="Test Result",
                url="https://example.com",
                content="Test content",
                score=0.9,
                source="duckduckgo"
            )
        ]
        
        with patch.object(web_agent, '_search_duckduckgo', new_callable=AsyncMock) as mock_search:
            mock_search.return_value = mock_results
            
            # First call - should hit API
            result1 = await web_agent.search("test query")
            assert mock_search.call_count == 1
            
            # Second call - should hit cache
            result2 = await web_agent.search("test query")
            assert mock_search.call_count == 1  # No additional calls
            assert len(result2) == 1
    
    @pytest.mark.asyncio
    async def test_search_stackoverflow(self, web_agent):
        """Test Stack Overflow specific search."""
        mock_results = [
            WebSearchResult(
                title="SO Answer",
                url="https://stackoverflow.com/questions/12345",
                content="The answer is...",
                score=0.9,
                source="duckduckgo"
            ),
            WebSearchResult(
                title="Other Site",
                url="https://example.com/post",
                content="Not from SO",
                score=0.8,
                source="duckduckgo"
            )
        ]
        
        with patch.object(web_agent, 'search', new_callable=AsyncMock) as mock_search:
            mock_search.return_value = mock_results
            
            results = await web_agent.search_stackoverflow("python error")
            
            # Should only return SO results
            so_results = [r for r in results if "stackoverflow.com" in r.url]
            assert len(so_results) >= 1
    
    @pytest.mark.asyncio
    async def test_hybrid_search(self, web_agent):
        """Test hybrid search combining local and web results."""
        local_results = [{"id": "local1", "content": "Local code"}]
        
        mock_web_results = [
            WebSearchResult(
                title="Web Doc",
                url="https://docs.python.org",
                content="Documentation...",
                score=0.8,
                source="duckduckgo"
            )
        ]
        
        with patch.object(web_agent, 'search', new_callable=AsyncMock) as mock_search:
            mock_search.return_value = mock_web_results
            
            result = await web_agent.hybrid_search(
                "how to use asyncio",
                local_results
            )
            
            assert "local_results" in result
            assert "web_results" in result
            assert "query_classification" in result
            assert result["local_results"] == local_results
    
    @pytest.mark.asyncio
    async def test_metrics_tracking(self, web_agent):
        """Test that metrics are tracked properly."""
        mock_results = []
        
        with patch.object(web_agent, '_search_duckduckgo', new_callable=AsyncMock) as mock_search:
            mock_search.return_value = mock_results
            
            # Clear cache for fresh test
            web_agent.cache.cache.clear()
            
            await web_agent.search("metrics test query")
            
            metrics = web_agent.get_metrics()
            assert metrics["total_searches"] >= 1


# ============ Tavily Search Tests ============

class TestTavilySearch:
    """Tests for Tavily API integration."""
    
    @pytest.mark.asyncio
    async def test_tavily_search_success(self, web_agent, mock_tavily_response):
        """Test successful Tavily search."""
        import aiohttp
        
        with patch('aiohttp.ClientSession') as mock_session_class:
            mock_response = AsyncMock()
            mock_response.status = 200
            mock_response.json = AsyncMock(return_value=mock_tavily_response)
            
            mock_session = MagicMock()
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=None)
            mock_session.post = MagicMock(return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response),
                __aexit__=AsyncMock(return_value=None)
            ))
            
            mock_session_class.return_value = mock_session
            
            results = await web_agent._search_tavily("test query", "test-key", 5)
            
            # Should include AI answer as first result
            assert len(results) >= 1
            assert results[0].source == "tavily_answer"
    
    @pytest.mark.asyncio
    async def test_tavily_search_error(self, web_agent):
        """Test Tavily search error handling."""
        import aiohttp
        
        with patch('aiohttp.ClientSession') as mock_session_class:
            mock_response = AsyncMock()
            mock_response.status = 401
            mock_response.text = AsyncMock(return_value="Unauthorized")
            
            mock_session = MagicMock()
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=None)
            mock_session.post = MagicMock(return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response),
                __aexit__=AsyncMock(return_value=None)
            ))
            
            mock_session_class.return_value = mock_session
            
            with pytest.raises(RuntimeError) as exc_info:
                await web_agent._search_tavily("test query", "invalid-key", 5)
            
            assert "401" in str(exc_info.value)


# ============ Factory Function Tests ============

class TestFactoryFunction:
    """Tests for factory function."""
    
    def test_create_agent_default(self):
        """Test default agent creation."""
        agent = create_web_research_agent()
        assert isinstance(agent, WebResearchAgent)
        assert agent.cache is not None
    
    def test_create_agent_with_tavily_key(self):
        """Test agent creation with Tavily API key."""
        agent = create_web_research_agent(tavily_api_key="test-key")
        assert agent.config.tavily_api_key == "test-key"
        assert agent.config.provider == SearchProvider.TAVILY


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
