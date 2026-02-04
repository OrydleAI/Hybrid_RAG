"""
Web Research Agent for augmenting code search with external documentation.
Supports Tavily AI, DuckDuckGo, and direct URL scraping via Firecrawl.
"""
import asyncio
import hashlib
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from enum import Enum


class SearchProvider(str, Enum):
    """Supported web search providers."""
    TAVILY = "tavily"
    DUCKDUCKGO = "duckduckgo"
    SEARXNG = "searxng"
    MOCK = "mock"


@dataclass
class WebSearchResult:
    """Result from web search."""
    title: str
    url: str
    content: str
    score: float
    source: str  # "tavily", "duckduckgo", "stackoverflow", etc.
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WebSearchConfig:
    """Configuration for web search."""
    # Provider settings
    provider: SearchProvider = SearchProvider.TAVILY
    tavily_api_key: Optional[str] = None
    searxng_url: Optional[str] = None
    
    # Search parameters
    max_results: int = 5
    search_depth: str = "basic"  # "basic" or "advanced" for Tavily
    
    # Domain filtering
    include_domains: List[str] = field(default_factory=lambda: [
        "stackoverflow.com",
        "github.com",
        "docs.python.org",
        "developer.mozilla.org",
        "reactjs.org",
        "nodejs.org",
        "fastapi.tiangolo.com"
    ])
    exclude_domains: List[str] = field(default_factory=list)
    
    # Caching
    cache_enabled: bool = True
    cache_ttl_sec: int = 3600
    
    # Rate limiting
    requests_per_minute: int = 30
    
    # Content processing
    max_content_length: int = 2000
    extract_code_blocks: bool = True


class WebSearchCache:
    """Simple cache for web search results."""
    
    def __init__(self, ttl_sec: int = 3600):
        self.cache: Dict[str, Tuple[List[WebSearchResult], float]] = {}
        self.ttl_sec = ttl_sec
    
    def _make_key(self, query: str, provider: str) -> str:
        key_data = f"{query}|{provider}"
        return hashlib.sha256(key_data.encode()).hexdigest()[:32]
    
    def get(self, query: str, provider: str) -> Optional[List[WebSearchResult]]:
        key = self._make_key(query, provider)
        if key in self.cache:
            results, timestamp = self.cache[key]
            if time.time() - timestamp < self.ttl_sec:
                return results
            del self.cache[key]
        return None
    
    def set(self, query: str, provider: str, results: List[WebSearchResult]):
        key = self._make_key(query, provider)
        self.cache[key] = (results, time.time())


class WebResearchAgent:
    """
    Web research agent for augmenting local code search.
    
    Capabilities:
    - Search documentation sites
    - Find Stack Overflow solutions
    - Fetch and parse web pages
    - Extract code blocks from results
    
    Usage:
        agent = WebResearchAgent()
        results = await agent.search("how to use FastAPI dependency injection")
    """
    
    def __init__(self, config: Optional[WebSearchConfig] = None):
        self.config = config or WebSearchConfig()
        self.cache = WebSearchCache(self.config.cache_ttl_sec) if self.config.cache_enabled else None
        
        # Rate limiting state
        self._request_times: List[float] = []
        
        # Metrics
        self.metrics = {
            "total_searches": 0,
            "cache_hits": 0,
            "provider_calls": {"tavily": 0, "duckduckgo": 0, "searxng": 0},
            "errors": 0
        }
    
    def _get_provider_key(self) -> Tuple[SearchProvider, Optional[str]]:
        """Get available search provider and API key."""
        # Check Tavily first
        tavily_key = self.config.tavily_api_key or os.environ.get("TAVILY_API_KEY")
        if tavily_key:
            return SearchProvider.TAVILY, tavily_key
        
        # Check SearXNG
        searxng_url = self.config.searxng_url or os.environ.get("SEARXNG_URL")
        if searxng_url:
            return SearchProvider.SEARXNG, searxng_url
        
        # Fall back to DuckDuckGo (no API key needed)
        return SearchProvider.DUCKDUCKGO, None
    
    async def _rate_limit(self):
        """Apply rate limiting."""
        now = time.time()
        minute_ago = now - 60
        self._request_times = [t for t in self._request_times if t > minute_ago]
        
        if len(self._request_times) >= self.config.requests_per_minute:
            sleep_time = 60 - (now - self._request_times[0])
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
        
        self._request_times.append(time.time())
    
    def _classify_query(self, query: str) -> Dict[str, bool]:
        """Classify query to determine search strategy."""
        query_lower = query.lower()
        
        return {
            "needs_docs": any(kw in query_lower for kw in [
                "how to", "how do i", "usage", "example", "tutorial",
                "documentation", "api", "guide", "getting started"
            ]),
            "is_error": any(kw in query_lower for kw in [
                "error", "exception", "failed", "doesn't work", "bug",
                "issue", "problem", "traceback", "crash"
            ]),
            "needs_best_practice": any(kw in query_lower for kw in [
                "best practice", "recommended", "should i", "better way",
                "pattern", "architecture", "design"
            ]),
            "is_comparison": any(kw in query_lower for kw in [
                "vs", "versus", "compare", "difference", "or"
            ])
        }
    
    def _build_search_query(self, query: str, classification: Dict[str, bool]) -> str:
        """Build optimized search query based on classification."""
        # Add relevant suffixes for better results
        if classification["is_error"]:
            # Add "solution" or "fix" for error queries
            if "solution" not in query.lower() and "fix" not in query.lower():
                return f"{query} solution"
        
        if classification["needs_docs"]:
            # Add "documentation" for doc queries
            if "docs" not in query.lower() and "documentation" not in query.lower():
                return f"{query} documentation"
        
        return query
    
    async def _search_tavily(
        self,
        query: str,
        api_key: str,
        max_results: int
    ) -> List[WebSearchResult]:
        """Search using Tavily AI API."""
        import aiohttp
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query,
                    "search_depth": self.config.search_depth,
                    "include_domains": self.config.include_domains or [],
                    "exclude_domains": self.config.exclude_domains or [],
                    "max_results": max_results,
                    "include_answer": True,
                    "include_raw_content": False
                },
                timeout=aiohttp.ClientTimeout(total=30)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise RuntimeError(f"Tavily API error ({resp.status}): {error_text}")
                
                data = await resp.json()
                
                results = []
                for item in data.get("results", []):
                    results.append(WebSearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        content=item.get("content", "")[:self.config.max_content_length],
                        score=item.get("score", 0.5),
                        source="tavily",
                        metadata={
                            "published_date": item.get("published_date"),
                            "domain": self._extract_domain(item.get("url", ""))
                        }
                    ))
                
                # Add Tavily's AI answer if available
                if data.get("answer"):
                    results.insert(0, WebSearchResult(
                        title="AI Summary",
                        url="",
                        content=data["answer"],
                        score=1.0,
                        source="tavily_answer",
                        metadata={"is_ai_summary": True}
                    ))
                
                return results
    
    async def _search_duckduckgo(
        self,
        query: str,
        max_results: int
    ) -> List[WebSearchResult]:
        """Search using DuckDuckGo (no API key required)."""
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            raise RuntimeError(
                "duckduckgo-search package not installed. "
                "Install with: pip install duckduckgo-search"
            )
        
        results = []
        
        # Run sync DDG in executor
        def do_search():
            with DDGS() as ddg:
                return list(ddg.text(query, max_results=max_results))
        
        loop = asyncio.get_event_loop()
        ddg_results = await loop.run_in_executor(None, do_search)
        
        for i, item in enumerate(ddg_results):
            results.append(WebSearchResult(
                title=item.get("title", ""),
                url=item.get("href", ""),
                content=item.get("body", "")[:self.config.max_content_length],
                score=1.0 - (i * 0.1),  # Decay score by position
                source="duckduckgo",
                metadata={
                    "domain": self._extract_domain(item.get("href", ""))
                }
            ))
        
        return results
    
    async def _search_searxng(
        self,
        query: str,
        base_url: str,
        max_results: int
    ) -> List[WebSearchResult]:
        """Search using self-hosted SearXNG instance."""
        import aiohttp
        
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{base_url}/search",
                params={
                    "q": query,
                    "format": "json",
                    "engines": "google,bing,duckduckgo",
                    "categories": "general,it"
                },
                timeout=aiohttp.ClientTimeout(total=30)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise RuntimeError(f"SearXNG error ({resp.status}): {error_text}")
                
                data = await resp.json()
                
                results = []
                for i, item in enumerate(data.get("results", [])[:max_results]):
                    results.append(WebSearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        content=item.get("content", "")[:self.config.max_content_length],
                        score=item.get("score", 1.0 - (i * 0.1)),
                        source="searxng",
                        metadata={
                            "engine": item.get("engine"),
                            "domain": self._extract_domain(item.get("url", ""))
                        }
                    ))
                
                return results
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL."""
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            return parsed.netloc
        except Exception:
            return ""
    
    def _extract_code_blocks(self, content: str) -> List[str]:
        """Extract code blocks from markdown/HTML content."""
        code_blocks = []
        
        # Markdown code blocks
        md_pattern = r'```[\w]*\n(.*?)```'
        code_blocks.extend(re.findall(md_pattern, content, re.DOTALL))
        
        # HTML code/pre blocks
        html_pattern = r'<(?:code|pre)[^>]*>(.*?)</(?:code|pre)>'
        code_blocks.extend(re.findall(html_pattern, content, re.DOTALL | re.IGNORECASE))
        
        return [block.strip() for block in code_blocks if block.strip()]
    
    async def search(
        self,
        query: str,
        max_results: Optional[int] = None
    ) -> List[WebSearchResult]:
        """
        Search the web for relevant documentation/solutions.
        
        Args:
            query: Search query
            max_results: Override default max results
            
        Returns:
            List of WebSearchResult
        """
        self.metrics["total_searches"] += 1
        max_results = max_results or self.config.max_results
        
        # Get provider
        provider, key_or_url = self._get_provider_key()
        
        # Check cache
        if self.cache:
            cached = self.cache.get(query, provider.value)
            if cached:
                self.metrics["cache_hits"] += 1
                return cached
        
        # Rate limit
        await self._rate_limit()
        
        # Classify and optimize query
        classification = self._classify_query(query)
        optimized_query = self._build_search_query(query, classification)
        
        # Execute search
        try:
            if provider == SearchProvider.TAVILY:
                results = await self._search_tavily(optimized_query, key_or_url, max_results)
                self.metrics["provider_calls"]["tavily"] += 1
            elif provider == SearchProvider.DUCKDUCKGO:
                results = await self._search_duckduckgo(optimized_query, max_results)
                self.metrics["provider_calls"]["duckduckgo"] += 1
            elif provider == SearchProvider.SEARXNG:
                results = await self._search_searxng(optimized_query, key_or_url, max_results)
                self.metrics["provider_calls"]["searxng"] += 1
            else:
                results = []
        except Exception as e:
            self.metrics["errors"] += 1
            raise
        
        # Extract code blocks if enabled
        if self.config.extract_code_blocks:
            for result in results:
                code_blocks = self._extract_code_blocks(result.content)
                if code_blocks:
                    result.metadata["code_blocks"] = code_blocks
        
        # Cache results
        if self.cache:
            self.cache.set(query, provider.value, results)
        
        return results
    
    async def search_stackoverflow(
        self,
        query: str,
        max_results: int = 3
    ) -> List[WebSearchResult]:
        """Search specifically on Stack Overflow."""
        so_query = f"site:stackoverflow.com {query}"
        results = await self.search(so_query, max_results=max_results)
        return [r for r in results if "stackoverflow.com" in r.url]
    
    async def search_documentation(
        self,
        query: str,
        tech: str,
        max_results: int = 3
    ) -> List[WebSearchResult]:
        """Search documentation for a specific technology."""
        # Map tech to documentation domains
        doc_domains = {
            "python": "docs.python.org",
            "javascript": "developer.mozilla.org",
            "typescript": "typescriptlang.org",
            "react": "reactjs.org",
            "fastapi": "fastapi.tiangolo.com",
            "node": "nodejs.org",
            "numpy": "numpy.org",
            "pandas": "pandas.pydata.org"
        }
        
        domain = doc_domains.get(tech.lower(), "")
        if domain:
            doc_query = f"site:{domain} {query}"
        else:
            doc_query = f"{tech} documentation {query}"
        
        return await self.search(doc_query, max_results=max_results)
    
    async def hybrid_search(
        self,
        query: str,
        local_results: List[Any],
        max_web_results: int = 5
    ) -> Dict[str, Any]:
        """
        Combine local code search with web research.
        
        Args:
            query: User query
            local_results: Results from local code search
            max_web_results: Max web results to fetch
            
        Returns:
            Combined results with local and web sources
        """
        classification = self._classify_query(query)
        
        web_results = []
        
        # Only fetch web results when beneficial
        if classification["needs_docs"] or classification["is_error"]:
            web_results = await self.search(query, max_results=max_web_results)
        
        # Search Stack Overflow for errors
        so_results = []
        if classification["is_error"]:
            so_results = await self.search_stackoverflow(query, max_results=3)
        
        return {
            "local_results": local_results,
            "web_results": web_results,
            "stackoverflow_results": so_results,
            "query_classification": classification
        }
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get agent metrics."""
        return self.metrics.copy()


# Factory function
def create_web_research_agent(
    tavily_api_key: Optional[str] = None,
    config: Optional[WebSearchConfig] = None
) -> WebResearchAgent:
    """Create a web research agent with optional Tavily API key."""
    if config is None:
        config = WebSearchConfig()
    
    if tavily_api_key:
        config.tavily_api_key = tavily_api_key
        config.provider = SearchProvider.TAVILY
    
    return WebResearchAgent(config=config)
