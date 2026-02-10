"""
Hybrid retriever combining vector search with graph traversal.
Implements Reciprocal Rank Fusion (RRF) for result merging.

Based on README section 3 (Code Search) and section 10 (Query Processing Workflow).
"""
import asyncio
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Set, Tuple
from enum import Enum
import time

from src.graph.schema import (
    NodeType, EdgeType, GraphNode, GraphQuery, GraphSearchResult
)
from src.graph.store import GraphStore
from src.storage.vector_store import VectorStore, SearchResult
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.security.validators import SearchQuery
from src.errors import RetrievalError, RetrievalDegradedError, ErrorSeverity
from src.reliability import retry_with_backoff
from src.observability import RequestContext

logger = None


class SearchStrategy(str, Enum):
    """Search strategy to use."""
    VECTOR_ONLY = "vector"
    GRAPH_ONLY = "graph"
    HYBRID = "hybrid"
    KEYWORD = "keyword"


@dataclass
class RetrievalResult:
    """Result from hybrid retrieval."""
    id: str
    content: str
    score: float
    source: str  # "vector", "graph", "keyword"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Graph-specific
    node: Optional[GraphNode] = None
    path: Optional[List[str]] = None
    
    # Location info
    file: Optional[str] = None
    line: Optional[int] = None
    repo: Optional[str] = None


@dataclass
class HybridSearchConfig:
    """Configuration for hybrid search."""
    # Result limits
    top_k: int = 10
    vector_k: int = 20  # Fetch more for fusion
    graph_k: int = 20
    
    # Fusion parameters
    rrf_k: int = 60  # RRF constant (commonly 60)
    
    # Weight factors
    vector_weight: float = 1.0
    graph_weight: float = 0.8
    keyword_weight: float = 0.6
    
    # Graph traversal
    graph_depth: int = 2
    expand_neighbors: bool = True
    
    # Filtering
    repos: Optional[List[str]] = None
    file_patterns: Optional[List[str]] = None
    node_types: Optional[List[NodeType]] = None


class HybridRetriever:
    """
    Hybrid retriever combining vector similarity search with graph traversal.
    
    Uses Reciprocal Rank Fusion (RRF) to merge results from multiple sources.
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        graph_store: GraphStore,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        config: Optional[HybridSearchConfig] = None
    ):
        """
        Initialize the hybrid retriever.
        
        Args:
            vector_store: Vector store for semantic search
            graph_store: Graph store for structural search
            embedding_generator: Generator for query embeddings
            config: Search configuration
        """
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.embedding_generator = embedding_generator
        self.config = config or HybridSearchConfig()
    
    async def retrieve(self, query: str, top_k: int = 5, trace_context: Optional[RequestContext] = None) -> List[Dict]:
        """Retrieve with error boundaries and metrics tracking."""
        if not trace_context:
            trace_context = RequestContext()
        
        # Validate query (Phase 1 Security)
        try:
            validated = SearchQuery(query=query, max_results=top_k)
            safe_query = validated.query
        except ValueError as e:
            raise RetrievalError(f"Invalid query: {e}", severity=ErrorSeverity.MEDIUM)
        
        sources = {'vector': [], 'graph': [], 'keyword': []}
        errors = []
        
        # VECTOR with error boundary
        try:
            sources['vector'] = await self._vector_search(safe_query, self.config)
        except Exception as e:
            errors.append(('vector', str(e)))
        
        # GRAPH with error boundary
        try:
            sources['graph'] = await self._graph_search(safe_query, self.config)
        except Exception as e:
            errors.append(('graph', str(e)))
        
        # KEYWORD with error boundary
        try:
            sources['keyword'] = await self._keyword_search(safe_query, self.config)
        except Exception as e:
            errors.append(('keyword', str(e)))
        
        # Check if we have any results
        all_results = sources['vector'] + sources['graph'] + sources['keyword']
        
        if not all_results and len(errors) == 3:
            # All sources failed
            raise RetrievalError(
                f"All retrieval sources failed: {errors}",
                severity=ErrorSeverity.HIGH,
                component="retriever",
                retryable=True,
            )
        elif errors:
            # Partial failure - log warning but continue with available results
            pass
        
        # Rank and merge results
        results = self._rrf_fusion(
            [(sources['vector'], self.config.vector_weight),
             (sources['graph'], self.config.graph_weight),
             (sources['keyword'], self.config.keyword_weight)],
            k=self.config.rrf_k
        )
        return results[:top_k]
    
    async def _hybrid_search(
        self,
        query: str,
        config: HybridSearchConfig
    ) -> List[RetrievalResult]:
        """
        Perform hybrid search combining vector, graph, and keyword results.
        Uses Reciprocal Rank Fusion (RRF) for merging.
        """
        # Run searches in parallel
        vector_results, graph_results, keyword_results = await asyncio.gather(
            self._vector_search(query, config),
            self._graph_search(query, config),
            self._keyword_search(query, config)
        )
        
        # Apply RRF fusion
        fused = self._rrf_fusion(
            [
                (vector_results, config.vector_weight),
                (graph_results, config.graph_weight),
                (keyword_results, config.keyword_weight),
            ],
            k=config.rrf_k
        )
        
        # Expand with graph neighbors if enabled
        if config.expand_neighbors and fused:
            fused = await self._expand_with_neighbors(fused[:5], config)
        
        return fused[:config.top_k]
    
    async def _vector_search(
        self,
        query: str,
        config: HybridSearchConfig
    ) -> List[RetrievalResult]:
        """Perform vector similarity search."""
        try:
            # Generate query embedding
            if not self.embedding_generator:
                return []
            
            query_result = await self.embedding_generator.embed_single(query)
            if not query_result.embedding or query_result.error:
                return []
            
            # Search vector store with embedding
            results = await self.vector_store.search(
                query_embedding=query_result.embedding,
                limit=config.vector_k
            )
            
            retrieval_results = []
            for result in results:
                retrieval_results.append(RetrievalResult(
                    id=result.chunk_id,
                    content=result.code or "",
                    score=result.score,
                    source="vector",
                    metadata=result.metadata,
                    file=result.metadata.get("file"),
                    line=result.metadata.get("line_start"),
                    repo=result.metadata.get("repo"),
                ))
            
            return retrieval_results
        except Exception as e:
            # Return empty on error
            return []
    
    async def _graph_search(
        self,
        query: str,
        config: HybridSearchConfig
    ) -> List[RetrievalResult]:
        """Perform graph-based search."""
        graph_query = GraphQuery(
            text=query,
            repos=config.repos,
            node_types=config.node_types,
            max_depth=config.graph_depth,
            include_neighbors=config.expand_neighbors,
            limit=config.graph_k
        )
        
        results = self.graph_store.search_nodes(graph_query)
        
        retrieval_results = []
        for result in results:
            node = result.node
            retrieval_results.append(RetrievalResult(
                id=node.id,
                content=self._node_to_content(node),
                score=result.score,
                source="graph",
                metadata=node.metadata,
                node=node,
                path=result.path,
                file=node.file,
                line=node.line,
                repo=node.repo,
            ))
        
        return retrieval_results
    
    async def _keyword_search(
        self,
        query: str,
        config: HybridSearchConfig
    ) -> List[RetrievalResult]:
        """Perform keyword-based search using graph store."""
        # Extract keywords from query
        keywords = self._extract_keywords(query)
        
        all_results = []
        seen_ids: Set[str] = set()
        
        for keyword in keywords:
            results = self.graph_store.find_by_text(
                keyword, 
                repos=config.repos,
                limit=config.graph_k // len(keywords) if keywords else config.graph_k
            )
            
            for result in results:
                if result.node.id not in seen_ids:
                    seen_ids.add(result.node.id)
                    all_results.append(RetrievalResult(
                        id=result.node.id,
                        content=self._node_to_content(result.node),
                        score=result.score,
                        source="keyword",
                        metadata=result.node.metadata,
                        node=result.node,
                        file=result.node.file,
                        line=result.node.line,
                        repo=result.node.repo,
                    ))
        
        return all_results
    
    def _rrf_fusion(
        self,
        result_lists: List[Tuple[List[RetrievalResult], float]],
        k: int = 60
    ) -> List[RetrievalResult]:
        """
        Reciprocal Rank Fusion for merging ranked lists.
        
        RRF Score = sum(weight * 1/(k + rank)) for each list
        
        Args:
            result_lists: List of (results, weight) tuples
            k: RRF constant (default 60)
            
        Returns:
            Fused results sorted by RRF score
        """
        scores: Dict[str, float] = {}
        results_by_id: Dict[str, RetrievalResult] = {}
        
        for results, weight in result_lists:
            for rank, result in enumerate(results):
                rrf_score = weight * (1.0 / (k + rank + 1))
                
                if result.id in scores:
                    scores[result.id] += rrf_score
                else:
                    scores[result.id] = rrf_score
                    results_by_id[result.id] = result
        
        # Sort by RRF score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        
        fused_results = []
        for result_id in sorted_ids:
            result = results_by_id[result_id]
            result.score = scores[result_id]  # Update with fused score
            fused_results.append(result)
        
        return fused_results
    
    async def _expand_with_neighbors(
        self,
        results: List[RetrievalResult],
        config: HybridSearchConfig
    ) -> List[RetrievalResult]:
        """Expand top results with graph neighbors."""
        seen_ids = {r.id for r in results}
        neighbor_results = []
        
        for result in results:
            if not result.node:
                continue
            
            # Get connected nodes
            neighbors = self.graph_store.get_neighbors(
                result.node.id,
                direction="both"
            )
            
            for neighbor, edge in neighbors[:3]:  # Limit neighbors per node
                if neighbor.id not in seen_ids:
                    seen_ids.add(neighbor.id)
                    neighbor_results.append(RetrievalResult(
                        id=neighbor.id,
                        content=self._node_to_content(neighbor),
                        score=result.score * 0.5,  # Reduce score for neighbors
                        source="neighbor",
                        metadata=neighbor.metadata,
                        node=neighbor,
                        path=[result.id, neighbor.id],
                        file=neighbor.file,
                        line=neighbor.line,
                        repo=neighbor.repo,
                    ))
        
        # Merge and sort
        all_results = results + neighbor_results
        all_results.sort(key=lambda x: x.score, reverse=True)
        
        return all_results
    
    def _node_to_content(self, node: GraphNode) -> str:
        """Convert graph node to searchable content string."""
        parts = [node.name]
        
        if node.signature:
            parts.append(f"Signature: {node.signature}")
        if node.docstring:
            parts.append(f"Doc: {node.docstring}")
        if node.file:
            parts.append(f"File: {node.file}")
        if node.tags:
            parts.append(f"Tags: {', '.join(node.tags)}")
        
        return "\n".join(parts)
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract keywords from natural language query."""
        # Remove common stop words
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "can", "shall",
            "to", "of", "in", "for", "on", "with", "at", "by", "from",
            "as", "into", "through", "during", "before", "after", "above",
            "below", "between", "under", "again", "further", "then", "once",
            "here", "there", "when", "where", "why", "how", "all", "each",
            "few", "more", "most", "other", "some", "such", "no", "nor",
            "not", "only", "own", "same", "so", "than", "too", "very",
            "just", "and", "but", "if", "or", "because", "until", "while",
            "find", "show", "get", "what", "which", "who", "me", "my", "i",
            "use", "using", "used", "code", "function", "class", "method",
        }
        
        # Tokenize and filter
        words = query.lower().split()
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        # Keep unique, ordered by position
        seen = set()
        unique_keywords = []
        for kw in keywords:
            if kw not in seen:
                seen.add(kw)
                unique_keywords.append(kw)
        
        return unique_keywords[:5]  # Limit to top 5 keywords
    
    async def find_related(
        self,
        node_id: str,
        edge_types: Optional[List[EdgeType]] = None,
        max_depth: int = 2
    ) -> List[RetrievalResult]:
        """
        Find nodes related to a given node via graph traversal.
        
        Args:
            node_id: Starting node ID
            edge_types: Filter by edge types
            max_depth: Maximum traversal depth
            
        Returns:
            Related nodes as RetrievalResult
        """
        traversed = self.graph_store.traverse(
            node_id,
            max_depth=max_depth,
            edge_types=edge_types
        )
        
        results = []
        for node, depth in traversed:
            if node.id == node_id:
                continue  # Skip start node
            
            results.append(RetrievalResult(
                id=node.id,
                content=self._node_to_content(node),
                score=1.0 / (depth + 1),  # Score decreases with depth
                source="traversal",
                metadata=node.metadata,
                node=node,
                file=node.file,
                line=node.line,
                repo=node.repo,
            ))
        
        return results
    
    async def find_callers(self, symbol_id: str) -> List[RetrievalResult]:
        """Find all callers of a symbol."""
        return await self.find_related(
            symbol_id,
            edge_types=[EdgeType.CALLS],
            max_depth=1
        )
    
    async def find_api_connections(
        self,
        repo_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Find cross-repository API connections.
        
        Returns list of {caller, endpoint, method, path} dicts.
        """
        query = GraphQuery(
            node_types=[NodeType.API_ENDPOINT],
            repos=[repo_id] if repo_id else None,
            limit=100
        )
        
        endpoints = self.graph_store.search_nodes(query)
        connections = []
        
        for result in endpoints:
            # Find who calls this endpoint
            callers = self.graph_store.get_neighbors(
                result.node.id,
                edge_types=[EdgeType.API_CALLS],
                direction="incoming"
            )
            
            for caller, edge in callers:
                connections.append({
                    "caller": caller.id,
                    "caller_repo": caller.repo,
                    "endpoint": result.node.id,
                    "endpoint_repo": result.node.repo,
                    "method": edge.method,
                    "path": edge.endpoint,
                })
        
        return connections


def create_hybrid_retriever(
    vector_store: VectorStore,
    graph_store: GraphStore,
    embedding_generator: Optional[EmbeddingGenerator] = None,
    config: Optional[HybridSearchConfig] = None
) -> HybridRetriever:
    """Factory function to create a hybrid retriever."""
    return HybridRetriever(vector_store, graph_store, embedding_generator, config)
