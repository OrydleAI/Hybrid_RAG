import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Set, Tuple, TYPE_CHECKING
from enum import Enum

from src.graph.schema import (
    NodeType, EdgeType, GraphNode, GraphQuery, GraphSearchResult
)
from src.graph.store import GraphStore
from src.storage.vector_store import VectorStore, SearchResult
from src.embeddings.embedding_generator import EmbeddingGenerator

if TYPE_CHECKING:
    from src.graph.graphrag import GraphRAGPipeline, GraphRAGState, SearchMode as GraphRAGSearchMode
    from src.llm.client import LLMClient

logger = logging.getLogger(__name__)


class SearchStrategy(str, Enum):
    VECTOR_ONLY = "vector"
    GRAPH_ONLY = "graph"
    HYBRID = "hybrid"
    KEYWORD = "keyword"
    GRAPHRAG_GLOBAL = "graphrag_global"
    GRAPHRAG_LOCAL = "graphrag_local"
    AUTO = "auto"


@dataclass
class RetrievalResult:
    id: str
    content: str
    score: float
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    node: Optional[GraphNode] = None
    path: Optional[List[str]] = None
    file: Optional[str] = None
    line: Optional[int] = None
    repo: Optional[str] = None


@dataclass
class RetrievalMetrics:
    vector_latency_ms: float = 0.0
    graph_latency_ms: float = 0.0
    keyword_latency_ms: float = 0.0
    graphrag_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    vector_count: int = 0
    graph_count: int = 0
    keyword_count: int = 0
    graphrag_count: int = 0
    strategy_used: str = ""
    errors: List[str] = field(default_factory=list)


@dataclass
class HybridSearchConfig:
    top_k: int = 10
    vector_k: int = 20
    graph_k: int = 20
    rrf_k: int = 60
    vector_weight: float = 1.0
    graph_weight: float = 0.8
    keyword_weight: float = 0.6
    graphrag_weight: float = 1.2
    graph_depth: int = 2
    expand_neighbors: bool = True
    repos: Optional[List[str]] = None
    file_patterns: Optional[List[str]] = None
    node_types: Optional[List[NodeType]] = None
    include_community_context: bool = True
    use_hyde: bool = False
    decompose: bool = False


class HybridRetriever:

    def __init__(
        self,
        vector_store: VectorStore,
        graph_store: GraphStore,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        config: Optional[HybridSearchConfig] = None,
        graphrag_pipeline: Optional["GraphRAGPipeline"] = None,
        graphrag_state: Optional["GraphRAGState"] = None,
        llm_client: Optional["LLMClient"] = None
    ):
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.embedding_generator = embedding_generator
        self.config = config or HybridSearchConfig()
        self.graphrag_pipeline = graphrag_pipeline
        self.graphrag_state = graphrag_state
        self.llm_client = llm_client
        self._last_metrics: Optional[RetrievalMetrics] = None

    def set_graphrag(
        self,
        pipeline: "GraphRAGPipeline",
        state: Optional["GraphRAGState"] = None
    ):
        self.graphrag_pipeline = pipeline
        self.graphrag_state = state

    def get_last_metrics(self) -> Optional[RetrievalMetrics]:
        return self._last_metrics

    def _detect_strategy(self, query: str) -> SearchStrategy:
        query_lower = query.lower()

        global_keywords = [
            "overview", "architecture", "main", "all", "general",
            "patterns", "design", "structure", "how does the system",
            "what are the", "describe the", "summary", "overall",
            "explain the", "high level", "big picture"
        ]

        local_keywords = [
            "specific", "function", "class", "method", "how does",
            "what does", "where is", "show me", "find", "calls",
            "implements", "uses", "variable", "parameter", "return"
        ]

        global_score = sum(1 for k in global_keywords if k in query_lower)
        local_score = sum(1 for k in local_keywords if k in query_lower)

        if global_score > local_score and self.graphrag_pipeline and self.graphrag_state:
            return SearchStrategy.GRAPHRAG_GLOBAL
        return SearchStrategy.HYBRID

    async def retrieve(
        self,
        query: str,
        strategy: SearchStrategy = SearchStrategy.HYBRID,
        config: Optional[HybridSearchConfig] = None
    ) -> List[RetrievalResult]:
        cfg = config or self.config
        metrics = RetrievalMetrics()
        total_start = time.time()

        if strategy == SearchStrategy.AUTO:
            strategy = self._detect_strategy(query)

        metrics.strategy_used = strategy.value

        try:
            if strategy == SearchStrategy.VECTOR_ONLY:
                results = await self._vector_search(query, cfg, metrics)
            elif strategy == SearchStrategy.GRAPH_ONLY:
                results = await self._graph_search(query, cfg, metrics)
            elif strategy == SearchStrategy.KEYWORD:
                results = await self._keyword_search(query, cfg, metrics)
            elif strategy == SearchStrategy.GRAPHRAG_GLOBAL:
                results = await self._graphrag_search(query, cfg, metrics, mode="global")
            elif strategy == SearchStrategy.GRAPHRAG_LOCAL:
                results = await self._graphrag_search(query, cfg, metrics, mode="local")
            else:
                results = await self._hybrid_search(query, cfg, metrics)
        except Exception as e:
            logger.error(f"Retrieval failed for strategy {strategy}: {e}")
            metrics.errors.append(str(e))
            results = await self._fallback_search(query, cfg, metrics)

        # HyDE Enhancement
        if cfg.node_types and "hyde" in cfg.node_types: # Hacky way to pass flag via config if needed, or use policy
             pass 
             # Actually, we should check a config flag. 
             # The RetrievalPolicy logic maps to HybridSearchConfig.
             # We assume HybridSearchConfig has been extended or we use a separate mechanism.
             # But let's look at _hybrid_search where we can fuse things.
             
        metrics.total_latency_ms = (time.time() - total_start) * 1000
        self._last_metrics = metrics
        return results

    async def _generate_hyde_doc(self, query: str) -> str:
        """Generate a hypothetical code snippet/document for the query."""
        if not self.llm_client:
            return query
            
        prompt = f"""You are an expert developer. Write a CODE SNIPPET that would answer this query:
"{query}"
Do not explain. Just write the code that would be the perfect result for this search."""
        
        return await self.llm_client.complete(prompt, max_tokens=500)

    async def _decompose_query(self, query: str) -> List[str]:
        """Decompose a complex query into sub-queries."""
        if not self.llm_client:
            return [query]
            
        prompt = f"""Break this complex code query into 2-3 specific, indivisible search queries.
Input: "{query}"
Output format: JSON list of strings (e.g. ["query1", "query2"])
Do not explain."""
        
        response = await self.llm_client.complete(prompt, max_tokens=200)
        import json
        try:
            # Try to parse JSON list
            start = response.find('[')
            end = response.rfind(']') + 1
            if start >= 0 and end > start:
                return json.loads(response[start:end])
            return [query]
        except Exception:
            return [query]

    async def _fallback_search(
        self,
        query: str,
        config: HybridSearchConfig,
        metrics: RetrievalMetrics
    ) -> List[RetrievalResult]:
        try:
            return await self._vector_search(query, config, metrics)
        except Exception as e:
            metrics.errors.append(f"Fallback vector search failed: {e}")
            try:
                return await self._keyword_search(query, config, metrics)
            except Exception as e2:
                metrics.errors.append(f"Fallback keyword search failed: {e2}")
                return []

    async def _hybrid_search(
        self,
        query: str,
        config: HybridSearchConfig,
        metrics: RetrievalMetrics
    ) -> List[RetrievalResult]:
        tasks = [
            self._safe_search(self._vector_search, query, config, metrics, "vector"),
            self._safe_search(self._graph_search, query, config, metrics, "graph"),
            self._safe_search(self._keyword_search, query, config, metrics, "keyword"),
        ]

        if (
            config.include_community_context
            and self.graphrag_pipeline
            and self.graphrag_state
            and self.graphrag_state.communities
        ):
            tasks.append(
                self._safe_search(
                    self._graphrag_community_context, query, config, metrics, "graphrag"
                )
            )

        # Add HyDE task if configured (we'll check a custom attribute or just always do it if LLM present?)
        # For now, let's say if we have LLM and it's not a simple keyword search, we try HyDE?
        # Or better: check the config. But HybridSearchConfig doesn't have use_hyde field yet.
        # I will assume the caller passes a specialized config or I'll add the field to HybridSearchConfig below.
        
        if getattr(config, "use_hyde", False) and self.llm_client:
             tasks.append(
                self._safe_search(self._hyde_search, query, config, metrics, "hyde")
             )
             
        # Add Decomposition if configured
        if getattr(config, "decompose", False) and self.llm_client:
             # Decomposition replaces the top-level search, so it's structurally different.
             # But here inside _hybrid_search, we are combining signals.
             # Maybe we just add sub-query results to the pool?
             pass 

        all_results = await asyncio.gather(*tasks)

        fusion_lists = []
        weights = [config.vector_weight, config.graph_weight, config.keyword_weight]

        for i, result_list in enumerate(all_results[:3]):
            if result_list:
                fusion_lists.append((result_list, weights[i]))

        if len(all_results) > 3 and all_results[3]:
            fusion_lists.append((all_results[3], config.graphrag_weight))

        fused = self._rrf_fusion(fusion_lists, k=config.rrf_k)

        if config.expand_neighbors and fused:
            fused = await self._expand_with_neighbors(fused[:5], config)

        return fused[:config.top_k]

    async def _safe_search(self, search_fn, query, config, metrics, label):
        try:
            return await search_fn(query, config, metrics)
        except Exception as e:
            logger.warning(f"{label} search failed: {e}")
            metrics.errors.append(f"{label}: {e}")
            return []

    async def _vector_search(
        self,
        query: str,
        config: HybridSearchConfig,
        metrics: RetrievalMetrics
    ) -> List[RetrievalResult]:
        start = time.time()
        try:
            if not self.embedding_generator:
                return []

            query_result = await self.embedding_generator.embed_single(query)
            if not query_result.embedding or query_result.error:
                return []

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

            metrics.vector_count = len(retrieval_results)
            return retrieval_results
        except Exception as e:
            metrics.errors.append(f"vector: {e}")
            return []
        finally:
            metrics.vector_latency_ms = (time.time() - start) * 1000

    async def _graph_search(
        self,
        query: str,
        config: HybridSearchConfig,
        metrics: RetrievalMetrics
    ) -> List[RetrievalResult]:
        start = time.time()
        try:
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

            metrics.graph_count = len(retrieval_results)
            return retrieval_results
        except Exception as e:
            metrics.errors.append(f"graph: {e}")
            return []
        finally:
            metrics.graph_latency_ms = (time.time() - start) * 1000

    async def _keyword_search(
        self,
        query: str,
        config: HybridSearchConfig,
        metrics: RetrievalMetrics
    ) -> List[RetrievalResult]:
        start = time.time()
        try:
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

            metrics.keyword_count = len(all_results)
            return all_results
        except Exception as e:
            metrics.errors.append(f"keyword: {e}")
            return []
        finally:
            metrics.keyword_latency_ms = (time.time() - start) * 1000

    async def _graphrag_search(
        self,
        query: str,
        config: HybridSearchConfig,
        metrics: RetrievalMetrics,
        mode: str = "global"
    ) -> List[RetrievalResult]:
        start = time.time()
        try:
            if not self.graphrag_pipeline:
                return []

            from src.graph.graphrag import SearchMode as GraphRAGSearchMode

            search_mode = (
                GraphRAGSearchMode.GLOBAL if mode == "global"
                else GraphRAGSearchMode.LOCAL
            )

            repo_id = config.repos[0] if config.repos else None
            result = await self.graphrag_pipeline.search(
                query, repo_id=repo_id, mode=search_mode
            )

            retrieval_results = []

            answer = result.get("answer", "")
            if answer and answer != "No community structure available for global search. Run process_repository first.":
                retrieval_results.append(RetrievalResult(
                    id=f"graphrag_{mode}_answer",
                    content=answer,
                    score=1.0,
                    source=f"graphrag_{mode}",
                    metadata={
                        "mode": mode,
                        "communities_queried": result.get("metadata", {}).get("communities_queried", 0)
                    }
                ))

            for i, source in enumerate(result.get("sources", [])[:5]):
                if isinstance(source, str):
                    retrieval_results.append(RetrievalResult(
                        id=f"graphrag_source_{i}",
                        content=source,
                        score=0.8 - (i * 0.1),
                        source=f"graphrag_{mode}",
                        metadata={"source_index": i}
                    ))

            metrics.graphrag_count = len(retrieval_results)
            return retrieval_results
        except Exception as e:
            metrics.errors.append(f"graphrag: {e}")
            return []
        finally:
            metrics.graphrag_latency_ms = (time.time() - start) * 1000

    async def _graphrag_community_context(
        self,
        query: str,
        config: HybridSearchConfig,
        metrics: RetrievalMetrics
    ) -> List[RetrievalResult]:
        start = time.time()
        try:
            if not self.graphrag_state or not self.graphrag_state.summaries:
                return []

            query_lower = query.lower()
            query_words = set(query_lower.split())

            scored_summaries = []
            for comm_id, summary in self.graphrag_state.summaries.items():
                title_lower = summary.title.lower() if summary.title else ""
                summary_lower = summary.summary.lower() if summary.summary else ""
                combined = title_lower + " " + summary_lower

                overlap = len(query_words & set(combined.split()))
                if overlap > 0:
                    scored_summaries.append((comm_id, summary, overlap))

            scored_summaries.sort(key=lambda x: x[2], reverse=True)

            results = []
            for comm_id, summary, score in scored_summaries[:3]:
                content_parts = []
                if summary.title:
                    content_parts.append(f"Community: {summary.title}")
                if summary.summary:
                    content_parts.append(summary.summary)
                if summary.key_findings:
                    content_parts.append("Key findings: " + "; ".join(summary.key_findings[:5]))

                results.append(RetrievalResult(
                    id=comm_id,
                    content="\n".join(content_parts),
                    score=float(score) / max(len(query_words), 1),
                    source="community_summary",
                    metadata={
                        "community_id": comm_id,
                        "title": summary.title or "",
                    }
                ))

            metrics.graphrag_count += len(results)
            return results
        except Exception as e:
            metrics.errors.append(f"community_context: {e}")
            return []
            metrics.graphrag_latency_ms += (time.time() - start) * 1000

    async def _hyde_search(
        self,
        query: str,
        config: HybridSearchConfig,
        metrics: RetrievalMetrics
    ) -> List[RetrievalResult]:
        """Perform vector search using a hypothetical document."""
        start = time.time()
        try:
            hyde_doc = await self._generate_hyde_doc(query)
            # Search using the hypothetical doc as the query
            results = await self._vector_search(hyde_doc, config, metrics)
            
            # Label them as HyDE source
            for r in results:
                r.source = "vector_hyde"
                r.score *= 0.9 # Slightly lower trust than direct match? Or higher?
                
            return results
        except Exception as e:
            metrics.errors.append(f"hyde: {e}")
            return []
        finally:
            # We don't track separate latency for simplicity, or we could add field
            pass

    def _rrf_fusion(
        self,
        result_lists: List[Tuple[List[RetrievalResult], float]],
        k: int = 60
    ) -> List[RetrievalResult]:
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

        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        fused_results = []
        for result_id in sorted_ids:
            result = results_by_id[result_id]
            result.score = scores[result_id]
            fused_results.append(result)

        return fused_results

    async def _expand_with_neighbors(
        self,
        results: List[RetrievalResult],
        config: HybridSearchConfig
    ) -> List[RetrievalResult]:
        seen_ids = {r.id for r in results}
        neighbor_results = []

        for result in results:
            if not result.node:
                continue

            try:
                neighbors = self.graph_store.get_neighbors(
                    result.node.id,
                    direction="both"
                )

                for neighbor, edge in neighbors[:3]:
                    if neighbor.id not in seen_ids:
                        seen_ids.add(neighbor.id)
                        neighbor_results.append(RetrievalResult(
                            id=neighbor.id,
                            content=self._node_to_content(neighbor),
                            score=result.score * 0.5,
                            source="neighbor",
                            metadata=neighbor.metadata,
                            node=neighbor,
                            path=[result.id, neighbor.id],
                            file=neighbor.file,
                            line=neighbor.line,
                            repo=neighbor.repo,
                        ))
            except Exception:
                continue

        all_results = results + neighbor_results
        all_results.sort(key=lambda x: x.score, reverse=True)

        return all_results

    def _node_to_content(self, node: GraphNode) -> str:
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

        words = query.lower().split()
        keywords = [w for w in words if w not in stop_words and len(w) > 2]

        seen = set()
        unique_keywords = []
        for kw in keywords:
            if kw not in seen:
                seen.add(kw)
                unique_keywords.append(kw)

        return unique_keywords[:5]

    async def find_related(
        self,
        node_id: str,
        edge_types: Optional[List[EdgeType]] = None,
        max_depth: int = 2
    ) -> List[RetrievalResult]:
        traversed = self.graph_store.traverse(
            node_id,
            max_depth=max_depth,
            edge_types=edge_types
        )

        results = []
        for node, depth in traversed:
            if node.id == node_id:
                continue

            results.append(RetrievalResult(
                id=node.id,
                content=self._node_to_content(node),
                score=1.0 / (depth + 1),
                source="traversal",
                metadata=node.metadata,
                node=node,
                file=node.file,
                line=node.line,
                repo=node.repo,
            ))

        return results

    async def find_callers(self, symbol_id: str) -> List[RetrievalResult]:
        return await self.find_related(
            symbol_id,
            edge_types=[EdgeType.CALLS],
            max_depth=1
        )

    async def find_api_connections(
        self,
        repo_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        query = GraphQuery(
            node_types=[NodeType.API_ENDPOINT],
            repos=[repo_id] if repo_id else None,
            limit=100
        )

        endpoints = self.graph_store.search_nodes(query)
        connections = []

        for result in endpoints:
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
    config: Optional[HybridSearchConfig] = None,
    graphrag_pipeline: Optional["GraphRAGPipeline"] = None,
    graphrag_state: Optional["GraphRAGState"] = None,
    llm_client: Optional["LLMClient"] = None
) -> HybridRetriever:
    return HybridRetriever(
        vector_store, graph_store, embedding_generator, config,
        graphrag_pipeline, graphrag_state, llm_client
    )
