"""
Microsoft GraphRAG Pipeline Integration.

This module provides a unified interface for the complete GraphRAG workflow:
1. Entity extraction (LLM-based)
2. Graph construction (AST + LLM entities)
3. Community detection (Leiden algorithm)
4. Community summarization (hierarchical)
5. Search (global + local modes)

Usage:
    pipeline = GraphRAGPipeline(llm_client, graph_store, vector_store, embedding_generator)
    await pipeline.process_repository(repo_id, index_result)
    result = await pipeline.search("What are the main design patterns?", mode="global")
"""
import asyncio
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import logging

from src.graph.schema import GraphNode, GraphEdge, NodeType, EdgeType
from src.graph.store import GraphStore, InMemoryGraphStore
from src.graph.extraction import (
    EntityExtractor, ExtractionResult,
    convert_to_graph_nodes, convert_to_graph_edges
)
from src.graph.community import (
    LeidenCommunityDetector, CommunityStructure, Community,
    detect_communities_with_graspologic, calculate_community_importance
)
from src.graph.summarization import (
    CommunitySummarizer, CommunitySummary, generate_all_summaries
)
from src.graph.global_search import (
    GlobalSearch, GlobalSearchConfig, GlobalSearchMode, GlobalSearchResult
)
from src.graph.local_search import (
    LocalSearch, LocalSearchConfig, LocalSearchMode, LocalSearchResult
)
from src.storage.vector_store import VectorStore
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.embeddings.chunker import FunctionLevelChunker
from src.models.symbols import IndexResult


logger = logging.getLogger(__name__)


class SearchMode(str, Enum):
    """Search mode selection."""
    GLOBAL = "global"              # Map-reduce over communities
    LOCAL = "local"                # Entity-focused search
    HYBRID = "hybrid"              # Combine global + local
    AUTO = "auto"                  # Automatically choose based on query


@dataclass
class GraphRAGConfig:
    """Configuration for GraphRAG pipeline."""
    # Entity extraction
    enable_llm_extraction: bool = True
    extraction_concurrency: int = 3
    
    # Community detection
    leiden_resolution: float = 1.0
    max_community_levels: int = 3
    min_community_size: int = 2
    
    # Summarization
    generate_reports: bool = True
    summarization_concurrency: int = 3
    
    # Search defaults
    default_search_mode: SearchMode = SearchMode.AUTO
    global_community_level: int = 1
    local_expansion_depth: int = 2


@dataclass
class GraphRAGState:
    """State of the GraphRAG pipeline."""
    repo_id: str
    communities: Optional[CommunityStructure] = None
    summaries: Dict[str, CommunitySummary] = field(default_factory=dict)
    extraction_results: List[ExtractionResult] = field(default_factory=list)
    
    # Stats
    total_nodes: int = 0
    total_edges: int = 0
    total_communities: int = 0
    processing_time_sec: float = 0.0


class GraphRAGPipeline:
    """
    Complete Microsoft GraphRAG-style pipeline.
    
    Orchestrates entity extraction, community detection, summarization,
    and both global and local search capabilities.
    """
    
    def __init__(
        self,
        llm_client: Any,
        graph_store: GraphStore,
        vector_store: VectorStore,
        embedding_generator: EmbeddingGenerator,
        config: Optional[GraphRAGConfig] = None
    ):
        """
        Initialize the GraphRAG pipeline.
        
        Args:
            llm_client: LLM client for extraction and summarization
            graph_store: Graph store for nodes and edges
            vector_store: Vector store for semantic search
            embedding_generator: For query embeddings
            config: Pipeline configuration
        """
        self.llm_client = llm_client
        self.graph_store = graph_store
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.config = config or GraphRAGConfig()
        
        # Initialize components
        self.entity_extractor = EntityExtractor(
            llm_client, max_concurrent=self.config.extraction_concurrency
        )
        self.community_detector = LeidenCommunityDetector(
            resolution=self.config.leiden_resolution,
            max_levels=self.config.max_community_levels,
            min_community_size=self.config.min_community_size
        )
        self.chunker = FunctionLevelChunker()
        
        # State per repository
        self._states: Dict[str, GraphRAGState] = {}
    
    async def process_repository(
        self,
        repo_id: str,
        index_result: Optional[IndexResult] = None,
        code_chunks: Optional[List[Dict[str, Any]]] = None
    ) -> GraphRAGState:
        """
        Process a repository through the complete GraphRAG pipeline.
        
        Args:
            repo_id: Repository identifier
            index_result: Optional index result from Tree-sitter parsing
            code_chunks: Optional pre-chunked code (alternative to index_result)
            
        Returns:
            GraphRAGState with processing results
        """
        import time
        start_time = time.time()
        
        state = GraphRAGState(repo_id=repo_id)
        
        # Phase 1: LLM Entity Extraction (if enabled)
        if self.config.enable_llm_extraction:
            logger.info(f"[GraphRAG] Phase 1: Entity extraction for {repo_id}")
            
            # Get chunks from index result or use provided chunks
            if code_chunks:
                chunks = code_chunks
            elif index_result:
                chunks = self._prepare_chunks_from_index(index_result, repo_id)
            else:
                chunks = []
            
            if chunks:
                extraction_results = await self.entity_extractor.extract_from_chunks(chunks)
                state.extraction_results = extraction_results
                
                # Merge and add to graph
                entities, relationships, claims = self.entity_extractor.merge_extraction_results(
                    extraction_results
                )
                
                # Convert to graph nodes/edges
                entity_nodes = convert_to_graph_nodes(entities, repo_id)
                entity_edges = convert_to_graph_edges(relationships, repo_id)
                
                for node in entity_nodes:
                    self.graph_store.add_node(node)
                for edge in entity_edges:
                    self.graph_store.add_edge(edge)
                
                logger.info(f"[GraphRAG] Extracted {len(entity_nodes)} entities, {len(entity_edges)} relationships")
        
        # Phase 2: Community Detection
        logger.info(f"[GraphRAG] Phase 2: Community detection for {repo_id}")
        
        try:
            # Try graspologic first, fall back to built-in
            state.communities = await detect_communities_with_graspologic(
                self.graph_store, repo_id, self.config.leiden_resolution
            )
        except Exception as e:
            logger.warning(f"[GraphRAG] Using fallback community detection: {e}")
            state.communities = self.community_detector.detect_communities(
                self.graph_store, repo_id
            )
        
        state.total_communities = len(state.communities.communities)
        logger.info(f"[GraphRAG] Detected {state.total_communities} communities across {state.communities.levels} levels")
        
        # Phase 3: Community Summarization
        logger.info(f"[GraphRAG] Phase 3: Community summarization for {repo_id}")
        
        summarizer = CommunitySummarizer(
            self.llm_client, self.graph_store, self.config.summarization_concurrency
        )
        state.summaries = await summarizer.summarize_community_structure(
            state.communities, generate_reports=self.config.generate_reports
        )
        
        logger.info(f"[GraphRAG] Generated {len(state.summaries)} community summaries")
        
        # Phase 4: Add community nodes to graph
        await self._add_community_nodes(state)
        
        # Calculate stats
        state.total_nodes = len(list(self.graph_store.get_nodes_by_repo(repo_id)))
        state.total_edges = self.graph_store.edge_count()
        state.processing_time_sec = time.time() - start_time
        
        # Store state
        self._states[repo_id] = state
        
        logger.info(
            f"[GraphRAG] Pipeline complete for {repo_id}: "
            f"{state.total_nodes} nodes, {state.total_edges} edges, "
            f"{state.total_communities} communities in {state.processing_time_sec:.1f}s"
        )
        
        return state
    
    async def search(
        self,
        query: str,
        repo_id: Optional[str] = None,
        mode: Optional[SearchMode] = None
    ) -> Dict[str, Any]:
        """
        Search the knowledge graph.
        
        Args:
            query: Natural language query
            repo_id: Optional repository filter
            mode: Search mode (global, local, hybrid, auto)
            
        Returns:
            Search results with answer and supporting evidence
        """
        search_mode = mode or self.config.default_search_mode
        
        # Get state for repo (or first available)
        if repo_id:
            state = self._states.get(repo_id)
        else:
            state = next(iter(self._states.values()), None)
        
        # Auto-detect mode based on query
        if search_mode == SearchMode.AUTO:
            search_mode = self._detect_search_mode(query)
        
        result: Dict[str, Any] = {
            "query": query,
            "mode": search_mode.value,
            "answer": "",
            "sources": [],
            "metadata": {}
        }
        
        if search_mode == SearchMode.GLOBAL:
            if state and state.communities and state.summaries:
                global_result = await self._global_search(query, state)
                result["answer"] = global_result.answer
                result["sources"] = global_result.sources
                result["metadata"]["communities_queried"] = global_result.communities_queried
                result["metadata"]["partial_answers"] = len(global_result.partial_answers)
            else:
                result["answer"] = "No community structure available for global search. Run process_repository first."
        
        elif search_mode == SearchMode.LOCAL:
            local_result = await self._local_search(query, state)
            result["answer"] = local_result.answer or "No answer synthesized"
            result["sources"] = [
                f"{e.node.name} ({e.node.file}:{e.node.line})"
                for e in local_result.entities[:10]
            ]
            result["metadata"]["entities_found"] = len(local_result.entities)
            result["metadata"]["relationships"] = local_result.relationships[:5]
        
        elif search_mode == SearchMode.HYBRID:
            # Run both and combine
            global_task = None
            if state and state.communities:
                global_task = self._global_search(query, state)
            
            local_result = await self._local_search(query, state)
            
            if global_task:
                global_result = await global_task
                result["answer"] = self._combine_answers(
                    global_result.answer, local_result.answer
                )
                result["sources"] = global_result.sources + [
                    e.node.name for e in local_result.entities[:5]
                ]
            else:
                result["answer"] = local_result.answer or "No answer synthesized"
                result["sources"] = [e.node.name for e in local_result.entities[:10]]
        
        return result
    
    async def _global_search(
        self,
        query: str,
        state: GraphRAGState
    ) -> GlobalSearchResult:
        """Perform global search."""
        config = GlobalSearchConfig(
            mode=GlobalSearchMode.MAP_REDUCE,
            community_level=self.config.global_community_level
        )
        
        searcher = GlobalSearch(
            llm_client=self.llm_client,
            graph_store=self.graph_store,
            community_structure=state.communities,
            community_summaries=state.summaries,
            config=config
        )
        
        return await searcher.search(query)
    
    async def _local_search(
        self,
        query: str,
        state: Optional[GraphRAGState]
    ) -> LocalSearchResult:
        """Perform local search."""
        config = LocalSearchConfig(
            mode=LocalSearchMode.MIXED,
            expansion_depth=self.config.local_expansion_depth,
            include_community_context=state is not None
        )
        
        searcher = LocalSearch(
            vector_store=self.vector_store,
            graph_store=self.graph_store,
            embedding_generator=self.embedding_generator,
            community_structure=state.communities if state else None,
            community_summaries=state.summaries if state else None,
            llm_client=self.llm_client,
            config=config
        )
        
        return await searcher.search(query)
    
    def _detect_search_mode(self, query: str) -> SearchMode:
        """Auto-detect best search mode based on query."""
        query_lower = query.lower()
        
        # Global indicators
        global_keywords = [
            "overview", "architecture", "main", "all", "general",
            "patterns", "design", "structure", "how does the system",
            "what are the", "describe the", "summary", "overall"
        ]
        
        # Local indicators
        local_keywords = [
            "specific", "function", "class", "method", "how does",
            "what does", "where is", "show me", "find", "calls",
            "implements", "uses"
        ]
        
        global_score = sum(1 for k in global_keywords if k in query_lower)
        local_score = sum(1 for k in local_keywords if k in query_lower)
        
        if global_score > local_score:
            return SearchMode.GLOBAL
        elif local_score > global_score:
            return SearchMode.LOCAL
        else:
            return SearchMode.HYBRID
    
    def _combine_answers(
        self,
        global_answer: str,
        local_answer: Optional[str]
    ) -> str:
        """Combine global and local answers."""
        if not local_answer:
            return global_answer
        
        return f"""## Overview (Global Context)
{global_answer}

## Detailed Findings (Local Search)
{local_answer}"""
    
    def _prepare_chunks_from_index(
        self,
        index_result: IndexResult,
        repo_id: str
    ) -> List[Dict[str, Any]]:
        """Prepare code chunks from index result for extraction."""
        chunks = []
        
        for file_result in index_result.files:
            # Create chunk for each symbol
            for symbol in file_result.symbols:
                if symbol.content:
                    chunks.append({
                        "id": symbol.id,
                        "code": symbol.content,
                        "file": file_result.file,
                        "language": file_result.language,
                        "line_start": symbol.range.start.line,
                        "line_end": symbol.range.end.line,
                        "name": symbol.name,
                        "type": symbol.type.value
                    })
        
        return chunks
    
    async def _add_community_nodes(self, state: GraphRAGState) -> None:
        """Add community nodes to the graph."""
        for comm_id, summary in state.summaries.items():
            community = state.communities.get_community(comm_id)
            if not community:
                continue
            
            # Create community node
            comm_node = GraphNode(
                id=comm_id,
                type=NodeType.COMMUNITY,
                name=summary.title,
                label=summary.title[:30],
                repo=state.repo_id,
                tier=1,  # Communities are tier 1
                tags=["community", f"level_{community.level}"],
                docstring=summary.summary,
                metadata={
                    "level": community.level,
                    "node_count": community.node_count,
                    "key_findings": summary.key_findings,
                    "report": summary.report[:500] if summary.report else None
                }
            )
            self.graph_store.add_node(comm_node)
            
            # Add MEMBER_OF edges
            for node_id in community.node_ids[:50]:  # Limit edges
                edge = GraphEdge(
                    id=GraphEdge.create_id(node_id, comm_id, EdgeType.MEMBER_OF),
                    source=node_id,
                    target=comm_id,
                    type=EdgeType.MEMBER_OF
                )
                self.graph_store.add_edge(edge)
    
    def get_state(self, repo_id: str) -> Optional[GraphRAGState]:
        """Get processing state for a repository."""
        return self._states.get(repo_id)
    
    def get_community_report(
        self,
        repo_id: str,
        community_id: str
    ) -> Optional[str]:
        """Get detailed report for a specific community."""
        state = self._states.get(repo_id)
        if state and community_id in state.summaries:
            return state.summaries[community_id].report
        return None
    
    def get_stats(self, repo_id: Optional[str] = None) -> Dict[str, Any]:
        """Get pipeline statistics."""
        if repo_id:
            state = self._states.get(repo_id)
            if state:
                return {
                    "repo_id": repo_id,
                    "total_nodes": state.total_nodes,
                    "total_edges": state.total_edges,
                    "total_communities": state.total_communities,
                    "community_levels": state.communities.levels if state.communities else 0,
                    "summaries_generated": len(state.summaries),
                    "processing_time_sec": state.processing_time_sec
                }
        
        # Aggregate stats
        return {
            "repositories_processed": len(self._states),
            "total_nodes": sum(s.total_nodes for s in self._states.values()),
            "total_edges": sum(s.total_edges for s in self._states.values()),
            "total_communities": sum(s.total_communities for s in self._states.values())
        }


# Convenience functions

async def create_graphrag_pipeline(
    llm_client: Any,
    graph_store: Optional[GraphStore] = None,
    vector_store: Optional[VectorStore] = None,
    embedding_generator: Optional[EmbeddingGenerator] = None
) -> GraphRAGPipeline:
    """
    Create a GraphRAG pipeline with default components.
    
    Args:
        llm_client: Required LLM client
        graph_store: Optional graph store (creates InMemoryGraphStore if None)
        vector_store: Optional vector store
        embedding_generator: Optional embedding generator
        
    Returns:
        Configured GraphRAGPipeline
    """
    from src.storage.vector_store import InMemoryVectorStore
    
    return GraphRAGPipeline(
        llm_client=llm_client,
        graph_store=graph_store or InMemoryGraphStore(),
        vector_store=vector_store or InMemoryVectorStore(),
        embedding_generator=embedding_generator or EmbeddingGenerator()
    )
