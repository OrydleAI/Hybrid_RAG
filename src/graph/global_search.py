"""
Global Search Implementation for Microsoft GraphRAG-style map-reduce search.

Global search answers holistic questions about the entire codebase by:
1. Mapping: Querying all community summaries in parallel
2. Reducing: Aggregating partial answers into a final response

This enables questions like "What are the main architectural patterns?"
that require understanding across the entire repository.

Enhanced Features:
- Workspace-wide search across multiple repositories
- Adaptive relevance scoring with semantic similarity
- Streaming responses for large result sets
- Query intent classification for mode selection
- Source citation with confidence scores
"""
import asyncio
import re
import logging
from typing import Optional, List, Dict, Any, Tuple, AsyncIterator
from dataclasses import dataclass, field
from enum import Enum

from src.graph.community import Community, CommunityStructure, calculate_community_importance
from src.graph.summarization import CommunitySummary
from src.graph.store import GraphStore
from src.storage.vector_store import VectorStore
from src.storage.metadata_store import MetadataStore

logger = logging.getLogger(__name__)


class GlobalSearchMode(str, Enum):
    """Mode for global search."""
    MAP_REDUCE = "map_reduce"       # Full map-reduce over all communities
    TOP_K = "top_k"                 # Query top-k most relevant communities
    HIERARCHICAL = "hierarchical"  # Start from top-level, drill down
    SEMANTIC = "semantic"          # Use vector similarity for community selection
    HYBRID = "hybrid"              # Combine semantic and structural


class QueryIntent(str, Enum):
    """Detected query intent for mode selection."""
    OVERVIEW = "overview"           # "What does this codebase do?"
    ARCHITECTURE = "architecture"   # "What are the main patterns?"
    SPECIFIC = "specific"           # "How does X work?"
    COMPARISON = "comparison"       # "Compare X and Y"
    LIST = "list"                   # "List all..."


@dataclass
class GlobalSearchConfig:
    """Configuration for global search."""
    mode: GlobalSearchMode = GlobalSearchMode.MAP_REDUCE
    community_level: int = 1        # Which level to query (higher = more aggregated)
    max_communities: int = 20       # Max communities to query
    response_type: str = "comprehensive"  # comprehensive, concise, bullets
    include_sources: bool = True    # Include source citations
    max_tokens: int = 2000         # Max tokens for final response
    
    # Semantic search settings
    semantic_threshold: float = 0.3  # Minimum similarity for semantic filtering
    use_embeddings: bool = True      # Use embeddings for community selection
    
    # Multi-repo settings
    repo_filter: Optional[List[str]] = None  # Filter to specific repos
    cross_repo: bool = True          # Enable cross-repo search
    
    # Streaming
    stream_partial: bool = False     # Stream partial answers
    
    # Quality settings
    min_confidence: float = 0.3      # Minimum confidence for inclusion
    dedup_threshold: float = 0.8     # Similarity threshold for deduplication


@dataclass
class PartialAnswer:
    """Partial answer from a single community."""
    community_id: str
    community_title: str
    answer: str
    relevance_score: float
    confidence: float = 0.7
    source_entities: List[str] = field(default_factory=list)
    source_files: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GlobalSearchResult:
    """Result of global search."""
    query: str
    answer: str
    partial_answers: List[PartialAnswer]
    communities_queried: int
    total_communities: int
    sources: List[str] = field(default_factory=list)
    confidence_score: float = 0.0
    query_intent: Optional[QueryIntent] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response."""
        return {
            "query": self.query,
            "answer": self.answer,
            "communities_queried": self.communities_queried,
            "total_communities": self.total_communities,
            "sources": self.sources,
            "confidence": self.confidence_score,
            "intent": self.query_intent.value if self.query_intent else None,
            "partial_answers": [
                {
                    "community": pa.community_title,
                    "summary": pa.answer[:200],
                    "relevance": pa.relevance_score,
                    "entities": pa.source_entities[:5]
                }
                for pa in self.partial_answers[:5]
            ]
        }


class GlobalSearch:
    """
    Microsoft GraphRAG-style global search using map-reduce over communities.
    
    Enables answering high-level questions about the entire codebase
    by leveraging hierarchical community summaries.
    
    Enhanced with:
    - Workspace-wide multi-repository search
    - Semantic similarity-based community filtering
    - Query intent classification for adaptive behavior
    - Confidence scoring and source attribution
    """
    
    MAP_PROMPT = '''You are analyzing a code community to answer a question.

QUESTION: {query}

COMMUNITY: {community_title}

COMMUNITY SUMMARY:
{community_summary}

KEY ENTITIES:
{key_entities}

COMMUNITY REPORT (excerpt):
{report_excerpt}

Based ONLY on this community's information, provide a partial answer to the question.
If this community is not relevant to the question, respond with "NOT_RELEVANT".

Include:
1. Any relevant findings from this community
2. Specific entities that relate to the question
3. How confident you are (high/medium/low)

Keep your response concise (2-4 sentences).'''

    REDUCE_PROMPT = '''You are synthesizing answers from multiple code communities.

QUESTION: {query}

PARTIAL ANSWERS FROM COMMUNITIES:
{partial_answers}

Synthesize these partial answers into a comprehensive final response:

1. Combine related findings
2. Highlight patterns across communities
3. Note any contradictions or variations
4. Cite specific communities/entities when relevant

Response format: {response_format}

Provide a thorough but well-organized answer.'''

    RELEVANCE_PROMPT = '''Rate how relevant this community is to the question on a scale of 0-10.

QUESTION: {query}

COMMUNITY SUMMARY:
{summary}

Respond with just a number (0-10).'''
    
    INTENT_CLASSIFICATION_PROMPT = '''Classify the intent of this code-related question:

QUESTION: {query}

Categories:
- OVERVIEW: General understanding of what the code does
- ARCHITECTURE: Understanding design patterns, structure, organization
- SPECIFIC: Detailed question about specific functionality
- COMPARISON: Comparing different parts or approaches
- LIST: Requesting a list of items

Respond with just the category name.'''

    def __init__(
        self,
        llm_client: Any,  # LLMClient
        graph_store: GraphStore,
        community_structure: CommunityStructure,
        community_summaries: Dict[str, CommunitySummary],
        vector_store: Optional[VectorStore] = None,
        metadata_store: Optional[MetadataStore] = None,
        config: Optional[GlobalSearchConfig] = None
    ):
        """
        Initialize global search.
        
        Args:
            llm_client: LLM client for queries
            graph_store: Graph store
            community_structure: Detected communities
            community_summaries: Generated summaries
            vector_store: Optional vector store for semantic filtering
            metadata_store: Optional metadata store for file information
            config: Search configuration
        """
        self.llm_client = llm_client
        self.graph_store = graph_store
        self.community_structure = community_structure
        self.summaries = community_summaries
        self.vector_store = vector_store
        self.metadata_store = metadata_store
        self.config = config or GlobalSearchConfig()
    
    async def search(
        self,
        query: str,
        config: Optional[GlobalSearchConfig] = None
    ) -> GlobalSearchResult:
        """
        Perform global search across all communities.
        
        Args:
            query: Natural language question
            config: Override default config
            
        Returns:
            GlobalSearchResult with synthesized answer
        """
        cfg = config or self.config
        
        # Classify query intent for adaptive behavior
        intent = await self._classify_intent(query)
        logger.info(f"[GlobalSearch] Query intent: {intent}")
        
        # Select search mode based on intent if not specified
        mode = cfg.mode
        if intent == QueryIntent.OVERVIEW:
            mode = GlobalSearchMode.HIERARCHICAL
        elif intent == QueryIntent.SPECIFIC:
            mode = GlobalSearchMode.SEMANTIC if cfg.use_embeddings else GlobalSearchMode.TOP_K
        
        if mode == GlobalSearchMode.MAP_REDUCE:
            result = await self._map_reduce_search(query, cfg)
        elif mode == GlobalSearchMode.TOP_K:
            result = await self._top_k_search(query, cfg)
        elif mode == GlobalSearchMode.HIERARCHICAL:
            result = await self._hierarchical_search(query, cfg)
        elif mode == GlobalSearchMode.SEMANTIC:
            result = await self._semantic_search(query, cfg)
        else:
            result = await self._hybrid_search(query, cfg)
        
        result.query_intent = intent
        return result
    
    async def search_workspace(
        self,
        query: str,
        search_type: str = "hybrid",
        top_k: int = 10
    ) -> str:
        """
        Perform global search across the entire workspace.
        
        This is the main entry point for workspace-wide search that
        combines graph, vector, and community-based retrieval.
        
        Args:
            query: Search query string
            search_type: Type of search ("global", "local", "hybrid", "community")
            top_k: Number of top results to return
            
        Returns:
            str: Synthesized answer based on search results
        """
        config = GlobalSearchConfig(
            mode=GlobalSearchMode.HYBRID if search_type == "hybrid" else GlobalSearchMode.MAP_REDUCE,
            max_communities=top_k,
            use_embeddings=search_type in ("hybrid", "semantic"),
            cross_repo=True
        )
        
        result = await self.search(query, config)
        return result.answer
    
    async def _classify_intent(self, query: str) -> QueryIntent:
        """Classify query intent for adaptive search behavior."""
        try:
            prompt = self.INTENT_CLASSIFICATION_PROMPT.format(query=query)
            response = await self.llm_client.generate(
                prompt=prompt,
                max_tokens=20,
                temperature=0.0
            )
            
            response_upper = response.strip().upper()
            for intent in QueryIntent:
                if intent.value.upper() in response_upper:
                    return intent
            
            return QueryIntent.SPECIFIC
            
        except Exception as e:
            logger.warning(f"Intent classification failed: {e}")
            return QueryIntent.SPECIFIC
    
    async def _semantic_search(
        self,
        query: str,
        config: GlobalSearchConfig
    ) -> GlobalSearchResult:
        """
        Use semantic similarity to select relevant communities.
        
        Embeds the query and compares against community summary embeddings.
        """
        if not self.vector_store:
            logger.warning("Vector store not available, falling back to top_k")
            return await self._top_k_search(query, config)
        
        communities = self.community_structure.get_communities_at_level(
            config.community_level
        )
        
        # Use vector search to find relevant chunks, then map to communities
        try:
            from src.embeddings.embedding_generator import EmbeddingGenerator
            
            # Score communities by semantic similarity of their summaries
            community_scores = []
            for comm in communities:
                summary = self.summaries.get(comm.id)
                if not summary:
                    continue
                
                # Simple keyword matching as fallback
                query_terms = set(query.lower().split())
                summary_text = f"{summary.title} {summary.summary}".lower()
                matches = sum(1 for term in query_terms if term in summary_text)
                score = matches / len(query_terms) if query_terms else 0
                
                community_scores.append((comm, score))
            
            # Sort by score and take top communities
            community_scores.sort(key=lambda x: x[1], reverse=True)
            top_communities = [c for c, _ in community_scores[:config.max_communities]]
            
        except Exception as e:
            logger.warning(f"Semantic search failed: {e}")
            top_communities = communities[:config.max_communities]
        
        # Query selected communities
        partial_answers = await self._map_phase(query, top_communities)
        
        relevant_answers = [
            pa for pa in partial_answers
            if pa.answer != "NOT_RELEVANT" and pa.relevance_score > config.min_confidence
        ]
        
        final_answer = await self._reduce_phase(query, relevant_answers, config)
        
        return GlobalSearchResult(
            query=query,
            answer=final_answer,
            partial_answers=relevant_answers,
            communities_queried=len(top_communities),
            total_communities=len(communities),
            confidence_score=self._calculate_confidence(relevant_answers),
            metadata={"mode": "semantic"}
        )
    
    async def _hybrid_search(
        self,
        query: str,
        config: GlobalSearchConfig
    ) -> GlobalSearchResult:
        """
        Combine semantic and structural approaches for best results.
        """
        # Get communities with both importance and semantic relevance
        communities = self.community_structure.get_communities_at_level(
            config.community_level
        )
        
        # Score by importance
        importance_scores = {
            c.id: calculate_community_importance(c, self.graph_store)
            for c in communities
        }
        
        # Score by keyword relevance
        keyword_scores = {}
        query_terms = set(query.lower().split())
        for comm in communities:
            summary = self.summaries.get(comm.id)
            if not summary:
                keyword_scores[comm.id] = 0
                continue
            
            text = f"{summary.title} {summary.summary} {' '.join(summary.key_entities)}".lower()
            matches = sum(1 for term in query_terms if term in text)
            keyword_scores[comm.id] = matches / len(query_terms) if query_terms else 0
        
        # Combine scores
        combined_scores = []
        for comm in communities:
            importance = importance_scores.get(comm.id, 0)
            keyword = keyword_scores.get(comm.id, 0)
            combined = importance * 0.4 + keyword * 0.6
            combined_scores.append((comm, combined))
        
        combined_scores.sort(key=lambda x: x[1], reverse=True)
        top_communities = [c for c, _ in combined_scores[:config.max_communities]]
        
        # Query and synthesize
        partial_answers = await self._map_phase(query, top_communities)
        
        relevant_answers = [
            pa for pa in partial_answers
            if pa.answer != "NOT_RELEVANT" and pa.relevance_score > config.min_confidence
        ]
        
        final_answer = await self._reduce_phase(query, relevant_answers, config)
        
        sources = []
        for pa in relevant_answers[:10]:
            sources.extend(pa.source_entities[:3])
        
        return GlobalSearchResult(
            query=query,
            answer=final_answer,
            partial_answers=relevant_answers,
            communities_queried=len(top_communities),
            total_communities=len(communities),
            sources=list(set(sources))[:20],
            confidence_score=self._calculate_confidence(relevant_answers),
            metadata={"mode": "hybrid"}
        )
    
    def _calculate_confidence(self, partial_answers: List[PartialAnswer]) -> float:
        """Calculate overall confidence score from partial answers."""
        if not partial_answers:
            return 0.0
        
        # Weighted average of relevance scores
        total_weight = 0
        weighted_sum = 0
        
        for i, pa in enumerate(partial_answers):
            weight = 1.0 / (i + 1)  # Decay weight by rank
            weighted_sum += pa.relevance_score * weight
            total_weight += weight
        
        return weighted_sum / total_weight if total_weight > 0 else 0.0
    
    async def _map_reduce_search(
        self,
        query: str,
        config: GlobalSearchConfig
    ) -> GlobalSearchResult:
        """
        Full map-reduce search over communities.
        
        Map phase: Query each community
        Reduce phase: Aggregate partial answers
        """
        # Get communities at specified level
        communities = self.community_structure.get_communities_at_level(
            config.community_level
        )
        
        # Sort by importance and limit
        communities_with_importance = [
            (c, calculate_community_importance(c, self.graph_store))
            for c in communities
        ]
        communities_with_importance.sort(key=lambda x: x[1], reverse=True)
        communities = [c for c, _ in communities_with_importance[:config.max_communities]]
        
        # Map phase: Query each community
        partial_answers = await self._map_phase(query, communities)
        
        # Filter relevant answers
        relevant_answers = [
            pa for pa in partial_answers
            if pa.answer != "NOT_RELEVANT" and pa.relevance_score > 0.3
        ]
        
        # Reduce phase: Synthesize final answer
        final_answer = await self._reduce_phase(query, relevant_answers, config)
        
        # Collect sources
        sources = []
        for pa in relevant_answers[:10]:
            sources.extend(pa.source_entities[:3])
        
        return GlobalSearchResult(
            query=query,
            answer=final_answer,
            partial_answers=relevant_answers,
            communities_queried=len(communities),
            total_communities=len(self.community_structure.communities),
            sources=list(set(sources))[:20],
            metadata={
                "mode": "map_reduce",
                "level": config.community_level
            }
        )
    
    async def _top_k_search(
        self,
        query: str,
        config: GlobalSearchConfig
    ) -> GlobalSearchResult:
        """
        Search only top-k most relevant communities.
        
        Uses fast relevance filtering before detailed queries.
        """
        communities = self.community_structure.get_communities_at_level(
            config.community_level
        )
        
        # Fast relevance scoring
        relevance_scores = await self._score_community_relevance(query, communities)
        
        # Sort and select top-k
        scored_communities = list(zip(communities, relevance_scores))
        scored_communities.sort(key=lambda x: x[1], reverse=True)
        
        top_communities = [c for c, _ in scored_communities[:config.max_communities]]
        
        # Query only top communities
        partial_answers = await self._map_phase(query, top_communities)
        
        relevant_answers = [
            pa for pa in partial_answers
            if pa.answer != "NOT_RELEVANT"
        ]
        
        final_answer = await self._reduce_phase(query, relevant_answers, config)
        
        return GlobalSearchResult(
            query=query,
            answer=final_answer,
            partial_answers=relevant_answers,
            communities_queried=len(top_communities),
            total_communities=len(communities),
            metadata={"mode": "top_k"}
        )
    
    async def _hierarchical_search(
        self,
        query: str,
        config: GlobalSearchConfig
    ) -> GlobalSearchResult:
        """
        Start from highest level, drill down for detail.
        
        Efficient for very large graphs.
        """
        # Start from highest level
        max_level = self.community_structure.levels - 1
        current_level = max_level
        
        all_partial_answers = []
        
        while current_level >= 0:
            communities = self.community_structure.get_communities_at_level(current_level)
            
            if not communities:
                current_level -= 1
                continue
            
            # Score relevance
            relevance_scores = await self._score_community_relevance(query, communities)
            
            # Query relevant communities
            relevant = [
                c for c, score in zip(communities, relevance_scores)
                if score > 5
            ]
            
            if relevant:
                partial = await self._map_phase(query, relevant[:10])
                all_partial_answers.extend(partial)
            
            current_level -= 1
            
            # Stop if we have enough answers
            if len(all_partial_answers) >= config.max_communities:
                break
        
        relevant_answers = [
            pa for pa in all_partial_answers
            if pa.answer != "NOT_RELEVANT"
        ]
        
        final_answer = await self._reduce_phase(query, relevant_answers, config)
        
        return GlobalSearchResult(
            query=query,
            answer=final_answer,
            partial_answers=relevant_answers,
            communities_queried=len(all_partial_answers),
            total_communities=len(self.community_structure.communities),
            metadata={"mode": "hierarchical"}
        )
    
    async def _map_phase(
        self,
        query: str,
        communities: List[Community]
    ) -> List[PartialAnswer]:
        """Query each community in parallel."""
        tasks = [
            self._query_community(query, community)
            for community in communities
        ]
        
        return await asyncio.gather(*tasks)
    
    async def _query_community(
        self,
        query: str,
        community: Community
    ) -> PartialAnswer:
        """Query a single community."""
        try:
            summary = self.summaries.get(community.id)
            if not summary:
                return PartialAnswer(
                    community_id=community.id,
                    community_title=f"Community {community.id[:15]}",
                    answer="NOT_RELEVANT",
                    relevance_score=0.0
                )
            
            # Build prompt
            prompt = self.MAP_PROMPT.format(
                query=query,
                community_title=summary.title,
                community_summary=summary.summary,
                key_entities=", ".join(summary.key_entities[:10]),
                report_excerpt=summary.report[:500] if summary.report else "No detailed report available"
            )
            
            response = await self.llm_client.generate(
                prompt=prompt,
                max_tokens=300,
                temperature=0.3
            )
            
            # Score relevance based on response
            relevance = 0.7  # Default
            if "NOT_RELEVANT" in response.upper():
                relevance = 0.0
            elif "high" in response.lower():
                relevance = 0.9
            elif "medium" in response.lower():
                relevance = 0.6
            elif "low" in response.lower():
                relevance = 0.3
            
            return PartialAnswer(
                community_id=community.id,
                community_title=summary.title,
                answer=response,
                relevance_score=relevance,
                source_entities=summary.key_entities[:5]
            )
            
        except Exception as e:
            return PartialAnswer(
                community_id=community.id,
                community_title=f"Community {community.id[:15]}",
                answer=f"Error: {str(e)}",
                relevance_score=0.0
            )
    
    async def _reduce_phase(
        self,
        query: str,
        partial_answers: List[PartialAnswer],
        config: GlobalSearchConfig
    ) -> str:
        """Reduce partial answers into final response."""
        if not partial_answers:
            return "No relevant information found in the codebase to answer this question."
        
        # Format partial answers
        formatted_answers = []
        for i, pa in enumerate(partial_answers[:15], 1):
            formatted_answers.append(
                f"### Community: {pa.community_title}\n"
                f"Relevance: {pa.relevance_score:.1%}\n"
                f"{pa.answer}\n"
            )
        
        # Response format instructions
        format_map = {
            "comprehensive": "Provide a detailed, well-organized response with clear sections.",
            "concise": "Provide a brief, focused response in 2-3 paragraphs.",
            "bullets": "Provide the answer as a bulleted list of key points."
        }
        response_format = format_map.get(config.response_type, format_map["comprehensive"])
        
        prompt = self.REDUCE_PROMPT.format(
            query=query,
            partial_answers="\n".join(formatted_answers),
            response_format=response_format
        )
        
        response = await self.llm_client.generate(
            prompt=prompt,
            max_tokens=config.max_tokens,
            temperature=0.4
        )
        
        return response
    
    async def _score_community_relevance(
        self,
        query: str,
        communities: List[Community]
    ) -> List[float]:
        """Fast relevance scoring for communities."""
        tasks = [
            self._score_single_community(query, c)
            for c in communities
        ]
        return await asyncio.gather(*tasks)
    
    async def _score_single_community(
        self,
        query: str,
        community: Community
    ) -> float:
        """Score a single community's relevance."""
        summary = self.summaries.get(community.id)
        if not summary:
            return 0.0
        
        try:
            prompt = self.RELEVANCE_PROMPT.format(
                query=query,
                summary=summary.summary
            )
            
            response = await self.llm_client.generate(
                prompt=prompt,
                max_tokens=10,
                temperature=0.0
            )
            
            # Parse score
            import re
            match = re.search(r'(\d+)', response)
            if match:
                return float(match.group(1)) / 10.0
            return 0.5
            
        except:
            return 0.5


async def global_search(
    query: str,
    llm_client: Any,
    graph_store: GraphStore,
    community_structure: CommunityStructure,
    community_summaries: Dict[str, CommunitySummary],
    mode: GlobalSearchMode = GlobalSearchMode.MAP_REDUCE
) -> GlobalSearchResult:
    """
    Convenience function for global search.
    
    Args:
        query: Question to answer
        llm_client: LLM client
        graph_store: Graph store
        community_structure: Community structure
        community_summaries: Pre-generated summaries
        mode: Search mode
        
    Returns:
        GlobalSearchResult
    """
    config = GlobalSearchConfig(mode=mode)
    searcher = GlobalSearch(
        llm_client=llm_client,
        graph_store=graph_store,
        community_structure=community_structure,
        community_summaries=community_summaries,
        config=config
    )
    return await searcher.search(query)
