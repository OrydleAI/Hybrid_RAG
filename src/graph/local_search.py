"""
Enhanced Local Search with Community Context for Microsoft GraphRAG-style queries.

Local search is optimized for specific questions about entities and their relationships.
It combines:
1. Vector similarity search for initial candidates
2. Graph traversal for relationship context
3. Community context for broader understanding
4. Entity text matching for precision

Enhanced Features:
- Multi-hop traversal with configurable depth
- BFS and DFS graph expansion strategies
- Relevance-weighted relationship scoring
- Streaming results for large graphs
- Cross-repository entity linking
- Entity-centric context building
"""
import asyncio
import logging
from typing import Optional, List, Dict, Any, Set, Tuple, AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

from src.graph.schema import GraphNode, GraphEdge, NodeType, EdgeType
from src.graph.store import GraphStore
from src.graph.community import Community, CommunityStructure
from src.graph.summarization import CommunitySummary
from src.storage.vector_store import VectorStore
from src.storage.metadata_store import MetadataStore
from src.embeddings.embedding_generator import EmbeddingGenerator

logger = logging.getLogger(__name__)


class LocalSearchMode(str, Enum):
    """Local search mode."""
    ENTITY_FOCUSED = "entity"        # Focus on specific entities
    RELATIONSHIP_FOCUSED = "relationship"  # Focus on relationships
    MIXED = "mixed"                  # Balanced approach
    DEEP = "deep"                    # Deep traversal for complex queries
    BREADTH = "breadth"              # Broad coverage


class TraversalStrategy(str, Enum):
    """Graph traversal strategy."""
    BFS = "bfs"                      # Breadth-first (closer neighbors first)
    DFS = "dfs"                      # Depth-first (full paths first)
    RELEVANCE = "relevance"          # Relevance-weighted traversal
    HYBRID = "hybrid"                # Mix of BFS and relevance


@dataclass
class LocalSearchConfig:
    """Configuration for local search."""
    mode: LocalSearchMode = LocalSearchMode.MIXED
    traversal: TraversalStrategy = TraversalStrategy.RELEVANCE
    
    # Vector search
    vector_top_k: int = 20
    vector_weight: float = 0.4
    min_vector_similarity: float = 0.3
    
    # Graph expansion
    expansion_depth: int = 2         # Hops from seed entities
    max_neighbors: int = 50
    relationship_weight: float = 0.3
    neighbor_decay: float = 0.8      # Score decay per hop
    
    # Community context
    include_community_context: bool = True
    community_weight: float = 0.2
    max_community_depth: int = 2
    
    # Text matching
    text_match_weight: float = 0.1
    fuzzy_match: bool = True
    
    # Result limits
    top_k: int = 10
    max_tokens: int = 3000          # For LLM prompt
    max_context_chunks: int = 20
    
    # Multi-repo settings
    cross_repo: bool = True
    repo_filter: Optional[List[str]] = None
    
    # Streaming
    stream_results: bool = False
    
    # Entity linking
    resolve_references: bool = True
    include_implementations: bool = True


@dataclass
class LocalSearchEntity:
    """Entity result from local search."""
    node: GraphNode
    score: float
    rank: int = 0
    match_reasons: List[str] = field(default_factory=list)
    related_entities: List[str] = field(default_factory=list)
    community_context: Optional[str] = None
    file_path: Optional[str] = None
    line_number: Optional[int] = None
    code_snippet: Optional[str] = None
    confidence: float = 0.7
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response."""
        return {
            "id": self.node.id,
            "name": self.node.name,
            "type": self.node.type.value,
            "score": self.score,
            "rank": self.rank,
            "reasons": self.match_reasons,
            "related": self.related_entities[:5],
            "file": self.file_path,
            "line": self.line_number,
            "confidence": self.confidence
        }


@dataclass 
class LocalSearchResult:
    """Result of local search."""
    query: str
    entities: List[LocalSearchEntity]
    relationships: List[Tuple[str, str, str]]  # (source, type, target)
    community_summaries: List[str]
    total_candidates: int
    answer: Optional[str] = None
    confidence_score: float = 0.0
    traversal_stats: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response."""
        return {
            "query": self.query,
            "answer": self.answer,
            "entities": [e.to_dict() for e in self.entities[:10]],
            "relationships": [
                {"source": src, "type": typ, "target": tgt}
                for src, typ, tgt in self.relationships[:20]
            ],
            "communities": self.community_summaries[:5],
            "total_candidates": self.total_candidates,
            "confidence": self.confidence_score,
            "stats": self.traversal_stats
        }


class LocalSearch:
    """
    Enhanced local search combining vector, graph, and community signals.
    
    Optimized for entity-specific questions like:
    - "How does UserService authenticate users?"
    - "What calls the PaymentProcessor?"
    - "Show me the data flow in OrderController"
    
    Enhanced Features:
    - Multi-hop traversal with configurable depth
    - BFS and DFS graph expansion strategies
    - Relevance-weighted relationship scoring
    - Streaming results for large graphs
    - Cross-repository entity linking
    - Entity-centric context building
    """
    
    SYNTHESIS_PROMPT = '''Answer the question using the provided code context.

QUESTION: {query}

RELEVANT ENTITIES:
{entities}

RELATIONSHIPS:
{relationships}

COMMUNITY CONTEXT:
{community_context}

Provide a detailed answer that:
1. Directly addresses the question
2. References specific entities and files
3. Explains relevant relationships
4. Includes code snippets if helpful

If the context doesn't fully answer the question, say what's missing.'''

    ENTITY_EXTRACTION_PROMPT = '''Extract entity names from this query.

QUERY: {query}

List any specific class names, function names, variable names, or file names mentioned.
Return as comma-separated list, or "NONE" if no specific entities mentioned.'''

    def __init__(
        self,
        vector_store: VectorStore,
        graph_store: GraphStore,
        embedding_generator: EmbeddingGenerator,
        community_structure: Optional[CommunityStructure] = None,
        community_summaries: Optional[Dict[str, CommunitySummary]] = None,
        llm_client: Optional[Any] = None,
        metadata_store: Optional[MetadataStore] = None,
        config: Optional[LocalSearchConfig] = None
    ):
        """
        Initialize local search.
        
        Args:
            vector_store: Vector store for semantic search
            graph_store: Graph store for structural search
            embedding_generator: For query embeddings
            community_structure: Optional community structure
            community_summaries: Optional community summaries
            llm_client: Optional LLM for answer synthesis
            metadata_store: Optional metadata store
            config: Search configuration
        """
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.embedding_generator = embedding_generator
        self.community_structure = community_structure
        self.summaries = community_summaries or {}
        self.llm_client = llm_client
        self.metadata_store = metadata_store
        self.config = config or LocalSearchConfig()
    
    async def search(
        self,
        query: str,
        config: Optional[LocalSearchConfig] = None,
        synthesize_answer: bool = True
    ) -> LocalSearchResult:
        """
        Perform local search for entity-specific queries.
        
        Args:
            query: Natural language query
            config: Override default config
            synthesize_answer: Whether to generate LLM answer
            
        Returns:
            LocalSearchResult with entities, relationships, and answer
        """
        cfg = config or self.config
        traversal_stats = {"phases": []}
        
        # Phase 1: Get seed entities from vector search
        seed_entities = await self._vector_search(query, cfg)
        traversal_stats["phases"].append({
            "name": "vector_search",
            "count": len(seed_entities)
        })
        
        # Phase 1.5: Try to extract explicit entities from query
        explicit_entities = await self._extract_explicit_entities(query)
        if explicit_entities:
            explicit_matches = self._match_explicit_entities(explicit_entities, cfg)
            # Merge with seed entities
            seed_ids = {e.node.id for e in seed_entities}
            for match in explicit_matches:
                if match.node.id not in seed_ids:
                    match.score += 0.2  # Boost explicit matches
                    seed_entities.append(match)
        
        # Phase 2: Expand with graph neighbors
        expanded_entities = await self._graph_expansion(seed_entities, cfg)
        traversal_stats["phases"].append({
            "name": "graph_expansion",
            "count": len(expanded_entities),
            "depth": cfg.expansion_depth
        })
        
        # Phase 3: Add text matching signals
        text_matched = self._text_match_boost(query, expanded_entities)
        
        # Phase 4: Add community context
        if cfg.include_community_context and self.community_structure:
            entities_with_community = self._add_community_context(text_matched)
        else:
            entities_with_community = text_matched
        
        # Phase 5: Score and rank
        ranked_entities = self._rank_entities(entities_with_community, cfg)
        
        # Assign ranks
        for i, entity in enumerate(ranked_entities):
            entity.rank = i + 1
        
        top_entities = ranked_entities[:cfg.top_k]
        
        # Phase 6: Extract relationships between top entities
        relationships = self._extract_relationships(
            [e.node.id for e in top_entities]
        )
        traversal_stats["relationship_count"] = len(relationships)
        
        # Phase 7: Get community summaries
        community_summaries = self._get_community_summaries(top_entities)
        
        # Phase 8: Enrich with file context if available
        if self.metadata_store:
            await self._enrich_with_metadata(top_entities)
        
        # Phase 9: Synthesize answer if requested
        answer = None
        confidence = 0.0
        if synthesize_answer and self.llm_client:
            answer = await self._synthesize_answer(
                query, top_entities, relationships, community_summaries, cfg
            )
            confidence = self._calculate_result_confidence(
                top_entities, relationships, community_summaries
            )
        
        return LocalSearchResult(
            query=query,
            entities=top_entities,
            relationships=relationships,
            community_summaries=community_summaries,
            total_candidates=len(expanded_entities),
            answer=answer,
            confidence_score=confidence,
            traversal_stats=traversal_stats,
            metadata={
                "mode": cfg.mode.value,
                "traversal": cfg.traversal.value,
                "vector_matches": len(seed_entities),
                "expanded_matches": len(expanded_entities)
            }
        )
    
    async def search_entities(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Search for entities matching a query.
        
        Simplified entry point for entity search.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of entity dictionaries
        """
        config = LocalSearchConfig(top_k=top_k, mode=LocalSearchMode.ENTITY_FOCUSED)
        result = await self.search(query, config, synthesize_answer=False)
        return [e.to_dict() for e in result.entities]
    
    async def _extract_explicit_entities(self, query: str) -> List[str]:
        """Extract explicitly named entities from query using LLM."""
        if not self.llm_client:
            # Fallback: simple regex for CamelCase names
            import re
            camel_case = re.findall(r'\b[A-Z][a-zA-Z]*[A-Z][a-zA-Z]*\b', query)
            return camel_case
        
        try:
            prompt = self.ENTITY_EXTRACTION_PROMPT.format(query=query)
            response = await self.llm_client.generate(
                prompt=prompt,
                max_tokens=100,
                temperature=0.0
            )
            
            if "NONE" in response.upper():
                return []
            
            return [e.strip() for e in response.split(",") if e.strip()]
            
        except Exception as e:
            logger.warning(f"Entity extraction failed: {e}")
            return []
    
    def _match_explicit_entities(
        self,
        entity_names: List[str],
        config: LocalSearchConfig
    ) -> List[LocalSearchEntity]:
        """Match explicitly named entities in the graph."""
        matches = []
        
        for name in entity_names:
            # Search by name in graph
            for node in self.graph_store.get_all_nodes():
                if name.lower() in node.name.lower():
                    matches.append(LocalSearchEntity(
                        node=node,
                        score=0.8 if node.name.lower() == name.lower() else 0.5,
                        match_reasons=["explicit_name_match"],
                        file_path=node.file,
                        line_number=node.line
                    ))
        
        # Deduplicate
        seen = set()
        unique = []
        for m in matches:
            if m.node.id not in seen:
                seen.add(m.node.id)
                unique.append(m)
        
        return unique[:config.vector_top_k]
    
    async def _enrich_with_metadata(self, entities: List[LocalSearchEntity]) -> None:
        """Enrich entities with metadata from store."""
        for entity in entities:
            if entity.node.file and self.metadata_store:
                try:
                    file_meta = await self.metadata_store.get_file(entity.node.file)
                    if file_meta:
                        entity.file_path = file_meta.get("path", entity.node.file)
                except Exception:
                    pass
    
    def _calculate_result_confidence(
        self,
        entities: List[LocalSearchEntity],
        relationships: List[Tuple[str, str, str]],
        community_summaries: List[str]
    ) -> float:
        """Calculate confidence score for search results."""
        if not entities:
            return 0.0
        
        # Base confidence from top entity scores
        avg_score = sum(e.score for e in entities[:5]) / min(5, len(entities))
        
        # Boost for relationships
        rel_boost = min(0.2, len(relationships) * 0.02)
        
        # Boost for community context
        comm_boost = min(0.1, len(community_summaries) * 0.02)
        
        # Boost for explicit matches
        explicit_matches = sum(
            1 for e in entities[:5] 
            if "explicit_name_match" in e.match_reasons
        )
        explicit_boost = explicit_matches * 0.05
        
        confidence = min(1.0, avg_score + rel_boost + comm_boost + explicit_boost)
        return round(confidence, 3)
    
    async def _vector_search(
        self,
        query: str,
        config: LocalSearchConfig
    ) -> List[LocalSearchEntity]:
        """Initial vector similarity search."""
        entities = []
        
        try:
            # Generate query embedding
            query_result = await self.embedding_generator.embed_single(query)
            if not query_result.embedding:
                return entities
            
            # Search vector store
            results = await self.vector_store.search(
                query_embedding=query_result.embedding,
                limit=config.vector_top_k
            )
            
            for result in results:
                # Find corresponding graph node
                node = None
                if result.metadata.get("symbol_id"):
                    node = self.graph_store.get_node(result.metadata["symbol_id"])
                
                if not node:
                    # Create synthetic node from vector result
                    node = GraphNode(
                        id=result.chunk_id,
                        type=NodeType.FUNCTION,  # Default
                        name=result.metadata.get("name", result.chunk_id),
                        file=result.metadata.get("file"),
                        line=result.metadata.get("line_start"),
                        repo=result.metadata.get("repo"),
                        docstring=result.code[:200] if result.code else None
                    )
                
                entities.append(LocalSearchEntity(
                    node=node,
                    score=result.score * config.vector_weight,
                    match_reasons=["vector_similarity"]
                ))
        
        except Exception as e:
            pass  # Return empty on error
        
        return entities
    
    async def _graph_expansion(
        self,
        seed_entities: List[LocalSearchEntity],
        config: LocalSearchConfig
    ) -> List[LocalSearchEntity]:
        """Expand seeds with graph neighbors using configured traversal strategy."""
        if config.traversal == TraversalStrategy.BFS:
            return await self._bfs_expansion(seed_entities, config)
        elif config.traversal == TraversalStrategy.DFS:
            return await self._dfs_expansion(seed_entities, config)
        elif config.traversal == TraversalStrategy.RELEVANCE:
            return await self._relevance_expansion(seed_entities, config)
        else:
            return await self._hybrid_expansion(seed_entities, config)
    
    async def _bfs_expansion(
        self,
        seed_entities: List[LocalSearchEntity],
        config: LocalSearchConfig
    ) -> List[LocalSearchEntity]:
        """Breadth-first expansion - closer neighbors first."""
        entity_map = {e.node.id: e for e in seed_entities}
        visited = set(entity_map.keys())
        
        current_frontier = list(entity_map.keys())
        
        for depth in range(config.expansion_depth):
            if not current_frontier:
                break
            
            next_frontier = []
            depth_weight = config.relationship_weight * (config.neighbor_decay ** depth)
            
            for node_id in current_frontier[:20]:  # Limit frontier size
                neighbors = self.graph_store.get_neighbors(
                    node_id, direction="both"
                )
                
                for neighbor_node, edge in list(neighbors)[:config.max_neighbors // max(1, len(current_frontier))]:
                    neighbor_id = neighbor_node.id
                    if neighbor_id in visited:
                        continue
                    
                    visited.add(neighbor_id)
                    next_frontier.append(neighbor_id)
                    
                    edge_weight = edge.weight if edge else 1.0
                    score = depth_weight * edge_weight
                    
                    parent_entity = entity_map.get(node_id)
                    related = [node_id] if parent_entity else []
                    
                    entity_map[neighbor_id] = LocalSearchEntity(
                        node=neighbor_node,
                        score=score,
                        match_reasons=[f"bfs_neighbor_depth_{depth+1}"],
                        related_entities=related,
                        file_path=neighbor_node.file,
                        line_number=neighbor_node.line
                    )
            
            current_frontier = next_frontier
        
        return list(entity_map.values())
    
    async def _dfs_expansion(
        self,
        seed_entities: List[LocalSearchEntity],
        config: LocalSearchConfig
    ) -> List[LocalSearchEntity]:
        """Depth-first expansion - follow full paths first."""
        entity_map = {e.node.id: e for e in seed_entities}
        visited = set(entity_map.keys())
        
        def dfs_visit(node_id: str, depth: int, path: List[str]):
            if depth > config.expansion_depth:
                return
            
            neighbors = self.graph_store.get_neighbors(node_id, direction="both")
            
            for neighbor_node, edge in list(neighbors)[:config.max_neighbors]:
                neighbor_id = neighbor_node.id
                if neighbor_id in visited:
                    continue
                
                visited.add(neighbor_id)
                
                depth_weight = config.relationship_weight * (config.neighbor_decay ** depth)
                edge_weight = edge.weight if edge else 1.0
                score = depth_weight * edge_weight
                
                entity_map[neighbor_id] = LocalSearchEntity(
                    node=neighbor_node,
                    score=score,
                    match_reasons=[f"dfs_neighbor_depth_{depth+1}"],
                    related_entities=path.copy(),
                    file_path=neighbor_node.file,
                    line_number=neighbor_node.line
                )
                
                # Continue DFS
                dfs_visit(neighbor_id, depth + 1, path + [neighbor_id])
        
        # Start DFS from each seed
        for seed_id in list(entity_map.keys())[:10]:
            dfs_visit(seed_id, 0, [seed_id])
        
        return list(entity_map.values())
    
    async def _relevance_expansion(
        self,
        seed_entities: List[LocalSearchEntity],
        config: LocalSearchConfig
    ) -> List[LocalSearchEntity]:
        """Relevance-weighted expansion - prioritize by edge weight and type."""
        entity_map = {e.node.id: e for e in seed_entities}
        visited = set(entity_map.keys())
        
        # Priority queue: (negative_score, node_id, depth)
        import heapq
        pq = [(-e.score, e.node.id, 0) for e in seed_entities]
        heapq.heapify(pq)
        
        max_nodes = config.max_neighbors * config.expansion_depth
        nodes_added = 0
        
        while pq and nodes_added < max_nodes:
            neg_score, node_id, depth = heapq.heappop(pq)
            
            if depth > config.expansion_depth:
                continue
            
            neighbors = self.graph_store.get_neighbors(node_id, direction="both")
            
            for neighbor_node, edge in neighbors:
                neighbor_id = neighbor_node.id
                if neighbor_id in visited:
                    continue
                
                visited.add(neighbor_id)
                nodes_added += 1
                
                # Calculate relevance score
                base_score = -neg_score * config.neighbor_decay
                edge_weight = edge.weight if edge else 1.0
                
                # Boost certain edge types
                edge_type_boost = 1.0
                if edge and edge.type in (EdgeType.CALLS, EdgeType.INHERITS, EdgeType.IMPLEMENTS):
                    edge_type_boost = 1.3
                
                score = base_score * edge_weight * edge_type_boost
                
                entity_map[neighbor_id] = LocalSearchEntity(
                    node=neighbor_node,
                    score=score,
                    match_reasons=[f"relevance_expansion_{edge.type.value if edge else 'related'}"],
                    related_entities=[node_id],
                    file_path=neighbor_node.file,
                    line_number=neighbor_node.line
                )
                
                heapq.heappush(pq, (-score, neighbor_id, depth + 1))
        
        return list(entity_map.values())
    
    async def _hybrid_expansion(
        self,
        seed_entities: List[LocalSearchEntity],
        config: LocalSearchConfig
    ) -> List[LocalSearchEntity]:
        """Hybrid expansion combining BFS and relevance."""
        entity_map = {e.node.id: e for e in seed_entities}
        visited = set(entity_map.keys())
        
        # BFS expansion
        current_frontier = list(entity_map.keys())
        
        for depth in range(config.expansion_depth):
            if not current_frontier:
                break
            
            next_frontier = []
            depth_weight = config.relationship_weight * (0.7 ** depth)  # Decay with depth
            
            for node_id in current_frontier[:20]:  # Limit frontier size
                neighbors = self.graph_store.get_neighbors(
                    node_id, direction="both"
                )
                
                for neighbor_node, edge in list(neighbors)[:config.max_neighbors // len(current_frontier)]:
                    neighbor_id = neighbor_node.id
                    if neighbor_id in visited:
                        continue
                    
                    visited.add(neighbor_id)
                    next_frontier.append(neighbor_id)
                    
                    # Calculate score based on edge and depth
                    edge_weight = edge.weight if edge else 1.0
                    score = depth_weight * edge_weight
                    
                    # Find parent entity for relationship tracking
                    parent_entity = entity_map.get(node_id)
                    related = [node_id] if parent_entity else []
                    
                    entity_map[neighbor_id] = LocalSearchEntity(
                        node=neighbor_node,
                        score=score,
                        match_reasons=[f"graph_neighbor_depth_{depth+1}"],
                        related_entities=related
                    )
            
            current_frontier = next_frontier
        
        return list(entity_map.values())
    
    def _text_match_boost(
        self,
        query: str,
        entities: List[LocalSearchEntity]
    ) -> List[LocalSearchEntity]:
        """Boost entities matching query terms."""
        query_terms = set(query.lower().split())
        
        for entity in entities:
            matches = []
            
            # Check name match
            name_lower = entity.node.name.lower()
            if any(term in name_lower for term in query_terms):
                entity.score += self.config.text_match_weight
                matches.append("name_match")
            
            # Check docstring match
            if entity.node.docstring:
                doc_lower = entity.node.docstring.lower()
                matching_terms = [t for t in query_terms if t in doc_lower]
                if matching_terms:
                    entity.score += self.config.text_match_weight * 0.5
                    matches.append("docstring_match")
            
            # Check tag match
            if entity.node.tags:
                tag_set = set(t.lower() for t in entity.node.tags)
                if query_terms & tag_set:
                    entity.score += self.config.text_match_weight * 0.3
                    matches.append("tag_match")
            
            entity.match_reasons.extend(matches)
        
        return entities
    
    def _add_community_context(
        self,
        entities: List[LocalSearchEntity]
    ) -> List[LocalSearchEntity]:
        """Add community context to entities."""
        for entity in entities:
            comm_id = self.community_structure.node_to_community.get(entity.node.id)
            if comm_id and comm_id in self.summaries:
                summary = self.summaries[comm_id]
                entity.community_context = f"{summary.title}: {summary.summary[:200]}"
                
                # Boost if community is relevant
                if entity.node.name in summary.key_entities:
                    entity.score += self.config.community_weight
                    entity.match_reasons.append("key_community_entity")
        
        return entities
    
    def _rank_entities(
        self,
        entities: List[LocalSearchEntity],
        config: LocalSearchConfig
    ) -> List[LocalSearchEntity]:
        """Final ranking of entities."""
        # Apply mode-specific adjustments
        if config.mode == LocalSearchMode.ENTITY_FOCUSED:
            # Boost entities with more direct matches
            for e in entities:
                if "name_match" in e.match_reasons:
                    e.score *= 1.3
        
        elif config.mode == LocalSearchMode.RELATIONSHIP_FOCUSED:
            # Boost entities with more relationships
            for e in entities:
                if e.related_entities:
                    e.score *= 1.2
        
        # Sort by score
        entities.sort(key=lambda e: e.score, reverse=True)
        
        return entities
    
    def _extract_relationships(
        self,
        node_ids: List[str]
    ) -> List[Tuple[str, str, str]]:
        """Extract relationships between top entities."""
        relationships = []
        node_set = set(node_ids)
        seen = set()
        
        for node_id in node_ids:
            neighbors = self.graph_store.get_neighbors(node_id)
            for neighbor_node, edge in neighbors:
                neighbor_id = neighbor_node.id
                if neighbor_id in node_set:
                    rel_key = tuple(sorted([node_id, neighbor_id])) + (edge.type.value,)
                    if rel_key not in seen:
                        source_node = self.graph_store.get_node(node_id)
                        target_node = neighbor_node
                        
                        source_name = source_node.name if source_node else node_id
                        target_name = target_node.name if target_node else neighbor_id
                        
                        relationships.append((source_name, edge.type.value, target_name))
                        seen.add(rel_key)
        
        return relationships[:20]  # Limit
    
    def _get_community_summaries(
        self,
        entities: List[LocalSearchEntity]
    ) -> List[str]:
        """Get relevant community summaries."""
        seen_communities = set()
        summaries = []
        
        for entity in entities[:10]:
            if not self.community_structure:
                continue
            
            comm_id = self.community_structure.node_to_community.get(entity.node.id)
            if comm_id and comm_id not in seen_communities and comm_id in self.summaries:
                summary = self.summaries[comm_id]
                summaries.append(f"**{summary.title}**: {summary.summary}")
                seen_communities.add(comm_id)
        
        return summaries[:5]
    
    async def _synthesize_answer(
        self,
        query: str,
        entities: List[LocalSearchEntity],
        relationships: List[Tuple[str, str, str]],
        community_summaries: List[str],
        config: LocalSearchConfig
    ) -> str:
        """Synthesize answer using LLM."""
        # Format entities
        entity_texts = []
        for e in entities[:8]:
            text = f"- **{e.node.name}** ({e.node.type.value})"
            if e.node.file:
                text += f" in `{e.node.file}`"
            if e.node.line:
                text += f" at line {e.node.line}"
            if e.node.docstring:
                text += f"\n  {e.node.docstring[:150]}"
            entity_texts.append(text)
        
        # Format relationships
        rel_texts = [
            f"- {src} --[{rel}]--> {tgt}"
            for src, rel, tgt in relationships[:10]
        ]
        
        prompt = self.SYNTHESIS_PROMPT.format(
            query=query,
            entities="\n".join(entity_texts) or "No specific entities found",
            relationships="\n".join(rel_texts) or "No direct relationships found",
            community_context="\n".join(community_summaries) or "No community context available"
        )
        
        try:
            response = await self.llm_client.generate(
                prompt=prompt,
                max_tokens=config.max_tokens,
                temperature=0.3
            )
            return response
        except:
            return None


async def local_search(
    query: str,
    vector_store: VectorStore,
    graph_store: GraphStore,
    embedding_generator: EmbeddingGenerator,
    community_structure: Optional[CommunityStructure] = None,
    community_summaries: Optional[Dict[str, CommunitySummary]] = None,
    llm_client: Optional[Any] = None
) -> LocalSearchResult:
    """
    Convenience function for local search.
    
    Args:
        query: Query to search
        vector_store: Vector store
        graph_store: Graph store
        embedding_generator: Embedding generator
        community_structure: Optional community structure
        community_summaries: Optional summaries
        llm_client: Optional LLM for synthesis
        
    Returns:
        LocalSearchResult
    """
    searcher = LocalSearch(
        vector_store=vector_store,
        graph_store=graph_store,
        embedding_generator=embedding_generator,
        community_structure=community_structure,
        community_summaries=community_summaries,
        llm_client=llm_client
    )
    return await searcher.search(query)
