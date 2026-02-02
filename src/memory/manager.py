"""
Memory Manager - Unified interface for the contextual memory system.

This module provides:
- Integration of episodic, working, and knowledge graph memories
- Context building for LLM prompts
- Cross-session learning and retrieval enhancement
- Memory persistence and session management
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path

from src.memory.episodic import EpisodicMemory, Episode, EpisodeType
from src.memory.working import WorkingMemory, ContextElement, ContextType, ContextFrame
from src.memory.knowledge_graph import (
    KnowledgeContextGraph, ConceptNode, ConceptType, RelationType
)
from src.graph.retriever import RetrievalResult


@dataclass
class MemoryContext:
    """
    Assembled memory context for LLM.
    
    Contains all relevant information from memory systems.
    """
    # Conversation history
    recent_turns: List[Dict[str, Any]]
    
    # Working memory
    active_context: Dict[str, Any]
    current_focus: Optional[str]
    goals: List[str]
    
    # Knowledge graph insights
    query_expansions: List[str]
    relevant_concepts: List[Dict[str, Any]]
    solution_patterns: List[Dict[str, Any]]
    
    # Similar past interactions
    similar_queries: List[Dict[str, Any]]
    successful_patterns: List[Dict[str, Any]]
    
    # Metadata
    session_id: str
    context_tokens_estimate: int
    
    def to_prompt_section(self, max_tokens: int = 2000) -> str:
        """
        Convert to prompt section for LLM.
        
        Args:
            max_tokens: Approximate token budget
            
        Returns:
            Formatted prompt section
        """
        sections = []
        estimated_tokens = 0
        
        # Add conversation history (highest priority)
        if self.recent_turns:
            history = "\n".join([
                f"User: {t['query']}\nAssistant: {t.get('response', '[pending]')[:200]}"
                for t in self.recent_turns[-3:]  # Last 3 turns
            ])
            sections.append(f"## Recent Conversation:\n{history}")
            estimated_tokens += len(history) // 4
        
        # Add active focus
        if self.current_focus and estimated_tokens < max_tokens * 0.3:
            sections.append(f"## Current Focus:\n{self.current_focus}")
            estimated_tokens += len(self.current_focus) // 4
        
        # Add goals
        if self.goals and estimated_tokens < max_tokens * 0.4:
            goals_str = "\n".join([f"- {g}" for g in self.goals[:3]])
            sections.append(f"## User Goals:\n{goals_str}")
            estimated_tokens += len(goals_str) // 4
        
        # Add query expansions
        if self.query_expansions and estimated_tokens < max_tokens * 0.5:
            exp_str = ", ".join(self.query_expansions[:5])
            sections.append(f"## Related Terms: {exp_str}")
            estimated_tokens += len(exp_str) // 4
        
        # Add solution patterns if space allows
        if self.solution_patterns and estimated_tokens < max_tokens * 0.7:
            pattern = self.solution_patterns[0]
            sections.append(
                f"## Similar Successful Pattern:\n"
                f"Pattern: {pattern.get('pattern', '')[:100]}\n"
                f"Success rate: {pattern.get('success_rate', 0):.0%}"
            )
            estimated_tokens += 50
        
        # Add similar queries if space allows
        if self.similar_queries and estimated_tokens < max_tokens * 0.85:
            similar = self.similar_queries[0]
            sections.append(
                f"## Similar Past Query:\n"
                f"Query: {similar.get('query', '')[:100]}"
            )
            estimated_tokens += 30
        
        self.context_tokens_estimate = estimated_tokens
        return "\n\n".join(sections)


class MemoryManager:
    """
    Unified memory manager integrating all memory systems.
    
    Features:
    - Session management
    - Context building for LLM
    - Cross-session learning
    - Memory persistence
    """
    
    def __init__(
        self,
        persistence_dir: Optional[str] = None,
        embedding_generator=None,
        max_episodes: int = 10000,
        max_working_elements: int = 50
    ):
        """
        Initialize memory manager.
        
        Args:
            persistence_dir: Directory for persisting memories
            embedding_generator: Optional embedding generator
            max_episodes: Maximum episodes in episodic memory
            max_working_elements: Maximum elements in working memory
        """
        self.persistence_dir = Path(persistence_dir) if persistence_dir else None
        if self.persistence_dir:
            self.persistence_dir.mkdir(parents=True, exist_ok=True)
        
        self.embedding_generator = embedding_generator
        
        # Initialize memory systems
        self.episodic = EpisodicMemory(
            max_episodes=max_episodes,
            embedding_generator=embedding_generator
        )
        
        self.working = WorkingMemory(
            max_elements=max_working_elements
        )
        
        kg_path = str(self.persistence_dir / "knowledge_graph.json") if self.persistence_dir else None
        self.knowledge = KnowledgeContextGraph(
            embedding_generator=embedding_generator,
            persistence_path=kg_path
        )
        
        # Session state
        self.current_session_id: Optional[str] = None
        self.session_start_time: Optional[float] = None
        
        # Load persisted knowledge
        if kg_path:
            self.knowledge.load()
    
    def start_session(
        self, 
        repos: Optional[List[str]] = None,
        session_id: Optional[str] = None
    ) -> str:
        """
        Start a new conversation session.
        
        Args:
            repos: Active repositories for this session
            session_id: Optional external session ID to use
            
        Returns:
            Session ID
        """
        # Start episodic session
        self.current_session_id = self.episodic.start_session(session_id=session_id)
        self.session_start_time = time.time()
        
        # Initialize working memory
        self.working.clear()
        self.working.create_frame()
        
        # Set active repos
        if repos:
            self.working.set_active_repos(repos)
        
        return self.current_session_id
    
    def end_session(self):
        """End the current session and persist state."""
        if not self.current_session_id:
            return
        
        # End episodic session
        self.episodic.end_session()
        
        # Save knowledge graph
        if self.persistence_dir:
            self.knowledge.save()
            
            # Export session for potential future import
            session_data = self.episodic.export_session(self.current_session_id)
            session_path = self.persistence_dir / f"session_{self.current_session_id}.json"
            with open(session_path, 'w') as f:
                json.dump(session_data, f)
        
        self.current_session_id = None
        self.session_start_time = None
    
    async def process_query(
        self,
        query: str,
        repos: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, MemoryContext]:
        """
        Process a user query and build context.
        
        Args:
            query: User's question
            repos: Active repositories
            metadata: Additional metadata
            
        Returns:
            Tuple of (query_episode_id, memory_context)
        """
        # Ensure session exists
        if not self.current_session_id:
            self.start_session(repos)
        
        # Record query in episodic memory
        query_episode_id = self.episodic.record_query(
            query=query,
            repos=repos,
            metadata=metadata
        )
        
        # Update working memory
        self.working.push_topic(query[:50])
        
        # Add code entities mentioned in query to working memory
        self._extract_and_add_entities(query)
        
        # Update repos if provided
        if repos:
            self.working.set_active_repos(repos)
        
        # Create new context frame
        self.working.create_frame()
        
        # Build memory context
        context = self._build_memory_context(query)
        
        return query_episode_id, context
    
    async def process_response(
        self,
        response: str,
        query_episode_id: str,
        retrievals: List[RetrievalResult],
        success_score: Optional[float] = None
    ) -> str:
        """
        Process system response and learn from interaction.
        
        Args:
            response: System's answer
            query_episode_id: ID of the query being answered
            retrievals: Retrievals used
            success_score: Optional success score
            
        Returns:
            Response episode ID
        """
        # Record response in episodic memory
        retrieval_ids = [r.id for r in retrievals]
        response_episode_id = self.episodic.record_response(
            response=response,
            query_episode_id=query_episode_id,
            retrieval_ids=retrieval_ids,
            success_score=success_score
        )
        
        # Add response entities to working memory
        self._extract_and_add_entities(response, boost=0.3)
        
        # Learn from interaction
        query_ep = self.episodic.episodes.get(query_episode_id)
        if query_ep and success_score is not None:
            self.knowledge.learn_from_interaction(
                query=query_ep.content,
                response=response,
                retrievals=[
                    {"id": r.id, "content": r.content[:200], "file": r.file}
                    for r in retrievals
                ],
                success_score=success_score,
                repos=query_ep.active_repos
            )
        
        # Infer success if not provided
        if success_score is None:
            inferred_score = self.episodic.infer_success(response_episode_id)
            self.episodic.episodes[response_episode_id].success_score = inferred_score
        
        return response_episode_id
    
    def record_feedback(
        self,
        feedback_type: str,
        episode_id: str,
        score: float
    ):
        """
        Record explicit user feedback.
        
        Args:
            feedback_type: Type of feedback
            episode_id: Episode being rated
            score: Feedback score (0-1)
        """
        self.episodic.record_feedback(
            feedback_type=feedback_type,
            related_episode_id=episode_id,
            score=score
        )
        
        # Update knowledge graph based on feedback
        episode = self.episodic.episodes.get(episode_id)
        if episode and episode.type == EpisodeType.RESPONSE:
            # Find associated query
            for rel_id in episode.related_ids:
                query_ep = self.episodic.episodes.get(rel_id)
                if query_ep and query_ep.type == EpisodeType.QUERY:
                    # Re-learn with explicit feedback
                    self.knowledge.learn_from_interaction(
                        query=query_ep.content,
                        response=episode.content,
                        retrievals=[],
                        success_score=score,
                        repos=query_ep.active_repos
                    )
                    break
    
    def _build_memory_context(self, query: str) -> MemoryContext:
        """Build complete memory context for a query."""
        # Get conversation history
        recent_turns = self.episodic.get_conversation_context(max_turns=5)
        
        # Get working memory context
        working_context = self.working.get_context_summary(max_elements=10)
        
        # Get current focus
        current_focus = None
        if self.working.current_frame and self.working.current_frame.primary_focus:
            focus_element = self.working.elements.get(
                self.working.current_frame.primary_focus
            )
            if focus_element:
                current_focus = focus_element.content
        
        # Get goals
        goals = [
            self.working.elements[g].content
            for g in self.working.goals
            if g in self.working.elements
        ]
        
        # Get knowledge graph context
        kg_context = self.knowledge.get_context_for_query(query)
        
        # Get similar past queries
        similar = self.episodic.get_similar_queries(query, top_k=3)
        similar_queries = [
            {
                "query": ep.content,
                "score": score,
                "success": ep.success_score,
                "time_ago": time.time() - ep.timestamp
            }
            for ep, score in similar if score > 0.3
        ]
        
        # Get successful patterns
        successful = self.episodic.get_successful_patterns(min_score=0.7)
        
        return MemoryContext(
            recent_turns=recent_turns,
            active_context=working_context,
            current_focus=current_focus,
            goals=goals,
            query_expansions=kg_context.get("expansions", []),
            relevant_concepts=kg_context.get("relevant_concepts", []),
            solution_patterns=kg_context.get("solution_patterns", []),
            similar_queries=similar_queries,
            successful_patterns=successful[:3],
            session_id=self.current_session_id or "",
            context_tokens_estimate=0
        )
    
    def _extract_and_add_entities(self, text: str, boost: float = 0.0):
        """Extract entities from text and add to working memory."""
        import re
        
        # Extract code entities
        code_patterns = [
            (r'`(\w+)\(`', ContextType.CODE_ENTITY),  # Function calls
            (r'`(\w+)`', ContextType.CODE_ENTITY),     # Inline code
            (r'class\s+(\w+)', ContextType.CODE_ENTITY),
            (r'function\s+(\w+)', ContextType.CODE_ENTITY),
            (r'def\s+(\w+)', ContextType.CODE_ENTITY),
        ]
        
        for pattern, ctx_type in code_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if len(match) > 2:
                    elem_id = self.working.add_element(
                        type=ctx_type,
                        content=match,
                        relevance=0.7 + boost
                    )
    
    def enhance_retrievals(
        self,
        query: str,
        retrievals: List[RetrievalResult],
        max_boost: int = 3
    ) -> List[RetrievalResult]:
        """
        Enhance retrieval results using memory context.
        
        Args:
            query: User query
            retrievals: Original retrieval results
            max_boost: Maximum results to boost
            
        Returns:
            Enhanced retrieval results
        """
        if not retrievals:
            return retrievals
        
        # Get query expansions from knowledge graph
        expansions = set(self.knowledge.expand_query(query))
        
        # Get relevant concepts
        query_keywords = set(query.lower().split())
        
        # Score boost based on memory relevance
        boosted = []
        for result in retrievals:
            boost = 0.0
            content_lower = result.content.lower()
            
            # Boost if matches expansion terms
            for exp in expansions:
                if exp in content_lower:
                    boost += 0.05
            
            # Boost if from currently focused file
            if self.working.current_frame:
                for file in self.working.current_frame.active_files:
                    if result.file and file in result.file:
                        boost += 0.1
                        break
            
            # Boost if entity is in working memory
            for element in self.working.elements.values():
                if element.type == ContextType.CODE_ENTITY:
                    if element.content.lower() in content_lower:
                        boost += 0.08
            
            # Apply boost (cap at 0.3)
            boosted_result = RetrievalResult(
                id=result.id,
                content=result.content,
                score=min(1.0, result.score + min(boost, 0.3)),
                source=result.source,
                metadata=result.metadata,
                node=result.node,
                path=result.path,
                file=result.file,
                line=result.line,
                repo=result.repo
            )
            boosted.append(boosted_result)
        
        # Re-sort by boosted score
        boosted.sort(key=lambda x: x.score, reverse=True)
        
        return boosted
    
    def get_enhanced_prompt_context(
        self,
        query: str,
        max_tokens: int = 2000
    ) -> str:
        """
        Get enhanced context section for LLM prompt.
        
        Args:
            query: Current query
            max_tokens: Token budget
            
        Returns:
            Formatted context section
        """
        context = self._build_memory_context(query)
        return context.to_prompt_section(max_tokens=max_tokens)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory system statistics."""
        return {
            "episodic": {
                "total_episodes": self.episodic.stats["total_episodes"],
                "total_sessions": self.episodic.stats["total_sessions"],
                "current_session_episodes": len(
                    self.episodic.sessions.get(self.current_session_id, [])
                ) if self.current_session_id else 0
            },
            "working": {
                "active_elements": len(self.working.elements),
                "topic_depth": len(self.working.topic_stack),
                "goals_count": len(self.working.goals)
            },
            "knowledge": {
                "total_concepts": self.knowledge.stats["total_concepts"],
                "total_relations": self.knowledge.stats["total_relations"],
                "queries_processed": self.knowledge.stats["queries_processed"]
            }
        }


def create_memory_manager(
    persistence_dir: Optional[str] = None,
    embedding_generator=None
) -> MemoryManager:
    """
    Factory function to create a memory manager.
    
    Args:
        persistence_dir: Directory for persistence
        embedding_generator: Optional embedding generator
        
    Returns:
        Configured MemoryManager
    """
    return MemoryManager(
        persistence_dir=persistence_dir,
        embedding_generator=embedding_generator
    )
