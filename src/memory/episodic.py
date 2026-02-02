"""
Episodic Memory System for storing conversation history and interaction outcomes.

Episodic memory captures:
- Individual conversation turns (queries + responses)
- Success/failure outcomes of interactions
- Temporal ordering of events
- Associations between episodes (follow-ups, clarifications)
"""

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Set, Tuple
from enum import Enum
from collections import defaultdict


class EpisodeType(str, Enum):
    """Types of episodes that can be stored."""
    QUERY = "query"           # User asked a question
    RESPONSE = "response"     # System generated answer
    RETRIEVAL = "retrieval"   # Context was retrieved
    FEEDBACK = "feedback"     # User gave feedback (implicit/explicit)
    CLARIFICATION = "clarification"  # User asked follow-up
    CODE_NAVIGATION = "code_navigation"  # User navigated to code
    ERROR = "error"           # An error occurred
    SESSION_START = "session_start"
    SESSION_END = "session_end"


@dataclass
class Episode:
    """
    A single episode in memory.
    
    Represents one interaction event with full context.
    """
    id: str
    type: EpisodeType
    timestamp: float
    session_id: str
    
    # Content
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Relationships
    parent_id: Optional[str] = None  # Previous episode in chain
    children_ids: List[str] = field(default_factory=list)
    related_ids: List[str] = field(default_factory=list)
    
    # Context at time of episode
    active_repos: List[str] = field(default_factory=list)
    retrieval_ids: List[str] = field(default_factory=list)
    
    # Outcome tracking
    success_score: Optional[float] = None  # 0-1, inferred or explicit
    follow_up_count: int = 0
    
    # Embeddings for semantic search
    embedding: Optional[List[float]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "id": self.id,
            "type": self.type.value,
            "timestamp": self.timestamp,
            "session_id": self.session_id,
            "content": self.content,
            "metadata": self.metadata,
            "parent_id": self.parent_id,
            "children_ids": self.children_ids,
            "related_ids": self.related_ids,
            "active_repos": self.active_repos,
            "retrieval_ids": self.retrieval_ids,
            "success_score": self.success_score,
            "follow_up_count": self.follow_up_count
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Episode":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            type=EpisodeType(data["type"]),
            timestamp=data["timestamp"],
            session_id=data["session_id"],
            content=data["content"],
            metadata=data.get("metadata", {}),
            parent_id=data.get("parent_id"),
            children_ids=data.get("children_ids", []),
            related_ids=data.get("related_ids", []),
            active_repos=data.get("active_repos", []),
            retrieval_ids=data.get("retrieval_ids", []),
            success_score=data.get("success_score"),
            follow_up_count=data.get("follow_up_count", 0)
        )


@dataclass
class SessionSummary:
    """Summary of a conversation session."""
    session_id: str
    start_time: float
    end_time: Optional[float]
    episode_count: int
    topics: List[str]
    repos_used: List[str]
    avg_success_score: float
    key_insights: List[str]


class EpisodicMemory:
    """
    Episodic memory store for conversation history.
    
    Features:
    - Session-based organization
    - Temporal indexing for recency queries
    - Semantic similarity search (if embeddings provided)
    - Automatic success inference from follow-up patterns
    - Session summarization
    """
    
    def __init__(
        self,
        max_episodes: int = 10000,
        session_timeout_sec: int = 3600,
        embedding_generator=None
    ):
        """
        Initialize episodic memory.
        
        Args:
            max_episodes: Maximum episodes to store (FIFO eviction)
            session_timeout_sec: Session timeout for auto-end
            embedding_generator: Optional embedding generator for semantic search
        """
        self.max_episodes = max_episodes
        self.session_timeout_sec = session_timeout_sec
        self.embedding_generator = embedding_generator
        
        # Storage
        self.episodes: Dict[str, Episode] = {}
        self.sessions: Dict[str, List[str]] = defaultdict(list)  # session_id -> [episode_ids]
        
        # Indices
        self.temporal_index: List[str] = []  # Ordered by timestamp
        self.type_index: Dict[EpisodeType, List[str]] = defaultdict(list)
        self.repo_index: Dict[str, List[str]] = defaultdict(list)  # repo -> episodes
        
        # Current state
        self.current_session_id: Optional[str] = None
        self.last_episode_id: Optional[str] = None
        
        # Metrics
        self.stats = {
            "total_episodes": 0,
            "total_sessions": 0,
            "avg_session_length": 0,
            "common_topics": {}
        }
    
    def _generate_episode_id(self, content: str, timestamp: float) -> str:
        """Generate unique episode ID."""
        hash_input = f"{content}:{timestamp}:{time.time_ns()}"
        return f"ep_{hashlib.sha256(hash_input.encode()).hexdigest()[:12]}"
    
    def _generate_session_id(self) -> str:
        """Generate unique session ID."""
        return f"sess_{hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:12]}"
    
    def start_session(self, session_id: Optional[str] = None) -> str:
        """
        Start a new conversation session.
        
        Args:
            session_id: Optional external session ID to use
            
        Returns:
            Session ID (provided or generated)
        """
        # Use provided session ID or generate new one
        if session_id:
            self.current_session_id = session_id
        else:
            self.current_session_id = self._generate_session_id()
        
        # Initialize session list if needed
        if self.current_session_id not in self.sessions:
            self.sessions[self.current_session_id] = []
        
        # Create session start episode
        episode = self._create_episode(
            type=EpisodeType.SESSION_START,
            content="Session started",
            metadata={"start_time": time.time()}
        )
        self.add_episode(episode)
        
        self.stats["total_sessions"] += 1
        
        return self.current_session_id
    
    def end_session(self):
        """End the current session."""
        if not self.current_session_id:
            return
        
        # Create session end episode
        episode = self._create_episode(
            type=EpisodeType.SESSION_END,
            content="Session ended",
            metadata={"end_time": time.time()}
        )
        self.add_episode(episode)
        
        # Generate session summary
        self._summarize_session(self.current_session_id)
        
        self.current_session_id = None
        self.last_episode_id = None
    
    def _create_episode(
        self,
        type: EpisodeType,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        active_repos: Optional[List[str]] = None,
        retrieval_ids: Optional[List[str]] = None
    ) -> Episode:
        """Create a new episode."""
        timestamp = time.time()
        episode_id = self._generate_episode_id(content, timestamp)
        
        # Ensure session exists
        if not self.current_session_id:
            self.start_session()
        
        return Episode(
            id=episode_id,
            type=type,
            timestamp=timestamp,
            session_id=self.current_session_id,
            content=content,
            metadata=metadata or {},
            parent_id=self.last_episode_id,
            active_repos=active_repos or [],
            retrieval_ids=retrieval_ids or []
        )
    
    def add_episode(self, episode: Episode) -> str:
        """
        Add an episode to memory.
        
        Args:
            episode: The episode to add
            
        Returns:
            Episode ID
        """
        # Enforce max size
        while len(self.episodes) >= self.max_episodes:
            self._evict_oldest()
        
        # Store episode
        self.episodes[episode.id] = episode
        
        # Update parent-child relationship
        if episode.parent_id and episode.parent_id in self.episodes:
            self.episodes[episode.parent_id].children_ids.append(episode.id)
        
        # Update indices
        self.temporal_index.append(episode.id)
        self.type_index[episode.type].append(episode.id)
        self.sessions[episode.session_id].append(episode.id)
        
        for repo in episode.active_repos:
            self.repo_index[repo].append(episode.id)
        
        # Update last episode
        self.last_episode_id = episode.id
        self.stats["total_episodes"] += 1
        
        return episode.id
    
    def record_query(
        self,
        query: str,
        repos: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Record a user query.
        
        Args:
            query: The user's question
            repos: Active repositories
            metadata: Additional metadata
            
        Returns:
            Episode ID
        """
        episode = self._create_episode(
            type=EpisodeType.QUERY,
            content=query,
            metadata=metadata or {},
            active_repos=repos or []
        )
        return self.add_episode(episode)
    
    def record_response(
        self,
        response: str,
        query_episode_id: str,
        retrieval_ids: List[str],
        success_score: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Record a system response.
        
        Args:
            response: The system's answer
            query_episode_id: ID of the query being answered
            retrieval_ids: IDs of retrievals used
            success_score: Optional success score (0-1)
            metadata: Additional metadata
        """
        episode = self._create_episode(
            type=EpisodeType.RESPONSE,
            content=response,
            metadata=metadata or {},
            retrieval_ids=retrieval_ids
        )
        episode.success_score = success_score
        episode.related_ids.append(query_episode_id)
        
        # Link to query
        if query_episode_id in self.episodes:
            self.episodes[query_episode_id].related_ids.append(episode.id)
        
        return self.add_episode(episode)
    
    def record_feedback(
        self,
        feedback_type: str,
        related_episode_id: str,
        score: float,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Record user feedback on an interaction.
        
        Args:
            feedback_type: Type of feedback (positive, negative, clarification, etc.)
            related_episode_id: Episode being rated
            score: Feedback score (0-1, where 1 is positive)
            metadata: Additional metadata
        """
        episode = self._create_episode(
            type=EpisodeType.FEEDBACK,
            content=feedback_type,
            metadata={"score": score, **(metadata or {})}
        )
        episode.related_ids.append(related_episode_id)
        
        # Update success score on related episode
        if related_episode_id in self.episodes:
            self.episodes[related_episode_id].success_score = score
        
        return self.add_episode(episode)
    
    def get_recent_episodes(
        self,
        count: int = 10,
        types: Optional[List[EpisodeType]] = None,
        session_only: bool = False
    ) -> List[Episode]:
        """
        Get most recent episodes.
        
        Args:
            count: Number of episodes to retrieve
            types: Filter by episode types
            session_only: Only from current session
            
        Returns:
            List of recent episodes
        """
        candidates = self.temporal_index.copy()
        candidates.reverse()  # Most recent first
        
        results = []
        for ep_id in candidates:
            if len(results) >= count:
                break
            
            episode = self.episodes.get(ep_id)
            if not episode:
                continue
            
            # Apply filters
            if session_only and episode.session_id != self.current_session_id:
                continue
            
            if types and episode.type not in types:
                continue
            
            results.append(episode)
        
        return results
    
    def get_conversation_context(
        self,
        max_turns: int = 5,
        include_retrievals: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Get recent conversation context for LLM.
        
        Args:
            max_turns: Maximum conversation turns to include
            include_retrievals: Include retrieval information
            
        Returns:
            List of conversation turns
        """
        recent = self.get_recent_episodes(
            count=max_turns * 2,
            types=[EpisodeType.QUERY, EpisodeType.RESPONSE],
            session_only=True
        )
        
        # Pair queries with responses
        turns = []
        i = 0
        while i < len(recent) and len(turns) < max_turns:
            if recent[i].type == EpisodeType.QUERY:
                turn = {
                    "query": recent[i].content,
                    "query_time": recent[i].timestamp
                }
                
                # Find associated response
                for j in range(i + 1, len(recent)):
                    if recent[j].type == EpisodeType.RESPONSE and \
                       recent[i].id in recent[j].related_ids:
                        turn["response"] = recent[j].content
                        turn["response_time"] = recent[j].timestamp
                        if include_retrievals:
                            turn["retrieval_ids"] = recent[j].retrieval_ids
                        break
                
                turns.append(turn)
            i += 1
        
        return turns[::-1]  # Chronological order
    
    def get_similar_queries(
        self,
        query: str,
        top_k: int = 5
    ) -> List[Tuple[Episode, float]]:
        """
        Find similar past queries.
        
        Args:
            query: Query to match
            top_k: Number of results
            
        Returns:
            List of (episode, similarity_score) tuples
        """
        query_episodes = [
            self.episodes[ep_id]
            for ep_id in self.type_index[EpisodeType.QUERY]
        ]
        
        if not query_episodes:
            return []
        
        # Simple keyword matching (could be enhanced with embeddings)
        query_words = set(query.lower().split())
        
        scored = []
        for ep in query_episodes:
            ep_words = set(ep.content.lower().split())
            overlap = len(query_words & ep_words)
            union = len(query_words | ep_words)
            score = overlap / union if union > 0 else 0
            scored.append((ep, score))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
    
    def get_successful_patterns(
        self,
        min_score: float = 0.7,
        min_count: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Find patterns from successful interactions.
        
        Returns:
            List of successful patterns with their contexts
        """
        successful = []
        
        for ep_id in self.type_index[EpisodeType.RESPONSE]:
            episode = self.episodes.get(ep_id)
            if not episode:
                continue
            
            if episode.success_score and episode.success_score >= min_score:
                # Find the query
                query_ep = None
                for rel_id in episode.related_ids:
                    if rel_id in self.episodes and \
                       self.episodes[rel_id].type == EpisodeType.QUERY:
                        query_ep = self.episodes[rel_id]
                        break
                
                if query_ep:
                    successful.append({
                        "query": query_ep.content,
                        "response": episode.content,
                        "retrieval_count": len(episode.retrieval_ids),
                        "repos": query_ep.active_repos,
                        "score": episode.success_score
                    })
        
        return successful
    
    def infer_success(self, episode_id: str) -> float:
        """
        Infer success score from follow-up patterns.
        
        Heuristics:
        - No follow-up = likely successful (0.7)
        - Clarification follow-up = somewhat unsuccessful (0.4)
        - Different topic follow-up = successful (0.8)
        - Quick follow-up on same topic = unsuccessful (0.3)
        """
        episode = self.episodes.get(episode_id)
        if not episode:
            return 0.5
        
        # Check for follow-ups
        children = [self.episodes[c] for c in episode.children_ids if c in self.episodes]
        
        if not children:
            return 0.7  # No follow-up suggests it was helpful
        
        # Analyze follow-up
        next_ep = children[0]
        time_gap = next_ep.timestamp - episode.timestamp
        
        if next_ep.type == EpisodeType.CLARIFICATION:
            return 0.4
        
        if next_ep.type == EpisodeType.QUERY:
            # Quick follow-up on same topic = unsuccessful
            if time_gap < 30:  # Within 30 seconds
                return 0.3
            
            # Check topic similarity
            overlap = len(
                set(episode.content.lower().split()) &
                set(next_ep.content.lower().split())
            )
            if overlap < 3:  # Different topic
                return 0.8
            
            return 0.5
        
        return 0.6
    
    def _summarize_session(self, session_id: str) -> SessionSummary:
        """Generate summary for a session."""
        episode_ids = self.sessions.get(session_id, [])
        episodes = [self.episodes[ep_id] for ep_id in episode_ids if ep_id in self.episodes]
        
        if not episodes:
            return SessionSummary(
                session_id=session_id,
                start_time=time.time(),
                end_time=time.time(),
                episode_count=0,
                topics=[],
                repos_used=[],
                avg_success_score=0.0,
                key_insights=[]
            )
        
        # Extract topics from queries
        topics = []
        repos = set()
        success_scores = []
        
        for ep in episodes:
            if ep.type == EpisodeType.QUERY:
                # Simple topic extraction (first few words)
                words = ep.content.split()[:5]
                topics.append(" ".join(words))
            
            repos.update(ep.active_repos)
            
            if ep.success_score is not None:
                success_scores.append(ep.success_score)
        
        avg_score = sum(success_scores) / len(success_scores) if success_scores else 0.0
        
        return SessionSummary(
            session_id=session_id,
            start_time=episodes[0].timestamp,
            end_time=episodes[-1].timestamp,
            episode_count=len(episodes),
            topics=topics[:10],
            repos_used=list(repos),
            avg_success_score=avg_score,
            key_insights=[]
        )
    
    def _evict_oldest(self):
        """Evict oldest episode."""
        if not self.temporal_index:
            return
        
        oldest_id = self.temporal_index.pop(0)
        episode = self.episodes.pop(oldest_id, None)
        
        if episode:
            # Update indices
            if oldest_id in self.type_index[episode.type]:
                self.type_index[episode.type].remove(oldest_id)
            
            if oldest_id in self.sessions[episode.session_id]:
                self.sessions[episode.session_id].remove(oldest_id)
            
            for repo in episode.active_repos:
                if oldest_id in self.repo_index[repo]:
                    self.repo_index[repo].remove(oldest_id)
    
    def export_session(self, session_id: str) -> Dict[str, Any]:
        """Export a session for persistence."""
        episode_ids = self.sessions.get(session_id, [])
        episodes = [
            self.episodes[ep_id].to_dict()
            for ep_id in episode_ids
            if ep_id in self.episodes
        ]
        
        return {
            "session_id": session_id,
            "episodes": episodes,
            "summary": self._summarize_session(session_id).__dict__
        }
    
    def import_session(self, data: Dict[str, Any]):
        """Import a session from persisted data."""
        session_id = data["session_id"]
        
        for ep_data in data.get("episodes", []):
            episode = Episode.from_dict(ep_data)
            episode.session_id = session_id
            self.add_episode(episode)
