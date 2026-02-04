"""
Working Memory System for maintaining active conversation context.

Working memory provides:
- Active context frames (current focus, recent entities)
- Context evolution tracking
- Attention mechanism for relevance scoring
- Dynamic context window management
"""

import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Set, Tuple
from collections import deque
from enum import Enum


class ContextType(str, Enum):
    """Types of context elements."""
    CODE_ENTITY = "code_entity"    # Function, class, variable
    FILE = "file"                   # File being discussed
    CONCEPT = "concept"             # Abstract concept
    REPO = "repo"                   # Repository context
    ERROR = "error"                 # Error/issue being discussed
    GOAL = "goal"                   # User's stated objective
    CONSTRAINT = "constraint"       # Constraints/requirements


@dataclass
class ContextElement:
    """A single element in working memory."""
    id: str
    type: ContextType
    content: str
    relevance: float  # Current relevance score (0-1)
    added_at: float
    last_accessed: float
    access_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Relationships
    related_elements: List[str] = field(default_factory=list)
    source_episode_id: Optional[str] = None
    
    def decay(self, decay_rate: float = 0.1, time_elapsed: float = 0) -> float:
        """Apply time-based decay to relevance."""
        time_factor = 1.0 - (time_elapsed * decay_rate / 60)  # Per minute
        self.relevance = max(0.1, self.relevance * max(0.5, time_factor))
        return self.relevance
    
    def boost(self, amount: float = 0.2):
        """Boost relevance (accessed or mentioned)."""
        self.relevance = min(1.0, self.relevance + amount)
        self.last_accessed = time.time()
        self.access_count += 1


@dataclass
class ContextFrame:
    """
    A snapshot of the current context state.
    
    Represents what the system is currently "thinking about".
    """
    id: str
    timestamp: float
    
    # Primary focus
    primary_focus: Optional[str] = None  # ID of main element
    focus_type: Optional[ContextType] = None
    
    # Active elements
    active_elements: List[str] = field(default_factory=list)  # Element IDs by relevance
    
    # Goals and constraints
    current_goals: List[str] = field(default_factory=list)
    active_constraints: List[str] = field(default_factory=list)
    
    # Repository context
    active_repos: List[str] = field(default_factory=list)
    active_files: List[str] = field(default_factory=list)
    
    # Conversation state
    topic_stack: List[str] = field(default_factory=list)  # Nested topics
    pending_clarifications: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "primary_focus": self.primary_focus,
            "focus_type": self.focus_type.value if self.focus_type else None,
            "active_elements": self.active_elements,
            "current_goals": self.current_goals,
            "active_constraints": self.active_constraints,
            "active_repos": self.active_repos,
            "active_files": self.active_files,
            "topic_stack": self.topic_stack,
            "pending_clarifications": self.pending_clarifications
        }


class WorkingMemory:
    """
    Working memory for maintaining active conversation context.
    
    Features:
    - Dynamic context window with relevance decay
    - Attention mechanism for prioritizing elements
    - Context frame snapshots for state tracking
    - Goal and constraint management
    - Topic tracking with stack-based nesting
    """
    
    def __init__(
        self,
        max_elements: int = 50,
        max_frames: int = 20,
        decay_rate: float = 0.05,
        relevance_threshold: float = 0.2
    ):
        """
        Initialize working memory.
        
        Args:
            max_elements: Maximum context elements
            max_frames: Maximum frame history
            decay_rate: Relevance decay per minute
            relevance_threshold: Minimum relevance to keep
        """
        self.max_elements = max_elements
        self.max_frames = max_frames
        self.decay_rate = decay_rate
        self.relevance_threshold = relevance_threshold
        
        # Storage
        self.elements: Dict[str, ContextElement] = {}
        self.frame_history: deque = deque(maxlen=max_frames)
        
        # Current state
        self.current_frame: Optional[ContextFrame] = None
        self.topic_stack: List[str] = []
        self.goals: List[str] = []
        self.constraints: List[str] = []
        
        # Indices
        self.type_index: Dict[ContextType, Set[str]] = {t: set() for t in ContextType}
        self.repo_elements: Dict[str, Set[str]] = {}  # repo -> element_ids
        
    def _generate_id(self, prefix: str = "ctx") -> str:
        """Generate unique ID."""
        import hashlib
        return f"{prefix}_{hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:10]}"
    
    def add_element(
        self,
        type: ContextType,
        content: str,
        relevance: float = 0.8,
        metadata: Optional[Dict[str, Any]] = None,
        related_to: Optional[List[str]] = None,
        source_episode_id: Optional[str] = None
    ) -> str:
        """
        Add a context element to working memory.
        
        Args:
            type: Type of context element
            content: Element content/description
            relevance: Initial relevance score
            metadata: Additional metadata
            related_to: IDs of related elements
            source_episode_id: Episode that introduced this
            
        Returns:
            Element ID
        """
        # Check for duplicates by content similarity
        for existing in self.elements.values():
            if existing.type == type and existing.content == content:
                existing.boost(0.3)
                return existing.id
        
        # Create new element
        element_id = self._generate_id(type.value[:3])
        now = time.time()
        
        element = ContextElement(
            id=element_id,
            type=type,
            content=content,
            relevance=relevance,
            added_at=now,
            last_accessed=now,
            metadata=metadata or {},
            related_elements=related_to or [],
            source_episode_id=source_episode_id
        )
        
        # Enforce capacity
        self._enforce_capacity()
        
        # Store
        self.elements[element_id] = element
        self.type_index[type].add(element_id)
        
        # Update related elements
        for rel_id in element.related_elements:
            if rel_id in self.elements:
                self.elements[rel_id].related_elements.append(element_id)
        
        return element_id
    
    def access_element(self, element_id: str) -> Optional[ContextElement]:
        """Access an element (boosts its relevance)."""
        element = self.elements.get(element_id)
        if element:
            element.boost(0.2)
            return element
        return None
    
    def set_focus(
        self,
        element_id: Optional[str] = None,
        focus_type: Optional[ContextType] = None,
        content: Optional[str] = None
    ):
        """
        Set the primary focus of attention.
        
        Can specify by element ID or create new focus.
        """
        if element_id and element_id in self.elements:
            element = self.elements[element_id]
            element.boost(0.4)
            
            if self.current_frame:
                self.current_frame.primary_focus = element_id
                self.current_frame.focus_type = element.type
        elif focus_type and content:
            new_id = self.add_element(focus_type, content, relevance=1.0)
            if self.current_frame:
                self.current_frame.primary_focus = new_id
                self.current_frame.focus_type = focus_type
    
    def push_topic(self, topic: str):
        """Push a new topic onto the stack (nested conversation)."""
        self.topic_stack.append(topic)
        if self.current_frame:
            self.current_frame.topic_stack = self.topic_stack.copy()
    
    def pop_topic(self) -> Optional[str]:
        """Pop the current topic (returning to previous)."""
        if self.topic_stack:
            topic = self.topic_stack.pop()
            if self.current_frame:
                self.current_frame.topic_stack = self.topic_stack.copy()
            return topic
        return None
    
    def add_goal(self, goal: str):
        """Add a user goal."""
        goal_id = self.add_element(
            ContextType.GOAL,
            goal,
            relevance=0.9
        )
        self.goals.append(goal_id)
        if self.current_frame:
            self.current_frame.current_goals = self.goals.copy()
    
    def add_constraint(self, constraint: str):
        """Add a constraint/requirement."""
        constraint_id = self.add_element(
            ContextType.CONSTRAINT,
            constraint,
            relevance=0.85
        )
        self.constraints.append(constraint_id)
        if self.current_frame:
            self.current_frame.active_constraints = self.constraints.copy()
    
    def set_active_repos(self, repos: List[str]):
        """Set the currently active repositories."""
        if self.current_frame:
            self.current_frame.active_repos = repos
        
        # Add repo elements
        for repo in repos:
            if repo not in self.repo_elements:
                self.repo_elements[repo] = set()
            
            self.add_element(
                ContextType.REPO,
                repo,
                relevance=0.7,
                metadata={"repo": repo}
            )
    
    def set_active_files(self, files: List[str]):
        """Set the currently active files."""
        if self.current_frame:
            self.current_frame.active_files = files
        
        # Add file elements
        for file in files:
            self.add_element(
                ContextType.FILE,
                file,
                relevance=0.75,
                metadata={"file": file}
            )
    
    def create_frame(self) -> ContextFrame:
        """
        Create a new context frame snapshot.
        
        Returns:
            The new context frame
        """
        # Apply decay to all elements
        now = time.time()
        for element in self.elements.values():
            time_elapsed = now - element.last_accessed
            element.decay(self.decay_rate, time_elapsed)
        
        # Remove low-relevance elements
        self._prune_low_relevance()
        
        # Sort elements by relevance
        sorted_elements = sorted(
            self.elements.values(),
            key=lambda e: e.relevance,
            reverse=True
        )
        
        # Create frame
        frame = ContextFrame(
            id=self._generate_id("frm"),
            timestamp=now,
            active_elements=[e.id for e in sorted_elements[:20]],
            current_goals=self.goals.copy(),
            active_constraints=self.constraints.copy(),
            topic_stack=self.topic_stack.copy()
        )
        
        # Set primary focus to highest relevance
        if sorted_elements:
            frame.primary_focus = sorted_elements[0].id
            frame.focus_type = sorted_elements[0].type
        
        # Store frame
        self.frame_history.append(frame)
        self.current_frame = frame
        
        return frame
    
    def get_context_summary(
        self,
        max_elements: int = 10,
        include_goals: bool = True,
        include_topics: bool = True
    ) -> Dict[str, Any]:
        """
        Get a summary of current context for LLM prompt.
        
        Args:
            max_elements: Maximum elements to include
            include_goals: Include goals
            include_topics: Include topic stack
            
        Returns:
            Context summary dictionary
        """
        # Get top elements by relevance
        sorted_elements = sorted(
            self.elements.values(),
            key=lambda e: e.relevance,
            reverse=True
        )[:max_elements]
        
        summary = {
            "focus": None,
            "elements": [],
            "repos": [],
            "files": []
        }
        
        for element in sorted_elements:
            elem_summary = {
                "type": element.type.value,
                "content": element.content[:200],
                "relevance": round(element.relevance, 2)
            }
            
            if element.type == ContextType.REPO:
                summary["repos"].append(element.content)
            elif element.type == ContextType.FILE:
                summary["files"].append(element.content)
            else:
                summary["elements"].append(elem_summary)
            
            # Set focus
            if self.current_frame and element.id == self.current_frame.primary_focus:
                summary["focus"] = elem_summary
        
        if include_goals and self.goals:
            summary["goals"] = [
                self.elements[g].content
                for g in self.goals
                if g in self.elements
            ]
        
        if include_topics and self.topic_stack:
            summary["topics"] = self.topic_stack.copy()
        
        return summary
    
    def get_relevant_elements(
        self,
        query: str,
        types: Optional[List[ContextType]] = None,
        top_k: int = 5
    ) -> List[ContextElement]:
        """
        Get elements relevant to a query.
        
        Args:
            query: Query to match against
            types: Filter by element types
            top_k: Maximum results
            
        Returns:
            List of relevant elements
        """
        candidates = list(self.elements.values())
        
        # Filter by type
        if types:
            candidates = [e for e in candidates if e.type in types]
        
        # Score by keyword overlap
        query_words = set(query.lower().split())
        
        scored = []
        for element in candidates:
            content_words = set(element.content.lower().split())
            overlap = len(query_words & content_words)
            
            # Combine keyword score with relevance
            score = (overlap * 0.3) + (element.relevance * 0.7)
            scored.append((element, score))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        
        # Boost accessed elements
        results = [e for e, _ in scored[:top_k]]
        for element in results:
            element.boost(0.1)
        
        return results
    
    def _enforce_capacity(self):
        """Enforce maximum capacity by evicting low-relevance elements."""
        while len(self.elements) >= self.max_elements:
            # Find lowest relevance element
            min_element = min(
                self.elements.values(),
                key=lambda e: e.relevance
            )
            self._remove_element(min_element.id)
    
    def _prune_low_relevance(self):
        """Remove elements below relevance threshold."""
        to_remove = [
            e.id for e in self.elements.values()
            if e.relevance < self.relevance_threshold
        ]
        
        for element_id in to_remove:
            self._remove_element(element_id)
    
    def _remove_element(self, element_id: str):
        """Remove an element from working memory."""
        element = self.elements.pop(element_id, None)
        if element:
            self.type_index[element.type].discard(element_id)
            
            # Remove from goals/constraints if present
            if element_id in self.goals:
                self.goals.remove(element_id)
            if element_id in self.constraints:
                self.constraints.remove(element_id)
    
    def clear(self):
        """Clear all working memory."""
        self.elements.clear()
        self.frame_history.clear()
        self.current_frame = None
        self.topic_stack.clear()
        self.goals.clear()
        self.constraints.clear()
        
        for type_set in self.type_index.values():
            type_set.clear()
