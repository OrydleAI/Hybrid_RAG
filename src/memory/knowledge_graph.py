"""
Knowledge-Context Graph for cross-session learning and concept relationships.

This module provides:
- Persistent knowledge graph connecting concepts, queries, and code entities
- Learning from successful interactions
- Semantic relationship tracking
- Query-to-concept mapping for improved retrieval
"""

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Set, Tuple
from collections import defaultdict
from enum import Enum
import re


class ConceptType(str, Enum):
    """Types of concepts in the knowledge graph."""
    QUERY_PATTERN = "query_pattern"      # Common query patterns
    CODE_CONCEPT = "code_concept"        # Code-related concept
    DOMAIN_TERM = "domain_term"          # Domain-specific terminology
    ENTITY = "entity"                    # Named entity (function, class)
    TECHNIQUE = "technique"              # Programming technique/pattern
    SOLUTION_PATTERN = "solution"        # Successful solution pattern
    ERROR_PATTERN = "error"              # Common error pattern


class RelationType(str, Enum):
    """Types of relationships between concepts."""
    RELATES_TO = "relates_to"            # General relationship
    IS_A = "is_a"                         # Taxonomy (X is a Y)
    PART_OF = "part_of"                   # Composition
    SOLVES = "solves"                     # Solution solves problem
    CAUSES = "causes"                     # Causation
    SIMILAR_TO = "similar_to"             # Semantic similarity
    USED_WITH = "used_with"               # Co-occurrence
    LEADS_TO = "leads_to"                 # Temporal sequence
    CONTRADICTS = "contradicts"           # Contradiction
    IMPLEMENTS = "implements"             # Implementation relationship


@dataclass
class ConceptNode:
    """A node in the knowledge graph representing a concept."""
    id: str
    type: ConceptType
    name: str
    description: str
    
    # Learning metrics
    frequency: int = 0                    # How often referenced
    success_rate: float = 0.0             # Success when used
    last_used: float = 0.0
    created_at: float = field(default_factory=time.time)
    
    # Content
    examples: List[str] = field(default_factory=list)
    keywords: Set[str] = field(default_factory=set)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Embedding for semantic search
    embedding: Optional[List[float]] = None
    
    def update_success(self, success: bool):
        """Update success rate with new data point."""
        self.frequency += 1
        # Running average
        self.success_rate = (
            (self.success_rate * (self.frequency - 1) + (1.0 if success else 0.0))
            / self.frequency
        )
        self.last_used = time.time()
    
    def add_example(self, example: str):
        """Add an example usage."""
        if example not in self.examples:
            self.examples.append(example)
            if len(self.examples) > 10:
                self.examples.pop(0)  # Keep most recent
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "id": self.id,
            "type": self.type.value,
            "name": self.name,
            "description": self.description,
            "frequency": self.frequency,
            "success_rate": self.success_rate,
            "last_used": self.last_used,
            "created_at": self.created_at,
            "examples": self.examples,
            "keywords": list(self.keywords),
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConceptNode":
        """Create from dictionary."""
        node = cls(
            id=data["id"],
            type=ConceptType(data["type"]),
            name=data["name"],
            description=data["description"]
        )
        node.frequency = data.get("frequency", 0)
        node.success_rate = data.get("success_rate", 0.0)
        node.last_used = data.get("last_used", 0.0)
        node.created_at = data.get("created_at", time.time())
        node.examples = data.get("examples", [])
        node.keywords = set(data.get("keywords", []))
        node.metadata = data.get("metadata", {})
        return node


@dataclass
class ConceptRelation:
    """A relationship between two concepts."""
    id: str
    source_id: str
    target_id: str
    type: RelationType
    weight: float = 1.0           # Relationship strength
    evidence_count: int = 0       # How many times observed
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def strengthen(self, amount: float = 0.1):
        """Strengthen the relationship."""
        self.weight = min(2.0, self.weight + amount)
        self.evidence_count += 1
    
    def weaken(self, amount: float = 0.05):
        """Weaken the relationship."""
        self.weight = max(0.1, self.weight - amount)


class KnowledgeContextGraph:
    """
    Knowledge graph for storing learned concepts and relationships.
    
    Features:
    - Automatic concept extraction from interactions
    - Relationship learning from successful patterns
    - Query expansion using concept relationships
    - Concept-based retrieval enhancement
    """
    
    def __init__(
        self,
        embedding_generator=None,
        auto_learn: bool = True,
        persistence_path: Optional[str] = None
    ):
        """
        Initialize knowledge graph.
        
        Args:
            embedding_generator: Optional embedding generator
            auto_learn: Automatically learn from interactions
            persistence_path: Path for persisting graph
        """
        self.embedding_generator = embedding_generator
        self.auto_learn = auto_learn
        self.persistence_path = persistence_path
        
        # Storage
        self.concepts: Dict[str, ConceptNode] = {}
        self.relations: Dict[str, ConceptRelation] = {}
        
        # Indices
        self.type_index: Dict[ConceptType, Set[str]] = {t: set() for t in ConceptType}
        self.keyword_index: Dict[str, Set[str]] = defaultdict(set)  # keyword -> concept_ids
        self.relation_index: Dict[str, Set[str]] = defaultdict(set)  # concept_id -> relation_ids
        
        # Learning state
        self.pending_concepts: List[Dict[str, Any]] = []
        self.learning_buffer: List[Dict[str, Any]] = []
        
        # Metrics
        self.stats = {
            "total_concepts": 0,
            "total_relations": 0,
            "queries_processed": 0,
            "concepts_learned": 0
        }
    
    def _generate_id(self, prefix: str, content: str) -> str:
        """Generate deterministic ID from content."""
        hash_input = f"{prefix}:{content.lower().strip()}"
        return f"{prefix}_{hashlib.sha256(hash_input.encode()).hexdigest()[:12]}"
    
    def add_concept(
        self,
        type: ConceptType,
        name: str,
        description: str,
        keywords: Optional[Set[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a concept to the knowledge graph.
        
        Args:
            type: Concept type
            name: Concept name
            description: Description
            keywords: Associated keywords
            metadata: Additional metadata
            
        Returns:
            Concept ID
        """
        concept_id = self._generate_id(type.value[:3], name)
        
        # Check for existing
        if concept_id in self.concepts:
            self.concepts[concept_id].frequency += 1
            return concept_id
        
        # Create new concept
        concept = ConceptNode(
            id=concept_id,
            type=type,
            name=name,
            description=description,
            keywords=keywords or set(),
            metadata=metadata or {}
        )
        
        # Extract keywords from name and description
        concept.keywords.update(self._extract_keywords(name))
        concept.keywords.update(self._extract_keywords(description))
        
        # Store
        self.concepts[concept_id] = concept
        self.type_index[type].add(concept_id)
        
        # Update keyword index
        for keyword in concept.keywords:
            self.keyword_index[keyword].add(concept_id)
        
        self.stats["total_concepts"] += 1
        
        return concept_id
    
    def add_relation(
        self,
        source_id: str,
        target_id: str,
        type: RelationType,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a relationship between concepts.
        
        Args:
            source_id: Source concept ID
            target_id: Target concept ID
            type: Relationship type
            weight: Relationship strength
            metadata: Additional metadata
            
        Returns:
            Relation ID
        """
        if source_id not in self.concepts or target_id not in self.concepts:
            return ""
        
        relation_id = f"{source_id}-{type.value}-{target_id}"
        
        # Check for existing
        if relation_id in self.relations:
            self.relations[relation_id].strengthen()
            return relation_id
        
        # Create new relation
        relation = ConceptRelation(
            id=relation_id,
            source_id=source_id,
            target_id=target_id,
            type=type,
            weight=weight,
            evidence_count=1,
            metadata=metadata or {}
        )
        
        # Store
        self.relations[relation_id] = relation
        self.relation_index[source_id].add(relation_id)
        self.relation_index[target_id].add(relation_id)
        
        self.stats["total_relations"] += 1
        
        return relation_id
    
    def _extract_keywords(self, text: str) -> Set[str]:
        """Extract keywords from text."""
        # Simple keyword extraction
        words = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b', text.lower())
        
        # Remove common stopwords
        stopwords = {
            'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can',
            'her', 'was', 'one', 'our', 'out', 'has', 'have', 'been', 'from',
            'this', 'that', 'with', 'what', 'when', 'where', 'which', 'how',
            'function', 'method', 'class', 'variable', 'code', 'file', 'line'
        }
        
        return {w for w in words if w not in stopwords}
    
    def learn_from_interaction(
        self,
        query: str,
        response: str,
        retrievals: List[Dict[str, Any]],
        success_score: float,
        repos: Optional[List[str]] = None
    ):
        """
        Learn from a successful interaction.
        
        Args:
            query: User query
            response: System response
            retrievals: Retrievals used
            success_score: How successful (0-1)
            repos: Repositories involved
        """
        if not self.auto_learn:
            return
        
        self.stats["queries_processed"] += 1
        
        # Extract concepts from query
        query_concepts = self._extract_concepts_from_query(query)
        
        # Extract concepts from response
        response_concepts = self._extract_concepts_from_response(response)
        
        # Add concepts
        for concept in query_concepts + response_concepts:
            concept_id = self.add_concept(
                type=concept["type"],
                name=concept["name"],
                description=concept.get("description", ""),
                keywords=concept.get("keywords", set())
            )
            
            # Update success rate
            if concept_id in self.concepts:
                self.concepts[concept_id].update_success(success_score >= 0.7)
        
        # Learn relationships
        if success_score >= 0.7:
            # Link query concepts to response concepts (LEADS_TO)
            for qc in query_concepts:
                qc_id = self._generate_id(qc["type"].value[:3], qc["name"])
                for rc in response_concepts:
                    rc_id = self._generate_id(rc["type"].value[:3], rc["name"])
                    if qc_id in self.concepts and rc_id in self.concepts:
                        self.add_relation(qc_id, rc_id, RelationType.LEADS_TO)
            
            # Link similar concepts (SIMILAR_TO)
            all_concepts = query_concepts + response_concepts
            for i, c1 in enumerate(all_concepts):
                for c2 in all_concepts[i+1:]:
                    if c1["type"] == c2["type"]:
                        c1_id = self._generate_id(c1["type"].value[:3], c1["name"])
                        c2_id = self._generate_id(c2["type"].value[:3], c2["name"])
                        if c1_id in self.concepts and c2_id in self.concepts:
                            # Check keyword overlap
                            overlap = self.concepts[c1_id].keywords & self.concepts[c2_id].keywords
                            if len(overlap) >= 2:
                                self.add_relation(c1_id, c2_id, RelationType.SIMILAR_TO)
            
            # Create solution pattern if highly successful
            if success_score >= 0.85:
                pattern_name = f"Pattern: {query[:50]}"
                pattern_id = self.add_concept(
                    type=ConceptType.SOLUTION_PATTERN,
                    name=pattern_name,
                    description=f"Query: {query}\nSolution elements: {[c['name'] for c in response_concepts]}",
                    metadata={"query": query, "repos": repos or []}
                )
                
                # Link to involved concepts
                for c in query_concepts + response_concepts:
                    c_id = self._generate_id(c["type"].value[:3], c["name"])
                    if c_id in self.concepts:
                        self.add_relation(pattern_id, c_id, RelationType.RELATES_TO)
    
    def _extract_concepts_from_query(self, query: str) -> List[Dict[str, Any]]:
        """Extract concepts from a query."""
        concepts = []
        
        # Extract technical terms
        tech_patterns = [
            (r'\b(function|method|class|interface|type|struct)\s+(\w+)', ConceptType.ENTITY),
            (r'\b(async|await|promise|observable|stream)\b', ConceptType.TECHNIQUE),
            (r'\b(error|exception|bug|issue|problem)\s+\w+', ConceptType.ERROR_PATTERN),
            (r'\b(implement|create|build|make|add|fix)\s+(\w+)', ConceptType.TECHNIQUE),
            (r'\b(api|endpoint|route|controller|service)\b', ConceptType.CODE_CONCEPT),
        ]
        
        for pattern, concept_type in tech_patterns:
            matches = re.findall(pattern, query.lower())
            for match in matches:
                name = match[1] if isinstance(match, tuple) and len(match) > 1 else match
                if isinstance(name, str) and len(name) > 2:
                    concepts.append({
                        "type": concept_type,
                        "name": name,
                        "keywords": self._extract_keywords(query)
                    })
        
        # Extract general query pattern
        concepts.append({
            "type": ConceptType.QUERY_PATTERN,
            "name": " ".join(query.split()[:5]),
            "description": query,
            "keywords": self._extract_keywords(query)
        })
        
        return concepts
    
    def _extract_concepts_from_response(self, response: str) -> List[Dict[str, Any]]:
        """Extract concepts from a response."""
        concepts = []
        
        # Extract code entities mentioned
        code_patterns = [
            (r'`(\w+)`', ConceptType.ENTITY),
            (r'\[([^\]]+):(\d+)\]', ConceptType.ENTITY),  # File references
        ]
        
        for pattern, concept_type in code_patterns:
            matches = re.findall(pattern, response)
            for match in matches:
                name = match[0] if isinstance(match, tuple) else match
                if len(name) > 2:
                    concepts.append({
                        "type": concept_type,
                        "name": name
                    })
        
        return concepts
    
    def expand_query(
        self,
        query: str,
        max_expansions: int = 5
    ) -> List[str]:
        """
        Expand a query using related concepts.
        
        Args:
            query: Original query
            max_expansions: Maximum expansion terms
            
        Returns:
            List of expansion terms
        """
        expansions = []
        
        # Find matching concepts by keyword
        query_keywords = self._extract_keywords(query)
        matching_concepts = set()
        
        for keyword in query_keywords:
            matching_concepts.update(self.keyword_index.get(keyword, set()))
        
        # Get related concepts
        related = set()
        for concept_id in matching_concepts:
            for relation_id in self.relation_index.get(concept_id, set()):
                relation = self.relations.get(relation_id)
                if relation and relation.weight >= 0.5:
                    if relation.source_id == concept_id:
                        related.add(relation.target_id)
                    else:
                        related.add(relation.source_id)
        
        # Collect expansion terms
        for concept_id in related:
            concept = self.concepts.get(concept_id)
            if concept and concept.success_rate >= 0.5:
                expansions.extend(list(concept.keywords)[:2])
        
        # Remove duplicates and original keywords
        expansions = list(set(expansions) - query_keywords)
        
        # Sort by frequency of associated concepts
        concept_freq = {}
        for exp in expansions:
            for cid in self.keyword_index.get(exp, set()):
                c = self.concepts.get(cid)
                if c:
                    concept_freq[exp] = concept_freq.get(exp, 0) + c.frequency
        
        expansions.sort(key=lambda x: concept_freq.get(x, 0), reverse=True)
        
        return expansions[:max_expansions]
    
    def get_related_concepts(
        self,
        concept_id: str,
        relation_types: Optional[List[RelationType]] = None,
        max_depth: int = 2
    ) -> List[Tuple[ConceptNode, float]]:
        """
        Get concepts related to a given concept.
        
        Args:
            concept_id: Starting concept
            relation_types: Filter by relation types
            max_depth: Maximum traversal depth
            
        Returns:
            List of (concept, relevance_score) tuples
        """
        if concept_id not in self.concepts:
            return []
        
        visited = {concept_id}
        results = []
        queue = [(concept_id, 1.0, 0)]  # (id, score, depth)
        
        while queue:
            current_id, score, depth = queue.pop(0)
            
            if depth >= max_depth:
                continue
            
            # Get relations
            for relation_id in self.relation_index.get(current_id, set()):
                relation = self.relations.get(relation_id)
                if not relation:
                    continue
                
                if relation_types and relation.type not in relation_types:
                    continue
                
                # Get connected concept
                other_id = (
                    relation.target_id
                    if relation.source_id == current_id
                    else relation.source_id
                )
                
                if other_id in visited:
                    continue
                
                visited.add(other_id)
                other_concept = self.concepts.get(other_id)
                
                if other_concept:
                    new_score = score * relation.weight * 0.8  # Decay
                    results.append((other_concept, new_score))
                    queue.append((other_id, new_score, depth + 1))
        
        # Sort by score
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results
    
    def find_solution_patterns(
        self,
        query: str,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Find successful solution patterns similar to query.
        
        Args:
            query: Query to match
            top_k: Maximum results
            
        Returns:
            List of matching solution patterns
        """
        query_keywords = self._extract_keywords(query)
        
        patterns = []
        for concept_id in self.type_index[ConceptType.SOLUTION_PATTERN]:
            concept = self.concepts.get(concept_id)
            if not concept:
                continue
            
            # Score by keyword overlap and success rate
            overlap = len(query_keywords & concept.keywords)
            score = (overlap * 0.5) + (concept.success_rate * 0.3) + (min(concept.frequency, 10) / 10 * 0.2)
            
            if score > 0.2:
                patterns.append({
                    "pattern": concept.name,
                    "description": concept.description,
                    "score": score,
                    "success_rate": concept.success_rate,
                    "examples": concept.examples[:3]
                })
        
        patterns.sort(key=lambda x: x["score"], reverse=True)
        return patterns[:top_k]
    
    def get_context_for_query(
        self,
        query: str,
        max_concepts: int = 10
    ) -> Dict[str, Any]:
        """
        Get relevant context from knowledge graph for a query.
        
        Args:
            query: User query
            max_concepts: Maximum concepts to include
            
        Returns:
            Context dictionary
        """
        context = {
            "expansions": self.expand_query(query),
            "relevant_concepts": [],
            "solution_patterns": [],
            "related_terms": []
        }
        
        # Find matching concepts
        query_keywords = self._extract_keywords(query)
        matching_ids = set()
        
        for keyword in query_keywords:
            matching_ids.update(self.keyword_index.get(keyword, set()))
        
        # Get concept details
        for concept_id in list(matching_ids)[:max_concepts]:
            concept = self.concepts.get(concept_id)
            if concept:
                context["relevant_concepts"].append({
                    "name": concept.name,
                    "type": concept.type.value,
                    "keywords": list(concept.keywords)[:5],
                    "success_rate": concept.success_rate
                })
        
        # Get solution patterns
        context["solution_patterns"] = self.find_solution_patterns(query)
        
        return context
    
    def save(self, path: Optional[str] = None):
        """Save knowledge graph to file."""
        save_path = path or self.persistence_path
        if not save_path:
            return
        
        data = {
            "concepts": {k: v.to_dict() for k, v in self.concepts.items()},
            "relations": {
                k: {
                    "id": v.id,
                    "source_id": v.source_id,
                    "target_id": v.target_id,
                    "type": v.type.value,
                    "weight": v.weight,
                    "evidence_count": v.evidence_count,
                    "metadata": v.metadata
                }
                for k, v in self.relations.items()
            },
            "stats": self.stats
        }
        
        with open(save_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, path: Optional[str] = None):
        """Load knowledge graph from file."""
        load_path = path or self.persistence_path
        if not load_path:
            return
        
        try:
            with open(load_path, 'r') as f:
                data = json.load(f)
            
            # Load concepts
            for k, v in data.get("concepts", {}).items():
                self.concepts[k] = ConceptNode.from_dict(v)
                self.type_index[self.concepts[k].type].add(k)
                for keyword in self.concepts[k].keywords:
                    self.keyword_index[keyword].add(k)
            
            # Load relations
            for k, v in data.get("relations", {}).items():
                self.relations[k] = ConceptRelation(
                    id=v["id"],
                    source_id=v["source_id"],
                    target_id=v["target_id"],
                    type=RelationType(v["type"]),
                    weight=v["weight"],
                    evidence_count=v["evidence_count"],
                    metadata=v.get("metadata", {})
                )
                self.relation_index[v["source_id"]].add(k)
                self.relation_index[v["target_id"]].add(k)
            
            self.stats = data.get("stats", self.stats)
            
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"Error loading knowledge graph: {e}")
