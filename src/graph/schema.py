"""
Graph schema for the hierarchical code knowledge graph.
Defines node types, edge types, and graph data structures.

Based on README section 11 (Graph Schema) and section 8 (Hierarchical Graph System).
"""
from enum import Enum
from typing import Optional, List, Dict, Any, Set
from pydantic import BaseModel, Field
from datetime import datetime


class NodeType(str, Enum):
    """
    Types of nodes in the code knowledge graph.
    
    Tier 1 (Global): REPOSITORY, API_ENDPOINT, COMMUNITY
    Tier 2 (Repository): FILE, MODULE, CLASS, INTERFACE
    Tier 3 (Detail): FUNCTION, METHOD, VARIABLE
    """
    # Tier 1: Global level
    REPOSITORY = "repository"
    API_ENDPOINT = "api_endpoint"
    EXTERNAL_SERVICE = "external_service"
    COMMUNITY = "community"           # GraphRAG community node
    
    # Tier 2: Repository level
    FILE = "file"
    MODULE = "module"
    CLASS = "class"
    INTERFACE = "interface"
    ENUM = "enum"
    
    # Tier 3: Detail level (on-demand)
    FUNCTION = "function"
    METHOD = "method"
    VARIABLE = "variable"
    CONSTANT = "constant"
    TYPE_ALIAS = "type_alias"
    
    # Semantic entities (from LLM extraction)
    CONCEPT = "concept"
    TECHNOLOGY = "technology"
    PATTERN = "pattern"


class EdgeType(str, Enum):
    """
    Types of relationships between nodes.
    
    Structural edges: CONTAINS, DEFINED_IN
    Dependency edges: IMPORTS, EXPORTS, CALLS, REFERENCES
    Cross-repo edges: API_CALLS, DEPENDS_ON
    Community edges: MEMBER_OF, SUMMARIZES
    """
    # Structural relationships
    CONTAINS = "contains"          # File contains class/function
    DEFINED_IN = "defined_in"      # Symbol defined in file
    
    # Code dependencies
    IMPORTS = "imports"            # File/module imports another
    EXPORTS = "exports"            # Module exports symbol
    CALLS = "calls"                # Function/method calls another
    REFERENCES = "references"      # Symbol references another
    EXTENDS = "extends"            # Class extends another
    IMPLEMENTS = "implements"      # Class implements interface
    
    # Cross-repository relationships
    API_CALLS = "api_calls"        # HTTP/RPC call to another service
    DEPENDS_ON = "depends_on"      # Package/repo dependency
    
    # Community relationships (GraphRAG)
    MEMBER_OF = "member_of"        # Node belongs to community
    SUMMARIZES = "summarizes"      # Community summarizes nodes
    SIMILAR_TO = "similar_to"      # Semantic similarity
    RELATED_TO = "related_to"      # General relationship


class GraphNode(BaseModel):
    """
    A node in the code knowledge graph.
    
    Represents a code entity (file, class, function, etc.)
    with metadata for search and visualization.
    """
    id: str = Field(..., description="Unique node identifier")
    type: NodeType = Field(..., description="Type of code entity")
    name: str = Field(..., description="Display name")
    label: Optional[str] = Field(default=None, description="Short label for UI")
    
    # Location info
    file: Optional[str] = Field(default=None, description="File path")
    line: Optional[int] = Field(default=None, description="Line number")
    repo: Optional[str] = Field(default=None, description="Repository/sandbox ID")
    
    # Search metadata
    tags: List[str] = Field(default_factory=list, description="Searchable tags")
    docstring: Optional[str] = Field(default=None, description="Documentation")
    signature: Optional[str] = Field(default=None, description="Type signature")
    
    # Graph metadata
    tier: int = Field(default=2, description="Hierarchy tier (1=global, 2=repo, 3=detail)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    # Timestamps
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    @classmethod
    def create_id(cls, repo: str, file: str, name: str, line: Optional[int] = None) -> str:
        """Generate unique node ID."""
        if line:
            return f"{repo}:{file}:{line}:{name}"
        return f"{repo}:{file}:{name}"
    
    def matches_query(self, query: str) -> bool:
        """Check if node matches a string query (case-insensitive)."""
        query_lower = query.lower()
        return (
            query_lower in self.name.lower() or
            (self.label and query_lower in self.label.lower()) or
            any(query_lower in tag.lower() for tag in self.tags) or
            (self.docstring and query_lower in self.docstring.lower())
        )
    
    def get_match_priority(self, query: str) -> int:
        """
        Return match priority for ranking results.
        1 = exact match, 2 = case-insensitive exact, 3 = starts with, 4 = contains
        """
        if self.name == query:
            return 1
        if self.name.lower() == query.lower():
            return 2
        if self.name.lower().startswith(query.lower()):
            return 3
        return 4


class GraphEdge(BaseModel):
    """
    An edge (relationship) in the code knowledge graph.
    
    Represents a relationship between two nodes
    (e.g., function calls another, file imports module).
    """
    id: str = Field(..., description="Unique edge identifier")
    source: str = Field(..., description="Source node ID")
    target: str = Field(..., description="Target node ID")
    type: EdgeType = Field(..., description="Type of relationship")
    
    # Edge metadata
    weight: float = Field(default=1.0, description="Edge weight for ranking")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    # For API calls
    method: Optional[str] = Field(default=None, description="HTTP method (GET, POST, etc.)")
    endpoint: Optional[str] = Field(default=None, description="API endpoint path")
    
    created_at: datetime = Field(default_factory=datetime.now)
    
    @classmethod
    def create_id(cls, source: str, target: str, edge_type: EdgeType) -> str:
        """Generate unique edge ID."""
        return f"{source}--{edge_type.value}-->{target}"


class GraphQuery(BaseModel):
    """Query specification for graph searches."""
    # Text search
    text: Optional[str] = Field(default=None, description="Text to search for")
    
    # Type filters
    node_types: Optional[List[NodeType]] = Field(default=None, description="Filter by node types")
    edge_types: Optional[List[EdgeType]] = Field(default=None, description="Filter by edge types")
    
    # Scope filters
    repos: Optional[List[str]] = Field(default=None, description="Filter by repositories")
    files: Optional[List[str]] = Field(default=None, description="Filter by file paths")
    
    # Traversal options
    max_depth: int = Field(default=2, description="Max traversal depth")
    include_neighbors: bool = Field(default=True, description="Include connected nodes")
    
    # Result limits
    limit: int = Field(default=20, description="Max results to return")


class GraphSearchResult(BaseModel):
    """Result of a graph search operation."""
    node: GraphNode
    score: float = Field(default=1.0, description="Relevance score")
    match_type: str = Field(default="exact", description="How the match was found")
    path: Optional[List[str]] = Field(default=None, description="Path from query node")
