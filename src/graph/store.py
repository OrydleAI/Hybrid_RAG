"""
Graph store implementations for the code knowledge graph.
Provides in-memory store with optional persistence.
Can be extended to use Neo4j or Redis for production.
"""
import json
import os
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Optional, List, Dict, Any, Set, Tuple
from pathlib import Path

from src.graph.schema import (
    NodeType, EdgeType, GraphNode, GraphEdge, 
    GraphQuery, GraphSearchResult
)


class GraphStore(ABC):
    """Abstract base class for graph storage."""
    
    @abstractmethod
    def add_node(self, node: GraphNode) -> None:
        """Add a node to the graph."""
        pass
    
    @abstractmethod
    def add_edge(self, edge: GraphEdge) -> None:
        """Add an edge to the graph."""
        pass
    
    @abstractmethod
    def get_node(self, node_id: str) -> Optional[GraphNode]:
        """Get a node by ID."""
        pass
    
    @abstractmethod
    def get_edge(self, edge_id: str) -> Optional[GraphEdge]:
        """Get an edge by ID."""
        pass
    
    @abstractmethod
    def get_neighbors(
        self, 
        node_id: str, 
        edge_types: Optional[List[EdgeType]] = None,
        direction: str = "both"
    ) -> List[Tuple[GraphNode, GraphEdge]]:
        """Get neighboring nodes with their connecting edges."""
        pass
    
    @abstractmethod
    def search_nodes(self, query: GraphQuery) -> List[GraphSearchResult]:
        """Search nodes by query specification."""
        pass
    
    @abstractmethod
    def remove_node(self, node_id: str) -> bool:
        """Remove a node and its edges."""
        pass
    
    @abstractmethod
    def remove_edge(self, edge_id: str) -> bool:
        """Remove an edge."""
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """Clear all nodes and edges."""
        pass
    
    @abstractmethod
    def get_all_nodes(self) -> List["GraphNode"]:
        """Get all nodes in the graph."""
        pass
    
    @abstractmethod
    def get_all_edges(self) -> List["GraphEdge"]:
        """Get all edges in the graph."""
        pass


class InMemoryGraphStore(GraphStore):
    """
    In-memory graph store implementation.
    
    Efficient for development and testing.
    Supports persistence to JSON for durability.
    """
    
    def __init__(self, persist_path: Optional[str] = None):
        """
        Initialize the graph store.
        
        Args:
            persist_path: Optional path for JSON persistence
        """
        self.persist_path = persist_path
        
        # Node storage
        self._nodes: Dict[str, GraphNode] = {}
        
        # Edge storage
        self._edges: Dict[str, GraphEdge] = {}
        
        # Adjacency lists for fast traversal
        self._outgoing: Dict[str, Set[str]] = defaultdict(set)  # node_id -> set of edge_ids
        self._incoming: Dict[str, Set[str]] = defaultdict(set)  # node_id -> set of edge_ids
        
        # Indexes for fast lookup
        self._by_type: Dict[NodeType, Set[str]] = defaultdict(set)  # type -> node_ids
        self._by_repo: Dict[str, Set[str]] = defaultdict(set)  # repo -> node_ids
        self._by_file: Dict[str, Set[str]] = defaultdict(set)  # file -> node_ids
        
        # Load from persistence if exists
        if persist_path and os.path.exists(persist_path):
            self._load()
    
    def add_node(self, node: GraphNode) -> None:
        """Add or update a node."""
        # Remove old indexes if updating
        if node.id in self._nodes:
            old_node = self._nodes[node.id]
            self._by_type[old_node.type].discard(node.id)
            if old_node.repo:
                self._by_repo[old_node.repo].discard(node.id)
            if old_node.file:
                self._by_file[old_node.file].discard(node.id)
        
        # Store node
        self._nodes[node.id] = node
        
        # Update indexes
        self._by_type[node.type].add(node.id)
        if node.repo:
            self._by_repo[node.repo].add(node.id)
        if node.file:
            self._by_file[node.file].add(node.id)
    
    def add_edge(self, edge: GraphEdge) -> None:
        """Add or update an edge."""
        # Verify nodes exist
        if edge.source not in self._nodes:
            raise ValueError(f"Source node not found: {edge.source}")
        if edge.target not in self._nodes:
            raise ValueError(f"Target node not found: {edge.target}")
        
        # Check for cycles in CALLS edges (should form a DAG)
        if edge.type == EdgeType.CALLS:
            if self._would_create_cycle(edge.source, edge.target):
                import logging
                logging.getLogger(__name__).warning(
                    f"Skipping CALLS edge {edge.source} -> {edge.target}: would create cycle"
                )
                return
        
        # Remove old adjacency if updating
        if edge.id in self._edges:
            old_edge = self._edges[edge.id]
            self._outgoing[old_edge.source].discard(edge.id)
            self._incoming[old_edge.target].discard(edge.id)
        
        # Store edge
        self._edges[edge.id] = edge
        
        # Update adjacency lists
        self._outgoing[edge.source].add(edge.id)
        self._incoming[edge.target].add(edge.id)
    
    def get_node(self, node_id: str) -> Optional[GraphNode]:
        """Get a node by ID."""
        return self._nodes.get(node_id)
    
    def get_edge(self, edge_id: str) -> Optional[GraphEdge]:
        """Get an edge by ID."""
        return self._edges.get(edge_id)
    
    def get_neighbors(
        self, 
        node_id: str, 
        edge_types: Optional[List[EdgeType]] = None,
        direction: str = "both"
    ) -> List[Tuple[GraphNode, GraphEdge]]:
        """
        Get neighboring nodes with their connecting edges.
        
        Args:
            node_id: The node to find neighbors for
            edge_types: Filter by edge types (None = all)
            direction: "outgoing", "incoming", or "both"
            
        Returns:
            List of (neighbor_node, connecting_edge) tuples
        """
        neighbors = []
        
        edge_ids = set()
        if direction in ("outgoing", "both"):
            edge_ids.update(self._outgoing.get(node_id, set()))
        if direction in ("incoming", "both"):
            edge_ids.update(self._incoming.get(node_id, set()))
        
        for edge_id in edge_ids:
            edge = self._edges.get(edge_id)
            if not edge:
                continue
            
            # Filter by edge type
            if edge_types and edge.type not in edge_types:
                continue
            
            # Get the neighbor node
            neighbor_id = edge.target if edge.source == node_id else edge.source
            neighbor = self._nodes.get(neighbor_id)
            
            if neighbor:
                neighbors.append((neighbor, edge))
        
        return neighbors
    
    def search_nodes(self, query: GraphQuery) -> List[GraphSearchResult]:
        """
        Search nodes by query specification.
        
        Supports text search, type filtering, and scope filtering.
        """
        results = []
        candidates = set(self._nodes.keys())
        
        # Filter by node types
        if query.node_types:
            type_candidates = set()
            for nt in query.node_types:
                type_candidates.update(self._by_type.get(nt, set()))
            candidates &= type_candidates
        
        # Filter by repositories
        if query.repos:
            repo_candidates = set()
            for repo in query.repos:
                repo_candidates.update(self._by_repo.get(repo, set()))
            candidates &= repo_candidates
        
        # Filter by files
        if query.files:
            file_candidates = set()
            for file in query.files:
                file_candidates.update(self._by_file.get(file, set()))
            candidates &= file_candidates
        
        # Text search
        for node_id in candidates:
            node = self._nodes[node_id]
            
            if query.text:
                if not node.matches_query(query.text):
                    continue
                priority = node.get_match_priority(query.text)
                score = 1.0 / priority
            else:
                score = 1.0
            
            results.append(GraphSearchResult(
                node=node,
                score=score,
                match_type="text" if query.text else "filter"
            ))
        
        # Sort by score and apply limit
        results.sort(key=lambda r: r.score, reverse=True)
        results = results[:query.limit]
        
        # Optionally include neighbors
        if query.include_neighbors and results:
            neighbor_results = []
            seen_ids = {r.node.id for r in results}
            
            for result in results[:5]:  # Expand top 5 results
                neighbors = self.get_neighbors(
                    result.node.id, 
                    edge_types=query.edge_types
                )
                for neighbor, edge in neighbors:
                    if neighbor.id not in seen_ids:
                        seen_ids.add(neighbor.id)
                        neighbor_results.append(GraphSearchResult(
                            node=neighbor,
                            score=result.score * 0.5,  # Reduce score for neighbors
                            match_type="neighbor",
                            path=[result.node.id, neighbor.id]
                        ))
            
            results.extend(neighbor_results)
            results.sort(key=lambda r: r.score, reverse=True)
            results = results[:query.limit]
        
        return results
    
    def find_by_text(self, query: str, repos: Optional[List[str]] = None, limit: int = 20) -> List[GraphSearchResult]:
        """
        Convenience method for string-based node search.
        Used for AI queries like "find AWS S3 usage".
        """
        return self.search_nodes(GraphQuery(
            text=query,
            repos=repos,
            limit=limit
        ))
    
    def traverse(
        self, 
        start_node_id: str, 
        max_depth: int = 2,
        edge_types: Optional[List[EdgeType]] = None
    ) -> List[Tuple[GraphNode, int]]:
        """
        BFS traversal from a starting node.
        
        Returns:
            List of (node, depth) tuples
        """
        if start_node_id not in self._nodes:
            return []
        
        visited = {start_node_id}
        result = [(self._nodes[start_node_id], 0)]
        queue = [(start_node_id, 0)]
        
        while queue:
            node_id, depth = queue.pop(0)
            
            if depth >= max_depth:
                continue
            
            for neighbor, edge in self.get_neighbors(node_id, edge_types):
                if neighbor.id not in visited:
                    visited.add(neighbor.id)
                    result.append((neighbor, depth + 1))
                    queue.append((neighbor.id, depth + 1))
        
        return result
    
    def get_path(
        self, 
        source_id: str, 
        target_id: str, 
        max_depth: int = 5
    ) -> Optional[List[str]]:
        """
        Find shortest path between two nodes using BFS.
        
        Returns:
            List of node IDs forming the path, or None if no path exists
        """
        if source_id not in self._nodes or target_id not in self._nodes:
            return None
        
        if source_id == target_id:
            return [source_id]
        
        visited = {source_id}
        queue = [(source_id, [source_id])]
        
        while queue:
            node_id, path = queue.pop(0)
            
            if len(path) > max_depth:
                continue
            
            for neighbor, _ in self.get_neighbors(node_id):
                if neighbor.id == target_id:
                    return path + [neighbor.id]
                
                if neighbor.id not in visited:
                    visited.add(neighbor.id)
                    queue.append((neighbor.id, path + [neighbor.id]))
        
        return None
    
    def remove_node(self, node_id: str) -> bool:
        """Remove a node and all connected edges."""
        if node_id not in self._nodes:
            return False
        
        node = self._nodes[node_id]
        
        # Remove connected edges
        edge_ids_to_remove = set()
        edge_ids_to_remove.update(self._outgoing.get(node_id, set()))
        edge_ids_to_remove.update(self._incoming.get(node_id, set()))
        
        for edge_id in edge_ids_to_remove:
            self.remove_edge(edge_id)
        
        # Remove from indexes
        self._by_type[node.type].discard(node_id)
        if node.repo:
            self._by_repo[node.repo].discard(node_id)
        if node.file:
            self._by_file[node.file].discard(node_id)
        
        # Remove node
        del self._nodes[node_id]
        
        return True
    
    def remove_edge(self, edge_id: str) -> bool:
        """Remove an edge."""
        if edge_id not in self._edges:
            return False
        
        edge = self._edges[edge_id]
        
        # Remove from adjacency lists
        self._outgoing[edge.source].discard(edge_id)
        self._incoming[edge.target].discard(edge_id)
        
        # Remove edge
        del self._edges[edge_id]
        
        return True
    
    def clear(self) -> None:
        """Clear all data."""
        self._nodes.clear()
        self._edges.clear()
        self._outgoing.clear()
        self._incoming.clear()
        self._by_type.clear()
        self._by_repo.clear()
        self._by_file.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get graph statistics."""
        return {
            "node_count": len(self._nodes),
            "edge_count": len(self._edges),
            "nodes_by_type": {
                nt.value: len(ids) for nt, ids in self._by_type.items()
            },
            "repos": list(self._by_repo.keys()),
        }
    
    def get_all_nodes(self) -> List[GraphNode]:
        """Get all nodes in the graph."""
        return list(self._nodes.values())
    
    def get_all_edges(self) -> List[GraphEdge]:
        """Get all edges in the graph."""
        return list(self._edges.values())
    
    def _would_create_cycle(self, source: str, target: str) -> bool:
        """Check if adding an edge would create a cycle (for CALLS edges)."""
        # DFS to check if there's already a path from target to source
        # If yes, adding source->target would create a cycle
        visited = set()
        
        def has_path(start: str, end: str) -> bool:
            if start == end:
                return True
            if start in visited:
                return False
            
            visited.add(start)
            
            # Follow only CALLS edges
            for edge_id in self._outgoing.get(start, set()):
                edge = self._edges.get(edge_id)
                if edge and edge.type == EdgeType.CALLS:
                    if has_path(edge.target, end):
                        return True
            
            return False
        
        return has_path(target, source)
    
    def detect_cycles(self, edge_type: Optional[EdgeType] = None) -> List[List[str]]:
        """Detect all cycles in the graph.
        
        Args:
            edge_type: Only check cycles for specific edge type (e.g., CALLS)
        
        Returns:
            List of cycles, where each cycle is a list of node IDs
        """
        visited = set()
        rec_stack = set()
        cycles = []
        
        def dfs(node_id: str, path: List[str]):
            visited.add(node_id)
            rec_stack.add(node_id)
            path.append(node_id)
            
            for edge_id in self._outgoing.get(node_id, set()):
                edge = self._edges.get(edge_id)
                if not edge:
                    continue
                
                # Filter by edge type if specified
                if edge_type and edge.type != edge_type:
                    continue
                
                neighbor = edge.target
                
                if neighbor not in visited:
                    dfs(neighbor, path.copy())
                elif neighbor in rec_stack:
                    # Found a cycle
                    cycle_start = path.index(neighbor)
                    cycle = path[cycle_start:] + [neighbor]
                    if cycle not in cycles:
                        cycles.append(cycle)
            
            path.pop()
            rec_stack.discard(node_id)
        
        for node_id in self._nodes:
            if node_id not in visited:
                dfs(node_id, [])
        
        return cycles
    
    def validate_graph_integrity(self) -> Dict[str, Any]:
        """Validate graph structure and return integrity report.
        
        Returns:
            Dictionary with validation results
        """
        issues = []
        
        # Check 1: All edges reference valid nodes
        orphan_edges = []
        for edge_id, edge in self._edges.items():
            if edge.source not in self._nodes:
                orphan_edges.append(f"Edge {edge_id} has missing source: {edge.source}")
            if edge.target not in self._nodes:
                orphan_edges.append(f"Edge {edge_id} has missing target: {edge.target}")
        
        if orphan_edges:
            issues.append({"type": "orphan_edges", "count": len(orphan_edges), "examples": orphan_edges[:5]})
        
        # Check 2: No cycles in CALLS edges
        calls_cycles = self.detect_cycles(EdgeType.CALLS)
        if calls_cycles:
            issues.append({
                "type": "calls_cycles",
                "count": len(calls_cycles),
                "examples": [" -> ".join(cycle) for cycle in calls_cycles[:3]]
            })
        
        # Check 3: Node type indexes are synchronized
        index_mismatches = []
        for node_id, node in self._nodes.items():
            if node_id not in self._by_type[node.type]:
                index_mismatches.append(f"Node {node_id} not in type index {node.type}")
        
        if index_mismatches:
            issues.append({"type": "index_mismatch", "count": len(index_mismatches), "examples": index_mismatches[:5]})
        
        return {
            "valid": len(issues) == 0,
            "total_nodes": len(self._nodes),
            "total_edges": len(self._edges),
            "issues": issues
        }
    
    def get_nodes_by_type(self, node_type: NodeType) -> List[GraphNode]:
        """Get all nodes of a specific type."""
        node_ids = self._by_type.get(node_type, set())
        return [self._nodes[nid] for nid in node_ids if nid in self._nodes]
    
    def get_nodes_by_repo(self, repo: str) -> List[GraphNode]:
        """Get all nodes belonging to a specific repository."""
        node_ids = self._by_repo.get(repo, set())
        return [self._nodes[nid] for nid in node_ids if nid in self._nodes]
    
    def get_edges_by_type(self, edge_type: EdgeType) -> List[GraphEdge]:
        """Get all edges of a specific type."""
        return [e for e in self._edges.values() if e.type == edge_type]
    
    def node_count(self) -> int:
        """Return the total number of nodes."""
        return len(self._nodes)
    
    def edge_count(self) -> int:
        """Return the total number of edges."""
        return len(self._edges)
    
    def save(self, path: Optional[str] = None) -> None:
        """Save graph to JSON file."""
        save_path = path or self.persist_path
        if not save_path:
            raise ValueError("No persist path specified")
        
        data = {
            "nodes": [node.model_dump() for node in self._nodes.values()],
            "edges": [edge.model_dump() for edge in self._edges.values()],
        }
        
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def _load(self) -> None:
        """Load graph from JSON file."""
        if not self.persist_path or not os.path.exists(self.persist_path):
            return
        
        with open(self.persist_path, 'r') as f:
            data = json.load(f)
        
        for node_data in data.get("nodes", []):
            node = GraphNode(**node_data)
            self.add_node(node)
        
        for edge_data in data.get("edges", []):
            edge = GraphEdge(**edge_data)
            try:
                self.add_edge(edge)
            except ValueError:
                # Skip edges with missing nodes
                pass


def create_graph_store(
    store_type: str = "memory",
    persist_path: Optional[str] = None,
    **kwargs
) -> GraphStore:
    """
    Factory function to create a graph store.
    
    Args:
        store_type: "memory" for in-memory (can extend to "neo4j", "redis")
        persist_path: Optional path for persistence
        
    Returns:
        GraphStore instance
    """
    if store_type == "memory":
        return InMemoryGraphStore(persist_path=persist_path)
    else:
        raise ValueError(f"Unknown store type: {store_type}")
