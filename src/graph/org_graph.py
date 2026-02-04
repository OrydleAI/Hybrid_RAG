"""
Organization-wide graph manager for cross-repository relationship tracking.
Handles unified graph operations across all repositories in an organization.
"""
import asyncio
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Set, Tuple
from datetime import datetime

from src.graph.schema import NodeType, EdgeType, GraphNode, GraphEdge, GraphSearchResult
from src.graph.store import GraphStore, InMemoryGraphStore
from src.graph.retriever import RetrievalResult, HybridSearchConfig, SearchStrategy


@dataclass
class DependencyInfo:
    """Tracks a dependency between repositories."""
    source_repo: str
    target_repo: str
    dependency_type: str  # "npm", "pip", "shared_code", "api_call"
    dependency_name: str
    version: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CrossRepoRelationship:
    """A relationship that spans multiple repositories."""
    relationship_type: str  # "shared_dependency", "api_consumer", "code_reference"
    repos_involved: List[str]
    description: str
    strength: float = 1.0  # How strong the relationship is
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OrgGraphStats:
    """Statistics for the organization graph."""
    org_name: str
    total_repos: int
    total_nodes: int
    total_edges: int
    cross_repo_edges: int
    shared_dependencies: Dict[str, List[str]]  # dep_name -> [repos using it]
    repo_connections: Dict[str, List[str]]  # repo -> [connected repos]
    most_connected_repos: List[Tuple[str, int]]  # [(repo_name, connection_count)]
    repos: List[str] = field(default_factory=list)  # List of repo names
    nodes_by_type: Dict[str, int] = field(default_factory=dict)  # node_type -> count
    edges_by_type: Dict[str, int] = field(default_factory=dict)  # edge_type -> count
    
    @property
    def repos_count(self) -> int:
        return self.total_repos


class OrganizationGraphManager:
    """
    Manages a unified graph across all repositories in an organization.
    
    Features:
    - Unified graph store for cross-repo queries
    - Automatic dependency detection and linking
    - Cross-repository relationship mapping
    - Organization-level search capabilities
    """
    
    def __init__(self, org_name: str):
        self.org_name = org_name
        self.unified_graph = InMemoryGraphStore()
        self.repo_graphs: Dict[str, GraphStore] = {}
        self.dependencies: Dict[str, List[DependencyInfo]] = defaultdict(list)
        self.cross_repo_relationships: List[CrossRepoRelationship] = []
        self._dependency_cache: Dict[str, Set[str]] = {}  # dep_name -> repos
        
    def add_repo_graph(self, repo_id: str, graph_store: GraphStore) -> None:
        """
        Add a repository's graph to the organization graph.
        Merges nodes and edges into the unified graph.
        """
        print(f"    [OrganizationGraph] Adding repo: {repo_id}")
        self.repo_graphs[repo_id] = graph_store
        
        # Create a repository node for cross-repo linking
        repo_node = GraphNode(
            id=f"repo:{repo_id}",
            type=NodeType.REPOSITORY,
            name=repo_id,
            label=repo_id,
            tier=0,
            tags=["repository", repo_id],
            metadata={"repo_id": repo_id, "is_repo_root": True}
        )
        self.unified_graph.add_node(repo_node)
        print(f"      Created repo node: repo:{repo_id}")
        
        node_count = 0
        edge_count = 0
        
        # Copy all nodes from repo graph to unified graph
        for node in graph_store.get_all_nodes():
            # Ensure repo is set
            node.repo = repo_id
            self.unified_graph.add_node(node)
            node_count += 1
        
        # Copy all edges
        for edge in graph_store.get_all_edges():
            try:
                self.unified_graph.add_edge(edge)
                edge_count += 1
            except ValueError:
                # Skip if nodes don't exist
                pass
        
        print(f"      Copied {node_count} nodes, {edge_count} edges")
        
        # Analyze dependencies
        self._analyze_repo_dependencies(repo_id, graph_store)
        
    def _analyze_repo_dependencies(self, repo_id: str, graph_store: GraphStore) -> None:
        """Analyze and extract dependencies from a repository."""
        # Find all import edges to detect dependencies
        for edge in graph_store.get_all_edges():
            if edge.type == EdgeType.IMPORTS:
                target_node = graph_store.get_node(edge.target)
                if target_node and target_node.type == NodeType.MODULE:
                    # Check if it's an external dependency
                    module_name = target_node.name
                    is_external = target_node.metadata.get("is_external", False)
                    
                    if is_external:
                        dep_info = DependencyInfo(
                            source_repo=repo_id,
                            target_repo="external",
                            dependency_type="import",
                            dependency_name=module_name.split(".")[0]  # Get root package
                        )
                        self.dependencies[repo_id].append(dep_info)
                        
                        # Track in cache for cross-repo matching
                        if module_name not in self._dependency_cache:
                            self._dependency_cache[module_name] = set()
                        self._dependency_cache[module_name].add(repo_id)
        
    def build_cross_repo_relationships(self) -> List[CrossRepoRelationship]:
        """
        Analyze all repos and build cross-repository relationships.
        
        Detects:
        - Shared dependencies (multiple repos using same package)
        - API producers/consumers
        - Similar code patterns
        """
        print(f"    [OrganizationGraph] Building cross-repo relationships for {len(self.repo_graphs)} repos...")
        relationships = []
        
        # 1. Find shared dependencies
        shared_dep_count = 0
        for dep_name, repos in self._dependency_cache.items():
            if len(repos) > 1:
                rel = CrossRepoRelationship(
                    relationship_type="shared_dependency",
                    repos_involved=list(repos),
                    description=f"Repos sharing dependency: {dep_name}",
                    strength=len(repos) / len(self.repo_graphs),  # More repos = stronger
                    metadata={"dependency": dep_name}
                )
                relationships.append(rel)
                shared_dep_count += 1
                
                # Create edges in unified graph
                self._create_shared_dependency_edges(dep_name, list(repos))
        
        print(f"      Found {shared_dep_count} shared dependencies")
        
        # 2. Find API relationships (producers and consumers)
        api_endpoints = self._find_api_endpoints()
        api_calls = self._find_api_calls()
        
        api_rel_count = 0
        for endpoint_id, endpoint_data in api_endpoints.items():
            producer_repo = endpoint_data["repo"]
            consumers = api_calls.get(endpoint_data["path"], [])
            
            for consumer_repo in consumers:
                if consumer_repo != producer_repo:
                    rel = CrossRepoRelationship(
                        relationship_type="api_consumer",
                        repos_involved=[producer_repo, consumer_repo],
                        description=f"{consumer_repo} calls API in {producer_repo}",
                        strength=1.0,
                        metadata={"endpoint": endpoint_data["path"]}
                    )
                    relationships.append(rel)
                    api_rel_count += 1
                    
                    # Create API_CALLS edge
                    self._create_api_call_edge(consumer_repo, producer_repo, endpoint_data["path"])
        
        print(f"      Found {api_rel_count} API relationships")
        print(f"      Total cross-repo relationships: {len(relationships)}")
        
        self.cross_repo_relationships = relationships
        return relationships
    
    def _create_shared_dependency_edges(self, dep_name: str, repos: List[str]) -> None:
        """Create edges between repos that share a dependency."""
        # Create a dependency node if not exists
        dep_node_id = f"dep:{dep_name}"
        if not self.unified_graph.get_node(dep_node_id):
            dep_node = GraphNode(
                id=dep_node_id,
                type=NodeType.MODULE,
                name=dep_name,
                label=dep_name,
                tier=1,
                tags=["dependency", "shared", dep_name],
                metadata={"is_shared": True, "repos": repos}
            )
            self.unified_graph.add_node(dep_node)
        
        # Create DEPENDS_ON edges from each repo to the dependency
        for repo_id in repos:
            repo_node_id = f"repo:{repo_id}"
            if self.unified_graph.get_node(repo_node_id):
                edge = GraphEdge(
                    id=f"{repo_node_id}->dep:{dep_name}",
                    source=repo_node_id,
                    target=dep_node_id,
                    type=EdgeType.DEPENDS_ON,
                    metadata={"shared_by": repos}
                )
                try:
                    self.unified_graph.add_edge(edge)
                except ValueError:
                    pass
    
    def _create_api_call_edge(self, consumer_repo: str, producer_repo: str, endpoint: str) -> None:
        """Create an API_CALLS edge between repos."""
        edge = GraphEdge(
            id=f"{consumer_repo}->api:{endpoint}->{producer_repo}",
            source=f"repo:{consumer_repo}",
            target=f"repo:{producer_repo}",
            type=EdgeType.API_CALLS,
            endpoint=endpoint,
            metadata={"endpoint": endpoint}
        )
        try:
            self.unified_graph.add_edge(edge)
        except ValueError:
            pass
    
    def _find_api_endpoints(self) -> Dict[str, Dict[str, Any]]:
        """Find all API endpoints across all repos."""
        endpoints = {}
        for node in self.unified_graph.get_all_nodes():
            if node.type == NodeType.API_ENDPOINT:
                endpoints[node.id] = {
                    "repo": node.repo,
                    "path": node.metadata.get("path", ""),
                    "method": node.metadata.get("method", "GET")
                }
        return endpoints
    
    def _find_api_calls(self) -> Dict[str, List[str]]:
        """Find API calls (HTTP requests) in code across repos."""
        # This would need code analysis - for now return empty
        # In a full implementation, this would scan for fetch(), axios, requests, etc.
        return {}
    
    async def search_organization(
        self,
        query: str,
        strategy: SearchStrategy = SearchStrategy.HYBRID,
        top_k: int = 20,
        repos: Optional[List[str]] = None
    ) -> List[RetrievalResult]:
        """
        Search across all repositories in the organization.
        
        Args:
            query: Search query
            strategy: Search strategy to use
            top_k: Max results
            repos: Optional filter for specific repos
            
        Returns:
            Combined results from all repos
        """
        all_results = []
        
        target_repos = repos or list(self.repo_graphs.keys())
        
        # Search unified graph for structural matches
        from src.graph.schema import GraphQuery
        graph_query = GraphQuery(
            text=query,
            repos=target_repos,
            limit=top_k * 2
        )
        graph_results = self.unified_graph.search_nodes(graph_query)
        
        for result in graph_results:
            all_results.append(RetrievalResult(
                id=result.node.id,
                content=self._node_to_content(result.node),
                score=result.score,
                source="org_graph",
                metadata=result.node.metadata,
                node=result.node,
                path=result.path,
                file=result.node.file,
                line=result.node.line,
                repo=result.node.repo
            ))
        
        # Sort by score
        all_results.sort(key=lambda x: x.score, reverse=True)
        return all_results[:top_k]
    
    def _node_to_content(self, node: GraphNode) -> str:
        """Convert a graph node to searchable content."""
        parts = [f"[{node.type.value}] {node.name}"]
        if node.signature:
            parts.append(f"Signature: {node.signature}")
        if node.docstring:
            parts.append(f"Doc: {node.docstring[:200]}")
        if node.file:
            parts.append(f"File: {node.file}")
        if node.repo:
            parts.append(f"Repo: {node.repo}")
        return "\n".join(parts)
    
    def get_repo_connections(self, repo_id: str) -> List[Dict[str, Any]]:
        """Get all connections for a specific repository."""
        connections = []
        
        # Find cross-repo relationships involving this repo
        for rel in self.cross_repo_relationships:
            if repo_id in rel.repos_involved:
                other_repos = [r for r in rel.repos_involved if r != repo_id]
                for other in other_repos:
                    connections.append({
                        "connected_repo": other,
                        "relationship_type": rel.relationship_type,
                        "description": rel.description,
                        "strength": rel.strength
                    })
        
        return connections
    
    def get_shared_dependencies(self) -> Dict[str, List[str]]:
        """Get all shared dependencies and which repos use them."""
        shared = {}
        for dep_name, repos in self._dependency_cache.items():
            if len(repos) > 1:
                shared[dep_name] = list(repos)
        return shared
    
    def get_cross_repo_relationships(self, node_id: str) -> List[CrossRepoRelationship]:
        """Get cross-repo relationships involving a specific node."""
        results = []
        for rel in self.cross_repo_relationships:
            # Check if any metadata references this node
            if node_id in str(rel.metadata.values()):
                results.append(rel)
        return results
    
    def get_all_cross_repo_relationships(self) -> List[CrossRepoRelationship]:
        """Get all cross-repository relationships."""
        return self.cross_repo_relationships.copy()
    
    def get_stats(self) -> OrgGraphStats:
        """Get statistics about the organization graph."""
        graph_stats = self.unified_graph.get_stats()
        
        # Count cross-repo edges
        cross_repo_edges = 0
        for edge in self.unified_graph.get_all_edges():
            if edge.type in (EdgeType.API_CALLS, EdgeType.DEPENDS_ON):
                cross_repo_edges += 1
        
        # Build repo connections map
        repo_connections = defaultdict(set)
        for rel in self.cross_repo_relationships:
            for repo in rel.repos_involved:
                for other in rel.repos_involved:
                    if other != repo:
                        repo_connections[repo].add(other)
        
        # Find most connected repos
        connection_counts = [(repo, len(conns)) for repo, conns in repo_connections.items()]
        connection_counts.sort(key=lambda x: x[1], reverse=True)
        
        # Count nodes and edges by type
        nodes_by_type = defaultdict(int)
        edges_by_type = defaultdict(int)
        
        for node in self.unified_graph.get_all_nodes():
            nodes_by_type[node.type.value] += 1
        
        for edge in self.unified_graph.get_all_edges():
            edges_by_type[edge.type.value] += 1
        
        return OrgGraphStats(
            org_name=self.org_name,
            total_repos=len(self.repo_graphs),
            total_nodes=graph_stats.get("node_count", 0),
            total_edges=graph_stats.get("edge_count", 0),
            cross_repo_edges=cross_repo_edges,
            shared_dependencies=self.get_shared_dependencies(),
            repo_connections={k: list(v) for k, v in repo_connections.items()},
            most_connected_repos=connection_counts[:10],
            repos=list(self.repo_graphs.keys()),
            nodes_by_type=dict(nodes_by_type),
            edges_by_type=dict(edges_by_type)
        )
    
    def get_visualization_data(self, max_nodes: int = 100) -> Dict[str, Any]:
        """
        Get data for visualizing the organization graph.
        
        Returns nodes and edges optimized for vis-network.
        """
        nodes = []
        edges = []
        seen_nodes = set()
        
        # Add repository nodes first
        for repo_id in self.repo_graphs.keys():
            repo_node_id = f"repo:{repo_id}"
            node = self.unified_graph.get_node(repo_node_id)
            if node:
                nodes.append({
                    "id": node.id,
                    "label": repo_id.replace("mock_sandbox_", ""),
                    "type": "repository",
                    "tier": 1,
                    "group": "repo"
                })
                seen_nodes.add(node.id)
        
        # Add shared dependency nodes
        for dep_name, repos in self.get_shared_dependencies().items():
            dep_node_id = f"dep:{dep_name}"
            node = self.unified_graph.get_node(dep_node_id)
            if node:
                nodes.append({
                    "id": node.id,
                    "label": dep_name,
                    "type": "dependency",
                    "tier": 1,
                    "group": "dependency",
                    "repos": repos
                })
                seen_nodes.add(node.id)
        
        # Add cross-repo edges
        for rel in self.cross_repo_relationships:
            if rel.relationship_type == "shared_dependency":
                dep_name = rel.metadata.get("dependency", "")
                for repo in rel.repos_involved:
                    edges.append({
                        "source": f"repo:{repo}",
                        "target": f"dep:{dep_name}",
                        "type": "depends_on",
                        "label": "uses"
                    })
            elif rel.relationship_type == "api_consumer":
                repos = rel.repos_involved
                if len(repos) >= 2:
                    edges.append({
                        "source": f"repo:{repos[0]}",
                        "target": f"repo:{repos[1]}",
                        "type": "api_calls",
                        "label": "calls API"
                    })
        
        # Add some detail nodes from each repo
        remaining = max_nodes - len(nodes)
        if remaining > 0:
            per_repo = remaining // max(len(self.repo_graphs), 1)
            for repo_id, graph in self.repo_graphs.items():
                count = 0
                for node in graph.get_all_nodes():
                    if node.id not in seen_nodes and node.type in (NodeType.CLASS, NodeType.FUNCTION):
                        nodes.append({
                            "id": node.id,
                            "label": node.name[:20],
                            "type": node.type.value,
                            "tier": node.tier,
                            "repo": repo_id,
                            "file": node.file
                        })
                        seen_nodes.add(node.id)
                        count += 1
                        if count >= per_repo:
                            break
        
        return {
            "nodes": nodes,
            "edges": edges,
            "repos": list(self.repo_graphs.keys()),
            "stats": {
                "total_repos": len(self.repo_graphs),
                "shared_deps": len(self.get_shared_dependencies()),
                "cross_repo_rels": len(self.cross_repo_relationships)
            }
        }


def create_org_graph_manager(org_name: str) -> OrganizationGraphManager:
    """Factory function to create an organization graph manager."""
    return OrganizationGraphManager(org_name)
