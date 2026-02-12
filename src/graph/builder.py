"""
Graph builder for constructing the code knowledge graph from IndexResult.
Converts Tree-sitter parse results into graph nodes and edges.

Based on README section 8 (Hierarchical Graph System) and section 9 (Indexing Pipeline).
"""
import re
from typing import Optional, List, Dict, Any, Set
from datetime import datetime

from src.models.symbols import (
    Symbol, SymbolType, FileParseResult, IndexResult, 
    ImportInfo, ExportInfo, LSPEnrichment
)
from src.graph.schema import (
    NodeType, EdgeType, GraphNode, GraphEdge
)
from src.graph.store import GraphStore, InMemoryGraphStore


# Mapping from SymbolType to NodeType
SYMBOL_TO_NODE_TYPE: Dict[SymbolType, NodeType] = {
    SymbolType.FUNCTION: NodeType.FUNCTION,
    SymbolType.CLASS: NodeType.CLASS,
    SymbolType.METHOD: NodeType.METHOD,
    SymbolType.VARIABLE: NodeType.VARIABLE,
    SymbolType.CONSTANT: NodeType.CONSTANT,
    SymbolType.INTERFACE: NodeType.INTERFACE,
    SymbolType.TYPE_ALIAS: NodeType.TYPE_ALIAS,
    SymbolType.ENUM: NodeType.ENUM,
    SymbolType.MODULE: NodeType.MODULE,
}


class GraphBuilder:
    """
    Builds a hierarchical code knowledge graph from IndexResult.
    
    Creates a 3-tier graph:
    - Tier 1: Repository nodes (global)
    - Tier 2: File/Module/Class nodes (repository level)
    - Tier 3: Function/Method/Variable nodes (detail level)
    """
    
    def __init__(self, graph_store: Optional[GraphStore] = None):
        self.graph = graph_store or InMemoryGraphStore()
        self._api_patterns = self._compile_api_patterns()
        self._data_flow_patterns = self._compile_data_flow_patterns()
        # Import BidirectionalEntityIndex
        from src.storage.vector_store import BidirectionalEntityIndex
        self.entity_index = BidirectionalEntityIndex()
        self._file_node_map: Dict[str, Set[str]] = {}
    
    def _compile_api_patterns(self) -> Dict[str, re.Pattern]:
        return {
            "fetch": re.compile(r'fetch\s*\(\s*[\'"`]([^\'"`]+)[\'"`]'),
            "axios": re.compile(r'axios\.(get|post|put|delete|patch)\s*\(\s*[\'"`]([^\'"`]+)[\'"`]'),
            "requests": re.compile(r'requests\.(get|post|put|delete|patch)\s*\(\s*[\'"`]([^\'"`]+)[\'"`]'),
            "http": re.compile(r'http\.(Get|Post|Put|Delete)\s*\(\s*[\'"`]([^\'"`]+)[\'"`]'),
        }

    def _compile_data_flow_patterns(self) -> Dict[str, List[re.Pattern]]:
        return {
            "reads": [
                re.compile(r'\bself\.(\w+)\b(?!\s*[=\(])'),
                re.compile(r'\b(\w+)\.(read|get|load|fetch|query)\b'),
            ],
            "writes": [
                re.compile(r'\bself\.(\w+)\s*='),
                re.compile(r'\b(\w+)\.(write|set|save|store|update|put)\b'),
            ],
            "mutates": [
                re.compile(r'\b(\w+)\.(append|extend|insert|pop|remove|clear|sort)\b'),
                re.compile(r'\b(\w+)\s*\+='),
                re.compile(r'\b(\w+)\s*\[.+\]\s*='),
            ],
            "throws": [
                re.compile(r'\braise\s+(\w+)'),
                re.compile(r'\bthrow\s+new\s+(\w+)'),
            ],
            "returns": [
                re.compile(r'\breturn\s+(\w+)'),
                re.compile(r'->\s*(\w+)'),
            ],
        }
    
    def build_from_index(
        self, 
        index_result: IndexResult,
        repo_id: Optional[str] = None
    ) -> GraphStore:
        repo_id = repo_id or index_result.sandbox_id or "default"
        
        repo_node = self._create_repo_node(repo_id, index_result)
        self.graph.add_node(repo_node)
        
        for file_result in index_result.files:
            self._process_file(file_result, repo_id)
        
        self._enrich_with_data_flow(index_result, repo_id)
        self._compute_node_importance()
        
        return self.graph

    def update_file(self, file_result: FileParseResult, repo_id: str) -> None:
        file_path = file_result.file
        stale_ids = self._file_node_map.get(file_path, set())
        for node_id in stale_ids:
            neighbors = self.graph.get_neighbors(node_id)
            for _, edge in neighbors:
                try:
                    self.graph.remove_edge(edge.id)
                except Exception:
                    pass
            try:
                self.graph.remove_node(node_id)
            except Exception:
                pass
            self._entity_to_chunks.pop(node_id, None)

        stale_chunk_ids = [cid for cid, ents in self._chunk_to_entities.items()
                          if any(e in stale_ids for e in ents)]
        for cid in stale_chunk_ids:
            self._chunk_to_entities.pop(cid, None)

        self._file_node_map[file_path] = set()
        self._process_file(file_result, repo_id)
        self._compute_node_importance()

    def register_chunk_entity_link(self, chunk_id: str, entity_id: str) -> None:
        self._entity_to_chunks.setdefault(entity_id, set()).add(chunk_id)
        self._chunk_to_entities.setdefault(chunk_id, set()).add(entity_id)

    def get_chunks_for_entity(self, entity_id: str) -> Set[str]:
        return self._entity_to_chunks.get(entity_id, set())

    def get_entities_for_chunk(self, chunk_id: str) -> Set[str]:
        return self._chunk_to_entities.get(chunk_id, set())

    def get_bidirectional_index(self) -> Dict[str, Any]:
        return {
            "entity_to_chunks": {k: list(v) for k, v in self._entity_to_chunks.items()},
            "chunk_to_entities": {k: list(v) for k, v in self._chunk_to_entities.items()},
        }

    def _enrich_with_data_flow(self, index_result: IndexResult, repo_id: str) -> None:
        for file_result in index_result.files:
            for symbol in file_result.symbols:
                body = ""
                if hasattr(symbol, 'metadata') and symbol.metadata:
                    body = symbol.metadata.get("body", "")
                if not body:
                    parts = []
                    if symbol.signature:
                        parts.append(symbol.signature)
                    if symbol.docstring:
                        parts.append(symbol.docstring)
                    body = "\n".join(parts)

                for pattern_type, patterns in self._data_flow_patterns.items():
                    targets: Set[str] = set()
                    for pat in patterns:
                        for match in pat.finditer(body):
                            target_name = match.group(1) if match.lastindex else match.group(0)
                            targets.add(target_name)

                    edge_type_map = {
                        "reads": EdgeType.READS,
                        "writes": EdgeType.WRITES,
                        "mutates": EdgeType.MUTATES,
                        "throws": EdgeType.THROWS,
                        "returns": EdgeType.RETURNS,
                    }
                    edge_type = edge_type_map.get(pattern_type)
                    if not edge_type:
                        continue

                    for target_name in targets:
                        target_nodes = [
                            n for n in self.graph.get_all_nodes()
                            if n.name == target_name and n.repo == repo_id
                        ]
                        for target_node in target_nodes[:3]:
                            edge_id = GraphEdge.create_id(symbol.id, target_node.id, edge_type)
                            existing = self.graph.get_edge(edge_id) if hasattr(self.graph, 'get_edge') else None
                            if not existing:
                                try:
                                    self.graph.add_edge(GraphEdge(
                                        id=edge_id,
                                        source=symbol.id,
                                        target=target_node.id,
                                        type=edge_type,
                                        metadata={"pattern": pattern_type}
                                    ))
                                except (ValueError, Exception):
                                    pass

    def _compute_node_importance(self) -> None:
        ref_counts: Dict[str, int] = {}
        call_counts: Dict[str, int] = {}

        for edge in self.graph.get_all_edges():
            if edge.type == EdgeType.REFERENCES:
                ref_counts[edge.target] = ref_counts.get(edge.target, 0) + 1
            elif edge.type == EdgeType.CALLS:
                call_counts[edge.target] = call_counts.get(edge.target, 0) + 1

        for node in self.graph.get_all_nodes():
            node.reference_count = ref_counts.get(node.id, 0)
            node.call_count = call_counts.get(node.id, 0)
            node.importance = (node.reference_count * 1.0) + (node.call_count * 2.0)
            if node.type in (NodeType.CLASS, NodeType.INTERFACE):
                node.importance *= 1.5
            elif node.type == NodeType.FILE:
                node.importance *= 1.2
            self.graph.add_node(node)
    
    def _create_repo_node(self, repo_id: str, index_result: IndexResult) -> GraphNode:
        """Create the repository root node."""
        return GraphNode(
            id=f"repo:{repo_id}",
            type=NodeType.REPOSITORY,
            name=repo_id,
            label=repo_id.split("_")[-1] if "_" in repo_id else repo_id,
            repo=repo_id,
            tier=1,
            metadata={
                "file_count": index_result.file_count,
                "symbol_count": index_result.symbol_count,
                "workspace_path": index_result.workspace_path,
            }
        )
    
    def _process_file(self, file_result: FileParseResult, repo_id: str) -> None:
        """Process a single file and add nodes/edges to graph."""
        # Create file node (Tier 2)
        file_node = self._create_file_node(file_result, repo_id)
        self.graph.add_node(file_node)
        
        # Add edge from repo to file
        repo_to_file_edge = GraphEdge(
            id=GraphEdge.create_id(f"repo:{repo_id}", file_node.id, EdgeType.CONTAINS),
            source=f"repo:{repo_id}",
            target=file_node.id,
            type=EdgeType.CONTAINS
        )
        self.graph.add_edge(repo_to_file_edge)
        
        # Process symbols
        class_nodes: Dict[str, GraphNode] = {}  # Track class nodes for method assignment
        
        for symbol in file_result.symbols:
            symbol_node = self._create_symbol_node(symbol, repo_id)
            self.graph.add_node(symbol_node)
            
            # Track class nodes
            if symbol.type == SymbolType.CLASS:
                class_nodes[symbol.id] = symbol_node
            
            # Determine parent for CONTAINS edge
            if symbol.parent and symbol.parent in class_nodes:
                # Method belongs to class
                parent_id = class_nodes[symbol.parent].id
            else:
                # Top-level symbol belongs to file
                parent_id = file_node.id
            
            # Add CONTAINS edge
            contains_edge = GraphEdge(
                id=GraphEdge.create_id(parent_id, symbol_node.id, EdgeType.CONTAINS),
                source=parent_id,
                target=symbol_node.id,
                type=EdgeType.CONTAINS
            )
            self.graph.add_edge(contains_edge)
        
        # Process imports
        for imp in file_result.imports:
            self._process_import(imp, file_node.id, repo_id)
        
        # Process exports
        for exp in file_result.exports:
            self._process_export(exp, file_node.id, file_result.symbols, repo_id)
    
    def _create_file_node(self, file_result: FileParseResult, repo_id: str) -> GraphNode:
        """Create a file node."""
        # Generate tags from file path
        tags = self._extract_file_tags(file_result.file)
        
        return GraphNode(
            id=GraphNode.create_id(repo_id, file_result.file, "file"),
            type=NodeType.FILE,
            name=file_result.file,
            label=file_result.file.split("/")[-1].split("\\")[-1],
            file=file_result.file,
            repo=repo_id,
            tier=2,
            tags=tags,
            metadata={
                "language": file_result.language,
                "hash": file_result.hash,
                "symbol_count": len(file_result.symbols),
                "import_count": len(file_result.imports),
                "export_count": len(file_result.exports),
            }
        )
    
    def link_node_to_chunk(self, node_id: str, chunk_id: str):
        """Link a graph node to a vector chunk for bidirectional lookup."""
        self.entity_index.add_mapping(node_id, chunk_id)
    
    def get_chunks_for_node(self, node_id: str) -> List[str]:
        """Get all chunk IDs associated with a graph node."""
        return self.entity_index.get_chunks_for_entity(node_id)
    
    def get_nodes_for_chunk(self, chunk_id: str) -> List[str]:
        """Get all graph node IDs associated with a chunk."""
        return self.entity_index.get_entities_for_chunk(chunk_id)
    
    def _create_symbol_node(self, symbol: Symbol, repo_id: str) -> GraphNode:
        """Create a node from a Symbol."""
        node_type = SYMBOL_TO_NODE_TYPE.get(symbol.type, NodeType.VARIABLE)
        
        # Determine tier based on symbol type
        if symbol.type in (SymbolType.CLASS, SymbolType.INTERFACE, SymbolType.MODULE):
            tier = 2
        else:
            tier = 3
        
        # Generate tags
        tags = self._extract_symbol_tags(symbol)
        
        return GraphNode(
            id=symbol.id,
            type=node_type,
            name=symbol.name,
            label=symbol.name,
            file=symbol.file,
            line=symbol.range.start.line,
            repo=repo_id,
            tier=tier,
            tags=tags,
            docstring=symbol.docstring,
            signature=symbol.signature,
            metadata={
                "scope": symbol.scope,
                "line_start": symbol.range.start.line,
                "line_end": symbol.range.end.line,
            }
        )
    
    def _process_import(self, imp: ImportInfo, file_node_id: str, repo_id: str) -> None:
        """Process an import statement and create edges."""
        # Create module node if it's an external import
        module_id = f"module:{imp.module}"
        
        # Check if module node exists, create if not
        if not self.graph.get_node(module_id):
            module_node = GraphNode(
                id=module_id,
                type=NodeType.MODULE,
                name=imp.module,
                label=imp.module.split("/")[-1].split(".")[-1],
                tier=1 if not imp.module.startswith(".") else 2,
                tags=self._extract_module_tags(imp.module),
                metadata={"is_external": not imp.module.startswith(".")}
            )
            self.graph.add_node(module_node)
        
        # Add IMPORTS edge
        imports_edge = GraphEdge(
            id=GraphEdge.create_id(file_node_id, module_id, EdgeType.IMPORTS),
            source=file_node_id,
            target=module_id,
            type=EdgeType.IMPORTS,
            metadata={
                "names": imp.names,
                "is_default": imp.is_default,
                "line": imp.line,
            }
        )
        self.graph.add_edge(imports_edge)
    
    def _process_export(
        self, 
        exp: ExportInfo, 
        file_node_id: str, 
        symbols: List[Symbol],
        repo_id: str
    ) -> None:
        """Process an export statement and create edges."""
        # Find the symbol being exported
        exported_symbol = None
        for symbol in symbols:
            if symbol.name == exp.name:
                exported_symbol = symbol
                break
        
        if exported_symbol:
            # Add EXPORTS edge from file to symbol
            exports_edge = GraphEdge(
                id=GraphEdge.create_id(file_node_id, exported_symbol.id, EdgeType.EXPORTS),
                source=file_node_id,
                target=exported_symbol.id,
                type=EdgeType.EXPORTS,
                metadata={
                    "is_default": exp.is_default,
                    "line": exp.line,
                }
            )
            self.graph.add_edge(exports_edge)
    
    def add_lsp_enrichment(self, enrichment: LSPEnrichment) -> None:
        """
        Enrich a symbol node with LSP information.
        Updates signature and adds reference edges.
        """
        node = self.graph.get_node(enrichment.symbol_id)
        if not node:
            return
        
        # Update node with LSP info
        node.signature = enrichment.signature or node.signature
        if enrichment.hover_docs:
            node.docstring = enrichment.hover_docs
        node.updated_at = datetime.now()
        
        self.graph.add_node(node)  # Update
        
        # Add reference edges
        for ref_location in enrichment.references:
            # Parse reference location (file:line:col)
            parts = ref_location.split(":")
            if len(parts) >= 2:
                ref_file = parts[0]
                ref_line = int(parts[1]) if parts[1].isdigit() else 0
                
                # Find if there's a node at this location
                # For now, create a reference edge to the file
                file_node_id = f"{node.repo}:{ref_file}:file" if node.repo else f"default:{ref_file}:file"
                
                if self.graph.get_node(file_node_id):
                    ref_edge = GraphEdge(
                        id=GraphEdge.create_id(file_node_id, enrichment.symbol_id, EdgeType.REFERENCES),
                        source=file_node_id,
                        target=enrichment.symbol_id,
                        type=EdgeType.REFERENCES,
                        metadata={"line": ref_line}
                    )
                    try:
                        self.graph.add_edge(ref_edge)
                    except ValueError:
                        pass  # Skip if nodes don't exist
    
    def add_call_edge(
        self, 
        caller_id: str, 
        callee_id: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add a CALLS edge between two symbols."""
        if not self.graph.get_node(caller_id) or not self.graph.get_node(callee_id):
            return
        
        call_edge = GraphEdge(
            id=GraphEdge.create_id(caller_id, callee_id, EdgeType.CALLS),
            source=caller_id,
            target=callee_id,
            type=EdgeType.CALLS,
            metadata=metadata or {}
        )
        self.graph.add_edge(call_edge)
    
    def add_api_endpoint(
        self,
        repo_id: str,
        method: str,
        path: str,
        handler_symbol_id: Optional[str] = None
    ) -> GraphNode:
        """
        Add an API endpoint node (for cross-repo API_CALLS detection).
        
        Args:
            repo_id: Repository containing the endpoint
            method: HTTP method (GET, POST, etc.)
            path: API path (/api/users, etc.)
            handler_symbol_id: Optional symbol ID of the handler function
            
        Returns:
            The created API endpoint node
        """
        endpoint_id = f"api:{method}:{path}"
        
        endpoint_node = GraphNode(
            id=endpoint_id,
            type=NodeType.API_ENDPOINT,
            name=f"{method} {path}",
            label=path,
            repo=repo_id,
            tier=1,
            tags=["api", method.lower(), *path.strip("/").split("/")],
            metadata={
                "method": method,
                "path": path,
                "handler": handler_symbol_id,
            }
        )
        self.graph.add_node(endpoint_node)
        
        # Link to handler if provided
        if handler_symbol_id and self.graph.get_node(handler_symbol_id):
            handler_edge = GraphEdge(
                id=GraphEdge.create_id(endpoint_id, handler_symbol_id, EdgeType.CONTAINS),
                source=endpoint_id,
                target=handler_symbol_id,
                type=EdgeType.CONTAINS
            )
            self.graph.add_edge(handler_edge)
        
        return endpoint_node
    
    def add_cross_repo_api_call(
        self,
        caller_symbol_id: str,
        method: str,
        endpoint_path: str
    ) -> None:
        """
        Add a cross-repository API call edge.
        
        Used when code in one repo calls an API in another repo.
        """
        endpoint_id = f"api:{method}:{endpoint_path}"
        
        if self.graph.get_node(caller_symbol_id):
            # Create endpoint node if it doesn't exist (external API)
            if not self.graph.get_node(endpoint_id):
                external_endpoint = GraphNode(
                    id=endpoint_id,
                    type=NodeType.API_ENDPOINT,
                    name=f"{method} {endpoint_path}",
                    label=endpoint_path,
                    tier=1,
                    tags=["api", "external", method.lower()],
                    metadata={"method": method, "path": endpoint_path, "is_external": True}
                )
                self.graph.add_node(external_endpoint)
            
            api_call_edge = GraphEdge(
                id=GraphEdge.create_id(caller_symbol_id, endpoint_id, EdgeType.API_CALLS),
                source=caller_symbol_id,
                target=endpoint_id,
                type=EdgeType.API_CALLS,
                method=method,
                endpoint=endpoint_path
            )
            self.graph.add_edge(api_call_edge)
    
    def _extract_file_tags(self, file_path: str) -> List[str]:
        """Extract searchable tags from file path."""
        tags = []
        
        # Add directory names as tags
        parts = file_path.replace("\\", "/").split("/")
        for part in parts[:-1]:  # Exclude filename
            if part and not part.startswith("."):
                tags.append(part.lower())
        
        # Add filename without extension
        filename = parts[-1]
        name_without_ext = filename.rsplit(".", 1)[0]
        tags.append(name_without_ext.lower())
        
        # Common patterns
        if "test" in file_path.lower():
            tags.append("test")
        if "spec" in file_path.lower():
            tags.append("spec")
        if "util" in file_path.lower():
            tags.append("utility")
        if "hook" in file_path.lower():
            tags.append("hook")
        if "component" in file_path.lower():
            tags.append("component")
        
        return list(set(tags))
    
    def _extract_symbol_tags(self, symbol: Symbol) -> List[str]:
        """Extract searchable tags from symbol."""
        tags = []
        
        # Add type as tag
        tags.append(symbol.type.value)
        
        # Add scope
        tags.append(symbol.scope)
        
        # Extract words from name (camelCase/snake_case)
        name_parts = re.findall(r'[A-Z][a-z]+|[a-z]+|[A-Z]+(?=[A-Z]|$)', symbol.name)
        tags.extend([p.lower() for p in name_parts])
        
        # Common patterns
        if symbol.name.startswith("use"):
            tags.append("hook")
        if symbol.name.startswith("get") or symbol.name.startswith("fetch"):
            tags.append("getter")
        if symbol.name.startswith("set") or symbol.name.startswith("update"):
            tags.append("setter")
        if symbol.name.startswith("is") or symbol.name.startswith("has"):
            tags.append("predicate")
        if "handler" in symbol.name.lower() or "callback" in symbol.name.lower():
            tags.append("handler")
        
        return list(set(tags))
    
    def _extract_module_tags(self, module_name: str) -> List[str]:
        """Extract searchable tags from module name."""
        tags = []
        
        # Split by common separators
        parts = re.split(r'[/\-_@]', module_name)
        tags.extend([p.lower() for p in parts if p])
        
        # Common external modules
        if module_name.startswith("@"):
            tags.append("scoped")
        if "react" in module_name.lower():
            tags.append("react")
        if "aws" in module_name.lower():
            tags.append("aws")
        if "redis" in module_name.lower():
            tags.append("redis")
        
        return list(set(tags))


def build_graph_from_index(
    index_result: IndexResult,
    repo_id: Optional[str] = None,
    graph_store: Optional[GraphStore] = None
) -> GraphStore:
    """
    Convenience function to build a graph from IndexResult.
    
    Args:
        index_result: Result from indexing pipeline
        repo_id: Repository identifier
        graph_store: Existing graph store (creates new if None)
        
    Returns:
        GraphStore with populated graph
    """
    builder = GraphBuilder(graph_store)
    return builder.build_from_index(index_result, repo_id)
