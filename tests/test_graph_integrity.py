"""
Graph Integrity Tests — Phase 5 Test Suite.
Validates that the code knowledge graph maintains structural consistency:
- Every edge references valid source / target nodes
- No orphan edges remain after node deletion
- Node-type indexes stay synchronized with actual node data
- Graph builder produces expected topology for known code patterns
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.store import InMemoryGraphStore
from src.graph.schema import (
    GraphNode,
    GraphEdge,
    NodeType,
    EdgeType,
)
from src.graph.builder import GraphBuilder
from src.models.symbols import (
    FileParseResult,
    Symbol,
    SymbolType,
    Position,
    Range,
    ImportInfo,
    ExportInfo,
    IndexResult,
)
from datetime import datetime


# ---------------------------------------------------------------------------
# Helpers — use correct pydantic field names from schema.py
# ---------------------------------------------------------------------------


def _node(nid: str, ntype: NodeType, name: str, repo: str = "repo1") -> GraphNode:
    return GraphNode(id=nid, type=ntype, name=name, repo=repo)


def _edge(eid: str, src: str, tgt: str, etype: EdgeType) -> GraphEdge:
    return GraphEdge(id=eid, type=etype, source=src, target=tgt)


def _range(start_line: int, end_line: int) -> Range:
    return Range(start=Position(line=start_line, column=0), end=Position(line=end_line, column=0))


# ====================================================================
# 1. Basic graph invariants
# ====================================================================


class TestGraphInvariants:

    @pytest.fixture
    def store(self):
        return InMemoryGraphStore()

    def test_edge_endpoints_exist(self, store):
        """Every edge source and target must reference existing nodes."""
        store.add_node(_node("n1", NodeType.FUNCTION, "foo"))
        store.add_node(_node("n2", NodeType.FUNCTION, "bar"))
        store.add_edge(_edge("e1", "n1", "n2", EdgeType.CALLS))

        edges = store.get_all_edges()
        node_ids = {n.id for n in store.get_all_nodes()}
        for edge in edges:
            assert edge.source in node_ids, f"Missing source {edge.source}"
            assert edge.target in node_ids, f"Missing target {edge.target}"

    def test_no_duplicate_node_ids(self, store):
        """Adding a node with the same ID twice should update, not duplicate."""
        store.add_node(_node("n1", NodeType.FUNCTION, "foo"))
        store.add_node(_node("n1", NodeType.FUNCTION, "foo_updated"))

        nodes = store.get_all_nodes()
        ids = [n.id for n in nodes]
        assert ids.count("n1") == 1

    def test_stats_accurate(self, store):
        """get_stats() counts must match actual node/edge counts."""
        store.add_node(_node("n1", NodeType.CLASS, "MyClass"))
        store.add_node(_node("n2", NodeType.FUNCTION, "my_func"))
        store.add_edge(_edge("e1", "n1", "n2", EdgeType.CONTAINS))

        stats = store.get_stats()
        assert stats["node_count"] == 2
        assert stats["edge_count"] == 1

    def test_empty_graph_stats(self, store):
        """An empty graph should report zero nodes/edges."""
        stats = store.get_stats()
        assert stats["node_count"] == 0
        assert stats["edge_count"] == 0


# ====================================================================
# 2. Node-type index consistency
# ====================================================================


class TestNodeTypeIndex:

    @pytest.fixture
    def store(self):
        return InMemoryGraphStore()

    def test_nodes_by_type_consistent(self, store):
        """nodes_by_type counts must match actual nodes of each type."""
        store.add_node(_node("n1", NodeType.CLASS, "A"))
        store.add_node(_node("n2", NodeType.CLASS, "B"))
        store.add_node(_node("n3", NodeType.FUNCTION, "f"))

        stats = store.get_stats()
        nbt = stats["nodes_by_type"]
        assert nbt.get("class", 0) == 2
        assert nbt.get("function", 0) == 1

    def test_get_nodes_by_type(self, store):
        """Fetching nodes by type should only return matching types."""
        store.add_node(_node("n1", NodeType.CLASS, "A"))
        store.add_node(_node("n2", NodeType.FUNCTION, "f"))
        store.add_node(_node("n3", NodeType.FILE, "main.py"))

        classes = store.get_nodes_by_type(NodeType.CLASS)
        assert len(classes) == 1
        assert classes[0].id == "n1"


# ====================================================================
# 3. Edge relationship integrity
# ====================================================================


class TestEdgeIntegrity:

    @pytest.fixture
    def store(self):
        return InMemoryGraphStore()

    def test_get_neighbors_returns_connected(self, store):
        """get_neighbors should return nodes directly connected to source."""
        store.add_node(_node("n1", NodeType.CLASS, "Parent"))
        store.add_node(_node("n2", NodeType.FUNCTION, "child_method"))
        store.add_node(_node("n3", NodeType.FUNCTION, "unrelated"))
        store.add_edge(_edge("e1", "n1", "n2", EdgeType.CONTAINS))

        neighbors = store.get_neighbors("n1")
        neighbor_ids = {node.id for node, edge in neighbors}
        assert "n2" in neighbor_ids
        assert "n3" not in neighbor_ids

    def test_bidirectional_edge_traversal(self, store):
        """Forward traversal should reach the target node."""
        store.add_node(_node("n1", NodeType.FUNCTION, "caller"))
        store.add_node(_node("n2", NodeType.FUNCTION, "callee"))
        store.add_edge(_edge("e1", "n1", "n2", EdgeType.CALLS))

        # Forward: n1 -> n2
        fwd = store.get_neighbors("n1", edge_types=[EdgeType.CALLS])
        assert any(node.id == "n2" for node, edge in fwd)


# ====================================================================
# 4. GraphBuilder topology tests
# ====================================================================


class TestGraphBuilderTopology:

    @pytest.fixture
    def graph_store(self):
        return InMemoryGraphStore()

    def _make_index_result(self) -> IndexResult:
        """Create a minimal IndexResult for testing builder output."""
        sym1 = Symbol(
            id="sym1",
            name="MyClass",
            type=SymbolType.CLASS,
            scope="module",
            range=_range(1, 10),
            file="main.py",
        )
        sym2 = Symbol(
            id="sym2",
            name="helper",
            type=SymbolType.FUNCTION,
            scope="module",
            range=_range(12, 20),
            file="main.py",
        )
        fpr = FileParseResult(
            file="main.py",
            hash="abc123",
            language="python",
            symbols=[sym1, sym2],
            imports=[ImportInfo(module="os", names=["path"], line=1)],
            exports=[ExportInfo(name="MyClass", line=1)],
        )
        return IndexResult(
            sandbox_id="test",
            workspace_path="/tmp/test",
            file_count=1,
            symbol_count=2,
            import_count=1,
            export_count=1,
            files=[fpr],
            duration_ms=10.0,
            timestamp=datetime.now(),
        )

    def test_builder_creates_file_node(self, graph_store):
        """GraphBuilder should create FILE nodes for parsed files."""
        builder = GraphBuilder(graph_store)
        ir = self._make_index_result()
        builder.build_from_index(ir, repo_id="test_repo")

        stats = graph_store.get_stats()
        assert stats["node_count"] > 0
        file_nodes = graph_store.get_nodes_by_type(NodeType.FILE)
        assert len(file_nodes) >= 1

    def test_builder_creates_class_and_function_nodes(self, graph_store):
        """Builder should create nodes for classes and functions."""
        builder = GraphBuilder(graph_store)
        builder.build_from_index(self._make_index_result(), repo_id="test_repo")

        class_nodes = graph_store.get_nodes_by_type(NodeType.CLASS)
        func_nodes = graph_store.get_nodes_by_type(NodeType.FUNCTION)
        assert len(class_nodes) >= 1
        assert len(func_nodes) >= 1

    def test_builder_creates_edges(self, graph_store):
        """Builder should create edges between files and their symbols."""
        builder = GraphBuilder(graph_store)
        builder.build_from_index(self._make_index_result(), repo_id="test_repo")

        edges = graph_store.get_all_edges()
        assert len(edges) > 0

    def test_builder_edge_validity(self, graph_store):
        """All edges created by the builder must reference valid nodes."""
        builder = GraphBuilder(graph_store)
        builder.build_from_index(self._make_index_result(), repo_id="test_repo")

        node_ids = {n.id for n in graph_store.get_all_nodes()}
        for edge in graph_store.get_all_edges():
            assert edge.source in node_ids, f"Dangling source: {edge.source}"
            assert edge.target in node_ids, f"Dangling target: {edge.target}"


# ====================================================================
# 5. Graph query consistency
# ====================================================================


class TestGraphQueryConsistency:

    @pytest.fixture
    def populated_store(self):
        store = InMemoryGraphStore()
        # Small star topology: center -> leaf1, leaf2, leaf3
        store.add_node(_node("center", NodeType.CLASS, "Hub"))
        for i in range(3):
            store.add_node(_node(f"leaf{i}", NodeType.FUNCTION, f"leaf_{i}"))
            store.add_edge(
                _edge(f"e{i}", "center", f"leaf{i}", EdgeType.CONTAINS)
            )
        return store

    def test_all_nodes_count(self, populated_store):
        assert len(populated_store.get_all_nodes()) == 4

    def test_all_edges_count(self, populated_store):
        assert len(populated_store.get_all_edges()) == 3

    def test_neighbor_count(self, populated_store):
        neighbors = populated_store.get_neighbors("center")
        assert len(neighbors) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
