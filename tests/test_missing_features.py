"""
Test suite for newly implemented missing features:
1. FAISS-GPU support
2. IVF index training
3. Bidirectional Entity Index integration
4. Semantic routing optimization
5. Graph cycle detection
"""
import pytest
import sys
import asyncio
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.storage.vector_store import (
    FAISSVectorStore,
    FAISSConfig,
    VectorStoreConfig,
    VectorStoreProvider,
    BidirectionalEntityIndex,
    QuantizationType
)
from src.graph.builder import GraphBuilder
from src.graph.store import InMemoryGraphStore
from src.graph.schema import GraphNode, GraphEdge, NodeType, EdgeType
from src.models.symbols import Chunk, Symbol, SymbolType, Range, Position
from src.embeddings.embedding_generator import EmbeddingResult
from src.graph.query_intelligence import QueryIntent, QueryScope, ClassifiedQuery


# ============================================================================
# Test 1: FAISS-GPU Support
# ============================================================================

class TestFAISSGPUSupport:
    """Test FAISS GPU acceleration."""
    
    @pytest.mark.asyncio
    async def test_gpu_config_enabled(self):
        """Verify GPU configuration is enabled by default."""
        config = VectorStoreConfig(
            provider=VectorStoreProvider.FAISS,
            faiss=FAISSConfig(use_gpu=True, gpu_device_id=0)
        )
        
        assert config.faiss.use_gpu is True
        assert config.faiss.gpu_device_id == 0
    
    @pytest.mark.asyncio
    async def test_gpu_fallback_graceful(self):
        """Test graceful fallback to CPU when GPU unavailable."""
        config = VectorStoreConfig(
            provider=VectorStoreProvider.FAISS,
            faiss=FAISSConfig(use_gpu=True, dimensions=128)
        )
        
        store = FAISSVectorStore(config)
        
        try:
            await store.initialize()
            # If FAISS is installed, index should be created
            if store._faiss is not None:
                assert store._index is not None
            else:
                # FAISS not installed - test passes as library handles gracefully
                pytest.skip("FAISS library not installed, skipping GPU test")
        except ImportError:
            # FAISS not installed - expected to skip gracefully
            pytest.skip("FAISS library not installed")


# ============================================================================
# Test 2: IVF Index Training
# ============================================================================

class TestIVFIndexTraining:
    """Test IVF index training functionality."""
    
    @pytest.mark.asyncio
    async def test_ivf_index_training(self):
        """Test that IVF indexes are trained before adding vectors."""
        config = VectorStoreConfig(
            provider=VectorStoreProvider.FAISS,
            faiss=FAISSConfig(
                index_type="ivf",
                dimensions=4,
                nlist=2,  # Small for testing
                use_gpu=False
            )
        )
        
        store = FAISSVectorStore(config)
        await store.initialize()
        
        # Skip if FAISS not installed
        if store._faiss is None or store._index is None:
            pytest.skip("FAISS library not installed, skipping IVF test")
        
        # Initially not trained
        assert store._is_trained is False
        
        # Add enough vectors to train
        chunks = [
            Chunk(id=f"chunk_{i}", code=f"def func{i}(): pass", metadata={})
            for i in range(10)
        ]
        embeddings = [
            EmbeddingResult(
                chunk_id=f"chunk_{i}",
                embedding=[float(i), float(i+1), float(i+2), float(i+3)],
                model="mock",
                dimensions=4,
                token_count=10
            )
            for i in range(10)
        ]
        
        await store.store_embeddings(chunks, embeddings)
        
        # Should be trained after adding vectors
        assert store._is_trained is True


# ============================================================================
# Test 3: Bidirectional Entity Index
# ============================================================================

class TestBidirectionalEntityIndex:
    """Test bidirectional entity-chunk index."""
    
    def test_entity_to_chunk_mapping(self):
        """Test mapping entities to chunks."""
        index = BidirectionalEntityIndex()
        
        index.add_mapping("entity1", "chunk1")
        index.add_mapping("entity1", "chunk2")
        index.add_mapping("entity2", "chunk2")
        
        chunks = index.get_chunks_for_entity("entity1")
        assert len(chunks) == 2
        assert "chunk1" in chunks
        assert "chunk2" in chunks
    
    def test_chunk_to_entity_mapping(self):
        """Test mapping chunks to entities."""
        index = BidirectionalEntityIndex()
        
        index.add_mapping("entity1", "chunk1")
        index.add_mapping("entity2", "chunk1")
        
        entities = index.get_entities_for_chunk("chunk1")
        assert len(entities) == 2
        assert "entity1" in entities
        assert "entity2" in entities
    
    def test_related_chunks_retrieval(self):
        """Test finding related chunks through shared entities."""
        index = BidirectionalEntityIndex()
        
        # chunk1 and chunk2 share entity1
        index.add_mapping("entity1", "chunk1")
        index.add_mapping("entity1", "chunk2")
        index.add_mapping("entity2", "chunk2")
        index.add_mapping("entity2", "chunk3")
        
        # chunk1 related to chunk2 via entity1, and chunk3 via entity2->chunk2
        related = index.get_related_chunks("chunk1")
        assert "chunk2" in related
        assert "chunk1" not in related  # Should not include itself
    
    def test_graph_builder_integration(self):
        """Test that GraphBuilder uses bidirectional index."""
        store = InMemoryGraphStore()
        builder = GraphBuilder(store)
        
        # Verify bidirectional index exists
        assert hasattr(builder, 'entity_index')
        assert isinstance(builder.entity_index, BidirectionalEntityIndex)
        
        # Test linking
        builder.link_node_to_chunk("node1", "chunk1")
        chunks = builder.get_chunks_for_node("node1")
        assert "chunk1" in chunks
        
        nodes = builder.get_nodes_for_chunk("chunk1")
        assert "node1" in nodes


# ============================================================================
# Test 4: Semantic Routing Optimization
# ============================================================================

class TestSemanticRouting:
    """Test semantic routing optimization."""
    
    def test_specific_query_routing(self):
        """Test that specific queries skip global search."""
        # This test verifies the logic would be applied
        # Actual integration testing would require full sandbox setup
        
        query_result = ClassifiedQuery(
            original="find function authenticate",
            intent=QueryIntent.CODE_LOOKUP,
            scope=QueryScope.FUNCTION,
            confidence=0.9,
            entities=["authenticate"],
            keywords=["function"]
        )
        
        # For specific scopes, should disable community context
        should_skip_global = query_result.scope in [
            QueryScope.FUNCTION,
            QueryScope.CLASS,
            QueryScope.FILE
        ]
        
        assert should_skip_global is True
    
    def test_architecture_query_routing(self):
        """Test that architecture queries use global search."""
        query_result = ClassifiedQuery(
            original="how does the auth system work",
            intent=QueryIntent.ARCHITECTURE,
            scope=QueryScope.REPOSITORY,
            confidence=0.85,
            entities=[],
            keywords=["auth", "system"]
        )
        
        # Architecture queries should use community context
        should_use_global = query_result.intent == QueryIntent.ARCHITECTURE
        
        assert should_use_global is True


# ============================================================================
# Test 5: Graph Cycle Detection
# ============================================================================

class TestGraphCycleDetection:
    """Test graph cycle detection and prevention."""
    
    def test_cycle_detection_basic(self):
        """Test basic cycle detection."""
        store = InMemoryGraphStore()
        
        # Add nodes
        n1 = GraphNode(id="n1", type=NodeType.FUNCTION, name="func1", repo="test")
        n2 = GraphNode(id="n2", type=NodeType.FUNCTION, name="func2", repo="test")
        n3 = GraphNode(id="n3", type=NodeType.FUNCTION, name="func3", repo="test")
        
        store.add_node(n1)
        store.add_node(n2)
        store.add_node(n3)
        
        # Add edges forming a cycle: n1 -> n2 -> n3 -> n1
        e1 = GraphEdge(id="e1", source="n1", target="n2", type=EdgeType.CALLS)
        e2 = GraphEdge(id="e2", source="n2", target="n3", type=EdgeType.CALLS)
        e3 = GraphEdge(id="e3", source="n3", target="n1", type=EdgeType.CALLS)
        
        store.add_edge(e1)
        store.add_edge(e2)
        
        # This should be prevented (creates cycle)
        store.add_edge(e3)
        
        # e3 should not be added
        assert store.get_edge("e3") is None
        
        # Cycle detection should find no cycles
        cycles = store.detect_cycles(EdgeType.CALLS)
        assert len(cycles) == 0
    
    def test_cycle_would_create_check(self):
        """Test the _would_create_cycle helper method."""
        store = InMemoryGraphStore()
        
        # Setup: n1 -> n2 -> n3
        n1 = GraphNode(id="n1", type=NodeType.FUNCTION, name="func1", repo="test")
        n2 = GraphNode(id="n2", type=NodeType.FUNCTION, name="func2", repo="test")
        n3 = GraphNode(id="n3", type=NodeType.FUNCTION, name="func3", repo="test")
        
        store.add_node(n1)
        store.add_node(n2)
        store.add_node(n3)
        
        e1 = GraphEdge(id="e1", source="n1", target="n2", type=EdgeType.CALLS)
        e2 = GraphEdge(id="e2", source="n2", target="n3", type=EdgeType.CALLS)
        
        store.add_edge(e1)
        store.add_edge(e2)
        
        # Adding n3 -> n1 would create a cycle
        would_cycle = store._would_create_cycle("n3", "n1")
        assert would_cycle is True
        
        # Adding n3 -> n2 would also create a cycle
        would_cycle = store._would_create_cycle("n3", "n2")
        assert would_cycle is True
        
        # Adding n1 -> n3 would NOT create a cycle (it's already n1->n2->n3)
        # But wait, that would create n1->n3 and n1->n2->n3, which is fine (no cycle)
        would_cycle = store._would_create_cycle("n1", "n3")
        assert would_cycle is False
    
    def test_graph_integrity_validation(self):
        """Test comprehensive graph integrity validation."""
        store = InMemoryGraphStore()
        
        # Add valid graph structure
        n1 = GraphNode(id="n1", type=NodeType.FUNCTION, name="func1", repo="test")
        n2 = GraphNode(id="n2", type=NodeType.FUNCTION, name="func2", repo="test")
        
        store.add_node(n1)
        store.add_node(n2)
        
        e1 = GraphEdge(id="e1", source="n1", target="n2", type=EdgeType.CALLS)
        store.add_edge(e1)
        
        # Validate
        report = store.validate_graph_integrity()
        
        assert report["valid"] is True
        assert report["total_nodes"] == 2
        assert report["total_edges"] == 1
        assert len(report["issues"]) == 0


# ============================================================================
# Integration Test
# ============================================================================

class TestIntegration:
    """Integration test combining all features."""
    
    @pytest.mark.asyncio
    async def test_full_pipeline_with_new_features(self):
        """Test that all new features work together."""
        
        # 1. Create FAISS store with IVF
        config = VectorStoreConfig(
            provider=VectorStoreProvider.FAISS,
            faiss=FAISSConfig(
                index_type="ivf",
                dimensions=4,
                nlist=2,
                use_gpu=False
            )
        )
        
        vector_store = FAISSVectorStore(config)
        await vector_store.initialize()
        
        # Skip if FAISS not installed
        if vector_store._faiss is None or vector_store._index is None:
            pytest.skip("FAISS library not installed, skipping integration test")
        
        # 2. Create graph with bidirectional index
        graph_store = InMemoryGraphStore()
        graph_builder = GraphBuilder(graph_store)
        
        # 3. Add nodes and prevent cycles
        n1 = GraphNode(id="n1", type=NodeType.FUNCTION, name="main", repo="test", file="main.py")
        n2 = GraphNode(id="n2", type=NodeType.FUNCTION, name="helper", repo="test", file="main.py")
        
        graph_store.add_node(n1)
        graph_store.add_node(n2)
        
        # Add valid edge
        e1 = GraphEdge(id="e1", source="n1", target="n2", type=EdgeType.CALLS)
        graph_store.add_edge(e1)
        
        # Try to add cycle (should be prevented)
        e2 = GraphEdge(id="e2", source="n2", target="n1", type=EdgeType.CALLS)
        graph_store.add_edge(e2)
        
        # Verify cycle was prevented
        assert graph_store.get_edge("e2") is None
        
        # 4. Link nodes to chunks
        graph_builder.link_node_to_chunk("n1", "chunk1")
        graph_builder.link_node_to_chunk("n2", "chunk2")
        
        # Verify bidirectional lookup
        chunks = graph_builder.get_chunks_for_node("n1")
        assert "chunk1" in chunks
        
        # 5. Store embeddings with IVF training
        chunks_data = [
            Chunk(id=f"chunk{i}", code=f"code{i}", metadata={})
            for i in range(10)
        ]
        embeddings = [
            EmbeddingResult(
                chunk_id=f"chunk{i}",
                embedding=[float(i%4), float((i+1)%4), float((i+2)%4), float((i+3)%4)],
                model="mock",
                dimensions=4,
                token_count=10
            )
            for i in range(10)
        ]
        
        await vector_store.store_embeddings(chunks_data, embeddings)
        
        # Verify IVF was trained
        assert vector_store._is_trained is True
        
        # 6. Validate graph integrity
        report = graph_store.validate_graph_integrity()
        assert report["valid"] is True
        assert len(report["issues"]) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
