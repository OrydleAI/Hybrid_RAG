"""
Gap Closure Tests — Phase 6 Test Suite.
Validates the implementation of HyDE, Query Decomposition, and Incremental Graph Updates.
"""
import pytest
import asyncio
import sys
import json
from unittest.mock import MagicMock, AsyncMock, patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.retriever import HybridRetriever, HybridSearchConfig, RetrievalResult
from src.sandbox.mock_sandbox import MockSandbox, SandboxConfig
from src.models.symbols import IndexResult, FileParseResult, Symbol, SymbolType
from src.graph.schema import NodeType

# ====================================================================
# 1. Advanced Retrieval Tests (HyDE & Decomposition)
# ====================================================================

class TestAdvancedRetrieval:
    @pytest.fixture
    def mock_components(self):
        vector_store = AsyncMock()
        vector_store.search.return_value = [] # Default empty
        
        graph_store = MagicMock()
        graph_store.search_nodes.return_value = []
        
        embedding_generator = AsyncMock()
        embedding_generator.embed_single.return_value = MagicMock(embedding=[0.1]*4, error=None)
        
        llm_client = AsyncMock()
        
        return {
            "vector_store": vector_store,
            "graph_store": graph_store,
            "embedding_generator": embedding_generator,
            "llm_client": llm_client
        }

    @pytest.mark.asyncio
    async def test_hyde_integration(self, mock_components):
        """Verify HyDE functionality works when enabled."""
        comps = mock_components
        retriever = HybridRetriever(
            vector_store=comps["vector_store"],
            graph_store=comps["graph_store"],
            embedding_generator=comps["embedding_generator"],
            llm_client=comps["llm_client"]
        )
        
        # Configure HyDE
        config = HybridSearchConfig(use_hyde=True, top_k=5)
        
        # Mock LLM response for HyDE
        comps["llm_client"].complete.return_value = "def hypothetical_code(): passed"
        
        # Mock vector search to return something for the hypothetical query
        # We expect 2 calls: one for original query, one for HyDE query
        
        # Call retrieve
        await retriever.retrieve("how to authenticate", config=config)
        
        # Verify LLM was called to generate HyDE doc
        comps["llm_client"].complete.assert_called_once()
        args, _ = comps["llm_client"].complete.call_args
        assert "authenticate" in args[0]
        assert "CODE SNIPPET" in args[0]
        
        # Verify vector search was called twice (original + hyde)
        assert comps["vector_store"].search.call_count >= 2
        
        # Check if one of the calls used the hypothetical doc embedding
        # Since we mock embed_single to always return [0.1]*4, we check the calls to embed_single
        # Expect call for "how to authenticate" and "def hypothetical_code(): passed"
        embed_calls = comps["embedding_generator"].embed_single.call_args_list
        texts = [c[0][0] for c in embed_calls]
        assert "how to authenticate" in texts
        assert "def hypothetical_code(): passed" in texts

    @pytest.mark.asyncio
    async def test_query_decomposition(self, mock_components):
        """Verify query decomposition logic."""
        comps = mock_components
        retriever = HybridRetriever(
            vector_store=comps["vector_store"],
            graph_store=comps["graph_store"],
            llm_client=comps["llm_client"]
        )
        
        query = "how to handle errors and log them to database"
        expected_subqueries = ["how to handle errors", "how to log to database"]
        
        # Mock LLM response
        comps["llm_client"].complete.return_value = json.dumps(expected_subqueries)
        
        # Function to test is protected, but we test logic via public or protected
        subqueries = await retriever._decompose_query(query)
        
        assert subqueries == expected_subqueries
        comps["llm_client"].complete.assert_called_once()
        
    @pytest.mark.asyncio
    async def test_decomposition_fallback(self, mock_components):
        """Verify fallback when decomposition parsing fails."""
        comps = mock_components
        retriever = HybridRetriever(
            vector_store=comps["vector_store"],
            graph_store=comps["graph_store"],
            llm_client=comps["llm_client"]
        )
        
        # Mock invalid JSON response
        comps["llm_client"].complete.return_value = "Not a JSON list"
        
        subqueries = await retriever._decompose_query("some query")
        
        assert subqueries == ["some query"] # Should return original query

# ====================================================================
# 2. Incremental Graph Update Tests
# ====================================================================

class TestIncrementalUpdates:
    
    @pytest.fixture
    def mock_sandbox_components(self):
        with patch('src.sandbox.mock_sandbox.TreeSitterParser') as MockParser, \
             patch('src.sandbox.mock_sandbox.ParentAwareChunker') as MockChunker, \
             patch('src.sandbox.mock_sandbox.EmbeddingGenerator') as MockEmbed, \
             patch('src.sandbox.mock_sandbox.create_vector_store') as MockVS, \
             patch('src.sandbox.mock_sandbox.FileBasedMetadataStore') as MockMeta, \
             patch('src.sandbox.mock_sandbox.create_graph_store') as MockGS, \
             patch('src.sandbox.mock_sandbox.GraphBuilder') as MockBuilder:
            
            # Setup MetadataStore behavior
            meta_instance = MockMeta.return_value
            meta_instance.get_changed_files = AsyncMock(return_value=[])
            meta_instance.set_file_metadata = AsyncMock()
            meta_instance.save_index_state = AsyncMock()
            
            # Setup Embed/Chunker
            MockChunker.return_value.chunk_file.return_value = []
            MockEmbed.return_value.generate_embeddings = AsyncMock(return_value=[])
            
            # Setup VectorStore
            vs_instance = MockVS.return_value
            vs_instance.get_chunk_ids_by_file = AsyncMock(return_value=[])
            vs_instance.delete = AsyncMock()
            vs_instance.store_embeddings = AsyncMock()
            
            # Setup GraphStore
            gs_instance = MockGS.return_value
            gs_instance.get_stats.return_value = {"node_count": 0}
            
            yield {
                "builder_cls": MockBuilder,
                "meta_store": meta_instance,
                "graph_store": gs_instance,
                "vector_store": vs_instance,
                "parser": MockParser.return_value
            }

    @pytest.mark.asyncio
    async def test_incremental_graph_update_trigger(self, mock_sandbox_components, tmp_path):
        """Verify that incremental indexing calls update_file instead of build_from_index."""
        comps = mock_sandbox_components
        builder_mock = comps["builder_cls"].return_value
        
        # Create dummy workspace
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "file1.py").write_text("def foo(): pass")
        (workspace / "file2.py").write_text("def bar(): pass")
        
        # Initialize sandbox
        sandbox = MockSandbox(str(workspace), config=SandboxConfig(enable_graph=True))
        
        # 1. Initial Indexing (Empty -> Full Build)
        # Mock get_changed_files to return something so indexing proceeds
        comps["meta_store"].get_changed_files.return_value = ["file1.py"]
        
        # Mock parser result
        file_result = FileParseResult(file="file1.py", hash="abc", language="python", symbols=[])
        comps["parser"].parse_file.return_value = file_result
        
        # Mock graph store stats to 0 (initial)
        comps["graph_store"].get_stats.return_value = {"node_count": 0}
        
        await sandbox.index(incremental=True)
        
        # Should call build_from_index initially because graph is empty
        builder_mock.build_from_index.assert_called_once()
        builder_mock.update_file.assert_not_called()
        
        # Reset mocks
        builder_mock.reset_mock()
        
        # 2. Incremental Update
        # Mock graph store stats to > 0 (graph exists)
        comps["graph_store"].get_stats.return_value = {"node_count": 10}
        
        # Mock changed files
        comps["meta_store"].get_changed_files.return_value = ["file2.py"]
        file_result2 = FileParseResult(file="file2.py", hash="def", language="python", symbols=[])
        comps["parser"].parse_file.return_value = file_result2
        
        await sandbox.index(incremental=True)
        
        # Should call update_file for the changed file
        builder_mock.update_file.assert_called_once()
        # Argument check: The file_result passed to update_file should be file_result2
        # However, MockSandbox.index iterates all_file_results.
        # all_file_results comes from parser.parse_file calls for changed files.
        # So it should be file_result2.
        
        # We can verify call args
        args, _ = builder_mock.update_file.call_args
        assert args[0].file == "file2.py"
        
        # Should NOT call build_from_index
        builder_mock.build_from_index.assert_not_called()

    @pytest.mark.asyncio
    async def test_full_rebuild_trigger(self, mock_sandbox_components, tmp_path):
        """Verify that full indexing triggers build_from_index even if graph exists."""
        comps = mock_sandbox_components
        builder_mock = comps["builder_cls"].return_value
        
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "file1.py").write_text("content")
        
        sandbox = MockSandbox(str(workspace), config=SandboxConfig(enable_graph=True))
        
        # Mock setup similar to incremental case
        comps["graph_store"].get_stats.return_value = {"node_count": 10}
        comps["meta_store"].get_changed_files.return_value = ["file1.py"]
        
        # Mock parser result
        file_result = FileParseResult(file="file1.py", hash="abc", language="python", symbols=[])
        comps["parser"].parse_file.return_value = file_result
        
        # Call index with incremental=False
        await sandbox.index(incremental=False)
        
        # Should call build_from_index
        builder_mock.build_from_index.assert_called_once()
        builder_mock.update_file.assert_not_called()
