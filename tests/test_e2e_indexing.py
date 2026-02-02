"""
End-to-end testing for the full indexing pipeline.
Verified the flow: Parse -> Chunk -> Embed -> Store.
"""
import pytest
import asyncio
import os
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.sandbox.mock_sandbox import create_mock_sandbox, SandboxConfig
from src.embeddings.embedding_generator import EmbeddingProvider
from src.storage.vector_store import SearchResult


# Test repository paths
TEST_REPOS_DIR = Path(__file__).parent / "test_repos"
SAMPLE_PY_DIR = TEST_REPOS_DIR / "sample_python"


class TestEndToEndIndexing:
    """E2E test cases for the indexing pipeline."""
    
    @pytest.fixture
    def workspace(self, tmp_path):
        """Create a temporary workspace by copying the sample repo."""
        ws_path = tmp_path / "sample_repo"
        shutil.copytree(SAMPLE_PY_DIR, ws_path)
        return str(ws_path)
    
    @pytest.fixture
    def config(self, tmp_path):
        """Create sandbox configuration with mock provider and temp storage."""
        return SandboxConfig(
            languages=["python"],
            use_real_lsp=False,
            embedding_provider=EmbeddingProvider.MOCK,
            storage_dir=str(tmp_path / ".orydle")
        )
    
    @pytest.mark.asyncio
    async def test_full_pipeline_indexing(self, workspace, config):
        """Test the full indexing pipeline (first run)."""
        sandbox = await create_mock_sandbox(workspace, config)
        await sandbox.vector_store.initialize()
        
        # Run index
        result = await sandbox.index()
        
        # Check results
        assert result.file_count >= 1
        assert result.symbol_count > 0
        
        # Check storage
        count = await sandbox.vector_store.count()
        assert count > 0
        
        # Check metadata
        state = await sandbox.metadata_store.get_index_state(workspace)
        assert state is not None
        assert state.total_files >= 1
        
        await sandbox.shutdown()
        
    @pytest.mark.asyncio
    async def test_incremental_indexing_no_changes(self, workspace, config):
        """Test that incremental indexing skips unchanged files."""
        sandbox = await create_mock_sandbox(workspace, config)
        await sandbox.vector_store.initialize()
        
        # First index
        await sandbox.index()
        initial_count = await sandbox.vector_store.count()
        
        # Second index (no changes)
        result = await sandbox.index(incremental=True)
        
        # Should have 0 processed files in the second run
        assert result.file_count == 0
        
        # Vector store count should remain the same
        assert await sandbox.vector_store.count() == initial_count
        
        await sandbox.shutdown()
        
    @pytest.mark.asyncio
    async def test_incremental_indexing_with_changes(self, workspace, config):
        """Test that incremental indexing picks up changed files."""
        sandbox = await create_mock_sandbox(workspace, config)
        await sandbox.vector_store.initialize()
        
        # First index
        await sandbox.index()
        initial_count = await sandbox.vector_store.count()
        
        # Modify a file - add a substantial function (not trivial pass)
        main_py = os.path.join(workspace, "main.py")
        with open(main_py, "a") as f:
            f.write('''

def process_user_data(user_id: str, data: dict) -> dict:
    """
    Process user data and return transformed result.
    
    This function validates input, transforms the data,
    and returns the processed result.
    """
    if not user_id or not data:
        raise ValueError("Invalid input")
    
    result = {
        "user_id": user_id,
        "processed": True,
        "items": []
    }
    
    for key, value in data.items():
        result["items"].append({
            "key": key,
            "value": str(value),
            "length": len(str(value))
        })
    
    return result
''')
            
        # Second index (with changes)
        result = await sandbox.index(incremental=True)
        
        # Should have processed 1 file
        assert result.file_count == 1
        
        # Vector store count should increase (new function adds a chunk)
        assert await sandbox.vector_store.count() > initial_count
        
        await sandbox.shutdown()

    @pytest.mark.asyncio
    async def test_search_integration(self, workspace, config):
        """Test search functionality after indexing."""
        sandbox = await create_mock_sandbox(workspace, config)
        await sandbox.vector_store.initialize()
        await sandbox.index()
        
        # Re-initialize vector store since it's in-memory in mock configuration
        # but the test above logic might have reset it. Actually, the sandbox.initialize
        # creates a fresh vector store each time in __init__.
        
        # Search for something that should be in main.py (e.g., validate_email)
        # We need an embedding for the query. Since we're using MOCK provider,
        # we can get one from the generator.
        query_text = "how do I validate an email?"
        query_embedding_result = await sandbox.embed_gen.embed_single(query_text)
        
        results = await sandbox.vector_store.search(query_embedding_result.embedding, limit=5)
        
        assert len(results) > 0
        # The top result's metadata should contain file info
        assert "file" in results[0].metadata
        
        await sandbox.shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
