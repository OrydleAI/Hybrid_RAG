"""
Tests for storage layer.
"""
import pytest
import asyncio
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.storage.vector_store import (
    InMemoryVectorStore, 
    VectorStoreConfig, 
    SearchResult,
    create_vector_store,
    VectorStoreProvider
)
from src.storage.metadata_store import (
    InMemoryMetadataStore,
    FileBasedMetadataStore,
    FileMetadata,
    IndexState
)
from src.models.symbols import Chunk
from src.embeddings.embedding_generator import EmbeddingResult


class TestInMemoryVectorStore:
    """Tests for InMemoryVectorStore."""
    
    @pytest.fixture
    def store(self) -> InMemoryVectorStore:
        return InMemoryVectorStore(VectorStoreConfig(dimensions=4))
    
    @pytest.fixture
    def sample_data(self):
        """Create sample chunks and embeddings."""
        chunks = [
            Chunk(id="chunk1", code="def hello(): pass", metadata={"type": "function", "file": "test.py"}),
            Chunk(id="chunk2", code="def world(): pass", metadata={"type": "function", "file": "test.py"}),
            Chunk(id="chunk3", code="class MyClass: pass", metadata={"type": "class", "file": "other.py"}),
        ]
        embeddings = [
            EmbeddingResult(chunk_id="chunk1", embedding=[1.0, 0.0, 0.0, 0.0], model="mock", dimensions=4, token_count=10),
            EmbeddingResult(chunk_id="chunk2", embedding=[0.9, 0.1, 0.0, 0.0], model="mock", dimensions=4, token_count=10),
            EmbeddingResult(chunk_id="chunk3", embedding=[0.0, 0.0, 1.0, 0.0], model="mock", dimensions=4, token_count=10),
        ]
        return chunks, embeddings
    
    @pytest.mark.asyncio
    async def test_store_embeddings(self, store: InMemoryVectorStore, sample_data):
        """Test storing embeddings."""
        chunks, embeddings = sample_data
        
        await store.initialize()
        stored = await store.store_embeddings(chunks, embeddings)
        
        assert stored == 3
        assert await store.count() == 3
    
    @pytest.mark.asyncio
    async def test_search(self, store: InMemoryVectorStore, sample_data):
        """Test vector search."""
        chunks, embeddings = sample_data
        
        await store.initialize()
        await store.store_embeddings(chunks, embeddings)
        
        # Search with a vector similar to chunk1
        query = [0.95, 0.05, 0.0, 0.0]
        results = await store.search(query, limit=2)
        
        assert len(results) >= 1
        assert results[0].chunk_id in ["chunk1", "chunk2"]  # Most similar
    
    @pytest.mark.asyncio
    async def test_search_with_filters(self, store: InMemoryVectorStore, sample_data):
        """Test search with metadata filters."""
        chunks, embeddings = sample_data
        
        await store.initialize()
        await store.store_embeddings(chunks, embeddings)
        
        # Search only in other.py
        query = [0.0, 0.0, 0.9, 0.1]
        results = await store.search(query, filters={"file": "other.py"})
        
        assert len(results) >= 1
        assert results[0].chunk_id == "chunk3"
    
    @pytest.mark.asyncio
    async def test_delete(self, store: InMemoryVectorStore, sample_data):
        """Test deleting embeddings."""
        chunks, embeddings = sample_data
        
        await store.initialize()
        await store.store_embeddings(chunks, embeddings)
        
        deleted = await store.delete(["chunk1", "chunk2"])
        
        assert deleted == 2
        assert await store.count() == 1
    
    @pytest.mark.asyncio
    async def test_get_by_ids(self, store: InMemoryVectorStore, sample_data):
        """Test getting embeddings by IDs."""
        chunks, embeddings = sample_data
        
        await store.initialize()
        await store.store_embeddings(chunks, embeddings)
        
        results = await store.get_by_ids(["chunk1", "chunk3"])
        
        assert len(results) == 2
        ids = [r[0] for r in results]
        assert "chunk1" in ids
        assert "chunk3" in ids


class TestInMemoryMetadataStore:
    """Tests for InMemoryMetadataStore."""
    
    @pytest.fixture
    def store(self) -> InMemoryMetadataStore:
        return InMemoryMetadataStore()
    
    @pytest.mark.asyncio
    async def test_file_metadata(self, store: InMemoryMetadataStore):
        """Test storing and retrieving file metadata."""
        metadata = FileMetadata(
            file_path="test.py",
            file_hash="abc123",
            language="python",
            symbol_count=5,
            import_count=2,
            export_count=1,
            chunk_count=3
        )
        
        await store.set_file_metadata("/workspace", metadata)
        
        result = await store.get_file_metadata("/workspace", "test.py")
        assert result is not None
        assert result.file_hash == "abc123"
        assert result.symbol_count == 5
    
    @pytest.mark.asyncio
    async def test_file_hash(self, store: InMemoryMetadataStore):
        """Test getting file hash."""
        metadata = FileMetadata(
            file_path="test.py",
            file_hash="hash123",
            language="python",
            symbol_count=1,
            import_count=0,
            export_count=0,
            chunk_count=1
        )
        
        await store.set_file_metadata("/workspace", metadata)
        
        hash_result = await store.get_file_hash("/workspace", "test.py")
        assert hash_result == "hash123"
    
    @pytest.mark.asyncio
    async def test_changed_files(self, store: InMemoryMetadataStore):
        """Test detecting changed files."""
        # Store initial metadata
        for i in range(3):
            await store.set_file_metadata("/workspace", FileMetadata(
                file_path=f"file{i}.py",
                file_hash=f"hash{i}",
                language="python",
                symbol_count=1,
                import_count=0,
                export_count=0,
                chunk_count=1
            ))
        
        # Check for changes
        current_hashes = {
            "file0.py": "hash0",      # Unchanged
            "file1.py": "newhash",    # Changed
            "file3.py": "hash3",      # New file
        }
        
        changed = await store.get_changed_files("/workspace", current_hashes)
        
        assert "file1.py" in changed
        assert "file3.py" in changed
        assert "file0.py" not in changed
    
    @pytest.mark.asyncio
    async def test_index_state(self, store: InMemoryMetadataStore):
        """Test saving and loading index state."""
        state = IndexState(
            sandbox_id="sandbox123",
            workspace_path="/workspace",
            total_files=10,
            total_symbols=100,
            total_chunks=50,
            embedding_model="voyage-code-2",
            file_states={"test.py": "hash123"}
        )
        
        await store.save_index_state(state)
        
        result = await store.get_index_state("/workspace")
        assert result is not None
        assert result.total_files == 10
        assert result.embedding_model == "voyage-code-2"
    
    @pytest.mark.asyncio
    async def test_delete_file_metadata(self, store: InMemoryMetadataStore):
        """Test deleting file metadata."""
        await store.set_file_metadata("/workspace", FileMetadata(
            file_path="test.py",
            file_hash="hash",
            language="python",
            symbol_count=1,
            import_count=0,
            export_count=0,
            chunk_count=1
        ))
        
        await store.delete_file_metadata("/workspace", "test.py")
        
        result = await store.get_file_metadata("/workspace", "test.py")
        assert result is None


class TestFileBasedMetadataStore:
    """Tests for FileBasedMetadataStore."""
    
    @pytest.fixture
    def store(self, tmp_path) -> FileBasedMetadataStore:
        return FileBasedMetadataStore(str(tmp_path / ".orydle"))
    
    @pytest.mark.asyncio
    async def test_persistence(self, store: FileBasedMetadataStore):
        """Test that metadata is persisted to disk."""
        metadata = FileMetadata(
            file_path="test.py",
            file_hash="persistent_hash",
            language="python",
            symbol_count=5,
            import_count=2,
            export_count=1,
            chunk_count=3
        )
        
        await store.set_file_metadata("/workspace", metadata)
        
        # Create new store instance to test persistence
        store2 = FileBasedMetadataStore(store.storage_dir)
        
        result = await store2.get_file_metadata("/workspace", "test.py")
        assert result is not None
        assert result.file_hash == "persistent_hash"


class TestVectorStoreFactory:
    """Tests for vector store factory."""
    
    def test_create_in_memory(self):
        """Test creating in-memory store."""
        config = VectorStoreConfig(provider=VectorStoreProvider.IN_MEMORY)
        store = create_vector_store(config)
        
        assert isinstance(store, InMemoryVectorStore)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
