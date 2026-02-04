"""
Tests for embedding generation module.
"""
import pytest
import asyncio
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.embeddings.chunker import FunctionLevelChunker, ChunkingConfig, FileChunker
from src.embeddings.embedding_generator import (
    EmbeddingGenerator, 
    EmbeddingConfig, 
    EmbeddingProvider,
    EmbeddingCache
)
from src.models.symbols import Symbol, SymbolType, Range, Position, Chunk, FileParseResult


# Test data
SAMPLE_PYTHON_CODE = '''
def hello_world():
    """Say hello to the world."""
    print("Hello, World!")

class Calculator:
    """A simple calculator class."""
    
    def add(self, a: int, b: int) -> int:
        """Add two numbers."""
        return a + b
    
    def multiply(self, a: int, b: int) -> int:
        """Multiply two numbers."""
        return a * b
'''

SAMPLE_TS_CODE = '''
export function useAuth() {
    const user = getCurrentUser();
    return { user };
}

export class AuthService {
    async login(email: string, password: string): Promise<User> {
        // Login logic
        return { id: "1", email };
    }
}
'''


class TestFunctionLevelChunker:
    """Tests for FunctionLevelChunker."""
    
    @pytest.fixture
    def chunker(self) -> FunctionLevelChunker:
        return FunctionLevelChunker(ChunkingConfig())
    
    def create_symbol(
        self, 
        name: str, 
        symbol_type: SymbolType,
        start_line: int = 1,
        end_line: int = 5,
        file: str = "test.py"
    ) -> Symbol:
        """Helper to create test symbols."""
        return Symbol(
            id=f"{file}:{start_line}:{name}",
            name=name,
            type=symbol_type,
            scope="export",
            range=Range(
                start=Position(line=start_line, column=0),
                end=Position(line=end_line, column=0)
            ),
            file=file,
            docstring=f"Docstring for {name}"
        )
    
    def test_chunk_symbols_basic(self, chunker: FunctionLevelChunker, tmp_path):
        """Test basic symbol chunking."""
        # Create test file
        test_file = tmp_path / "test.py"
        test_file.write_text(SAMPLE_PYTHON_CODE)
        
        symbols = [
            self.create_symbol("hello_world", SymbolType.FUNCTION, 2, 4, str(test_file)),
            self.create_symbol("Calculator", SymbolType.CLASS, 6, 15, str(test_file)),
        ]
        
        # Provide file contents
        chunks = chunker.chunk_symbols(
            symbols, 
            file_contents={str(test_file): SAMPLE_PYTHON_CODE}
        )
        
        assert len(chunks) == 2
        assert all(isinstance(c, Chunk) for c in chunks)
    
    def test_chunk_metadata(self, chunker: FunctionLevelChunker, tmp_path):
        """Test that chunk metadata is correct."""
        test_file = tmp_path / "test.py"
        test_file.write_text(SAMPLE_PYTHON_CODE)
        
        symbol = self.create_symbol("hello_world", SymbolType.FUNCTION, 2, 4, str(test_file))
        chunks = chunker.chunk_symbols(
            [symbol],
            file_contents={str(test_file): SAMPLE_PYTHON_CODE}
        )
        
        assert len(chunks) == 1
        chunk = chunks[0]
        
        assert chunk.metadata["name"] == "hello_world"
        assert chunk.metadata["type"] == "function"
        assert "file" in chunk.metadata
    
    def test_skip_import_symbols(self, chunker: FunctionLevelChunker, tmp_path):
        """Test that import symbols are skipped."""
        test_file = tmp_path / "test.py"
        test_file.write_text("import os\nimport sys")
        
        symbols = [
            self.create_symbol("os", SymbolType.IMPORT, 1, 1, str(test_file)),
            self.create_symbol("sys", SymbolType.IMPORT, 2, 2, str(test_file)),
        ]
        
        chunks = chunker.chunk_symbols(
            symbols,
            file_contents={str(test_file): "import os\nimport sys"}
        )
        
        assert len(chunks) == 0
    
    def test_large_symbol_splitting(self, chunker: FunctionLevelChunker, tmp_path):
        """Test that large symbols are split into chunks."""
        # Create a large function with many lines
        large_code = "def large_function():\n" + "\n".join([f"    line_{i} = {i}" for i in range(600)])
        
        test_file = tmp_path / "large.py"
        test_file.write_text(large_code)
        
        # Create chunker with smaller max lines for testing
        small_chunker = FunctionLevelChunker(ChunkingConfig(max_chunk_lines=100, overlap_lines=10))
        
        symbol = self.create_symbol("large_function", SymbolType.FUNCTION, 1, 601, str(test_file))
        chunks = small_chunker.chunk_symbols(
            [symbol],
            file_contents={str(test_file): large_code}
        )
        
        # Should create multiple chunks
        assert len(chunks) > 1
        assert all(c.metadata.get("is_partial", False) for c in chunks)


class TestFileChunker:
    """Tests for FileChunker."""
    
    def test_small_file_single_chunk(self):
        """Test that small files become a single chunk."""
        chunker = FileChunker(max_chunk_size=4000)
        chunks = chunker.chunk_file("test.py", SAMPLE_PYTHON_CODE, "python")
        
        assert len(chunks) == 1
        assert chunks[0].metadata["type"] == "file"
    
    def test_large_file_multiple_chunks(self):
        """Test that large files are split."""
        chunker = FileChunker(max_chunk_size=100)
        large_content = "# comment\n" * 50
        
        chunks = chunker.chunk_file("test.py", large_content, "python")
        
        assert len(chunks) > 1


class TestEmbeddingCache:
    """Tests for EmbeddingCache."""
    
    def test_basic_cache(self):
        """Test basic cache operations."""
        cache = EmbeddingCache(max_size=100)
        
        embedding = [0.1, 0.2, 0.3]
        cache.set("chunk1", embedding)
        
        assert cache.get("chunk1") == embedding
        assert cache.size == 1
    
    def test_content_hash_deduplication(self):
        """Test deduplication via content hash."""
        cache = EmbeddingCache()
        
        content_hash = cache.compute_content_hash("some code")
        embedding = [0.1, 0.2, 0.3]
        
        cache.set("chunk1", embedding, content_hash)
        
        # Different chunk ID, same content hash
        result = cache.get("chunk2", content_hash)
        assert result == embedding
    
    def test_cache_eviction(self):
        """Test that old entries are evicted when full."""
        cache = EmbeddingCache(max_size=10)
        
        # Fill cache
        for i in range(15):
            cache.set(f"chunk{i}", [float(i)])
        
        # Should have evicted some entries
        assert cache.size <= 10
    
    def test_cache_clear(self):
        """Test cache clearing."""
        cache = EmbeddingCache()
        cache.set("chunk1", [0.1])
        cache.clear()
        
        assert cache.size == 0
        assert cache.get("chunk1") is None


class TestEmbeddingGenerator:
    """Tests for EmbeddingGenerator."""
    
    @pytest.fixture
    def generator(self) -> EmbeddingGenerator:
        """Create generator with mock provider."""
        config = EmbeddingConfig(
            provider=EmbeddingProvider.MOCK,
            dimensions=1024,
            cache_enabled=True
        )
        return EmbeddingGenerator(config)
    
    @pytest.mark.asyncio
    async def test_generate_embeddings(self, generator: EmbeddingGenerator):
        """Test basic embedding generation."""
        chunks = [
            Chunk(id="test1", code="def hello(): pass", metadata={}),
            Chunk(id="test2", code="def world(): pass", metadata={}),
        ]
        
        results = await generator.generate_embeddings(chunks)
        
        assert len(results) == 2
        assert all(r.embedding for r in results)
        assert all(len(r.embedding) == 1024 for r in results)
        assert all(r.error is None for r in results)
    
    @pytest.mark.asyncio
    async def test_caching(self, generator: EmbeddingGenerator):
        """Test that results are cached."""
        chunks = [Chunk(id="cache_test", code="def test(): pass", metadata={})]
        
        # First generation
        results1 = await generator.generate_embeddings(chunks)
        assert not results1[0].cached
        
        # Second generation should use cache
        results2 = await generator.generate_embeddings(chunks)
        assert results2[0].cached
        
        # Embeddings should be identical
        assert results1[0].embedding == results2[0].embedding
    
    @pytest.mark.asyncio
    async def test_embed_single(self, generator: EmbeddingGenerator):
        """Test single text embedding."""
        result = await generator.embed_single("def hello(): pass")
        
        assert result.embedding
        assert len(result.embedding) == 1024
    
    def test_stats(self, generator: EmbeddingGenerator):
        """Test getting generator stats."""
        stats = generator.get_stats()
        
        assert stats["provider"] == "mock"
        assert stats["dimensions"] == 1024
        assert stats["cache_enabled"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
