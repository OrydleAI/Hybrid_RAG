"""
Integration tests for the mock sandbox.
Tests the full indexing pipeline.
"""
import os
import pytest
import asyncio
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.sandbox.mock_sandbox import MockSandbox, SandboxConfig, create_mock_sandbox
from src.models.symbols import SymbolType


# Test repository paths
TEST_REPOS_DIR = Path(__file__).parent / "test_repos"
SAMPLE_TS_DIR = TEST_REPOS_DIR / "sample_typescript"
SAMPLE_PY_DIR = TEST_REPOS_DIR / "sample_python"


class TestMockSandbox:
    """Test cases for MockSandbox."""
    
    @pytest.fixture
    def config(self) -> SandboxConfig:
        """Create test configuration."""
        return SandboxConfig(
            languages=["python", "typescript"],
            use_real_lsp=False  # Use mock LSP for tests
        )
    
    @pytest.mark.asyncio
    async def test_sandbox_creation(self, config: SandboxConfig):
        """Test sandbox can be created and initialized."""
        if not SAMPLE_PY_DIR.exists():
            pytest.skip("Sample Python directory not found")
        
        sandbox = await create_mock_sandbox(str(SAMPLE_PY_DIR), config)
        
        assert sandbox.id is not None
        assert sandbox.status == "running"
        assert sandbox.workspace_path == str(SAMPLE_PY_DIR.absolute())
        
        await sandbox.shutdown()
        assert sandbox.status == "stopped"
    
    @pytest.mark.asyncio
    async def test_parse_repository(self, config: SandboxConfig):
        """Test parsing all files in repository."""
        if not SAMPLE_PY_DIR.exists():
            pytest.skip("Sample Python directory not found")
        
        sandbox = await create_mock_sandbox(str(SAMPLE_PY_DIR), config)
        
        results = await sandbox.parse_repository()
        
        # Should have parsed at least one file
        assert len(results) >= 1
        
        # All should be Python
        for result in results:
            assert result.language == "python"
        
        await sandbox.shutdown()
    
    @pytest.mark.asyncio
    async def test_full_index(self, config: SandboxConfig):
        """Test full indexing pipeline."""
        if not SAMPLE_PY_DIR.exists():
            pytest.skip("Sample Python directory not found")
        
        sandbox = await create_mock_sandbox(str(SAMPLE_PY_DIR), config)
        
        result = await sandbox.index()
        
        # Check index result
        assert result.file_count >= 1
        assert result.symbol_count > 0
        assert result.duration_ms > 0
        assert result.success
        
        # Check sandbox state
        assert sandbox.status == "indexed"
        assert sandbox.index_result is not None
        
        await sandbox.shutdown()
    
    @pytest.mark.asyncio
    async def test_index_typescript(self, config: SandboxConfig):
        """Test indexing TypeScript repository."""
        if not SAMPLE_TS_DIR.exists():
            pytest.skip("Sample TypeScript directory not found")
        
        sandbox = await create_mock_sandbox(str(SAMPLE_TS_DIR), config)
        
        result = await sandbox.index()
        
        # Should have parsed TypeScript files
        assert result.file_count >= 1
        
        # Should have found symbols
        ts_files = [f for f in result.files if f.language == "typescript"]
        assert len(ts_files) >= 1
        
        # Check for expected symbols
        all_symbols = []
        for file in result.files:
            all_symbols.extend(file.symbols)
        
        symbol_names = [s.name for s in all_symbols]
        assert len(symbol_names) > 0
        
        await sandbox.shutdown()
    
    @pytest.mark.asyncio
    async def test_read_file(self, config: SandboxConfig):
        """Test reading file from sandbox."""
        if not SAMPLE_PY_DIR.exists():
            pytest.skip("Sample Python directory not found")
        
        sandbox = await create_mock_sandbox(str(SAMPLE_PY_DIR), config)
        
        content = await sandbox.read_file("main.py")
        
        assert content is not None
        assert len(content) > 0
        assert "def" in content or "class" in content
        
        await sandbox.shutdown()
    
    @pytest.mark.asyncio
    async def test_sandbox_stats(self, config: SandboxConfig):
        """Test getting sandbox statistics."""
        if not SAMPLE_PY_DIR.exists():
            pytest.skip("Sample Python directory not found")
        
        sandbox = await create_mock_sandbox(str(SAMPLE_PY_DIR), config)
        await sandbox.index()
        
        stats = sandbox.get_stats()
        
        assert "id" in stats
        assert "status" in stats
        assert "index" in stats
        assert stats["index"]["file_count"] >= 1
        assert stats["index"]["symbol_count"] > 0
        
        await sandbox.shutdown()
    
    @pytest.mark.asyncio
    async def test_symbol_enrichment(self, config: SandboxConfig):
        """Test symbol enrichment with mock LSP."""
        if not SAMPLE_PY_DIR.exists():
            pytest.skip("Sample Python directory not found")
        
        sandbox = await create_mock_sandbox(str(SAMPLE_PY_DIR), config)
        result = await sandbox.index()
        
        # Get all symbols
        all_symbols = []
        for file in result.files:
            all_symbols.extend(file.symbols)
        
        if not all_symbols:
            await sandbox.shutdown()
            pytest.skip("No symbols found")
        
        # Enrich first few symbols
        enrichments = await sandbox.enrich_symbols(all_symbols[:3])
        
        # Should have enrichments
        assert len(enrichments) > 0
        
        for enrichment in enrichments:
            assert enrichment.symbol_id is not None
        
        await sandbox.shutdown()


class TestSandboxConfig:
    """Test SandboxConfig."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = SandboxConfig()
        
        assert "python" in config.languages
        assert "typescript" in config.languages
        assert config.use_real_lsp == False
        assert "node_modules" in config.exclude_patterns
        assert ".git" in config.exclude_patterns
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = SandboxConfig(
            languages=["python"],
            use_real_lsp=True,
            exclude_patterns=["venv"]
        )
        
        assert config.languages == ["python"]
        assert config.use_real_lsp == True
        assert config.exclude_patterns == ["venv"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
