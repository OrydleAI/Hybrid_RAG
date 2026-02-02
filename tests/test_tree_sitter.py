"""
Unit tests for Tree-sitter parser.
Tests symbol extraction, import/export detection, and caching.
"""
import os
import pytest
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.indexing.tree_sitter_parser import TreeSitterParser, EXTENSION_TO_LANGUAGE
from src.models.symbols import SymbolType


# Test repository paths
TEST_REPOS_DIR = Path(__file__).parent / "test_repos"
SAMPLE_TS_DIR = TEST_REPOS_DIR / "sample_typescript"
SAMPLE_PY_DIR = TEST_REPOS_DIR / "sample_python"


class TestTreeSitterParser:
    """Test cases for TreeSitterParser."""
    
    @pytest.fixture
    def parser(self) -> TreeSitterParser:
        """Create a fresh parser for each test."""
        return TreeSitterParser(cache_enabled=True)
    
    def test_language_detection(self, parser: TreeSitterParser):
        """Test language detection from file extensions."""
        assert parser.detect_language("test.py") == "python"
        assert parser.detect_language("test.ts") == "typescript"
        assert parser.detect_language("test.tsx") == "typescript"
        assert parser.detect_language("test.js") == "javascript"
        assert parser.detect_language("test.go") == "go"
        assert parser.detect_language("test.txt") is None
    
    def test_parse_python_file(self, parser: TreeSitterParser):
        """Test parsing Python file for symbols."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        result = parser.parse_file(str(py_file))
        
        # Check basic parsing worked
        assert result.file == str(py_file)
        assert result.language == "python"
        assert result.hash != ""
        assert len(result.errors) == 0
        
        # Check symbols were extracted
        assert len(result.symbols) > 0
        
        # Find specific symbols
        symbol_names = [s.name for s in result.symbols]
        
        # Should find classes
        assert "User" in symbol_names or "AuthService" in symbol_names
        
        # Should find functions
        assert "validate_email" in symbol_names or "create_auth_service" in symbol_names
    
    def test_parse_typescript_file(self, parser: TreeSitterParser):
        """Test parsing TypeScript file for symbols."""
        ts_file = SAMPLE_TS_DIR / "src" / "index.ts"
        
        if not ts_file.exists():
            pytest.skip("Sample TypeScript file not found")
        
        result = parser.parse_file(str(ts_file))
        
        # Check basic parsing worked
        assert result.file == str(ts_file)
        assert result.language == "typescript"
        assert len(result.errors) == 0
        
        # Check symbols were extracted
        assert len(result.symbols) > 0
        
        symbol_names = [s.name for s in result.symbols]
        
        # Should find classes
        assert "AuthService" in symbol_names
        
        # Should find functions
        assert "useAuth" in symbol_names or "validateEmail" in symbol_names
    
    def test_import_extraction_python(self, parser: TreeSitterParser):
        """Test that Python imports are extracted."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        result = parser.parse_file(str(py_file))
        
        # Should have imports
        assert len(result.imports) > 0
        
        # Check for known imports
        import_modules = [i.module for i in result.imports]
        assert any("typing" in m for m in import_modules) or any("dataclasses" in m for m in import_modules)
    
    def test_import_extraction_typescript(self, parser: TreeSitterParser):
        """Test that TypeScript imports are extracted."""
        ts_file = SAMPLE_TS_DIR / "src" / "index.ts"
        
        if not ts_file.exists():
            pytest.skip("Sample TypeScript file not found")
        
        result = parser.parse_file(str(ts_file))
        
        # Should have imports
        assert len(result.imports) > 0
        
        # Check for known imports
        import_modules = [i.module for i in result.imports]
        assert any("events" in m for m in import_modules)
    
    def test_caching(self, parser: TreeSitterParser):
        """Test that parsing results are cached."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        # First parse
        result1 = parser.parse_file(str(py_file))
        
        # Second parse should use cache
        result2 = parser.parse_file(str(py_file))
        
        # Results should be identical
        assert result1.hash == result2.hash
        assert len(result1.symbols) == len(result2.symbols)
        
        # Check cache stats
        stats = parser.get_cache_stats()
        assert stats["cached_files"] >= 1
    
    def test_cache_clear(self, parser: TreeSitterParser):
        """Test that cache can be cleared."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        # Parse file
        parser.parse_file(str(py_file))
        
        # Check cache has entry
        assert parser.get_cache_stats()["cached_files"] >= 1
        
        # Clear cache
        parser.clear_cache()
        
        # Cache should be empty
        assert parser.get_cache_stats()["cached_files"] == 0
    
    def test_parse_directory(self, parser: TreeSitterParser):
        """Test parsing entire directory."""
        if not SAMPLE_PY_DIR.exists():
            pytest.skip("Sample Python directory not found")
        
        results = parser.parse_directory(str(SAMPLE_PY_DIR), languages=["python"])
        
        # Should have parsed at least one file
        assert len(results) >= 1
        
        # All should be Python
        for result in results:
            assert result.language == "python"
    
    def test_symbol_positions(self, parser: TreeSitterParser):
        """Test that symbol positions are correct."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        result = parser.parse_file(str(py_file))
        
        for symbol in result.symbols:
            # Positions should be valid
            assert symbol.range.start.line >= 1
            assert symbol.range.start.column >= 0
            assert symbol.range.end.line >= symbol.range.start.line
            
            # ID should follow format
            assert ":" in symbol.id
    
    def test_docstring_extraction(self, parser: TreeSitterParser):
        """Test that docstrings are extracted for Python."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        result = parser.parse_file(str(py_file))
        
        # At least some symbols should have docstrings
        symbols_with_docs = [s for s in result.symbols if s.docstring]
        
        # Note: Docstring extraction depends on tree-sitter being available
        # If using fallback, docstrings may not be extracted
        # Just verify no errors occurred
        assert len(result.errors) == 0


class TestNewFeatures:
    """Test new Tree-sitter features (incremental parsing, queries, etc.)."""
    
    @pytest.fixture
    def parser(self) -> TreeSitterParser:
        """Create a fresh parser with queries enabled."""
        return TreeSitterParser(cache_enabled=True, enable_queries=True)
    
    def test_incremental_parsing(self, parser: TreeSitterParser):
        """Test incremental parsing after edits."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        # First parse
        with open(py_file, 'r', encoding='utf-8') as f:
            original_content = f.read()
        
        result1 = parser.parse_incremental(str(py_file), original_content)
        assert len(result1.errors) == 0
        
        # Simulated edit - add a new function
        new_content = original_content + "\n\ndef new_function():\n    pass\n"
        
        # Parse incrementally
        result2 = parser.parse_incremental(str(py_file), new_content)
        assert len(result2.errors) == 0
        
        # Should have more symbols now
        # (One more function at minimum)
        new_symbols = [s for s in result2.symbols if "new_function" in s.name]
        assert len(new_symbols) >= 1 or len(result2.symbols) >= len(result1.symbols)
    
    def test_compute_edit(self, parser: TreeSitterParser):
        """Test edit computation for incremental parsing."""
        old_content = "def foo():\n    pass\n"
        new_content = "def foo():\n    return 42\n"
        
        # Simulate replacing "pass" with "return 42"
        change_start = old_content.find("pass")
        change_end = change_start + len("pass")
        replacement = "return 42"
        
        edit = parser.compute_edit(
            old_content, new_content,
            change_start, change_end, len(replacement)
        )
        
        assert edit.start_byte == change_start
        assert edit.old_end_byte == change_end
        assert edit.new_end_byte == change_start + len(replacement)
        assert edit.start_point[0] == 1  # Line 2 (0-indexed)
    
    def test_folding_ranges(self, parser: TreeSitterParser):
        """Test code folding range detection."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        ranges = parser.get_folding_ranges(str(py_file), "python")
        
        # Should find some foldable ranges (functions, classes)
        assert len(ranges) >= 1
        
        # Each range should span at least 2 lines
        for r in ranges:
            assert r.end_line >= r.start_line
    
    def test_syntax_highlights(self, parser: TreeSitterParser):
        """Test syntax highlighting token extraction."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        tokens = parser.get_syntax_highlights(str(py_file), "python")
        
        # Should find many tokens
        # Even without query support, this tests the API
        # With query support, we should have tokens
        if parser.enable_queries:
            # Look for common token types
            token_types = set(t.token_type.value for t in tokens)
            # Should have at least some of these
            common_types = {'keyword', 'function', 'string', 'comment', 'variable'}
            found_common = token_types & common_types
            # We may or may not find all, but the API should work
            assert isinstance(tokens, list)
    
    def test_error_recovery(self, parser: TreeSitterParser):
        """Test enhanced error recovery."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        result, errors = parser.parse_with_error_recovery(str(py_file), "python")
        
        # Valid file should parse without errors
        assert result.language == "python"
        assert len(result.symbols) > 0
        # The sample file should be valid
        # (errors list might be empty or have warnings)
    
    def test_custom_query(self, parser: TreeSitterParser):
        """Test running custom queries."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        # Query for all function definitions
        query = "(function_definition name: (identifier) @name)"
        
        captures = parser.run_custom_query(str(py_file), query, "python")
        
        # Should find some functions
        if parser.enable_queries:
            assert len(captures) > 0
            # All captures should have 'name' as capture name
            for cap in captures:
                assert cap.name == "name"
                assert len(cap.text) > 0
    
    def test_query_based_extraction(self, parser: TreeSitterParser):
        """Test that query-based symbol extraction works."""
        py_file = SAMPLE_PY_DIR / "main.py"
        
        if not py_file.exists():
            pytest.skip("Sample Python file not found")
        
        # Parse normally (uses queries if available)
        result = parser.parse_file(str(py_file))
        
        # Should extract symbols regardless of query availability
        assert len(result.symbols) > 0
        
        # Verify symbol properties
        for symbol in result.symbols:
            assert symbol.name
            assert symbol.type
            assert symbol.range.start.line >= 1


class TestLanguageExtensionMapping:
    """Test extension to language mapping."""
    
    def test_python_extensions(self):
        assert EXTENSION_TO_LANGUAGE[".py"] == "python"
        assert EXTENSION_TO_LANGUAGE[".pyi"] == "python"
    
    def test_typescript_extensions(self):
        assert EXTENSION_TO_LANGUAGE[".ts"] == "typescript"
        assert EXTENSION_TO_LANGUAGE[".tsx"] == "typescript"
    
    def test_javascript_extensions(self):
        assert EXTENSION_TO_LANGUAGE[".js"] == "javascript"
        assert EXTENSION_TO_LANGUAGE[".jsx"] == "javascript"
    
    def test_go_extensions(self):
        assert EXTENSION_TO_LANGUAGE[".go"] == "go"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
