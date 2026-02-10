"""Security validation tests."""

import pytest
from pathlib import Path
from src.security.validators import SafePath, SearchQuery


class TestSecurity:
    
    def test_path_traversal_blocked(self):
        """Path traversal attacks must be blocked."""
        with pytest.raises(ValueError) as exc_info:
            SafePath(
                workspace_root="/home/user/project",
                user_path="../../../../etc/passwd"
            )
        assert "traversal" in str(exc_info.value).lower()
    
    def test_path_within_workspace_allowed(self):
        """Valid paths within workspace should pass."""
        safe = SafePath(
            workspace_root="/home/user/project",
            user_path="src/main.py"
        )
        assert safe.workspace_root == "/home/user/project"
    
    def test_query_injection_template_blocked(self):
        """Template injection patterns must be blocked."""
        with pytest.raises(ValueError) as exc_info:
            SearchQuery(query="find ${process.env.PASSWORD}")
        assert "dangerous" in str(exc_info.value).lower() or "pattern" in str(exc_info.value).lower()
    
    def test_query_injection_xss_blocked(self):
        """XSS patterns must be blocked."""
        with pytest.raises(ValueError):
            SearchQuery(query="test</script><img src=x>")
    
    def test_query_injection_javascript_blocked(self):
        """JavaScript protocol must be blocked."""
        with pytest.raises(ValueError):
            SearchQuery(query="test javascript:alert('xss')")
    
    def test_valid_query_allowed(self):
        """Valid queries should pass."""
        query = SearchQuery(query="find main function")
        assert query.query == "find main function"
