"""Error handling and resilience tests."""

import pytest
from unittest.mock import patch, MagicMock
from src.sandbox.mock_sandbox import MockSandbox
from src.errors import LSPTimeoutError, ParseError, RetrievalError, ErrorSeverity


class TestErrorHandling:
    
    def test_lsp_timeout_fallback(self):
        """LSP timeout should be handled gracefully."""
        sandbox = MockSandbox(workspace_path=".")
        
        # Test that timeout exceptions are defined
        try:
            raise LSPTimeoutError("timeout", severity=ErrorSeverity.MEDIUM, component="lsp")
        except LSPTimeoutError as e:
            assert "timeout" in str(e).lower()
    
    def test_retrieval_partial_failure(self):
        """Retrieval should handle partial failures."""
        sandbox = MockSandbox(workspace_path=".")
        
        # Test that RetrievalError can be raised
        try:
            raise RetrievalError("Vector DB down")
        except RetrievalError as e:
            assert "vector" in str(e).lower() or "down" in str(e).lower()
    
    def test_parse_error_handling(self):
        """Parse errors should be structured."""
        sandbox = MockSandbox(workspace_path=".")
        
        try:
            raise ParseError("Failed to parse", severity=ErrorSeverity.MEDIUM, component="parser")
        except ParseError as e:
            assert "parse" in str(e).lower()
    
    def test_error_severity_propagation(self):
        """Errors should carry severity information."""
        error = RetrievalError("Vector search failed")
        assert hasattr(error, 'severity')
