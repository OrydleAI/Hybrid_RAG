"""Input validation and path safety for Hybrid_RAG."""

from pathlib import Path
from typing import Optional
from pydantic import BaseModel, validator
import logging

logger = logging.getLogger(__name__)

class PathValidationError(ValueError):
    """Raised when path validation fails - escape attempt detected."""
    pass

class QueryValidationError(ValueError):
    """Raised when query fails validation - injection pattern detected."""
    pass

class SafePath:
    """Validate filesystem paths are within workspace boundary."""
    
    @staticmethod
    def validate_within_workspace(workspace_root: str, user_path: str) -> Path:
        """
        Prevent path traversal by ensuring user_path stays in workspace.
        raises PathValidationError if escape attempt detected.
        """
        workspace_root = Path(workspace_root).resolve()
        requested = (workspace_root / user_path).resolve()
        
        # Critical check: requested must be within workspace
        try:
            requested.relative_to(workspace_root)
        except ValueError:
            logger.warning(f"SECURITY: Path traversal attempt: {user_path}")
            raise PathValidationError(f"Path '{user_path}' escapes workspace")
        
        return requested

class SearchQuery(BaseModel):
    """Validate search query against injection patterns."""
    
    text: str
    max_length: int = 500
    
    @validator('text')
    def check_length(cls, v):
        if len(v) > 500:
            raise ValueError("Query exceeds 500 chars")
        return v.strip()
    
    @validator('text')
    def block_injections(cls, v):
        """Block template/XSS injection patterns."""
        dangerous = ['${', '{{', '<%', '</script>', 'javascript:', 'onerror=']
        for pattern in dangerous:
            if pattern.lower() in v.lower():
                raise ValueError(f"Blocked pattern: {pattern}")
        return v

def validate_symbol_id(symbol_id: str) -> str:
    """Validate symbol name - only alphanumeric + safe chars."""
    if len(symbol_id) > 256:
        raise ValueError("Symbol ID too long")
    if not all(c.isalnum() or c in '._/@-' for c in symbol_id):
        raise ValueError(f"Invalid chars in symbol: {symbol_id}")
    return symbol_id