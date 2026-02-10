"""Input validation and security checks for Hybrid RAG."""

from pathlib import Path
from typing import Optional
from pydantic import BaseModel, field_validator
import re


class SafePath(BaseModel):
    """Validates file paths to prevent directory traversal attacks."""
    
    workspace_root: str
    user_path: str
    
    @field_validator('user_path')
    @classmethod
    def validate_within_workspace(cls, user_path: str, info) -> str:
        """Ensure user_path stays within workspace_root."""
        workspace = Path(info.data.get('workspace_root', ''))
        requested = workspace / user_path
        
        try:
            requested_resolved = requested.resolve()
            workspace_resolved = workspace.resolve()
            requested_resolved.relative_to(workspace_resolved)
        except ValueError:
            raise ValueError(f"Path traversal attempt detected: {user_path}")
        
        return str(requested_resolved)
    
    @classmethod
    def validate_and_resolve(cls, workspace_root: str, user_path: str) -> Path:
        """Validate path and return as Path object."""
        safe_path_obj = cls(workspace_root=workspace_root, user_path=user_path)
        return Path(safe_path_obj.user_path)


class SearchQuery(BaseModel):
    """Validates search queries to prevent injection attacks."""
    
    query: str
    max_results: int = 10
    
    @field_validator('query')
    @classmethod
    def validate_query(cls, query: str) -> str:
        """Block injection patterns in queries."""
        dangerous_patterns = [
            r'\$\{.*?\}',      # ${...} template injection
            r'\{\{.*?\}\}',     # {{...}} template injection
            r'<script',         # XSS patterns
            r'javascript:',     # XSS javascript protocol
            r'on\w+\s*=',       # Event handlers
        ]
        
        for pattern in dangerous_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                raise ValueError(f"Dangerous pattern detected in query: {pattern}")
        
        return query.strip()


def validate_symbol_id(symbol_id: str) -> str:
    """Validate symbol identifier format to prevent injection."""
    if not re.match(r'^[a-zA-Z0-9_/.:]+$', symbol_id):
        raise ValueError(f"Invalid symbol ID format: {symbol_id}")
    return symbol_id
