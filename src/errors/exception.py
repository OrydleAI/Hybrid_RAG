"""Structured error types for Hybrid_RAG."""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from enum import Enum

class ErrorSeverity(Enum):
    """Severity guides recovery decision."""
    CRITICAL = "critical"  # System integrity compromised
    HIGH = "high"          # Request fails but can try fallback
    MEDIUM = "medium"      # Fallback available, degraded ok
    LOW = "low"            # Non-critical, can ignore

@dataclass
class HybridRAGError(Exception):
    """Base error with recovery metadata."""
    message: str
    severity: ErrorSeverity
    component: str  # e.g., "lsp_client", "vector_search"
    context: Dict[str, Any] = field(default_factory=dict)
    original_error: Optional[Exception] = None
    
    def __str__(self):
        return f"[{self.component}] {self.message} ({self.severity.value})"

# PARSING
@dataclass
class ParseError(HybridRAGError):
    component: str = "tree_sitter"
    severity: ErrorSeverity = ErrorSeverity.MEDIUM

@dataclass
class ParseTimeoutError(ParseError):
    severity: ErrorSeverity = ErrorSeverity.MEDIUM

# LSP
@dataclass
class LSPError(HybridRAGError):
    component: str = "lsp_client"
    severity: ErrorSeverity = ErrorSeverity.MEDIUM

@dataclass
class LSPTimeoutError(LSPError):
    severity: ErrorSeverity = ErrorSeverity.MEDIUM

@dataclass
class LSPUnavailableError(LSPError):
    severity: ErrorSeverity = ErrorSeverity.HIGH

# GRAPH
@dataclass
class GraphError(HybridRAGError):
    component: str = "graph"
    severity: ErrorSeverity = ErrorSeverity.HIGH

@dataclass
class GraphCorruptionError(GraphError):
    severity: ErrorSeverity = ErrorSeverity.CRITICAL

# EMBEDDING
@dataclass
class EmbeddingError(HybridRAGError):
    component: str = "embeddings"
    severity: ErrorSeverity = ErrorSeverity.MEDIUM

# RETRIEVAL
@dataclass
class RetrievalError(HybridRAGError):
    component: str = "retriever"
    severity: ErrorSeverity = ErrorSeverity.HIGH

@dataclass
class RetrievalDegradedError(RetrievalError):
    severity: ErrorSeverity = ErrorSeverity.LOW