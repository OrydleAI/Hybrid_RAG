"""Structured exception hierarchy for Hybrid RAG."""

from enum import Enum
from typing import Optional


class ErrorSeverity(Enum):
    """Severity levels for error recovery decisions."""
    CRITICAL = "critical"      # Unrecoverable, abort operation
    HIGH = "high"              # Retry or fallback required
    MEDIUM = "medium"          # Degraded, try alternative
    LOW = "low"                # Warning, can continue


class HybridRAGError(Exception):
    """Base exception for Hybrid RAG system."""
    
    severity: ErrorSeverity = ErrorSeverity.MEDIUM
    component: Optional[str] = None
    retryable: bool = False
    
    def __init__(self, message: str, severity: ErrorSeverity = ErrorSeverity.MEDIUM, 
                 component: Optional[str] = None, retryable: bool = False):
        super().__init__(message)
        self.severity = severity
        self.component = component
        self.retryable = retryable


# Security Errors
class SecurityError(HybridRAGError):
    """Security violation detected."""
    severity = ErrorSeverity.CRITICAL


class PathTraversalError(SecurityError):
    """Path traversal attack attempted."""
    pass


class InjectionError(SecurityError):
    """Injection attack pattern detected."""
    pass


# Retrieval Errors
class RetrievalError(HybridRAGError):
    """Retrieval operation failed."""
    severity = ErrorSeverity.HIGH
    retryable = True


class RetrievalDegradedError(HybridRAGError):
    """Retrieval returned partial results."""
    severity = ErrorSeverity.MEDIUM


class VectorSearchError(RetrievalError):
    """Vector search backend failed."""
    component = "vector_store"


class GraphSearchError(RetrievalError):
    """Graph search failed."""
    component = "graph_store"


# LSP Errors
class LSPError(HybridRAGError):
    """Language Server Protocol error."""
    severity = ErrorSeverity.MEDIUM
    component = "lsp"


class LSPTimeoutError(LSPError):
    """LSP request timed out."""
    severity = ErrorSeverity.MEDIUM
    retryable = True


class LSPUnavailableError(LSPError):
    """LSP server unavailable."""
    severity = ErrorSeverity.MEDIUM
    retryable = False


class LSPParseError(LSPError):
    """Failed to parse LSP response."""
    severity = ErrorSeverity.MEDIUM


# Parsing Errors
class ParseError(HybridRAGError):
    """Code parsing failed."""
    severity = ErrorSeverity.MEDIUM
    component = "parser"


class ParseTimeoutError(ParseError):
    """Parsing operation timed out."""
    severity = ErrorSeverity.MEDIUM
    retryable = True


class TreeSitterError(ParseError):
    """Tree-sitter parsing failed."""
    pass


# Graph Errors
class GraphError(HybridRAGError):
    """Graph operation failed."""
    severity = ErrorSeverity.HIGH
    component = "graph"


class GraphCorruptionError(GraphError):
    """Graph data is corrupted."""
    severity = ErrorSeverity.CRITICAL
    retryable = False


# Embedding Errors
class EmbeddingError(HybridRAGError):
    """Embedding generation failed."""
    severity = ErrorSeverity.HIGH
    component = "embeddings"
    retryable = True


# LLM Errors
class LLMError(HybridRAGError):
    """LLM operation failed."""
    severity = ErrorSeverity.HIGH
    retryable = True


class LLMTimeoutError(LLMError):
    """LLM request timed out."""
    retryable = True


class LLMRateLimitError(LLMError):
    """LLM rate limit exceeded."""
    severity = ErrorSeverity.MEDIUM
    retryable = True


# Storage Errors
class StorageError(HybridRAGError):
    """Storage operation failed."""
    severity = ErrorSeverity.HIGH
    component = "storage"


class IndexError(StorageError):
    """Indexing operation failed."""
    pass


# Sandbox Errors
class SandboxError(HybridRAGError):
    """Sandbox operation failed."""
    severity = ErrorSeverity.CRITICAL
    component = "sandbox"


class FileAccessError(SandboxError):
    """File access denied or not found."""
    retryable = False


class ExecutionError(SandboxError):
    """Code execution failed."""
    retryable = False
