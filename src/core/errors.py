from enum import Enum
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime


class ErrorSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class ErrorContext:
    component: str
    operation: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    trace_id: Optional[str] = None
    repo_id: Optional[str] = None
    file_path: Optional[str] = None


class HybridRAGError(Exception):
    def __init__(
        self,
        message: str,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        context: Optional[ErrorContext] = None,
        cause: Optional[Exception] = None
    ):
        super().__init__(message)
        self.severity = severity
        self.context = context
        self.cause = cause
        self.timestamp = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "error_type": self.__class__.__name__,
            "message": str(self),
            "severity": self.severity.value,
            "timestamp": self.timestamp.isoformat(),
        }
        if self.context:
            result["context"] = {
                "component": self.context.component,
                "operation": self.context.operation,
                "trace_id": self.context.trace_id,
                "repo_id": self.context.repo_id,
                "file_path": self.context.file_path,
                "metadata": self.context.metadata,
            }
        if self.cause:
            result["cause"] = str(self.cause)
        return result


class ParseError(HybridRAGError):
    def __init__(self, message: str, file_path: Optional[str] = None, line: Optional[int] = None, **kwargs):
        context = ErrorContext(
            component="parser",
            operation="parse",
            file_path=file_path,
            metadata={"line": line} if line else {}
        )
        super().__init__(message, context=context, **kwargs)
        self.file_path = file_path
        self.line = line


class LSPTimeoutError(HybridRAGError):
    def __init__(self, message: str, language: Optional[str] = None, timeout_sec: Optional[float] = None, **kwargs):
        context = ErrorContext(
            component="lsp",
            operation="request",
            metadata={"language": language, "timeout_sec": timeout_sec}
        )
        super().__init__(message, severity=ErrorSeverity.HIGH, context=context, **kwargs)
        self.language = language
        self.timeout_sec = timeout_sec


class GraphCorruptionError(HybridRAGError):
    def __init__(self, message: str, node_id: Optional[str] = None, edge_id: Optional[str] = None, **kwargs):
        context = ErrorContext(
            component="graph",
            operation="integrity_check",
            metadata={"node_id": node_id, "edge_id": edge_id}
        )
        super().__init__(message, severity=ErrorSeverity.CRITICAL, context=context, **kwargs)
        self.node_id = node_id
        self.edge_id = edge_id


class EmbeddingError(HybridRAGError):
    def __init__(self, message: str, chunk_id: Optional[str] = None, provider: Optional[str] = None, **kwargs):
        context = ErrorContext(
            component="embedding",
            operation="embed",
            metadata={"chunk_id": chunk_id, "provider": provider}
        )
        super().__init__(message, context=context, **kwargs)
        self.chunk_id = chunk_id
        self.provider = provider


class VectorStoreError(HybridRAGError):
    def __init__(self, message: str, store_type: Optional[str] = None, operation: Optional[str] = None, **kwargs):
        context = ErrorContext(
            component="vector_store",
            operation=operation or "unknown",
            metadata={"store_type": store_type}
        )
        super().__init__(message, context=context, **kwargs)
        self.store_type = store_type


class LLMError(HybridRAGError):
    def __init__(self, message: str, provider: Optional[str] = None, model: Optional[str] = None, tokens_used: int = 0, **kwargs):
        context = ErrorContext(
            component="llm",
            operation="generate",
            metadata={"provider": provider, "model": model, "tokens_used": tokens_used}
        )
        super().__init__(message, context=context, **kwargs)
        self.provider = provider
        self.model = model
        self.tokens_used = tokens_used


class CircuitOpenError(HybridRAGError):
    def __init__(self, service_name: str, failure_count: int = 0, recovery_at: Optional[datetime] = None, **kwargs):
        context = ErrorContext(
            component="circuit_breaker",
            operation=service_name,
            metadata={"failure_count": failure_count, "recovery_at": recovery_at.isoformat() if recovery_at else None}
        )
        super().__init__(
            f"Circuit open for {service_name}: {failure_count} consecutive failures",
            severity=ErrorSeverity.HIGH,
            context=context,
            **kwargs
        )
        self.service_name = service_name
        self.failure_count = failure_count
        self.recovery_at = recovery_at


class SecurityError(HybridRAGError):
    def __init__(self, message: str, violation_type: Optional[str] = None, **kwargs):
        context = ErrorContext(
            component="security",
            operation="validate",
            metadata={"violation_type": violation_type}
        )
        super().__init__(message, severity=ErrorSeverity.CRITICAL, context=context, **kwargs)
        self.violation_type = violation_type
