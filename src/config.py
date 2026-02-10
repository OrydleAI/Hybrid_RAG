"""Centralized configuration for Hybrid_RAG."""

import os
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class LSPConfig:
    """LSP client settings."""
    enabled: bool = True
    timeout_seconds: int = 30
    cache_ttl_minutes: int = 10
    fallback_to_tree_sitter: bool = True

@dataclass
class CircuitBreakerConfig:
    """Circuit breaker tuning."""
    failure_threshold: int = 5
    recovery_timeout_seconds: int = 60
    success_threshold: int = 2

@dataclass
class RetrievalConfig:
    """Retrieval weights and behavior."""
    top_k: int = 10
    vector_weight: float = 0.4
    graph_weight: float = 0.3
    keyword_weight: float = 0.3
    degrade_on_errors: bool = True

@dataclass
class ObservabilityConfig:
    """Tracing, metrics, LangSmith."""
    jaeger_enabled: bool = os.getenv("JAEGER_ENABLED", "false").lower() == "true"
    jaeger_host: str = os.getenv("JAEGER_HOST", "localhost")
    jaeger_port: int = int(os.getenv("JAEGER_PORT", "6831"))
    
    langsmith_enabled: bool = os.getenv("LANGSMITH_ENABLED", "true").lower() == "true"
    langsmith_api_key: Optional[str] = os.getenv("LANGSMITH_API_KEY")
    
    metrics_enabled: bool = True
    prometheus_port: int = int(os.getenv("PROMETHEUS_PORT", "8000"))

@dataclass
class Config:
    """Global configuration."""
    lsp: LSPConfig = field(default_factory=LSPConfig)
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    
    @classmethod
    def from_env(cls) -> 'Config':
        """Load from environment variables."""
        return cls(
            lsp=LSPConfig(
                enabled=os.getenv("LSP_ENABLED", "true").lower() == "true",
                timeout_seconds=int(os.getenv("LSP_TIMEOUT", "30")),
            ),
            retrieval=RetrievalConfig(
                top_k=int(os.getenv("RETRIEVAL_TOP_K", "10")),
                vector_weight=float(os.getenv("VECTOR_WEIGHT", "0.4")),
                graph_weight=float(os.getenv("GRAPH_WEIGHT", "0.3")),
                keyword_weight=float(os.getenv("KEYWORD_WEIGHT", "0.3")),
            ),
        )

_config: Optional[Config] = None

def get_config() -> Config:
    """Get global config singleton."""
    global _config
    if not _config:
        _config = Config.from_env()
    return _config