import logging
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class EmbeddingStrategy(str, Enum):
    CODE = "code"
    NATURAL_LANGUAGE = "natural_language"
    GRAPH_CONTEXT = "graph_context"
    COMMUNITY_SUMMARY = "community_summary"


@dataclass
class EmbeddingRequest:
    text: str
    strategy: EmbeddingStrategy
    chunk_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiEmbeddingResult:
    chunk_id: str
    embeddings: Dict[EmbeddingStrategy, List[float]] = field(default_factory=dict)
    primary_strategy: EmbeddingStrategy = EmbeddingStrategy.CODE
    metadata: Dict[str, Any] = field(default_factory=dict)


class MultiEmbeddingRouter:
    def __init__(self, embedding_generator=None):
        self._generator = embedding_generator
        self._strategy_weights = {
            EmbeddingStrategy.CODE: 1.0,
            EmbeddingStrategy.NATURAL_LANGUAGE: 0.8,
            EmbeddingStrategy.GRAPH_CONTEXT: 0.6,
            EmbeddingStrategy.COMMUNITY_SUMMARY: 0.5,
        }

    def classify_chunk(self, chunk_type: str, metadata: Optional[Dict[str, Any]] = None) -> EmbeddingStrategy:
        metadata = metadata or {}

        if chunk_type in ("community_summary", "community"):
            return EmbeddingStrategy.COMMUNITY_SUMMARY
        if chunk_type in ("docstring", "comment", "readme", "documentation"):
            return EmbeddingStrategy.NATURAL_LANGUAGE
        if metadata.get("has_graph_context") or metadata.get("neighbor_count", 0) > 0:
            return EmbeddingStrategy.GRAPH_CONTEXT
        return EmbeddingStrategy.CODE

    def prepare_text(self, text: str, strategy: EmbeddingStrategy, context: Optional[Dict[str, Any]] = None) -> str:
        context = context or {}

        if strategy == EmbeddingStrategy.CODE:
            return self._prepare_code_text(text, context)
        elif strategy == EmbeddingStrategy.NATURAL_LANGUAGE:
            return self._prepare_nl_text(text, context)
        elif strategy == EmbeddingStrategy.GRAPH_CONTEXT:
            return self._prepare_graph_text(text, context)
        elif strategy == EmbeddingStrategy.COMMUNITY_SUMMARY:
            return self._prepare_community_text(text, context)
        return text

    def _prepare_code_text(self, text: str, context: Dict[str, Any]) -> str:
        parts = []
        if context.get("file_path"):
            parts.append(f"File: {context['file_path']}")
        if context.get("symbol_name"):
            parts.append(f"Symbol: {context['symbol_name']}")
        if context.get("symbol_type"):
            parts.append(f"Type: {context['symbol_type']}")
        parts.append(text)
        return "\n".join(parts)

    def _prepare_nl_text(self, text: str, context: Dict[str, Any]) -> str:
        parts = []
        if context.get("symbol_name"):
            parts.append(f"Documentation for {context['symbol_name']}:")
        parts.append(text)
        return "\n".join(parts)

    def _prepare_graph_text(self, text: str, context: Dict[str, Any]) -> str:
        parts = [text]
        neighbors = context.get("neighbors", [])
        if neighbors:
            parts.append("Related symbols: " + ", ".join(neighbors[:10]))
        calls = context.get("calls", [])
        if calls:
            parts.append("Calls: " + ", ".join(calls[:10]))
        called_by = context.get("called_by", [])
        if called_by:
            parts.append("Called by: " + ", ".join(called_by[:10]))
        return "\n".join(parts)

    def _prepare_community_text(self, text: str, context: Dict[str, Any]) -> str:
        parts = []
        if context.get("community_id"):
            parts.append(f"Community {context['community_id']}:")
        if context.get("member_count"):
            parts.append(f"Members: {context['member_count']}")
        parts.append(text)
        return "\n".join(parts)

    async def embed(self, request: EmbeddingRequest) -> Optional[List[float]]:
        if not self._generator:
            return None
        prepared = self.prepare_text(request.text, request.strategy, request.metadata)
        try:
            result = await self._generator.embed_single(prepared)
            return result.embedding if result else None
        except Exception as e:
            logger.warning(f"Embedding failed for strategy {request.strategy}: {e}")
            return None

    async def embed_multi(self, text: str, strategies: List[EmbeddingStrategy],
                          context: Optional[Dict[str, Any]] = None) -> MultiEmbeddingResult:
        result = MultiEmbeddingResult(
            chunk_id=context.get("chunk_id", "") if context else "",
            primary_strategy=strategies[0] if strategies else EmbeddingStrategy.CODE,
        )
        for strategy in strategies:
            request = EmbeddingRequest(
                text=text,
                strategy=strategy,
                metadata=context or {}
            )
            embedding = await self.embed(request)
            if embedding:
                result.embeddings[strategy] = embedding
        return result

    def get_search_strategy(self, query: str) -> EmbeddingStrategy:
        query_lower = query.lower()
        nl_indicators = [
            "how", "why", "what", "explain", "describe", "overview",
            "architecture", "design", "purpose", "documentation"
        ]
        if any(indicator in query_lower for indicator in nl_indicators):
            return EmbeddingStrategy.NATURAL_LANGUAGE

        community_indicators = [
            "module", "component", "system", "subsystem", "layer",
            "package", "group", "cluster"
        ]
        if any(indicator in query_lower for indicator in community_indicators):
            return EmbeddingStrategy.COMMUNITY_SUMMARY

        return EmbeddingStrategy.CODE

    def get_strategy_weight(self, strategy: EmbeddingStrategy) -> float:
        return self._strategy_weights.get(strategy, 1.0)
