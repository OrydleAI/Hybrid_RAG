import time
import hashlib
import logging
from typing import Optional, Dict, Any, List, Tuple, TypeVar, Generic
from dataclasses import dataclass, field
from collections import OrderedDict
from threading import Lock

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    total_sets: int = 0

    @property
    def hit_ratio(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "total_sets": self.total_sets,
            "hit_ratio": round(self.hit_ratio, 4),
        }


@dataclass
class CacheEntry:
    value: Any
    created_at: float = field(default_factory=time.time)
    ttl_sec: Optional[float] = None

    @property
    def is_expired(self) -> bool:
        if self.ttl_sec is None:
            return False
        return (time.time() - self.created_at) > self.ttl_sec


class LRUCache:
    def __init__(self, max_size: int = 1000, default_ttl_sec: Optional[float] = None, name: str = "default"):
        self.max_size = max_size
        self.default_ttl_sec = default_ttl_sec
        self.name = name
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._stats = CacheStats()
        self._lock = Lock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                self._stats.misses += 1
                return None
            if entry.is_expired:
                del self._cache[key]
                self._stats.misses += 1
                return None
            self._cache.move_to_end(key)
            self._stats.hits += 1
            return entry.value

    def set(self, key: str, value: Any, ttl_sec: Optional[float] = None):
        with self._lock:
            if key in self._cache:
                del self._cache[key]
            elif len(self._cache) >= self.max_size:
                self._cache.popitem(last=False)
                self._stats.evictions += 1
            self._cache[key] = CacheEntry(
                value=value,
                ttl_sec=ttl_sec or self.default_ttl_sec
            )
            self._stats.total_sets += 1

    def delete(self, key: str) -> bool:
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False

    def clear(self):
        with self._lock:
            self._cache.clear()

    @property
    def stats(self) -> CacheStats:
        return self._stats

    @property
    def size(self) -> int:
        return len(self._cache)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "size": self.size,
            "max_size": self.max_size,
            "stats": self._stats.to_dict(),
        }


def _make_cache_key(*parts: Any) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


class EmbeddingCache(LRUCache):
    def __init__(self, max_size: int = 5000, ttl_sec: float = 3600.0):
        super().__init__(max_size=max_size, default_ttl_sec=ttl_sec, name="embedding")

    def get_embedding(self, text: str, model: str = "default") -> Optional[List[float]]:
        key = _make_cache_key("embed", model, text)
        return self.get(key)

    def set_embedding(self, text: str, embedding: List[float], model: str = "default"):
        key = _make_cache_key("embed", model, text)
        self.set(key, embedding)


class CommunityCache(LRUCache):
    def __init__(self, max_size: int = 500, ttl_sec: float = 7200.0):
        super().__init__(max_size=max_size, default_ttl_sec=ttl_sec, name="community")

    def get_summary(self, community_id: str) -> Optional[str]:
        return self.get(f"summary:{community_id}")

    def set_summary(self, community_id: str, summary: str):
        self.set(f"summary:{community_id}", summary)

    def get_members(self, community_id: str) -> Optional[List[str]]:
        return self.get(f"members:{community_id}")

    def set_members(self, community_id: str, members: List[str]):
        self.set(f"members:{community_id}", members)


class EntityExpansionCache(LRUCache):
    def __init__(self, max_size: int = 2000, ttl_sec: float = 1800.0):
        super().__init__(max_size=max_size, default_ttl_sec=ttl_sec, name="entity_expansion")

    def get_expansion(self, entity_id: str, depth: int = 1) -> Optional[List[str]]:
        key = _make_cache_key("expand", entity_id, depth)
        return self.get(key)

    def set_expansion(self, entity_id: str, related_ids: List[str], depth: int = 1):
        key = _make_cache_key("expand", entity_id, depth)
        self.set(key, related_ids)


class RetrievalPlanCache(LRUCache):
    def __init__(self, max_size: int = 500, ttl_sec: float = 900.0):
        super().__init__(max_size=max_size, default_ttl_sec=ttl_sec, name="retrieval_plan")

    def get_plan(self, query_hash: str, intent: str) -> Optional[Dict[str, Any]]:
        key = _make_cache_key("plan", query_hash, intent)
        return self.get(key)

    def set_plan(self, query_hash: str, intent: str, plan: Dict[str, Any]):
        key = _make_cache_key("plan", query_hash, intent)
        self.set(key, plan)


class GraphTraversalCache(LRUCache):
    def __init__(self, max_size: int = 3000, ttl_sec: float = 1800.0):
        super().__init__(max_size=max_size, default_ttl_sec=ttl_sec, name="graph_traversal")

    def get_traversal(self, start_node: str, edge_types: Tuple[str, ...], depth: int) -> Optional[List[str]]:
        key = _make_cache_key("traverse", start_node, edge_types, depth)
        return self.get(key)

    def set_traversal(self, start_node: str, edge_types: Tuple[str, ...], depth: int, result_ids: List[str]):
        key = _make_cache_key("traverse", start_node, edge_types, depth)
        self.set(key, result_ids)


class CacheManager:
    def __init__(self):
        self.embedding = EmbeddingCache()
        self.community = CommunityCache()
        self.entity_expansion = EntityExpansionCache()
        self.retrieval_plan = RetrievalPlanCache()
        self.graph_traversal = GraphTraversalCache()
        self.llm_response = LRUCache(max_size=200, default_ttl_sec=3600.0, name="llm_response")

    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        return {
            "embedding": self.embedding.to_dict(),
            "community": self.community.to_dict(),
            "entity_expansion": self.entity_expansion.to_dict(),
            "retrieval_plan": self.retrieval_plan.to_dict(),
            "graph_traversal": self.graph_traversal.to_dict(),
            "llm_response": self.llm_response.to_dict(),
        }

    def clear_all(self):
        self.embedding.clear()
        self.community.clear()
        self.entity_expansion.clear()
        self.retrieval_plan.clear()
        self.graph_traversal.clear()
        self.llm_response.clear()
