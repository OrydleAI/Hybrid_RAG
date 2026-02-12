import time
import uuid
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

logger = logging.getLogger(__name__)


class SpanKind(str, Enum):
    RETRIEVAL = "retrieval"
    EMBEDDING = "embedding"
    LLM = "llm"
    GRAPH = "graph"
    VECTOR = "vector"
    PARSING = "parsing"
    CACHE = "cache"
    SECURITY = "security"
    INTERNAL = "internal"


@dataclass
class Span:
    name: str
    kind: SpanKind
    trace_id: str
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    parent_span_id: Optional[str] = None
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    status: str = "ok"

    def finish(self, error: Optional[str] = None):
        self.end_time = time.time()
        self.duration_ms = (self.end_time - self.start_time) * 1000
        if error:
            self.error = error
            self.status = "error"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "metadata": self.metadata,
            "error": self.error,
            "status": self.status,
        }


@dataclass
class TraceContext:
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    query: str = ""
    repo_id: Optional[str] = None
    start_time: float = field(default_factory=time.time)
    spans: List[Span] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def create_span(self, name: str, kind: SpanKind, parent_span_id: Optional[str] = None) -> Span:
        span = Span(
            name=name,
            kind=kind,
            trace_id=self.trace_id,
            parent_span_id=parent_span_id
        )
        self.spans.append(span)
        return span

    def total_duration_ms(self) -> float:
        if not self.spans:
            return 0.0
        return (time.time() - self.start_time) * 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "query": self.query,
            "repo_id": self.repo_id,
            "total_duration_ms": self.total_duration_ms(),
            "span_count": len(self.spans),
            "spans": [s.to_dict() for s in self.spans],
            "metadata": self.metadata,
        }


class QueryTracer:
    def __init__(self):
        self._active_traces: Dict[str, TraceContext] = {}
        self._completed_traces: List[Dict[str, Any]] = []
        self._max_stored = 1000

    def start_trace(self, query: str, repo_id: Optional[str] = None) -> TraceContext:
        ctx = TraceContext(query=query, repo_id=repo_id)
        self._active_traces[ctx.trace_id] = ctx
        return ctx

    def finish_trace(self, trace_id: str) -> Optional[Dict[str, Any]]:
        ctx = self._active_traces.pop(trace_id, None)
        if not ctx:
            return None
        result = ctx.to_dict()
        self._completed_traces.append(result)
        if len(self._completed_traces) > self._max_stored:
            self._completed_traces = self._completed_traces[-self._max_stored:]
        return result

    def get_trace(self, trace_id: str) -> Optional[TraceContext]:
        return self._active_traces.get(trace_id)

    def get_recent_traces(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self._completed_traces[-limit:]


class MetricsCollector:
    def __init__(self):
        self._counters: Dict[str, int] = defaultdict(int)
        self._histograms: Dict[str, List[float]] = defaultdict(list)
        self._gauges: Dict[str, float] = {}
        self._max_histogram_size = 10000

    def increment(self, name: str, value: int = 1):
        self._counters[name] += value

    def record(self, name: str, value: float):
        hist = self._histograms[name]
        hist.append(value)
        if len(hist) > self._max_histogram_size:
            self._histograms[name] = hist[-self._max_histogram_size:]

    def set_gauge(self, name: str, value: float):
        self._gauges[name] = value

    def get_counter(self, name: str) -> int:
        return self._counters.get(name, 0)

    def get_histogram_stats(self, name: str) -> Dict[str, float]:
        values = self._histograms.get(name, [])
        if not values:
            return {"count": 0, "min": 0, "max": 0, "mean": 0, "p50": 0, "p95": 0, "p99": 0}
        sorted_vals = sorted(values)
        n = len(sorted_vals)
        return {
            "count": n,
            "min": sorted_vals[0],
            "max": sorted_vals[-1],
            "mean": sum(sorted_vals) / n,
            "p50": sorted_vals[n // 2],
            "p95": sorted_vals[int(n * 0.95)],
            "p99": sorted_vals[int(n * 0.99)],
        }

    def get_all_metrics(self) -> Dict[str, Any]:
        return {
            "counters": dict(self._counters),
            "histograms": {k: self.get_histogram_stats(k) for k in self._histograms},
            "gauges": dict(self._gauges),
        }

    def reset(self):
        self._counters.clear()
        self._histograms.clear()
        self._gauges.clear()


class DiagnosticsStore:
    def __init__(self, max_entries: int = 500):
        self._entries: List[Dict[str, Any]] = []
        self._max_entries = max_entries

    def store(self, trace: Dict[str, Any], query_result: Optional[Dict[str, Any]] = None):
        entry = {
            "trace": trace,
            "result_summary": query_result,
            "stored_at": time.time(),
        }
        self._entries.append(entry)
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries:]

    def get_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self._entries[-limit:]

    def get_slow_queries(self, threshold_ms: float = 1000.0, limit: int = 20) -> List[Dict[str, Any]]:
        slow = [
            e for e in self._entries
            if e.get("trace", {}).get("total_duration_ms", 0) > threshold_ms
        ]
        return slow[-limit:]

    def get_error_queries(self, limit: int = 20) -> List[Dict[str, Any]]:
        errors = [
            e for e in self._entries
            if any(s.get("status") == "error" for s in e.get("trace", {}).get("spans", []))
        ]
        return errors[-limit:]

    def clear(self):
        self._entries.clear()
