"""Pipeline metrics collection."""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from datetime import datetime
import time

@dataclass
class PipelineMetrics:
    """Metrics for single request through retrieval pipeline."""
    
    trace_id: str
    query: str
    
    # Latencies (ms)
    parsing_latency: float = 0
    embedding_latency: float = 0
    vector_search_latency: float = 0
    graph_search_latency: float = 0
    keyword_search_latency: float = 0
    ranking_latency: float = 0
    llm_latency: float = 0
    
    # Retrieval results
    vector_results_count: int = 0
    graph_results_count: int = 0
    keyword_results_count: int = 0
    final_results_count: int = 0
    
    # Caching
    vector_cache_hit: bool = False
    embedding_cache_hit: bool = False
    query_cache_hit: bool = False
    
    # Tokens (LLM)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    
    # Errors
    errors: List[Dict] = field(default_factory=list)
    
    @property
    def total_latency_ms(self) -> float:
        return (self.parsing_latency + self.embedding_latency + 
                self.vector_search_latency + self.graph_search_latency + 
                self.keyword_search_latency + self.ranking_latency + self.llm_latency)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'trace_id': self.trace_id,
            'query': self.query,
            'latencies': {
                'parsing_ms': self.parsing_latency,
                'embedding_ms': self.embedding_latency,
                'vector_ms': self.vector_search_latency,
                'graph_ms': self.graph_search_latency,
                'keyword_ms': self.keyword_search_latency,
                'ranking_ms': self.ranking_latency,
                'llm_ms': self.llm_latency,
                'total_ms': self.total_latency_ms,
            },
            'results': {
                'vector': self.vector_results_count,
                'graph': self.graph_results_count,
                'keyword': self.keyword_results_count,
                'final': self.final_results_count,
            },
            'tokens': {
                'input': self.input_tokens,
                'output': self.output_tokens,
                'cost': self.cost_usd,
            },
            'errors': self.errors,
        }

class MetricsCollector:
    """Aggregate metrics across requests."""
    
    def __init__(self):
        self.requests: Dict[str, PipelineMetrics] = {}
        self.aggregates = {
            'total_requests': 0,
            'avg_latency_ms': 0,
            'p99_latency_ms': 0,
        }
    
    def start_trace(self, trace_id: str, query: str) -> PipelineMetrics:
        metrics = PipelineMetrics(trace_id=trace_id, query=query)
        self.requests[trace_id] = metrics
        return metrics
    
    def record_latency(self, trace_id: str, stage: str, latency_ms: float):
        if trace_id in self.requests:
            setattr(self.requests[trace_id], f'{stage}_latency', latency_ms)
    
    def finalize(self, trace_id: str) -> Optional[PipelineMetrics]:
        if trace_id not in self.requests:
            return None
        metrics = self.requests[trace_id]
        self.aggregates['total_requests'] += 1
        return metrics
    
    def get_summary(self) -> Dict:
        latencies = [m.total_latency_ms for m in self.requests.values() if m.total_latency_ms > 0]
        if latencies:
            latencies.sort()
            self.aggregates['avg_latency_ms'] = int(sum(latencies) / len(latencies))
            self.aggregates['p99_latency_ms'] = int(latencies[max(0, int(len(latencies) * 0.99))])
        return self.aggregates

_collector = MetricsCollector()

def get_metrics_collector() -> MetricsCollector:
    return _collector