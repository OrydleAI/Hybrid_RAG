"""OpenTelemetry tracing with structlog."""

import logging
import uuid
from typing import Optional, Dict, Any
from dataclasses import dataclass
from datetime import datetime
import structlog
from opentelemetry import trace, metrics

@dataclass
class RequestContext:
    """Trace context for single request - propagates through all logs."""
    trace_id: Optional[str] = None
    user_id: Optional[str] = None
    start_time: Optional[datetime] = None
    
    def __post_init__(self):
        if not self.trace_id:
            self.trace_id = str(uuid.uuid4())[:8]
        if not self.start_time:
            self.start_time = datetime.utcnow()
    
    @property
    def duration_ms(self) -> float:
        if self.start_time:
            return (datetime.utcnow() - self.start_time).total_seconds() * 1000
        return 0.0

class TracingLogger:
    """Logger that adds trace_id to every log."""
    
    def __init__(self, name: str):
        self.logger = structlog.get_logger(name)
        self.tracer = trace.get_tracer(name)
    
    def log_with_context(
        self,
        level: str,
        message: str,
        context: Optional[RequestContext] = None,
        **kw
    ):
        """Log with trace context."""
        if not context:
            context = RequestContext()
        
        data = {
            'message': message,
            'trace_id': context.trace_id,
            'duration_ms': context.duration_ms,
            **kw,
        }
        getattr(self.logger, level)(**data)
    
    def span(self, name: str, context: Optional[RequestContext] = None):
        """Create traced operation."""
        if not context:
            context = RequestContext()
        return self.tracer.start_as_current_span(f"{name} [{context.trace_id}]")

def init_tracing():
    """Initialize structlog for JSON output."""
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

def get_tracing_logger(name: str) -> TracingLogger:
    """Get logger for module."""
    return TracingLogger(name)