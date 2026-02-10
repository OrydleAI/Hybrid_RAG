"""LangSmith integration for LLM observability."""

import os
from typing import Optional, Dict, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

try:
    from langsmith import Client
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    Client = None  # type: ignore

class LangSmithTracer:
    """Track LLM calls in LangSmith dashboard."""
    
    def __init__(self, api_key: Optional[str] = None, project_name: str = "Hybrid_RAG"):
        self.project_name = project_name
        self.enabled = False
        self.client = None
        
        if not LANGSMITH_AVAILABLE:
            logger.warning("langsmith package not installed, LangSmith disabled")
            return
        
        api_key = api_key or os.getenv("LANGSMITH_API_KEY")
        if not api_key:
            logger.warning("LANGSMITH_API_KEY not set, LangSmith disabled")
            return
        
        try:
            self.client = Client(api_key=api_key)
            self.enabled = True
            logger.info(f"✓ LangSmith initialized for '{project_name}'")
        except Exception as e:
            logger.error(f"Failed to init LangSmith: {e}")
    
    def trace_llm_call(
        self,
        model: str,
        prompt: str,
        response: str,
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        trace_id: str,
        error: Optional[str] = None,
    ):
        """Log LLM call: model, latency, tokens, cost, errors."""
        if not self.enabled or not self.client:
            return
        
        try:
            run = self.client.create_run(
                name=f"llm_{model.split('/')[-1]}",
                run_type="llm",
                inputs={
                    'model': model,
                    'prompt': prompt[:500],
                    'trace_id': trace_id,
                },
                project_name=self.project_name,
            )
            
            self.client.update_run(
                run.id if run else "",
                outputs={
                    'response': response[:500],
                    'latency_ms': latency_ms,
                    'tokens_in': input_tokens,
                    'tokens_out': output_tokens,
                    'cost_usd': cost_usd,
                } if not error else None,
                error=error,
                end_time=datetime.utcnow(),
            )
            
            if error:
                logger.warning(f"LangSmith logged: {model} ({latency_ms:.0f}ms, ${cost_usd:.4f})")
            else:
                logger.info(f"LangSmith logged: {model} ({latency_ms:.0f}ms, ${cost_usd:.4f})")
        
        except Exception as e:
            logger.error(f"LangSmith log failed: {e}")

def get_langsmith_tracer(api_key: Optional[str] = None) -> LangSmithTracer:
    return LangSmithTracer(api_key=api_key)