"""Circuit breaker pattern for resilience."""

from enum import Enum
from typing import Callable, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
import asyncio
import functools
import time

logger = logging.getLogger(__name__)

class CircuitState(Enum):
    CLOSED = "closed"          # Normal operation
    OPEN = "open"              # Failing, reject calls
    HALF_OPEN = "half_open"    # Testing recovery

@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 5       # Open after 5 failures
    recovery_timeout: int = 60       # Wait 60s before testing recovery
    success_threshold: int = 2       # 2 successes = close circuit

class CircuitBreaker:
    """Prevents cascading failures by failing fast."""
    
    def __init__(self, name: str, config: CircuitBreakerConfig = None):
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
    
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute func through circuit breaker."""
        if self.state == CircuitState.OPEN:
            if self._should_attempt_recovery():
                self.state = CircuitState.HALF_OPEN
                self.success_count = 0
                logger.info(f"[{self.name}] Circuit HALF_OPEN, testing recovery")
            else:
                raise Exception(f"Circuit breaker OPEN: {self.name}")
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise
    
    def _on_success(self):
        self.failure_count = 0
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.config.success_threshold:
                self.state = CircuitState.CLOSED
                logger.info(f"[{self.name}] Circuit CLOSED (recovered)")
    
    def _on_failure(self):
        self.failure_count += 1
        self.last_failure_time = datetime.now()
        if self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.OPEN
            logger.error(f"[{self.name}] Circuit OPEN (recovery failed)")
        elif self.failure_count >= self.config.failure_threshold:
            self.state = CircuitState.OPEN
            logger.error(f"[{self.name}] Circuit OPEN ({self.failure_count} failures)")
    
    def _should_attempt_recovery(self) -> bool:
        if not self.last_failure_time:
            return True
        elapsed = (datetime.now() - self.last_failure_time).total_seconds()
        return elapsed >= self.config.recovery_timeout

def retry_with_backoff(max_retries: int = 3, initial_delay: float = 0.5, backoff_factor: float = 2.0):
    """Decorator: retry with exponential backoff."""
    def decorator(func):
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            delay = initial_delay
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    if attempt == max_retries:
                        break
                    logger.warning(f"Attempt {attempt+1} failed, retrying in {delay:.1f}s")
                    await asyncio.sleep(delay)
                    delay *= backoff_factor
            raise last_error
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            delay = initial_delay
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    if attempt == max_retries:
                        break
                    logger.warning(f"Attempt {attempt+1} failed, retrying in {delay:.1f}s")
                    time.sleep(delay)
                    delay *= backoff_factor
            raise last_error
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    return decorator