"""
Multi-provider LLM client with async support, caching, and fallback logic.
Supports Anthropic/Claude (primary), OpenAI (fallback), and Google Gemini.

Integrated with the advanced contextual memory system for:
- Episodic memory (conversation history)
- Working memory (active context)
- Knowledge graph (learned concepts)
"""
import asyncio
import hashlib
import json
import os
import re
import time
import random
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple, Union, TYPE_CHECKING
from enum import Enum

# Import RetrievalResult from retriever
from src.graph.retriever import RetrievalResult

# Type hint for memory manager without circular import
if TYPE_CHECKING:
    from src.memory.manager import MemoryManager


class LLMProvider(str, Enum):
    """Supported LLM providers."""
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GEMINI = "gemini"
    MOCK = "mock"


@dataclass
class LLMConfig:
    """Configuration for LLM client."""
    # Provider priority (first available wins)
    provider_priority: List[LLMProvider] = field(default_factory=lambda: [
        LLMProvider.ANTHROPIC,
        LLMProvider.OPENAI,
        LLMProvider.GEMINI
    ])
    
    # Model defaults per provider
    default_models: Dict[str, str] = field(default_factory=lambda: {
        "anthropic": "claude-sonnet-4-20250514",
        "openai": "gpt-4o",
        "gemini": "gemini-2.0-flash"
    })
    
    # Token limits
    max_tokens: int = 1600
    max_context_tokens: int = 12000
    max_retrievals: int = 8
    
    # Reliability
    timeout_sec: int = 60
    max_retries: int = 3
    retry_base_delay: float = 1.0
    
    # Caching
    cache_enabled: bool = True
    cache_ttl_sec: int = 3600
    
    # Safety
    redact_secrets: bool = True
    secret_patterns: List[str] = field(default_factory=lambda: [
        r'["\']?[a-zA-Z_]*(?:api[_-]?key|secret|password|token|credential)["\']?\s*[:=]\s*["\'][^"\']{8,}["\']',
        r'(?:sk-|pk_|ghp_|gho_|ghu_|ghs_|ghr_)[a-zA-Z0-9]{20,}',
        r'(?:AKIA|ABIA|ACCA|ASIA)[A-Z0-9]{16}',
        r'eyJ[a-zA-Z0-9_-]*\.eyJ[a-zA-Z0-9_-]*\.[a-zA-Z0-9_-]*',
    ])


@dataclass
class LLMResponse:
    """Response from LLM generation."""
    answer: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cached: bool = False
    reasoning_trace: Optional[List[str]] = None
    used_retrievals: Optional[List[Dict[str, Any]]] = None


class LLMCache:
    """Simple in-memory cache for LLM responses."""
    
    def __init__(self, ttl_sec: int = 3600):
        self.cache: Dict[str, Tuple[LLMResponse, float]] = {}
        self.ttl_sec = ttl_sec
    
    def _make_key(self, query: str, retrieval_ids: List[str], model: str) -> str:
        """Create cache key from query + retrieval context + model."""
        sorted_ids = sorted(retrieval_ids)
        key_data = f"{query}|{','.join(sorted_ids)}|{model}"
        return hashlib.sha256(key_data.encode()).hexdigest()[:32]
    
    def get(self, query: str, retrieval_ids: List[str], model: str) -> Optional[LLMResponse]:
        """Get cached response if exists and not expired."""
        key = self._make_key(query, retrieval_ids, model)
        if key in self.cache:
            response, timestamp = self.cache[key]
            if time.time() - timestamp < self.ttl_sec:
                response.cached = True
                return response
            else:
                del self.cache[key]
        return None
    
    def set(self, query: str, retrieval_ids: List[str], model: str, response: LLMResponse):
        """Cache a response."""
        key = self._make_key(query, retrieval_ids, model)
        self.cache[key] = (response, time.time())
    
    def clear(self):
        """Clear all cached responses."""
        self.cache.clear()


class LLMClient:
    """
    Multi-provider async LLM client for code question answering.
    
    Supports:
    - Anthropic Claude (primary)
    - OpenAI GPT-4 (fallback)
    - Google Gemini (alternative)
    
    Features:
    - Automatic provider selection based on available API keys
    - Prompt assembly with retrieval context
    - Secret redaction in code snippets
    - Caching to avoid duplicate calls
    - Exponential backoff retries
    - Advanced contextual memory system integration:
      * Episodic memory for conversation history
      * Working memory for active context tracking
      * Knowledge graph for cross-session learning
    """
    
    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        cache_enabled: bool = True,
        memory_manager: Optional["MemoryManager"] = None
    ):
        """
        Initialize LLM client.
        
        Args:
            config: LLM configuration
            cache_enabled: Enable response caching
            memory_manager: Optional memory manager for contextual memory features
        """
        self.config = config or LLMConfig()
        self.cache = LLMCache(self.config.cache_ttl_sec) if cache_enabled else None
        self.memory_manager = memory_manager
        
        # Lazy-loaded clients
        self._anthropic_client = None
        self._openai_client = None
        self._gemini_client = None
        
        # Metrics
        self.metrics = {
            "total_calls": 0,
            "cache_hits": 0,
            "provider_calls": {"anthropic": 0, "openai": 0, "gemini": 0},
            "total_tokens": 0,
            "errors": 0,
            "memory_hits": 0,
            "memory_enhancements": 0
        }
    
    def _get_available_provider(self, preferred: Optional[str] = None) -> Tuple[LLMProvider, str]:
        """
        Determine which provider to use based on available API keys.
        
        Returns:
            Tuple of (provider, api_key)
        """
        # Check preferred provider first
        if preferred:
            key_map = {
                "anthropic": "ANTHROPIC_API_KEY",
                "claude": "ANTHROPIC_API_KEY",
                "openai": "OPENAI_API_KEY",
                "gpt": "OPENAI_API_KEY",
                "gemini": "AIzaSyBhu3pqlvfoOulnOF4znptMH-8aBHHafZE"
            }
            env_var = key_map.get(preferred.lower())
            if env_var:
                api_key = os.environ.get(env_var) or os.environ.get("CLAUDE_API_KEY")
                if api_key:
                    provider = LLMProvider.ANTHROPIC if "ANTHROPIC" in env_var or "CLAUDE" in env_var else \
                               LLMProvider.OPENAI if "OPENAI" in env_var else LLMProvider.GEMINI
                    return provider, api_key
        
        # Check in priority order
        env_keys = [
            (LLMProvider.ANTHROPIC, ["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"]),
            (LLMProvider.OPENAI, ["OPENAI_API_KEY"]),
            (LLMProvider.GEMINI, ["GOOGLE_API_KEY", "GEMINI_API_KEY"])
        ]
        
        for provider, key_names in env_keys:
            for key_name in key_names:
                api_key = os.environ.get(key_name)
                if api_key:
                    return provider, api_key
        
        raise RuntimeError(
            "No LLM provider configured. Set one of these environment variables:\n"
            "  - ANTHROPIC_API_KEY or CLAUDE_API_KEY (recommended)\n"
            "  - OPENAI_API_KEY\n"
            "  - GOOGLE_API_KEY or GEMINI_API_KEY"
        )
    
    def _redact_secrets(self, text: str) -> str:
        """Redact potential secrets from text."""
        if not self.config.redact_secrets:
            return text
        
        redacted = text
        for pattern in self.config.secret_patterns:
            redacted = re.sub(pattern, "[REDACTED_SECRET]", redacted, flags=re.IGNORECASE)
        
        return redacted
    
    def _truncate_content(self, content: str, max_chars: int = 400) -> str:
        """Truncate content to max chars, preserving code structure."""
        if len(content) <= max_chars:
            return content
        
        # Try to break at a newline
        truncated = content[:max_chars]
        last_newline = truncated.rfind('\n')
        if last_newline > max_chars * 0.6:
            truncated = truncated[:last_newline]
        
        return truncated + "\n... [truncated]"
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation (4 chars per token average for code)."""
        return len(text) // 4
    
    async def build_prompt(
        self,
        user_query: str,
        context: List[RetrievalResult],
        max_retrievals: int = 8,
        session_id: Optional[str] = None
    ) -> Tuple[str, int]:
        """
        Build the complete prompt with context for LLM.
        
        Args:
            user_query: The user's question
            context: Retrieved code snippets/nodes
            max_retrievals: Maximum number of retrievals to include
            session_id: Optional session ID for memory context
            
        Returns:
            Tuple of (assembled_prompt, estimated_token_count)
        """
        # System message with memory-aware instructions
        system_msg = """You are an expert code assistant answering developer questions using ONLY the supplied context.

Guidelines:
- Be concise and direct
- Show code citations using [file:line] format
- Include relevant code snippets when helpful
- If the answer isn't in the context, say so clearly
- Never invent code that isn't in the context
- When memory context is provided, leverage previous conversation context for continuity
- Use learned patterns and concepts from the knowledge base when applicable"""

        # Build context block
        context_parts = []
        used_retrievals = []
        
        for i, result in enumerate(context[:max_retrievals]):
            metadata = {
                "id": result.id,
                "file": result.file or "unknown",
                "line": result.line or 0,
                "repo": result.repo or "unknown",
                "score": round(result.score, 3),
                "source": result.source
            }

            content = self._redact_secrets(result.content)
            content = self._truncate_content(content, max_chars=400)

            if result.source == "vector":
                reason = f"High semantic similarity ({result.score:.2f}) to query"
            elif result.source == "graph":
                reason = f"Graph relationship: {result.path[0] if result.path else 'structural match'}"
            elif result.source == "keyword":
                reason = f"Keyword match (score: {result.score:.2f})"
            elif result.source in ("graphrag_global", "graphrag_local", "community_summary"):
                reason = f"GraphRAG {result.source} context"
            else:
                reason = f"Matched via {result.source}"

            context_part = f"""--- RETRIEVAL {i + 1} ---
{json.dumps(metadata)}
```
{content}
```
REASON: {reason}"""

            context_parts.append(context_part)
            used_retrievals.append(metadata)
        
        context_block = "\n\n".join(context_parts) if context_parts else "No relevant context found."

        graphrag_sources = [r for r in context[:max_retrievals] if r.source in ("graphrag_global", "graphrag_local", "community_summary")]
        graphrag_block = ""
        if graphrag_sources:
            overview_parts = []
            for r in graphrag_sources:
                overview_parts.append(r.content[:500])
            graphrag_block = f"""

<architectural_overview>
{chr(10).join(overview_parts)}
</architectural_overview>"""
        
        # Build memory context section if memory manager available
        memory_context_block = ""
        if self.memory_manager and session_id:
            try:
                # get_enhanced_prompt_context returns a string (formatted prompt section)
                memory_context_str = self.memory_manager.get_enhanced_prompt_context(
                    query=user_query,
                    max_tokens=2000
                )
                if memory_context_str:
                    memory_context_block = f"""

<memory_context>
{memory_context_str}
</memory_context>"""
                    self.metrics["memory_enhancements"] += 1
            except Exception as e:
                # Don't fail if memory system has issues
                print(f"Warning: Memory context generation failed: {e}")
        
        # User message with instructions
        user_msg = f"""Based on the code context above, answer this question:

{user_query}

Instructions:
- Keep your answer concise (under 500 words)
- Cite specific files and lines using [file:line] format
- Include a brief reasoning trace showing which retrievals you used
- If the context doesn't contain enough information, say so"""

        full_prompt = f"""<system>
{system_msg}
</system>

<context>
{context_block}
</context>{graphrag_block}{memory_context_block}

<user>
{user_msg}
</user>"""

        estimated_tokens = self._estimate_tokens(full_prompt)
        
        return full_prompt, estimated_tokens
    
    async def _call_anthropic(
        self,
        prompt: str,
        api_key: str,
        model: str,
        max_tokens: int
    ) -> Tuple[str, int, int]:
        """
        Call Anthropic Claude API.
        
        Returns:
            Tuple of (response_text, prompt_tokens, completion_tokens)
        """
        try:
            import anthropic
        except ImportError:
            # Fall back to HTTP
            return await self._call_anthropic_http(prompt, api_key, model, max_tokens)
        
        if self._anthropic_client is None:
            self._anthropic_client = anthropic.AsyncAnthropic(api_key=api_key)
        
        # Parse system/user from prompt
        system_match = re.search(r'<system>(.*?)</system>', prompt, re.DOTALL)
        user_content = re.sub(r'<system>.*?</system>\s*', '', prompt, flags=re.DOTALL)
        user_content = re.sub(r'</?(?:context|user)>', '', user_content)
        
        system_msg = system_match.group(1).strip() if system_match else ""
        
        response = await self._anthropic_client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_msg,
            messages=[{"role": "user", "content": user_content.strip()}]
        )
        
        text = response.content[0].text
        prompt_tokens = response.usage.input_tokens
        completion_tokens = response.usage.output_tokens
        
        return text, prompt_tokens, completion_tokens
    
    async def _call_anthropic_http(
        self,
        prompt: str,
        api_key: str,
        model: str,
        max_tokens: int
    ) -> Tuple[str, int, int]:
        """Call Anthropic API via HTTP (fallback if SDK not installed)."""
        import aiohttp
        
        # Parse system/user from prompt
        system_match = re.search(r'<system>(.*?)</system>', prompt, re.DOTALL)
        user_content = re.sub(r'<system>.*?</system>\s*', '', prompt, flags=re.DOTALL)
        user_content = re.sub(r'</?(?:context|user)>', '', user_content)
        
        system_msg = system_match.group(1).strip() if system_match else ""
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json"
                },
                json={
                    "model": model,
                    "max_tokens": max_tokens,
                    "system": system_msg,
                    "messages": [{"role": "user", "content": user_content.strip()}]
                },
                timeout=aiohttp.ClientTimeout(total=self.config.timeout_sec)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise RuntimeError(f"Anthropic API error ({resp.status}): {error_text}")
                
                data = await resp.json()
                text = data["content"][0]["text"]
                prompt_tokens = data["usage"]["input_tokens"]
                completion_tokens = data["usage"]["output_tokens"]
                
                return text, prompt_tokens, completion_tokens
    
    async def _call_openai(
        self,
        prompt: str,
        api_key: str,
        model: str,
        max_tokens: int
    ) -> Tuple[str, int, int]:
        """
        Call OpenAI API.
        
        Returns:
            Tuple of (response_text, prompt_tokens, completion_tokens)
        """
        try:
            import openai
        except ImportError:
            return await self._call_openai_http(prompt, api_key, model, max_tokens)
        
        if self._openai_client is None:
            self._openai_client = openai.AsyncOpenAI(api_key=api_key)
        
        # Parse system/user from prompt
        system_match = re.search(r'<system>(.*?)</system>', prompt, re.DOTALL)
        user_content = re.sub(r'<system>.*?</system>\s*', '', prompt, flags=re.DOTALL)
        user_content = re.sub(r'</?(?:context|user)>', '', user_content)
        
        system_msg = system_match.group(1).strip() if system_match else ""
        
        messages = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": user_content.strip()})
        
        response = await self._openai_client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens
        )
        
        text = response.choices[0].message.content
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens
        
        return text, prompt_tokens, completion_tokens
    
    async def _call_openai_http(
        self,
        prompt: str,
        api_key: str,
        model: str,
        max_tokens: int
    ) -> Tuple[str, int, int]:
        """Call OpenAI API via HTTP (fallback if SDK not installed)."""
        import aiohttp
        
        # Parse system/user from prompt
        system_match = re.search(r'<system>(.*?)</system>', prompt, re.DOTALL)
        user_content = re.sub(r'<system>.*?</system>\s*', '', prompt, flags=re.DOTALL)
        user_content = re.sub(r'</?(?:context|user)>', '', user_content)
        
        system_msg = system_match.group(1).strip() if system_match else ""
        
        messages = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": user_content.strip()})
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens
                },
                timeout=aiohttp.ClientTimeout(total=self.config.timeout_sec)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise RuntimeError(f"OpenAI API error ({resp.status}): {error_text}")
                
                data = await resp.json()
                text = data["choices"][0]["message"]["content"]
                prompt_tokens = data["usage"]["prompt_tokens"]
                completion_tokens = data["usage"]["completion_tokens"]
                
                return text, prompt_tokens, completion_tokens
    
    async def _call_gemini(
        self,
        prompt: str,
        api_key: str,
        model: str,
        max_tokens: int
    ) -> Tuple[str, int, int]:
        """Call Google Gemini API via HTTP."""
        import aiohttp
        
        # Gemini uses different prompt format - combine system + user
        clean_prompt = re.sub(r'</?(?:system|context|user)>', '', prompt)
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"Content-Type": "application/json"},
                params={"key": api_key},
                json={
                    "contents": [{"parts": [{"text": clean_prompt}]}],
                    "generationConfig": {"maxOutputTokens": max_tokens}
                },
                timeout=aiohttp.ClientTimeout(total=self.config.timeout_sec)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise RuntimeError(f"Gemini API error ({resp.status}): {error_text}")
                
                data = await resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                
                # Gemini doesn't always return token counts
                usage = data.get("usageMetadata", {})
                prompt_tokens = usage.get("promptTokenCount", self._estimate_tokens(prompt))
                completion_tokens = usage.get("candidatesTokenCount", self._estimate_tokens(text))
                
                return text, prompt_tokens, completion_tokens
    
    async def _call_with_retry(
        self,
        call_fn,
        *args,
        **kwargs
    ) -> Tuple[str, int, int]:
        """Execute API call with exponential backoff retry and rate limit handling."""
        last_error = None
        max_attempts = self.config.max_retries + 2  # Extra attempts for rate limits
        
        for attempt in range(max_attempts):
            try:
                # Apply rate limiting before call
                await self._apply_rate_limit()
                return await call_fn(*args, **kwargs)
            except Exception as e:
                last_error = e
                error_str = str(e).lower()
                
                # Don't retry on auth errors or invalid requests
                if any(x in error_str for x in ["401", "403", "invalid", "unauthorized"]):
                    raise
                
                # Handle rate limiting (429) with longer backoff
                is_rate_limit = "429" in error_str or "resource_exhausted" in error_str or "rate" in error_str
                
                if attempt < max_attempts - 1:
                    if is_rate_limit:
                        # Longer backoff for rate limits: 30s, 60s, 120s
                        delay = 30 * (2 ** attempt)
                        print(f"Rate limited, waiting {delay}s before retry {attempt + 1}...")
                    else:
                        # Normal exponential backoff with jitter
                        delay = self.config.retry_base_delay * (2 ** attempt)
                    
                    jitter = random.uniform(0, delay * 0.1)
                    await asyncio.sleep(delay + jitter)
        
        raise RuntimeError(f"API call failed after {max_attempts} attempts: {last_error}")
    
    async def _apply_rate_limit(self):
        """Apply rate limiting to prevent 429 errors."""
        # Gemini free tier: ~15 requests per minute
        # Add a small delay between requests
        if not hasattr(self, '_last_request_time'):
            self._last_request_time = 0
        
        elapsed = time.time() - self._last_request_time
        min_interval = 4.0  # At least 4 seconds between requests (15/min)
        
        if elapsed < min_interval:
            await asyncio.sleep(min_interval - elapsed)
        
        self._last_request_time = time.time()
    
    async def generate_response(
        self,
        user_query: str,
        context: List[RetrievalResult],
        model_preference: Optional[str] = None,
        max_tokens: int = 1600,
        explain: bool = False,
        session_id: Optional[str] = None
    ) -> Union[str, LLMResponse]:
        """
        Generate an answer using retrieval context with memory integration.
        
        Args:
            user_query: The user's question
            context: Retrieved code context
            model_preference: Preferred provider/model
            max_tokens: Maximum response tokens
            explain: If True, return full LLMResponse with metadata
            session_id: Optional session ID for memory tracking
            
        Returns:
            Answer string, or LLMResponse if explain=True
        """
        self.metrics["total_calls"] += 1
        start_time = time.time()
        
        # Process query through memory system if available
        enhanced_context = context
        query_episode_id = None
        if self.memory_manager and session_id:
            try:
                # Ensure session is started with provided session_id
                self.memory_manager.start_session(session_id=session_id)
                
                # Process query through memory - updates working memory, episodic memory
                query_episode_id, memory_ctx = await self.memory_manager.process_query(
                    user_query
                )
                
                # Enhance retrievals with memory-based context (sync method)
                enhanced_context = self.memory_manager.enhance_retrievals(
                    query=user_query,
                    retrievals=context
                )
                self.metrics["memory_hits"] += 1
            except Exception as e:
                print(f"Warning: Memory processing failed: {e}")
                enhanced_context = context
        
        # Check cache
        retrieval_ids = [r.id for r in enhanced_context]
        provider, api_key = self._get_available_provider(model_preference)
        model = self.config.default_models.get(provider.value, "claude-sonnet-4-20250514")
        
        if self.cache:
            cached = self.cache.get(user_query, retrieval_ids, model)
            if cached:
                self.metrics["cache_hits"] += 1
                return cached if explain else cached.answer
        
        # Build prompt with memory context
        prompt, estimated_tokens = await self.build_prompt(
            user_query, 
            enhanced_context,
            session_id=session_id
        )
        
        # Call appropriate provider
        try:
            if provider == LLMProvider.ANTHROPIC:
                text, prompt_tokens, completion_tokens = await self._call_with_retry(
                    self._call_anthropic, prompt, api_key, model, max_tokens
                )
            elif provider == LLMProvider.OPENAI:
                text, prompt_tokens, completion_tokens = await self._call_with_retry(
                    self._call_openai, prompt, api_key, model, max_tokens
                )
            elif provider == LLMProvider.GEMINI:
                text, prompt_tokens, completion_tokens = await self._call_with_retry(
                    self._call_gemini, prompt, api_key, model, max_tokens
                )
            else:
                raise RuntimeError(f"Unknown provider: {provider}")
            
            self.metrics["provider_calls"][provider.value] += 1
            self.metrics["total_tokens"] += prompt_tokens + completion_tokens
            
        except Exception as e:
            self.metrics["errors"] += 1
            raise
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Prepare used retrievals metadata
        used_retrievals = [
            {
                "id": r.id,
                "file": r.file,
                "line": r.line,
                "score": round(r.score, 3),
                "source": r.source
            }
            for r in enhanced_context[:self.config.max_retrievals]
        ]
        
        # Build response
        response = LLMResponse(
            answer=text,
            provider=provider.value,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(latency_ms, 2),
            cached=False,
            used_retrievals=used_retrievals
        )
        
        # Process response through memory system - record interaction, learn patterns
        if self.memory_manager and session_id and query_episode_id:
            try:
                await self.memory_manager.process_response(
                    response=text,
                    query_episode_id=query_episode_id,
                    retrievals=enhanced_context
                )
            except Exception as e:
                print(f"Warning: Memory response processing failed: {e}")
        
        # Cache response
        if self.cache:
            self.cache.set(user_query, retrieval_ids, model, response)
        
        return response if explain else response.answer
    
    def set_memory_manager(self, memory_manager: "MemoryManager"):
        """
        Set or update the memory manager.
        
        Args:
            memory_manager: Memory manager instance
        """
        self.memory_manager = memory_manager
    
    async def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model_preference: Optional[str] = None,
        max_tokens: int = 1000
    ) -> str:
        """
        Generic text completion (for HyDE, summarization, etc.).
        
        Args:
            prompt: User prompt
            system_prompt: Optional system instruction
            model_preference: Preferred provider
            max_tokens: Max output tokens
            
        Returns:
            Generated text string
        """
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"<system>{system_prompt}</system>\n<user>{prompt}</user>"
            
        provider, api_key = self._get_available_provider(model_preference)
        model = self.config.default_models.get(provider.value, "claude-sonnet-4-20250514")
        
        try:
            if provider == LLMProvider.ANTHROPIC:
                text, _, _ = await self._call_with_retry(
                    self._call_anthropic, full_prompt, api_key, model, max_tokens
                )
            elif provider == LLMProvider.OPENAI:
                text, _, _ = await self._call_with_retry(
                    self._call_openai, full_prompt, api_key, model, max_tokens
                )
            elif provider == LLMProvider.GEMINI:
                text, _, _ = await self._call_with_retry(
                    self._call_gemini, full_prompt, api_key, model, max_tokens
                )
            else:
                return "Mock completion response"
                
            return text
        except Exception as e:
            print(f"Error in LLM completion: {e}")
            return ""

    def get_metrics(self) -> Dict[str, Any]:
        metrics = self.metrics.copy()
        if self.memory_manager:
            metrics["memory_enabled"] = True
            metrics["memory_stats"] = self.memory_manager.get_stats()
        else:
            metrics["memory_enabled"] = False
        return metrics

    async def enhance_query_hyde(
        self,
        user_query: str,
        model_preference: Optional[str] = None
    ) -> str:
        provider, api_key = self._get_available_provider(model_preference)
        model = self.config.default_models.get(provider.value, "claude-sonnet-4-20250514")

        hyde_prompt = f"""<system>
You are a code search assistant. Given a developer question, generate a hypothetical code snippet or documentation passage that would perfectly answer the question. Output ONLY the hypothetical document, nothing else.
</system>
<user>
Question: {user_query}

Generate a short hypothetical code snippet or documentation that answers this question:
</user>"""

        try:
            if provider == LLMProvider.ANTHROPIC:
                text, _, _ = await self._call_with_retry(
                    self._call_anthropic, hyde_prompt, api_key, model, 400
                )
            elif provider == LLMProvider.OPENAI:
                text, _, _ = await self._call_with_retry(
                    self._call_openai, hyde_prompt, api_key, model, 400
                )
            elif provider == LLMProvider.GEMINI:
                text, _, _ = await self._call_with_retry(
                    self._call_gemini, hyde_prompt, api_key, model, 400
                )
            else:
                return user_query

            return f"{user_query}\n\n{text.strip()}"
        except Exception:
            return user_query

    def decompose_query(self, query: str) -> List[str]:
        query_lower = query.lower()

        conjunctions = [" and ", " also ", " plus ", " as well as "]
        for conj in conjunctions:
            if conj in query_lower:
                parts = query.split(conj, 1)
                if len(parts) == 2 and len(parts[0].strip()) > 10 and len(parts[1].strip()) > 10:
                    return [parts[0].strip(), parts[1].strip()]

        if len(query.split()) > 20:
            question_words = ["how", "what", "where", "why", "which", "when"]
            sentences = [s.strip() for s in query.replace("?", "?||").replace(".", ".  ||").split("||") if s.strip()]
            if len(sentences) > 1:
                sub_queries = []
                for s in sentences:
                    s_lower = s.lower().strip()
                    if any(s_lower.startswith(w) for w in question_words) or "?" in s:
                        sub_queries.append(s)
                if len(sub_queries) > 1:
                    return sub_queries[:3]

        return [query]


def create_llm_client(
    cache_enabled: bool = True,
    config: Optional[LLMConfig] = None,
    memory_manager: Optional["MemoryManager"] = None
) -> LLMClient:
    return LLMClient(
        config=config,
        cache_enabled=cache_enabled,
        memory_manager=memory_manager
    )
