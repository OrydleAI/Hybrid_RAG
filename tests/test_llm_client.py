"""
Tests for LLM client module.
"""
import asyncio
import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.llm.client import (
    LLMClient, LLMConfig, LLMResponse, LLMProvider,
    LLMCache, create_llm_client
)
from src.graph.retriever import RetrievalResult


# ============ Fixtures ============

@pytest.fixture
def mock_retrieval_results():
    """Create mock retrieval results for testing."""
    return [
        RetrievalResult(
            id="file1:10:authenticate",
            content="""def authenticate(username: str, password: str) -> User:
    \"\"\"Authenticate a user and return User object.\"\"\"
    user = db.find_user(username)
    if user and verify_password(password, user.password_hash):
        return user
    raise AuthenticationError("Invalid credentials")""",
            score=0.95,
            source="vector",
            file="src/auth/service.py",
            line=10,
            repo="main-app"
        ),
        RetrievalResult(
            id="file2:25:User",
            content="""class User:
    \"\"\"User model.\"\"\"
    id: int
    username: str
    email: str
    created_at: datetime""",
            score=0.87,
            source="graph",
            file="src/models/user.py",
            line=25,
            repo="main-app"
        ),
        RetrievalResult(
            id="file3:5:verify_password",
            content="""def verify_password(plain: str, hashed: str) -> bool:
    \"\"\"Verify password against hash.\"\"\"
    return bcrypt.checkpw(plain.encode(), hashed.encode())""",
            score=0.82,
            source="vector",
            file="src/auth/utils.py",
            line=5,
            repo="main-app"
        )
    ]


@pytest.fixture
def llm_client():
    """Create LLM client for testing."""
    return LLMClient(cache_enabled=True)


@pytest.fixture
def llm_config():
    """Create test configuration."""
    return LLMConfig(
        max_tokens=1000,
        max_retrievals=5,
        cache_enabled=True
    )


# ============ Cache Tests ============

class TestLLMCache:
    """Tests for LLM response cache."""
    
    def test_cache_miss(self):
        """Test cache miss returns None."""
        cache = LLMCache(ttl_sec=3600)
        result = cache.get("test query", ["id1", "id2"], "test-model")
        assert result is None
    
    def test_cache_hit(self):
        """Test cache hit returns stored response."""
        cache = LLMCache(ttl_sec=3600)
        
        response = LLMResponse(
            answer="Test answer",
            provider="anthropic",
            model="claude-3",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            latency_ms=500
        )
        
        cache.set("test query", ["id1", "id2"], "test-model", response)
        cached = cache.get("test query", ["id1", "id2"], "test-model")
        
        assert cached is not None
        assert cached.answer == "Test answer"
        assert cached.cached is True
    
    def test_cache_expiry(self):
        """Test cache expiry after TTL."""
        cache = LLMCache(ttl_sec=0)  # Immediate expiry
        
        response = LLMResponse(
            answer="Test answer",
            provider="anthropic",
            model="claude-3",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            latency_ms=500
        )
        
        cache.set("test query", ["id1"], "test-model", response)
        cached = cache.get("test query", ["id1"], "test-model")
        
        assert cached is None
    
    def test_cache_key_uniqueness(self):
        """Test different queries produce different cache keys."""
        cache = LLMCache(ttl_sec=3600)
        
        response1 = LLMResponse(
            answer="Answer 1",
            provider="anthropic",
            model="claude-3",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            latency_ms=500
        )
        
        response2 = LLMResponse(
            answer="Answer 2",
            provider="anthropic",
            model="claude-3",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            latency_ms=500
        )
        
        cache.set("query 1", ["id1"], "model", response1)
        cache.set("query 2", ["id1"], "model", response2)
        
        cached1 = cache.get("query 1", ["id1"], "model")
        cached2 = cache.get("query 2", ["id1"], "model")
        
        assert cached1.answer == "Answer 1"
        assert cached2.answer == "Answer 2"


# ============ Prompt Building Tests ============

class TestPromptBuilding:
    """Tests for prompt assembly."""
    
    @pytest.mark.asyncio
    async def test_build_prompt_basic(self, llm_client, mock_retrieval_results):
        """Test basic prompt building."""
        prompt, tokens = await llm_client.build_prompt(
            "How does authentication work?",
            mock_retrieval_results
        )
        
        assert "<system>" in prompt
        assert "<context>" in prompt
        assert "<user>" in prompt
        assert "authentication" in prompt.lower()
        assert tokens > 0
    
    @pytest.mark.asyncio
    async def test_build_prompt_includes_retrievals(self, llm_client, mock_retrieval_results):
        """Test prompt includes retrieval context."""
        prompt, _ = await llm_client.build_prompt(
            "How does authentication work?",
            mock_retrieval_results
        )
        
        # Should include file paths
        assert "src/auth/service.py" in prompt
        assert "src/models/user.py" in prompt
        
        # Should include retrieval markers
        assert "RETRIEVAL 1" in prompt
        assert "RETRIEVAL 2" in prompt
        
        # Should include code content
        assert "authenticate" in prompt
        assert "User" in prompt
    
    @pytest.mark.asyncio
    async def test_build_prompt_respects_max_retrievals(self, llm_client, mock_retrieval_results):
        """Test max_retrievals parameter limits context."""
        prompt, _ = await llm_client.build_prompt(
            "Test query",
            mock_retrieval_results,
            max_retrievals=1
        )
        
        assert "RETRIEVAL 1" in prompt
        assert "RETRIEVAL 2" not in prompt
    
    @pytest.mark.asyncio
    async def test_build_prompt_includes_reasoning(self, llm_client, mock_retrieval_results):
        """Test prompt includes reasoning hints."""
        prompt, _ = await llm_client.build_prompt(
            "Test query",
            mock_retrieval_results
        )
        
        assert "REASON:" in prompt
        assert "semantic similarity" in prompt.lower() or "graph relationship" in prompt.lower()
    
    @pytest.mark.asyncio
    async def test_empty_context_handling(self, llm_client):
        """Test handling of empty retrieval context."""
        prompt, _ = await llm_client.build_prompt(
            "Test query with no context",
            []
        )
        
        assert "No relevant context found" in prompt


# ============ Secret Redaction Tests ============

class TestSecretRedaction:
    """Tests for secret redaction."""
    
    def test_redact_api_key(self, llm_client):
        """Test API key pattern redaction."""
        text = 'api_key = "sk-1234567890abcdefghijklmnop"'
        redacted = llm_client._redact_secrets(text)
        assert "[REDACTED_SECRET]" in redacted
        assert "sk-1234567890" not in redacted
    
    def test_redact_aws_key(self, llm_client):
        """Test AWS key pattern redaction."""
        text = "AKIAIOSFODNN7EXAMPLE"
        redacted = llm_client._redact_secrets(text)
        assert "[REDACTED_SECRET]" in redacted
    
    def test_redact_jwt(self, llm_client):
        """Test JWT token redaction."""
        text = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        redacted = llm_client._redact_secrets(text)
        assert "[REDACTED_SECRET]" in redacted
    
    def test_normal_code_not_redacted(self, llm_client):
        """Test normal code is not redacted."""
        text = """def hello():
    print("Hello, world!")
    return True"""
        redacted = llm_client._redact_secrets(text)
        assert redacted == text


# ============ Provider Selection Tests ============

class TestProviderSelection:
    """Tests for provider selection logic."""
    
    def test_no_provider_raises_error(self, llm_client):
        """Test error when no API keys configured."""
        # Clear all env vars
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(RuntimeError) as exc_info:
                llm_client._get_available_provider()
            
            assert "No LLM provider configured" in str(exc_info.value)
    
    def test_anthropic_preferred(self, llm_client):
        """Test Anthropic is preferred when available."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            provider, key = llm_client._get_available_provider()
            assert provider == LLMProvider.ANTHROPIC
            assert key == "test-key"
    
    def test_openai_fallback(self, llm_client):
        """Test OpenAI is used as fallback."""
        env = {"OPENAI_API_KEY": "test-openai-key"}
        with patch.dict(os.environ, env, clear=True):
            provider, key = llm_client._get_available_provider()
            assert provider == LLMProvider.OPENAI
            assert key == "test-openai-key"
    
    def test_gemini_fallback(self, llm_client):
        """Test Gemini is used as last fallback."""
        env = {"GOOGLE_API_KEY": "test-gemini-key"}
        with patch.dict(os.environ, env, clear=True):
            provider, key = llm_client._get_available_provider()
            assert provider == LLMProvider.GEMINI
            assert key == "test-gemini-key"
    
    def test_preference_override(self, llm_client):
        """Test model preference overrides default priority."""
        env = {
            "ANTHROPIC_API_KEY": "anthropic-key",
            "OPENAI_API_KEY": "openai-key"
        }
        with patch.dict(os.environ, env):
            # Should use OpenAI when preferred even though Anthropic is available
            provider, key = llm_client._get_available_provider("openai")
            assert provider == LLMProvider.OPENAI


# ============ Generate Response Tests ============

class TestGenerateResponse:
    """Tests for response generation."""
    
    @pytest.mark.asyncio
    async def test_generate_response_with_mock(self, llm_client, mock_retrieval_results):
        """Test response generation with mocked API."""
        mock_response = ("This is a test answer about authentication.", 100, 50)
        
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with patch.object(
                llm_client, '_call_anthropic',
                new_callable=AsyncMock,
                return_value=mock_response
            ):
                result = await llm_client.generate_response(
                    "How does authentication work?",
                    mock_retrieval_results,
                    explain=True
                )
                
                assert isinstance(result, LLMResponse)
                assert result.answer == "This is a test answer about authentication."
                assert result.provider == "anthropic"
                assert result.prompt_tokens == 100
                assert result.completion_tokens == 50
    
    @pytest.mark.asyncio
    async def test_generate_response_caching(self, llm_client, mock_retrieval_results):
        """Test that responses are cached."""
        mock_response = ("Cached answer", 100, 50)
        
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with patch.object(
                llm_client, '_call_anthropic',
                new_callable=AsyncMock,
                return_value=mock_response
            ) as mock_call:
                # First call
                result1 = await llm_client.generate_response(
                    "Test query",
                    mock_retrieval_results,
                    explain=True
                )
                
                # Second call - should hit cache
                result2 = await llm_client.generate_response(
                    "Test query",
                    mock_retrieval_results,
                    explain=True
                )
                
                # API should only be called once
                assert mock_call.call_count == 1
                assert result2.cached is True
    
    @pytest.mark.asyncio
    async def test_generate_response_returns_string_by_default(
        self, llm_client, mock_retrieval_results
    ):
        """Test that generate_response returns string when explain=False."""
        mock_response = ("Simple answer", 100, 50)
        
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with patch.object(
                llm_client, '_call_anthropic',
                new_callable=AsyncMock,
                return_value=mock_response
            ):
                result = await llm_client.generate_response(
                    "Test query",
                    mock_retrieval_results,
                    explain=False
                )
                
                assert isinstance(result, str)
                assert result == "Simple answer"
    
    @pytest.mark.asyncio
    async def test_metrics_tracking(self, llm_client, mock_retrieval_results):
        """Test that metrics are properly tracked."""
        mock_response = ("Answer", 100, 50)
        
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with patch.object(
                llm_client, '_call_anthropic',
                new_callable=AsyncMock,
                return_value=mock_response
            ):
                # Clear cache for fresh test
                llm_client.cache.clear()
                
                await llm_client.generate_response(
                    "Metrics test query",
                    mock_retrieval_results
                )
                
                metrics = llm_client.get_metrics()
                assert metrics["total_calls"] >= 1
                assert metrics["provider_calls"]["anthropic"] >= 1
                assert metrics["total_tokens"] >= 150


# ============ Retry Logic Tests ============

class TestRetryLogic:
    """Tests for retry logic."""
    
    @pytest.mark.asyncio
    async def test_retry_on_transient_error(self, llm_client):
        """Test retry on transient errors."""
        call_count = 0
        
        async def failing_then_success(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RuntimeError("Connection timeout")
            return ("Success after retry", 100, 50)
        
        llm_client.config.retry_base_delay = 0.01  # Fast retry for tests
        
        result = await llm_client._call_with_retry(failing_then_success)
        
        assert result[0] == "Success after retry"
        assert call_count == 3
    
    @pytest.mark.asyncio
    async def test_no_retry_on_auth_error(self, llm_client):
        """Test no retry on authentication errors."""
        call_count = 0
        
        async def auth_error(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("401 Unauthorized")
        
        with pytest.raises(RuntimeError) as exc_info:
            await llm_client._call_with_retry(auth_error)
        
        assert "401" in str(exc_info.value)
        assert call_count == 1  # No retries


# ============ Token Estimation Tests ============

class TestTokenEstimation:
    """Tests for token estimation."""
    
    def test_token_estimation(self, llm_client):
        """Test basic token estimation."""
        text = "This is a test string with about 40 characters."
        tokens = llm_client._estimate_tokens(text)
        
        # ~4 chars per token
        assert 8 <= tokens <= 15
    
    def test_empty_string_tokens(self, llm_client):
        """Test token estimation for empty string."""
        tokens = llm_client._estimate_tokens("")
        assert tokens == 0


# ============ Content Truncation Tests ============

class TestContentTruncation:
    """Tests for content truncation."""
    
    def test_short_content_not_truncated(self, llm_client):
        """Test short content is not truncated."""
        content = "Short content"
        truncated = llm_client._truncate_content(content, max_chars=100)
        assert truncated == content
    
    def test_long_content_truncated(self, llm_client):
        """Test long content is truncated."""
        content = "x" * 500
        truncated = llm_client._truncate_content(content, max_chars=100)
        
        assert len(truncated) < len(content)
        assert "truncated" in truncated.lower()
    
    def test_truncation_at_newline(self, llm_client):
        """Test truncation tries to break at newline."""
        content = "line1\nline2\nline3\n" + "x" * 400
        truncated = llm_client._truncate_content(content, max_chars=50)
        
        # Should include truncation marker
        assert "truncated" in truncated.lower()
        # Should be shorter than original
        assert len(truncated) < len(content)


# ============ Factory Function Tests ============

class TestFactoryFunction:
    """Tests for factory function."""
    
    def test_create_llm_client_default(self):
        """Test default client creation."""
        client = create_llm_client()
        
        assert isinstance(client, LLMClient)
        assert client.cache is not None
    
    def test_create_llm_client_no_cache(self):
        """Test client creation without cache."""
        client = create_llm_client(cache_enabled=False)
        
        assert isinstance(client, LLMClient)
        assert client.cache is None
    
    def test_create_llm_client_custom_config(self):
        """Test client creation with custom config."""
        config = LLMConfig(max_tokens=500, max_retrievals=3)
        client = create_llm_client(config=config)
        
        assert client.config.max_tokens == 500
        assert client.config.max_retrievals == 3


# ============ Integration-Style Tests ============

class TestIntegration:
    """Integration-style tests (still mocked but more comprehensive)."""
    
    @pytest.mark.asyncio
    async def test_full_flow(self, mock_retrieval_results):
        """Test full flow from query to response."""
        client = create_llm_client()
        
        mock_answer = """Based on the code context, authentication works as follows:

1. The `authenticate` function in [src/auth/service.py:10] takes username and password
2. It looks up the user in the database
3. Password verification happens via `verify_password` in [src/auth/utils.py:5]

**Reasoning trace:**
- Used RETRIEVAL 1 (score: 0.95) for main auth logic
- Used RETRIEVAL 3 (score: 0.82) for password verification details"""
        
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with patch.object(
                client, '_call_anthropic',
                new_callable=AsyncMock,
                return_value=(mock_answer, 500, 200)
            ):
                response = await client.generate_response(
                    "How does authentication work in this codebase?",
                    mock_retrieval_results,
                    explain=True
                )
                
                assert isinstance(response, LLMResponse)
                assert "authenticate" in response.answer
                assert response.used_retrievals is not None
                assert len(response.used_retrievals) == 3
                assert response.used_retrievals[0]["file"] == "src/auth/service.py"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
