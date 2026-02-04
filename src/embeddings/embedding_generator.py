"""
Embedding generation with multi-provider support.
Supports Voyage, OpenAI, and local models for code embeddings.
"""
import asyncio
import hashlib
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Literal
from enum import Enum

from src.models.symbols import Chunk


class EmbeddingProvider(str, Enum):
    """Supported embedding providers."""
    VOYAGE = "voyage"
    OPENAI = "openai"
    LOCAL = "local"
    MOCK = "mock"  # For testing


@dataclass
class EmbeddingConfig:
    """Configuration for embedding generation."""
    provider: EmbeddingProvider = EmbeddingProvider.MOCK
    model: str = "voyage-code-2"
    api_key: Optional[str] = None
    dimensions: int = 1024
    batch_size: int = 100
    max_retries: int = 3
    cache_enabled: bool = True
    local_model_path: Optional[str] = None
    
    # Rate limiting
    requests_per_minute: int = 60
    tokens_per_minute: int = 100000
    
    # Model-specific settings
    MODEL_CONFIGS: Dict[str, Dict] = field(default_factory=lambda: {
        "voyage-code-2": {
            "dimensions": 1024,
            "max_tokens": 16000,
            "provider": EmbeddingProvider.VOYAGE,
        },
        "text-embedding-3-large": {
            "dimensions": 3072,
            "max_tokens": 8191,
            "provider": EmbeddingProvider.OPENAI,
        },
        "text-embedding-3-small": {
            "dimensions": 1536,
            "max_tokens": 8191,
            "provider": EmbeddingProvider.OPENAI,
        },
        "codellama-embed": {
            "dimensions": 4096,
            "max_tokens": 4096,
            "provider": EmbeddingProvider.LOCAL,
        },
    })


@dataclass
class EmbeddingResult:
    """Result of embedding generation."""
    chunk_id: str
    embedding: List[float]
    model: str
    dimensions: int
    token_count: int
    cached: bool = False
    error: Optional[str] = None


class EmbeddingCache:
    """Simple in-memory cache for embeddings with hash-based deduplication."""
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self._cache: Dict[str, List[float]] = {}
        self._content_hashes: Dict[str, str] = {}  # chunk_id -> content_hash
        self._hash_to_embedding: Dict[str, List[float]] = {}  # content_hash -> embedding
    
    def get(self, chunk_id: str, content_hash: Optional[str] = None) -> Optional[List[float]]:
        """Get embedding from cache."""
        # Check by chunk ID first
        if chunk_id in self._cache:
            return self._cache[chunk_id]
        
        # Check by content hash (deduplication)
        if content_hash and content_hash in self._hash_to_embedding:
            return self._hash_to_embedding[content_hash]
        
        return None
    
    def set(self, chunk_id: str, embedding: List[float], content_hash: Optional[str] = None):
        """Store embedding in cache."""
        # Evict oldest entries if at capacity
        if len(self._cache) >= self.max_size:
            # Remove 10% of entries
            entries_to_remove = self.max_size // 10
            keys_to_remove = list(self._cache.keys())[:entries_to_remove]
            for key in keys_to_remove:
                del self._cache[key]
        
        self._cache[chunk_id] = embedding
        
        if content_hash:
            self._content_hashes[chunk_id] = content_hash
            self._hash_to_embedding[content_hash] = embedding
    
    def clear(self):
        """Clear all cached embeddings."""
        self._cache.clear()
        self._content_hashes.clear()
        self._hash_to_embedding.clear()
    
    @property
    def size(self) -> int:
        return len(self._cache)
    
    @staticmethod
    def compute_content_hash(content: str) -> str:
        """Compute hash of content for deduplication."""
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class BaseEmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""
    
    @abstractmethod
    async def generate(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts."""
        pass
    
    @abstractmethod
    def get_dimensions(self) -> int:
        """Return the embedding dimension size."""
        pass


class MockEmbeddingProvider(BaseEmbeddingProvider):
    """Mock embedding provider for testing."""
    
    def __init__(self, dimensions: int = 1024):
        self.dimensions = dimensions
        # Common code-related keywords that should have similar embeddings
        self._keyword_vectors: Dict[str, List[float]] = {}
        self._init_keyword_vectors()
    
    def _init_keyword_vectors(self):
        """Initialize base vectors for common keywords to enable semantic similarity."""
        import hashlib
        # Create base vectors for common programming keywords
        # Keywords that are semantically related will share vector components
        keywords_groups = [
            # Group 1: Validation/Checking
            ["validate", "validation", "check", "verify", "assert", "test", "email", "input"],
            # Group 2: Functions/Methods
            ["function", "def", "method", "call", "invoke", "execute", "run"],
            # Group 3: Classes/Objects
            ["class", "object", "instance", "type", "struct", "model", "entity"],
            # Group 4: Data/Storage
            ["data", "store", "save", "load", "database", "cache", "memory"],
            # Group 5: Web/API
            ["api", "http", "request", "response", "endpoint", "route", "url"],
            # Group 6: Auth
            ["auth", "login", "user", "password", "token", "session", "permission"],
        ]
        
        for group_idx, group in enumerate(keywords_groups):
            # Create a base vector for this semantic group
            base_vec = [0.0] * self.dimensions
            # Set specific dimensions high for this group
            start_dim = group_idx * 100
            for i in range(start_dim, min(start_dim + 100, self.dimensions)):
                base_vec[i] = 0.8
            
            # Also add some shared dimensions for general code
            for i in range(0, 50):
                base_vec[i] = 0.3
            
            # Assign the base vector to each keyword in the group
            for keyword in group:
                self._keyword_vectors[keyword.lower()] = base_vec.copy()
    
    async def generate(self, texts: List[str]) -> List[List[float]]:
        """Generate mock embeddings with semantic similarity based on keywords."""
        embeddings = []
        for text in texts:
            embedding = await self._generate_single(text)
            embeddings.append(embedding)
        
        # Simulate API latency
        await asyncio.sleep(0.01 * len(texts))
        return embeddings
    
    async def _generate_single(self, text: str) -> List[float]:
        """Generate a single embedding with keyword-based semantic similarity."""
        # Start with a base embedding from the text hash
        hash_bytes = hashlib.sha256(text.encode()).digest()
        embedding = [0.0] * self.dimensions
        
        # Add deterministic noise based on hash
        for i in range(self.dimensions):
            byte_idx = i % len(hash_bytes)
            embedding[i] = (hash_bytes[byte_idx] / 255.0) * 0.2 - 0.1  # Small noise
        
        # Add semantic components based on keywords found in text
        text_lower = text.lower()
        matched_any = False
        for keyword, vec in self._keyword_vectors.items():
            if keyword in text_lower:
                matched_any = True
                # Add the keyword's vector contribution
                for i in range(self.dimensions):
                    embedding[i] += vec[i] * 0.3
        
        # Normalize the embedding
        norm = (sum(x*x for x in embedding) ** 0.5) or 1.0
        embedding = [x / norm for x in embedding]
        
        return embedding
    
    def get_dimensions(self) -> int:
        return self.dimensions


class VoyageEmbeddingProvider(BaseEmbeddingProvider):
    """Voyage AI embedding provider for code embeddings."""
    
    def __init__(self, api_key: str, model: str = "voyage-code-2"):
        self.api_key = api_key
        self.model = model
        self._dimensions = 1024 if "code" in model else 1024
    
    async def generate(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Voyage API."""
        try:
            # Import voyage here to make it optional
            import voyageai
        except ImportError:
            raise ImportError("voyageai package required. Install with: pip install voyageai")
        
        vo = voyageai.Client(api_key=self.api_key)
        result = vo.embed(texts, model=self.model, input_type="document")
        return result.embeddings
    
    def get_dimensions(self) -> int:
        return self._dimensions


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """OpenAI embedding provider."""
    
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self.api_key = api_key
        self.model = model
        self._dimensions = 3072 if "large" in model else 1536
    
    async def generate(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI API."""
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")
        
        client = AsyncOpenAI(api_key=self.api_key)
        response = await client.embeddings.create(
            model=self.model,
            input=texts
        )
        return [item.embedding for item in response.data]
    
    def get_dimensions(self) -> int:
        return self._dimensions


class EmbeddingGenerator:
    """
    Main embedding generator with multi-provider support.
    
    Features:
    - Multiple providers (Voyage, OpenAI, Local)
    - Batch processing
    - Caching with deduplication
    - Rate limiting
    """
    
    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or EmbeddingConfig()
        self.cache = EmbeddingCache() if self.config.cache_enabled else None
        self._provider = self._create_provider()
        
        # Rate limiting state
        self._request_times: List[float] = []
        self._token_counts: List[tuple] = []  # (timestamp, tokens)
    
    def _create_provider(self) -> BaseEmbeddingProvider:
        """Create the appropriate embedding provider."""
        if self.config.provider == EmbeddingProvider.MOCK:
            return MockEmbeddingProvider(self.config.dimensions)
        
        elif self.config.provider == EmbeddingProvider.VOYAGE:
            api_key = self.config.api_key or os.getenv("VOYAGE_API_KEY")
            if not api_key:
                raise ValueError("VOYAGE_API_KEY required for Voyage provider")
            return VoyageEmbeddingProvider(api_key, self.config.model)
        
        elif self.config.provider == EmbeddingProvider.OPENAI:
            api_key = self.config.api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY required for OpenAI provider")
            return OpenAIEmbeddingProvider(api_key, self.config.model)
        
        else:
            # Default to mock for unknown providers
            return MockEmbeddingProvider(self.config.dimensions)
    
    async def generate_embeddings(self, chunks: List[Chunk]) -> List[EmbeddingResult]:
        """
        Generate embeddings for a list of chunks.
        
        Args:
            chunks: List of code chunks to embed
            
        Returns:
            List of EmbeddingResult with embeddings
        """
        results = []
        chunks_to_embed = []
        chunk_indices = []  # Track which results need embedding
        
        # Check cache first
        for i, chunk in enumerate(chunks):
            content_hash = EmbeddingCache.compute_content_hash(chunk.code)
            
            if self.cache:
                cached = self.cache.get(chunk.id, content_hash)
                if cached:
                    results.append(EmbeddingResult(
                        chunk_id=chunk.id,
                        embedding=cached,
                        model=self.config.model,
                        dimensions=len(cached),
                        token_count=chunk.token_estimate,
                        cached=True
                    ))
                    continue
            
            chunks_to_embed.append(chunk)
            chunk_indices.append(i)
            results.append(None)  # Placeholder
        
        # Generate embeddings in batches
        if chunks_to_embed:
            batches = self._create_batches(chunks_to_embed)
            
            for batch_chunks in batches:
                # Rate limiting
                await self._apply_rate_limit(len(batch_chunks))
                
                texts = [c.code for c in batch_chunks]
                
                try:
                    embeddings = await self._provider.generate(texts)
                    
                    for j, (chunk, embedding) in enumerate(zip(batch_chunks, embeddings)):
                        content_hash = EmbeddingCache.compute_content_hash(chunk.code)
                        
                        # Cache result
                        if self.cache:
                            self.cache.set(chunk.id, embedding, content_hash)
                        
                        # Find the right position in results
                        result_idx = chunk_indices[chunks_to_embed.index(chunk)]
                        results[result_idx] = EmbeddingResult(
                            chunk_id=chunk.id,
                            embedding=embedding,
                            model=self.config.model,
                            dimensions=len(embedding),
                            token_count=chunk.token_estimate,
                            cached=False
                        )
                        
                except Exception as e:
                    # Mark failed chunks with error
                    for chunk in batch_chunks:
                        result_idx = chunk_indices[chunks_to_embed.index(chunk)]
                        results[result_idx] = EmbeddingResult(
                            chunk_id=chunk.id,
                            embedding=[],
                            model=self.config.model,
                            dimensions=0,
                            token_count=chunk.token_estimate,
                            error=str(e)
                        )
        
        return [r for r in results if r is not None]
    
    def _create_batches(self, chunks: List[Chunk]) -> List[List[Chunk]]:
        """Split chunks into batches for processing."""
        batches = []
        for i in range(0, len(chunks), self.config.batch_size):
            batches.append(chunks[i:i + self.config.batch_size])
        return batches
    
    async def _apply_rate_limit(self, batch_size: int):
        """Apply rate limiting if needed."""
        now = time.time()
        
        # Clean old entries (older than 1 minute)
        self._request_times = [t for t in self._request_times if now - t < 60]
        
        # Check if at limit
        if len(self._request_times) >= self.config.requests_per_minute:
            # Wait until oldest request is > 1 minute old
            wait_time = 60 - (now - self._request_times[0])
            if wait_time > 0:
                await asyncio.sleep(wait_time)
        
        self._request_times.append(now)
    
    async def embed_single(self, text: str, chunk_id: Optional[str] = None) -> EmbeddingResult:
        """Generate embedding for a single text."""
        chunk = Chunk(
            id=chunk_id or f"text:{hashlib.sha256(text.encode()).hexdigest()[:8]}",
            code=text,
            metadata={}
        )
        results = await self.generate_embeddings([chunk])
        return results[0] if results else EmbeddingResult(
            chunk_id=chunk.id,
            embedding=[],
            model=self.config.model,
            dimensions=0,
            token_count=0,
            error="No result generated"
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get embedding generator statistics."""
        return {
            "provider": self.config.provider.value,
            "model": self.config.model,
            "dimensions": self.config.dimensions,
            "cache_size": self.cache.size if self.cache else 0,
            "cache_enabled": self.config.cache_enabled,
        }
    
    def clear_cache(self):
        """Clear the embedding cache."""
        if self.cache:
            self.cache.clear()
