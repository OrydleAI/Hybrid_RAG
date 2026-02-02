"""
Vector storage interface for embeddings.
Supports Qdrant for production and in-memory store for testing.
"""
import asyncio
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from enum import Enum

from src.models.symbols import Chunk
from src.embeddings.embedding_generator import EmbeddingResult


class VectorStoreProvider(str, Enum):
    """Supported vector store providers."""
    QDRANT = "qdrant"
    IN_MEMORY = "in_memory"


@dataclass
class VectorStoreConfig:
    """Configuration for vector store."""
    provider: VectorStoreProvider = VectorStoreProvider.IN_MEMORY
    collection_name: str = "code_embeddings"
    dimensions: int = 1024
    
    # Qdrant-specific
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    
    # Performance settings
    similarity_threshold: float = 0.7
    default_limit: int = 10
    use_quantization: bool = True  # 4x space savings


@dataclass
class SearchResult:
    """Result of a vector search."""
    chunk_id: str
    score: float
    metadata: Dict[str, Any]
    code: Optional[str] = None


class VectorStore(ABC):
    """Abstract base class for vector stores."""
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the vector store and create collection if needed."""
        pass
    
    @abstractmethod
    async def store_embeddings(
        self, 
        chunks: List[Chunk], 
        embeddings: List[EmbeddingResult]
    ) -> int:
        """
        Store embeddings in the vector store.
        
        Returns:
            Number of embeddings stored
        """
        pass
    
    @abstractmethod
    async def search(
        self, 
        query_embedding: List[float],
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search for similar vectors.
        
        Args:
            query_embedding: Query vector
            limit: Maximum results to return
            filters: Optional metadata filters
            
        Returns:
            List of search results ordered by similarity
        """
        pass
    
    @abstractmethod
    async def delete(self, chunk_ids: List[str]) -> int:
        """Delete embeddings by chunk IDs."""
        pass
    
    @abstractmethod
    async def get_by_ids(self, chunk_ids: List[str]) -> List[Tuple[str, List[float], Dict]]:
        """Get embeddings by chunk IDs."""
        pass
    
    @abstractmethod
    async def get_chunk_ids_by_file(self, file_path: str) -> List[str]:
        """Get all chunk IDs for a specific file."""
        pass
    
    @abstractmethod
    async def count(self) -> int:
        """Get total number of stored embeddings."""
        pass


class InMemoryVectorStore(VectorStore):
    """In-memory vector store for testing and development."""
    
    def __init__(self, config: Optional[VectorStoreConfig] = None):
        self.config = config or VectorStoreConfig()
        self._vectors: Dict[str, List[float]] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._code: Dict[str, str] = {}
    
    async def initialize(self) -> None:
        """Initialize (no-op for in-memory)."""
        pass
    
    async def store_embeddings(
        self, 
        chunks: List[Chunk], 
        embeddings: List[EmbeddingResult]
    ) -> int:
        """Store embeddings in memory."""
        stored = 0
        for chunk, result in zip(chunks, embeddings):
            if result.embedding and not result.error:
                self._vectors[chunk.id] = result.embedding
                self._metadata[chunk.id] = chunk.metadata
                self._code[chunk.id] = chunk.code
                stored += 1
        return stored
    
    async def search(
        self, 
        query_embedding: List[float],
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search using cosine similarity."""
        if not self._vectors:
            return []
        
        results = []
        for chunk_id, vector in self._vectors.items():
            # Apply filters
            if filters:
                metadata = self._metadata.get(chunk_id, {})
                if not self._matches_filters(metadata, filters):
                    continue
            
            # Calculate cosine similarity
            score = self._cosine_similarity(query_embedding, vector)
            
            if score >= self.config.similarity_threshold:
                results.append(SearchResult(
                    chunk_id=chunk_id,
                    score=score,
                    metadata=self._metadata.get(chunk_id, {}),
                    code=self._code.get(chunk_id)
                ))
        
        # Sort by score descending
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]
    
    async def delete(self, chunk_ids: List[str]) -> int:
        """Delete embeddings by chunk IDs."""
        deleted = 0
        for chunk_id in chunk_ids:
            if chunk_id in self._vectors:
                del self._vectors[chunk_id]
                self._metadata.pop(chunk_id, None)
                self._code.pop(chunk_id, None)
                deleted += 1
        return deleted
    
    async def get_by_ids(self, chunk_ids: List[str]) -> List[Tuple[str, List[float], Dict]]:
        """Get embeddings by chunk IDs."""
        results = []
        for chunk_id in chunk_ids:
            if chunk_id in self._vectors:
                results.append((
                    chunk_id,
                    self._vectors[chunk_id],
                    self._metadata.get(chunk_id, {})
                ))
        return results
    
    async def count(self) -> int:
        """Get total count."""
        return len(self._vectors)
    
    async def get_chunk_ids_by_file(self, file_path: str) -> List[str]:
        """Get all chunk IDs for a specific file."""
        return [
            chunk_id for chunk_id, metadata in self._metadata.items()
            if metadata.get("file") == file_path
        ]
    
    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        if len(a) != len(b):
            return 0.0
        
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)
    
    def _matches_filters(self, metadata: Dict, filters: Dict) -> bool:
        """Check if metadata matches filters."""
        for key, value in filters.items():
            if key not in metadata:
                return False
            if metadata[key] != value:
                return False
        return True
    
    def clear(self):
        """Clear all stored data."""
        self._vectors.clear()
        self._metadata.clear()
        self._code.clear()


class QdrantVectorStore(VectorStore):
    """Qdrant vector store for production use."""
    
    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self._client = None
    
    async def initialize(self) -> None:
        """Initialize Qdrant client and create collection."""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams, QuantizationConfig, ScalarQuantization
        except ImportError:
            raise ImportError("qdrant-client required. Install with: pip install qdrant-client")
        
        # Connect to Qdrant
        if self.config.qdrant_url:
            self._client = QdrantClient(
                url=self.config.qdrant_url,
                api_key=self.config.qdrant_api_key
            )
        else:
            # Use in-memory Qdrant for local development
            self._client = QdrantClient(":memory:")
        
        # Create collection if it doesn't exist
        collections = self._client.get_collections().collections
        collection_names = [c.name for c in collections]
        
        if self.config.collection_name not in collection_names:
            vector_params = VectorParams(
                size=self.config.dimensions,
                distance=Distance.COSINE
            )
            
            # Enable quantization for space savings
            quantization = None
            if self.config.use_quantization:
                quantization = QuantizationConfig(
                    scalar=ScalarQuantization(
                        type="int8",
                        always_ram=True
                    )
                )
            
            self._client.create_collection(
                collection_name=self.config.collection_name,
                vectors_config=vector_params,
                quantization_config=quantization
            )
    
    async def store_embeddings(
        self, 
        chunks: List[Chunk], 
        embeddings: List[EmbeddingResult]
    ) -> int:
        """Store embeddings in Qdrant."""
        from qdrant_client.models import PointStruct
        
        points = []
        for chunk, result in zip(chunks, embeddings):
            if result.embedding and not result.error:
                points.append(PointStruct(
                    id=hash(chunk.id) % (10**18),  # Convert string ID to int
                    vector=result.embedding,
                    payload={
                        "chunk_id": chunk.id,
                        "code": chunk.code[:1000],  # Truncate for storage
                        **chunk.metadata
                    }
                ))
        
        if points:
            self._client.upsert(
                collection_name=self.config.collection_name,
                points=points
            )
        
        return len(points)
    
    async def search(
        self, 
        query_embedding: List[float],
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search in Qdrant."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        
        # Build filter
        qdrant_filter = None
        if filters:
            conditions = []
            for key, value in filters.items():
                conditions.append(FieldCondition(
                    key=key,
                    match=MatchValue(value=value)
                ))
            qdrant_filter = Filter(must=conditions)
        
        results = self._client.search(
            collection_name=self.config.collection_name,
            query_vector=query_embedding,
            limit=limit,
            query_filter=qdrant_filter,
            score_threshold=self.config.similarity_threshold
        )
        
        return [
            SearchResult(
                chunk_id=r.payload.get("chunk_id", str(r.id)),
                score=r.score,
                metadata={k: v for k, v in r.payload.items() if k not in ("chunk_id", "code")},
                code=r.payload.get("code")
            )
            for r in results
        ]
    
    async def delete(self, chunk_ids: List[str]) -> int:
        """Delete embeddings by chunk IDs."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        
        for chunk_id in chunk_ids:
            self._client.delete(
                collection_name=self.config.collection_name,
                points_selector=Filter(
                    must=[FieldCondition(
                        key="chunk_id",
                        match=MatchValue(value=chunk_id)
                    )]
                )
            )
        return len(chunk_ids)
    
    async def get_by_ids(self, chunk_ids: List[str]) -> List[Tuple[str, List[float], Dict]]:
        """Get embeddings by chunk IDs."""
        # Qdrant uses integer IDs, so we need to search by payload
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        
        results = []
        for chunk_id in chunk_ids:
            points = self._client.scroll(
                collection_name=self.config.collection_name,
                scroll_filter=Filter(
                    must=[FieldCondition(
                        key="chunk_id",
                        match=MatchValue(value=chunk_id)
                    )]
                ),
                with_vectors=True,
                limit=1
            )[0]
            
            if points:
                p = points[0]
                results.append((chunk_id, p.vector, p.payload))
        
        return results
    
    async def count(self) -> int:
        """Get total count."""
        info = self._client.get_collection(self.config.collection_name)
        return info.points_count
    
    async def get_chunk_ids_by_file(self, file_path: str) -> List[str]:
        """Get all chunk IDs for a specific file."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        
        points, _ = self._client.scroll(
            collection_name=self.config.collection_name,
            scroll_filter=Filter(
                must=[FieldCondition(
                    key="file",
                    match=MatchValue(value=file_path)
                )]
            ),
            with_payload=True,
            limit=10000  # Reasonable limit
        )
        
        return [p.payload.get("chunk_id", str(p.id)) for p in points]


def create_vector_store(config: VectorStoreConfig) -> VectorStore:
    """Factory function to create the appropriate vector store."""
    if config.provider == VectorStoreProvider.QDRANT:
        return QdrantVectorStore(config)
    return InMemoryVectorStore(config)
