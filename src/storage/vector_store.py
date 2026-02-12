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
    QDRANT = "qdrant"
    IN_MEMORY = "in_memory"
    FAISS = "faiss"
    HYBRID = "hybrid"


class QuantizationType(str, Enum):
    NONE = "none"
    SCALAR_INT8 = "scalar_int8"
    PRODUCT = "product"
    BINARY = "binary"


@dataclass
class QuantizationConfig:
    quantization_type: QuantizationType = QuantizationType.NONE
    pq_subvectors: int = 8
    pq_bits: int = 8
    rerank_multiplier: int = 4


@dataclass
class FAISSConfig:
    index_type: str = "hnsw"  # "hnsw", "ivf", "flat"
    dimensions: int = 1024
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 128
    nprobe: int = 16
    nlist: int = 100
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    use_gpu: bool = True  # Automatically use GPU if available
    gpu_device_id: int = 0  # Which GPU to use


@dataclass
class VectorStoreConfig:
    provider: VectorStoreProvider = VectorStoreProvider.IN_MEMORY
    collection_name: str = "code_embeddings"
    dimensions: int = 1024
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    similarity_threshold: float = 0.7
    default_limit: int = 10
    use_quantization: bool = True
    faiss: FAISSConfig = field(default_factory=FAISSConfig)
    hybrid_alpha: float = 0.7


@dataclass
class SearchResult:
    chunk_id: str
    score: float
    metadata: Dict[str, Any]
    code: Optional[str] = None


class VectorStore(ABC):

    @abstractmethod
    async def initialize(self) -> None:
        pass

    @abstractmethod
    async def store_embeddings(
        self,
        chunks: List[Chunk],
        embeddings: List[EmbeddingResult]
    ) -> int:
        pass

    @abstractmethod
    async def search(
        self,
        query_embedding: List[float],
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        pass

    @abstractmethod
    async def delete(self, chunk_ids: List[str]) -> int:
        pass

    @abstractmethod
    async def get_by_ids(self, chunk_ids: List[str]) -> List[Tuple[str, List[float], Dict]]:
        pass

    @abstractmethod
    async def get_chunk_ids_by_file(self, file_path: str) -> List[str]:
        pass

    @abstractmethod
    async def count(self) -> int:
        pass


class InMemoryVectorStore(VectorStore):

    def __init__(self, config: Optional[VectorStoreConfig] = None):
        self.config = config or VectorStoreConfig()
        self._vectors: Dict[str, List[float]] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._code: Dict[str, str] = {}

    async def initialize(self) -> None:
        pass

    async def store_embeddings(
        self,
        chunks: List[Chunk],
        embeddings: List[EmbeddingResult]
    ) -> int:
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
        if not self._vectors:
            return []

        results = []
        for chunk_id, vector in self._vectors.items():
            if filters:
                metadata = self._metadata.get(chunk_id, {})
                if not self._matches_filters(metadata, filters):
                    continue

            score = self._cosine_similarity(query_embedding, vector)

            if score >= self.config.similarity_threshold:
                results.append(SearchResult(
                    chunk_id=chunk_id,
                    score=score,
                    metadata=self._metadata.get(chunk_id, {}),
                    code=self._code.get(chunk_id)
                ))

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]

    async def delete(self, chunk_ids: List[str]) -> int:
        deleted = 0
        for chunk_id in chunk_ids:
            if chunk_id in self._vectors:
                del self._vectors[chunk_id]
                self._metadata.pop(chunk_id, None)
                self._code.pop(chunk_id, None)
                deleted += 1
        return deleted

    async def get_by_ids(self, chunk_ids: List[str]) -> List[Tuple[str, List[float], Dict]]:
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
        return len(self._vectors)

    async def get_chunk_ids_by_file(self, file_path: str) -> List[str]:
        return [
            chunk_id for chunk_id, metadata in self._metadata.items()
            if metadata.get("file") == file_path
        ]

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        if len(a) != len(b):
            return 0.0
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)

    def _matches_filters(self, metadata: Dict, filters: Dict) -> bool:
        for key, value in filters.items():
            if key not in metadata:
                return False
            if metadata[key] != value:
                return False
        return True

    def clear(self):
        self._vectors.clear()
        self._metadata.clear()
        self._code.clear()


class FAISSVectorStore(VectorStore):

    def __init__(self, config: Optional[VectorStoreConfig] = None):
        self.config = config or VectorStoreConfig(provider=VectorStoreProvider.FAISS)
        self._faiss_config = self.config.faiss
        self._index = None
        self._id_map: Dict[int, str] = {}
        self._reverse_id_map: Dict[str, int] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._code: Dict[str, str] = {}
        self._next_id = 0
        self._faiss = None
        self._np = None
        self._gpu_resources = None
        self._is_trained = False  # Track if IVF index is trained

    async def initialize(self) -> None:
        try:
            import numpy as np
            self._np = np
        except ImportError:
            raise ImportError("numpy required for FAISS store. Install with: pip install numpy")

        try:
            import faiss
            self._faiss = faiss
        except ImportError:
            self._faiss = None

        dims = self._faiss_config.dimensions

        if self._faiss is not None:
            self._index = self._build_faiss_index(dims)
            # Transfer to GPU if available and enabled
            if self._faiss_config.use_gpu:
                self._index = self._move_to_gpu(self._index)
        else:
            self._index = None

    def _build_faiss_index(self, dims: int):
        faiss = self._faiss
        quant_cfg = self._faiss_config.quantization

        if self._faiss_config.index_type == "hnsw":
            base_index = faiss.IndexHNSWFlat(dims, self._faiss_config.hnsw_m)
            base_index.hnsw.efConstruction = self._faiss_config.hnsw_ef_construction
            base_index.hnsw.efSearch = self._faiss_config.hnsw_ef_search
        elif self._faiss_config.index_type == "ivf":
            quantizer = faiss.IndexFlatIP(dims)
            base_index = faiss.IndexIVFFlat(
                quantizer, dims, self._faiss_config.nlist
            )
            # IVF indexes require training before adding vectors
            self._is_trained = False
        else:
            base_index = faiss.IndexFlatIP(dims)
            self._is_trained = True

        if quant_cfg.quantization_type == QuantizationType.SCALAR_INT8:
            sq = faiss.IndexScalarQuantizer(
                dims, faiss.ScalarQuantizer.QT_8bit
            )
            if self._faiss_config.index_type == "hnsw":
                index = faiss.IndexHNSWSQ(
                    dims, faiss.ScalarQuantizer.QT_8bit, self._faiss_config.hnsw_m
                )
                index.hnsw.efConstruction = self._faiss_config.hnsw_ef_construction
                index.hnsw.efSearch = self._faiss_config.hnsw_ef_search
                return index
            return sq
        elif quant_cfg.quantization_type == QuantizationType.PRODUCT:
            pq_index = faiss.IndexPQ(
                dims, quant_cfg.pq_subvectors, quant_cfg.pq_bits
            )
            return pq_index
        elif quant_cfg.quantization_type == QuantizationType.BINARY:
            return faiss.IndexBinaryFlat(dims)

        self._is_trained = (self._faiss_config.index_type != "ivf")
        return base_index

    def _move_to_gpu(self, index):
        """Transfer FAISS index to GPU if available."""
        faiss = self._faiss
        if faiss is None:
            return index
        
        try:
            if hasattr(faiss, 'get_num_gpus') and faiss.get_num_gpus() > 0:
                if self._gpu_resources is None:
                    self._gpu_resources = faiss.StandardGpuResources()
                
                # Transfer to GPU
                gpu_index = faiss.index_cpu_to_gpu(
                    self._gpu_resources,
                    self._faiss_config.gpu_device_id,
                    index
                )
                return gpu_index
        except Exception as e:
            # GPU not available or transfer failed, continue with CPU
            import logging
            logging.getLogger(__name__).warning(f"GPU transfer failed: {e}. Using CPU index.")
            pass
        
        return index

    def _train_ivf_index(self, vectors: list):
        """Train IVF index with sample vectors."""
        np = self._np
        if self._is_trained or self._faiss_config.index_type != "ivf":
            return
        
        if not vectors or len(vectors) < self._faiss_config.nlist:
            # Not enough data to train yet
            return
        
        # Use subset for training (max 100k vectors)
        train_size = min(len(vectors), 100000)
        train_vecs = np.array(vectors[:train_size], dtype=np.float32)
        
        # Normalize
        norms = np.linalg.norm(train_vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        train_vecs = train_vecs / norms
        
        # Train
        self._index.train(train_vecs)
        self._is_trained = True
        
        # Set nprobe for search
        if hasattr(self._index, 'nprobe'):
            self._index.nprobe = self._faiss_config.nprobe

    async def store_embeddings(
        self,
        chunks: List[Chunk],
        embeddings: List[EmbeddingResult]
    ) -> int:
        np = self._np
        stored = 0
        vectors_to_add = []
        ids_to_add = []

        for chunk, result in zip(chunks, embeddings):
            if result.embedding and not result.error:
                vec = result.embedding
                internal_id = self._next_id
                self._next_id += 1
                self._id_map[internal_id] = chunk.id
                self._reverse_id_map[chunk.id] = internal_id
                self._metadata[chunk.id] = chunk.metadata
                self._code[chunk.id] = chunk.code
                vectors_to_add.append(vec)
                ids_to_add.append(internal_id)
                stored += 1

        if vectors_to_add and self._index is not None:
            vecs_np = np.array(vectors_to_add, dtype=np.float32)
            norms = np.linalg.norm(vecs_np, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            vecs_np = vecs_np / norms
            
            # Train IVF index if needed
            if self._faiss_config.index_type == "ivf" and not self._is_trained:
                self._train_ivf_index(vectors_to_add)
            
            self._index.add(vecs_np)
        elif vectors_to_add:
            for vec, iid in zip(vectors_to_add, ids_to_add):
                self._metadata.setdefault("__vectors__", {})

        return stored

    async def search(
        self,
        query_embedding: List[float],
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        np = self._np

        if self._index is not None:
            query_vec = np.array([query_embedding], dtype=np.float32)
            norm = np.linalg.norm(query_vec)
            if norm > 0:
                query_vec = query_vec / norm

            fetch_limit = limit * (self._faiss_config.quantization.rerank_multiplier
                                   if self._faiss_config.quantization.quantization_type != QuantizationType.NONE
                                   else 1)
            fetch_limit = min(fetch_limit, max(self._index.ntotal, 1))

            if self._index.ntotal == 0:
                return []

            distances, indices = self._index.search(query_vec, fetch_limit)

            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx == -1:
                    continue
                chunk_id = self._id_map.get(int(idx))
                if chunk_id is None:
                    continue

                meta = self._metadata.get(chunk_id, {})
                if filters and not self._matches_filters(meta, filters):
                    continue

                score = float(dist)
                if score < 0:
                    score = 1.0 / (1.0 + abs(score))

                if score >= self.config.similarity_threshold:
                    results.append(SearchResult(
                        chunk_id=chunk_id,
                        score=score,
                        metadata=meta,
                        code=self._code.get(chunk_id)
                    ))

            results.sort(key=lambda x: x.score, reverse=True)
            return results[:limit]
        else:
            fallback = InMemoryVectorStore(self.config)
            fallback._vectors = {cid: [] for cid in self._metadata if cid != "__vectors__"}
            fallback._metadata = {k: v for k, v in self._metadata.items() if k != "__vectors__"}
            fallback._code = dict(self._code)
            return await fallback.search(query_embedding, limit, filters)

    async def delete(self, chunk_ids: List[str]) -> int:
        deleted = 0
        for chunk_id in chunk_ids:
            if chunk_id in self._reverse_id_map:
                internal_id = self._reverse_id_map.pop(chunk_id)
                self._id_map.pop(internal_id, None)
                self._metadata.pop(chunk_id, None)
                self._code.pop(chunk_id, None)
                deleted += 1
        return deleted

    async def get_by_ids(self, chunk_ids: List[str]) -> List[Tuple[str, List[float], Dict]]:
        results = []
        for chunk_id in chunk_ids:
            if chunk_id in self._metadata and chunk_id != "__vectors__":
                results.append((
                    chunk_id,
                    [],
                    self._metadata.get(chunk_id, {})
                ))
        return results

    async def count(self) -> int:
        if self._index is not None:
            return self._index.ntotal
        return len(self._reverse_id_map)

    async def get_chunk_ids_by_file(self, file_path: str) -> List[str]:
        return [
            cid for cid, meta in self._metadata.items()
            if cid != "__vectors__" and meta.get("file") == file_path
        ]

    def _matches_filters(self, metadata: Dict, filters: Dict) -> bool:
        for key, value in filters.items():
            if key not in metadata:
                return False
            if metadata[key] != value:
                return False
        return True


class BM25SparseIndex:

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self._k1 = k1
        self._b = b
        self._inverted_index: Dict[str, Dict[str, float]] = {}
        self._doc_lengths: Dict[str, int] = {}
        self._avg_doc_length: float = 0.0
        self._total_docs: int = 0
        self._doc_code: Dict[str, str] = {}
        self._doc_metadata: Dict[str, Dict[str, Any]] = {}

    def _tokenize(self, text: str) -> List[str]:
        import re
        text = text.lower()
        tokens = re.findall(r'[a-z_][a-z0-9_]*', text)
        expanded = []
        for token in tokens:
            expanded.append(token)
            parts = token.split('_')
            if len(parts) > 1:
                expanded.extend(p for p in parts if len(p) > 1)
            import re as _re
            camel_parts = _re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)', token)
            if len(camel_parts) > 1:
                expanded.extend(p.lower() for p in camel_parts if len(p) > 1)
        return expanded

    def add_document(self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None, code: Optional[str] = None):
        tokens = self._tokenize(text)
        self._doc_lengths[doc_id] = len(tokens)
        self._total_docs += 1
        if self._total_docs > 0:
            self._avg_doc_length = sum(self._doc_lengths.values()) / self._total_docs
        if code is not None:
            self._doc_code[doc_id] = code
        if metadata is not None:
            self._doc_metadata[doc_id] = metadata

        term_freqs: Dict[str, int] = {}
        for token in tokens:
            term_freqs[token] = term_freqs.get(token, 0) + 1

        for term, freq in term_freqs.items():
            if term not in self._inverted_index:
                self._inverted_index[term] = {}
            self._inverted_index[term][doc_id] = float(freq)

    def remove_document(self, doc_id: str):
        if doc_id in self._doc_lengths:
            del self._doc_lengths[doc_id]
            self._total_docs = max(0, self._total_docs - 1)
            if self._total_docs > 0:
                self._avg_doc_length = sum(self._doc_lengths.values()) / self._total_docs
            else:
                self._avg_doc_length = 0.0

        self._doc_code.pop(doc_id, None)
        self._doc_metadata.pop(doc_id, None)

        for term in list(self._inverted_index.keys()):
            self._inverted_index[term].pop(doc_id, None)
            if not self._inverted_index[term]:
                del self._inverted_index[term]

    def search(self, query: str, limit: int = 10, filters: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        import math
        tokens = self._tokenize(query)
        if not tokens or self._total_docs == 0:
            return []

        scores: Dict[str, float] = {}

        for token in tokens:
            if token not in self._inverted_index:
                continue
            postings = self._inverted_index[token]
            df = len(postings)
            idf = math.log((self._total_docs - df + 0.5) / (df + 0.5) + 1.0)

            for doc_id, tf in postings.items():
                dl = self._doc_lengths.get(doc_id, 0)
                numerator = tf * (self._k1 + 1)
                denominator = tf + self._k1 * (1 - self._b + self._b * dl / max(self._avg_doc_length, 1.0))
                score = idf * (numerator / denominator)
                scores[doc_id] = scores.get(doc_id, 0.0) + score

        if not scores:
            return []

        max_score = max(scores.values())
        if max_score > 0:
            scores = {k: v / max_score for k, v in scores.items()}

        results = []
        for doc_id, score in scores.items():
            meta = self._doc_metadata.get(doc_id, {})
            if filters:
                skip = False
                for key, value in filters.items():
                    if key not in meta or meta[key] != value:
                        skip = True
                        break
                if skip:
                    continue
            results.append(SearchResult(
                chunk_id=doc_id,
                score=score,
                metadata=meta,
                code=self._doc_code.get(doc_id)
            ))

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]

    def count(self) -> int:
        return self._total_docs


class HybridVectorStore(VectorStore):

    def __init__(self, config: Optional[VectorStoreConfig] = None):
        self.config = config or VectorStoreConfig(provider=VectorStoreProvider.HYBRID)
        self._alpha = self.config.hybrid_alpha
        self._dense: VectorStore = InMemoryVectorStore(self.config)
        self._sparse: BM25SparseIndex = BM25SparseIndex()

    async def initialize(self) -> None:
        await self._dense.initialize()

    async def store_embeddings(
        self,
        chunks: List[Chunk],
        embeddings: List[EmbeddingResult]
    ) -> int:
        stored = await self._dense.store_embeddings(chunks, embeddings)
        for chunk in chunks:
            self._sparse.add_document(
                doc_id=chunk.id,
                text=chunk.code,
                metadata=chunk.metadata,
                code=chunk.code
            )
        return stored

    async def search(
        self,
        query_embedding: List[float],
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        query_text: Optional[str] = None,
        alpha: Optional[float] = None
    ) -> List[SearchResult]:
        effective_alpha = alpha if alpha is not None else self._alpha
        fetch_limit = min(limit * 3, 100)

        dense_results = await self._dense.search(query_embedding, fetch_limit, filters)

        sparse_results = []
        if query_text:
            sparse_results = self._sparse.search(query_text, fetch_limit, filters)

        if not sparse_results:
            return dense_results[:limit]
        if not dense_results:
            return sparse_results[:limit]

        dense_scores: Dict[str, float] = {}
        dense_data: Dict[str, SearchResult] = {}
        for r in dense_results:
            dense_scores[r.chunk_id] = r.score
            dense_data[r.chunk_id] = r

        sparse_scores: Dict[str, float] = {}
        sparse_data: Dict[str, SearchResult] = {}
        for r in sparse_results:
            sparse_scores[r.chunk_id] = r.score
            sparse_data[r.chunk_id] = r

        all_ids = set(dense_scores.keys()) | set(sparse_scores.keys())
        combined: List[SearchResult] = []

        for chunk_id in all_ids:
            d_score = dense_scores.get(chunk_id, 0.0)
            s_score = sparse_scores.get(chunk_id, 0.0)
            final_score = effective_alpha * d_score + (1.0 - effective_alpha) * s_score

            ref = dense_data.get(chunk_id) or sparse_data.get(chunk_id)
            combined.append(SearchResult(
                chunk_id=chunk_id,
                score=final_score,
                metadata=ref.metadata if ref else {},
                code=ref.code if ref else None
            ))

        combined.sort(key=lambda x: x.score, reverse=True)
        return combined[:limit]

    async def delete(self, chunk_ids: List[str]) -> int:
        deleted = await self._dense.delete(chunk_ids)
        for chunk_id in chunk_ids:
            self._sparse.remove_document(chunk_id)
        return deleted

    async def get_by_ids(self, chunk_ids: List[str]) -> List[Tuple[str, List[float], Dict]]:
        return await self._dense.get_by_ids(chunk_ids)

    async def count(self) -> int:
        return await self._dense.count()

    async def get_chunk_ids_by_file(self, file_path: str) -> List[str]:
        return await self._dense.get_chunk_ids_by_file(file_path)


class BidirectionalEntityIndex:

    def __init__(self):
        self._entity_to_chunks: Dict[str, set] = {}
        self._chunk_to_entities: Dict[str, set] = {}

    def add_mapping(self, entity_id: str, chunk_id: str):
        if entity_id not in self._entity_to_chunks:
            self._entity_to_chunks[entity_id] = set()
        self._entity_to_chunks[entity_id].add(chunk_id)

        if chunk_id not in self._chunk_to_entities:
            self._chunk_to_entities[chunk_id] = set()
        self._chunk_to_entities[chunk_id].add(entity_id)

    def remove_entity(self, entity_id: str):
        chunks = self._entity_to_chunks.pop(entity_id, set())
        for chunk_id in chunks:
            if chunk_id in self._chunk_to_entities:
                self._chunk_to_entities[chunk_id].discard(entity_id)
                if not self._chunk_to_entities[chunk_id]:
                    del self._chunk_to_entities[chunk_id]

    def remove_chunk(self, chunk_id: str):
        entities = self._chunk_to_entities.pop(chunk_id, set())
        for entity_id in entities:
            if entity_id in self._entity_to_chunks:
                self._entity_to_chunks[entity_id].discard(chunk_id)
                if not self._entity_to_chunks[entity_id]:
                    del self._entity_to_chunks[entity_id]

    def get_chunks_for_entity(self, entity_id: str) -> List[str]:
        return list(self._entity_to_chunks.get(entity_id, set()))

    def get_entities_for_chunk(self, chunk_id: str) -> List[str]:
        return list(self._chunk_to_entities.get(chunk_id, set()))

    def get_related_chunks(self, chunk_id: str) -> List[str]:
        entities = self._chunk_to_entities.get(chunk_id, set())
        related: set = set()
        for entity_id in entities:
            related.update(self._entity_to_chunks.get(entity_id, set()))
        related.discard(chunk_id)
        return list(related)

    def count_entities(self) -> int:
        return len(self._entity_to_chunks)

    def count_chunks(self) -> int:
        return len(self._chunk_to_entities)


class QdrantVectorStore(VectorStore):

    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self._client = None

    async def initialize(self) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams, QuantizationConfig as QdrantQuantConfig, ScalarQuantization
        except ImportError:
            raise ImportError("qdrant-client required. Install with: pip install qdrant-client")

        if self.config.qdrant_url:
            self._client = QdrantClient(
                url=self.config.qdrant_url,
                api_key=self.config.qdrant_api_key
            )
        else:
            self._client = QdrantClient(":memory:")

        collections = self._client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.config.collection_name not in collection_names:
            vector_params = VectorParams(
                size=self.config.dimensions,
                distance=Distance.COSINE
            )

            quantization = None
            if self.config.use_quantization:
                quantization = QdrantQuantConfig(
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
        from qdrant_client.models import PointStruct

        points = []
        for chunk, result in zip(chunks, embeddings):
            if result.embedding and not result.error:
                points.append(PointStruct(
                    id=hash(chunk.id) % (10**18),
                    vector=result.embedding,
                    payload={
                        "chunk_id": chunk.id,
                        "code": chunk.code[:1000],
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
        from qdrant_client.models import Filter, FieldCondition, MatchValue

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
        info = self._client.get_collection(self.config.collection_name)
        return info.points_count

    async def get_chunk_ids_by_file(self, file_path: str) -> List[str]:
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
            limit=10000
        )

        return [p.payload.get("chunk_id", str(p.id)) for p in points]


def create_vector_store(config: Optional[VectorStoreConfig] = None) -> VectorStore:
    if config is None:
        config = VectorStoreConfig()
    if config.provider == VectorStoreProvider.QDRANT:
        return QdrantVectorStore(config)
    if config.provider == VectorStoreProvider.FAISS:
        return FAISSVectorStore(config)
    if config.provider == VectorStoreProvider.HYBRID:
        return HybridVectorStore(config)
    return InMemoryVectorStore(config)
