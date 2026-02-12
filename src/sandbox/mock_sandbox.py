
import os
import asyncio
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

from src.models.symbols import (
    Symbol, FileParseResult, IndexResult, LSPEnrichment, Chunk
)
from src.indexing.tree_sitter_parser import TreeSitterParser, EXTENSION_TO_LANGUAGE
from src.indexing.lsp_client import BaseLSPClient, MockLSPClient, StdioLSPClient, create_lsp_client
from src.indexing.symbol_operator import (
    SymbolOperator, SymbolMatch, CodeEdit, ReferencingSymbol, SymbolSearchScope
)

from src.embeddings.embedding_generator import EmbeddingGenerator, EmbeddingConfig, EmbeddingProvider
from src.embeddings.chunker import FunctionLevelChunker, ParentAwareChunker, ChunkingConfig
from src.storage.vector_store import VectorStore, VectorStoreConfig, InMemoryVectorStore, create_vector_store
from src.storage.metadata_store import MetadataStore, FileBasedMetadataStore, FileMetadata, IndexState

# Graph RAG components
from src.graph.schema import NodeType, EdgeType, GraphNode, GraphQuery, GraphSearchResult
from src.graph.store import GraphStore, InMemoryGraphStore, create_graph_store
from src.graph.builder import GraphBuilder, build_graph_from_index
from src.graph.retriever import (
    HybridRetriever, HybridSearchConfig, SearchStrategy, 
    RetrievalResult, create_hybrid_retriever
)

# GraphRAG pipeline components
from src.graph.graphrag import (
    GraphRAGPipeline, GraphRAGConfig, GraphRAGState, SearchMode as GraphRAGSearchMode
)

# Core infrastructure
from src.core.circuit_breaker import CircuitBreaker, CircuitState, CircuitBreakerConfig
from src.core.security import QuerySanitizer, ContextSizeLimiter
from src.core.observability import QueryTracer, MetricsCollector, TraceContext, SpanKind
from src.graph.query_intelligence import IntentClassifier, ContextReranker, RetrievalPolicyEngine
from src.llm.client import LLMClient, LLMConfig


logger = logging.getLogger(__name__)


class SandboxConfig:
    """Configuration for sandbox creation."""
    
    def __init__(
        self,
        languages: Optional[List[str]] = None,
        use_real_lsp: bool = False,
        exclude_patterns: Optional[List[str]] = None,
        embedding_provider: EmbeddingProvider = EmbeddingProvider.MOCK,
        storage_dir: str = ".orydle",
        enable_graph: bool = True,
        graph_persist_path: Optional[str] = None,
        # GraphRAG configuration
        graphrag_enable_llm_extraction: bool = True,
        graphrag_extraction_concurrency: int = 3,
        graphrag_leiden_resolution: float = 1.0,
        graphrag_max_community_levels: int = 3,
        graphrag_generate_reports: bool = True
    ):
        self.languages = languages or ["python", "typescript", "javascript"]
        self.use_real_lsp = use_real_lsp
        self.exclude_patterns = exclude_patterns or [
            "node_modules", ".git", "__pycache__", "venv", ".venv", 
            "dist", "build", ".next", "coverage"
        ]
        self.embedding_provider = embedding_provider
        self.storage_dir = storage_dir
        self.enable_graph = enable_graph
        self.graph_persist_path = graph_persist_path
        
        # GraphRAG settings
        self.graphrag_enable_llm_extraction = graphrag_enable_llm_extraction
        self.graphrag_extraction_concurrency = graphrag_extraction_concurrency
        self.graphrag_leiden_resolution = graphrag_leiden_resolution
        self.graphrag_max_community_levels = graphrag_max_community_levels
        self.graphrag_generate_reports = graphrag_generate_reports
    
    def get_graphrag_config(self) -> GraphRAGConfig:
        """Get GraphRAG configuration from sandbox config."""
        return GraphRAGConfig(
            enable_llm_extraction=self.graphrag_enable_llm_extraction,
            extraction_concurrency=self.graphrag_extraction_concurrency,
            leiden_resolution=self.graphrag_leiden_resolution,
            max_community_levels=self.graphrag_max_community_levels,
            generate_reports=self.graphrag_generate_reports
        )


# Track which LSP warnings have been shown (module-level to persist across instances)
_lsp_warnings_shown: set = set()

class MockSandbox:
    """
    Mock sandbox for local development and testing.
    
    Provides the same interface as Daytona sandbox but runs locally.
    Includes Graph RAG layer for hybrid retrieval.
    
    Useful for:

    - Development without Daytona setup
    - Unit testing
    - CI/CD pipelines
    """
    
    def __init__(
        self,
        workspace_path: str,
        config: Optional[SandboxConfig] = None
    ):
        """
        Initialize mock sandbox.
        
        Args:
            workspace_path: Path to the code directory
            config: Sandbox configuration
        """
        self.workspace_path = os.path.abspath(workspace_path)
        self.config = config or SandboxConfig()
        
        # Core components
        self.parser = TreeSitterParser(cache_enabled=True)
        self._lsp_clients: Dict[str, BaseLSPClient] = {}
        
        # Embedding pipeline components
        self.chunker = ParentAwareChunker(ChunkingConfig())
        self.embed_gen = EmbeddingGenerator(EmbeddingConfig(provider=self.config.embedding_provider))
        self.vector_store = create_vector_store(VectorStoreConfig())
        self.metadata_store = FileBasedMetadataStore(self.config.storage_dir)
        
        # Graph RAG components
        if self.config.enable_graph:
            self.graph_store: GraphStore = create_graph_store(
                store_type="memory",
                persist_path=self.config.graph_persist_path
            )
            self.graph_builder: Optional[GraphBuilder] = None
            self.retriever: Optional[HybridRetriever] = None
        else:
            self.graph_store = None
            self.graph_builder = None
            self.retriever = None
        
        # GraphRAG pipeline components (Microsoft GraphRAG style)
        self.graphrag_pipeline: Optional[GraphRAGPipeline] = None
        self.graphrag_state: Optional[GraphRAGState] = None
        self.graphrag_config: Optional[GraphRAGConfig] = None
        
        # Symbol operations (code manipulation capabilities)
        self.symbol_operator: Optional[SymbolOperator] = None
        
        # Core infrastructure
        self._query_sanitizer = QuerySanitizer()
        self._context_limiter = ContextSizeLimiter(max_tokens=8000)
        self._query_tracer = QueryTracer()
        self._metrics = MetricsCollector()
        self._intent_classifier = IntentClassifier()
        self._context_reranker = ContextReranker()
        self._cb_vector = CircuitBreaker(
            service_name="vector_store",
            config=CircuitBreakerConfig(failure_threshold=5, recovery_timeout_sec=30.0)
        )
        self._cb_llm = CircuitBreaker(
            service_name="llm",
            config=CircuitBreakerConfig(failure_threshold=3, recovery_timeout_sec=60.0)
        )
        
        # Intelligence & LLM
        self._policy_engine = RetrievalPolicyEngine()
        self.llm_client = LLMClient(LLMConfig(), memory_manager=None)
        
        if self.config.enable_graph:
            self.retriever = create_hybrid_retriever(
                self.vector_store,
                self.graph_store,
                self.embed_gen,
                self.llm_client
            )
        
        # State
        self.id = f"mock_sandbox_{Path(workspace_path).name}"
        self.status = "created"
        self.index_result: Optional[IndexResult] = None
        self.created_at = datetime.now()
    
    async def initialize(self):
        """Initialize the sandbox (start LSP servers if configured)."""
        self.status = "initializing"
        
        if self.config.use_real_lsp:
            # Start LSP servers for each language
            for lang in self.config.languages:
                try:
                    client = create_lsp_client(lang, mock=False)
                    await client.initialize(self.workspace_path)
                    self._lsp_clients[lang] = client
                except Exception as e:
                    # Only show warning once per language to reduce noise

                    if lang not in _lsp_warnings_shown:
                        print(f"Note: {lang} LSP not available ({e}). Code intelligence for {lang} files will be limited.")
                        _lsp_warnings_shown.add(lang)
        
        # Initialize symbol operator for code manipulation
        self.symbol_operator = SymbolOperator(
            parser=self.parser,
            workspace_path=self.workspace_path
        )
        await self.symbol_operator.initialize(self.workspace_path)
        
        self.status = "running"
        return self
    
    async def shutdown(self):
        """Shutdown the sandbox."""
        self.status = "stopping"
        
        # Shutdown LSP clients
        for client in self._lsp_clients.values():
            await client.shutdown()
        
        self._lsp_clients.clear()
        
        # Clear symbol operator cache
        if self.symbol_operator:
            self.symbol_operator.clear_cache()
        
        self.status = "stopped"
    
    async def parse_repository(self) -> List[FileParseResult]:
        """
        Parse all source files in the workspace.
        
        Returns:
            List of FileParseResult for each parsed file
        """
        results = self.parser.parse_directory(
            self.workspace_path,
            languages=self.config.languages,

            exclude_patterns=self.config.exclude_patterns
        )
        return results
    
    async def index(self, incremental: bool = True) -> IndexResult:
        """
        Run full indexing pipeline (incremental by default).
        
        Steps:
        1. Detect changed files using MetadataStore
        2. Parse only changed files with Tree-sitter
        3. Create chunks for new/changed files
        4. Generate embeddings for new chunks
        5. Store in VectorStore and MetadataStore
        
        Returns:
            IndexResult with all parsed files and symbols
        """
        import time
        start_time = time.time()
        self.status = "indexing"
        
        # 1. Get current file hashes for change detection
        current_files = []
        for root, _, files in os.walk(self.workspace_path):
            # Apply exclude patterns
            if any(p in root for p in self.config.exclude_patterns):
                continue
                
            for file in files:
                if any(file.endswith(ext) for lang in self.config.languages for ext in EXTENSION_TO_LANGUAGE if EXTENSION_TO_LANGUAGE[ext] == lang):
                    current_files.append(os.path.join(root, file))
        
        current_hashes = {}
        for file_path in current_files:
            rel_path = os.path.relpath(file_path, self.workspace_path)
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                current_hashes[rel_path] = FileParseResult.compute_file_hash(content)
        
        # 2. Detect changed files
        changed_files = await self.metadata_store.get_changed_files(self.workspace_path, current_hashes)
        
        # Check if graph needs rebuilding (empty but files exist)
        graph_needs_rebuild = (
            self.config.enable_graph and 
            self.graph_store and 
            self.graph_store.get_stats()["node_count"] == 0 and
            len(current_files) > 0
        )
        
        if not changed_files and incremental and not graph_needs_rebuild:
            self.status = "indexed"
            # Return zero-count result since no files were processed in this run
            return IndexResult(
                sandbox_id=self.id,
                workspace_path=self.workspace_path,
                file_count=0,
                symbol_count=0,
                duration_ms=(time.time() - start_time) * 1000,
                timestamp=datetime.now()
            )
        
        # If graph needs rebuild but no files changed, force re-parse all
        if graph_needs_rebuild and not changed_files:
            changed_files = list(current_hashes.keys())

        # 3. Delete old embeddings for changed files (for true incremental updates)
        if incremental and changed_files:
            for rel_path in changed_files:
                # Get old chunks for this file and delete them using the proper API
                # Note: chunk metadata stores absolute paths, so we need to use abs_path
                abs_path = os.path.join(self.workspace_path, rel_path)
                old_chunks_to_delete = await self.vector_store.get_chunk_ids_by_file(abs_path)
                if old_chunks_to_delete:
                    await self.vector_store.delete(old_chunks_to_delete)
        
        # 4. Parse changed files
        all_file_results = []
        for rel_path in changed_files:
            abs_path = os.path.join(self.workspace_path, rel_path)
            try:
                result = self.parser.parse_file(abs_path)
                # Correct file path to relative for serialization
                result.file = rel_path
                all_file_results.append(result)
            except Exception as e:
                print(f"Error parsing {rel_path}: {e}")

        # 5. Chunk changed files and generate embeddings
        all_chunks = []
        for file_result in all_file_results:
            abs_path = os.path.join(self.workspace_path, file_result.file)
            with open(abs_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                chunks = self.chunker.chunk_file(file_result, content)
                all_chunks.extend(chunks)
        
        if all_chunks:
            # Generate embeddings
            embedding_results = await self.embed_gen.generate_embeddings(all_chunks)
            
            # 6. Store in vector store
            await self.vector_store.store_embeddings(all_chunks, embedding_results)
            
            # 7. Update metadata for changed files
            for file_result in all_file_results:
                # Count chunks for this file
                file_chunks = [c for c in all_chunks if c.metadata.get("file") == file_result.file]
                
                metadata = FileMetadata(
                    file_path=file_result.file,
                    file_hash=file_result.hash,
                    language=file_result.language,
                    symbol_count=len(file_result.symbols),
                    import_count=len(file_result.imports),
                    export_count=len(file_result.exports),
                    chunk_count=len(file_chunks),
                    embedding_model=self.embed_gen.config.model
                )
                await self.metadata_store.set_file_metadata(self.workspace_path, metadata)
        
        # Finalize IndexResult
        total_symbols = sum(len(f.symbols) for f in all_file_results)
        total_imports = sum(len(f.imports) for f in all_file_results)
        total_exports = sum(len(f.exports) for f in all_file_results)
        errors = [err for f in all_file_results for err in f.errors]

        self.index_result = IndexResult(
            sandbox_id=self.id,
            workspace_path=self.workspace_path,
            file_count=len(all_file_results),
            symbol_count=total_symbols,
            import_count=total_imports,
            export_count=total_exports,
            files=all_file_results,
            errors=errors,
            duration_ms=(time.time() - start_time) * 1000,
            timestamp=datetime.now()
        )
        
        if self.config.enable_graph and self.graph_store:
            self.graph_builder = GraphBuilder(self.graph_store)
            
            # Incremental Update Strategy
            graph_node_count = self.graph_store.get_stats().get("node_count", 0)
            
            if incremental and graph_node_count > 0:
                # Update only changed files (remove stale, add new)
                for file_result in all_file_results:
                    self.graph_builder.update_file(file_result, self.id)
            else:
                # Full rebuild
                self.graph_builder.build_from_index(self.index_result, repo_id=self.id)
            
            # Link graph nodes to chunks for bidirectional lookup
            self._link_nodes_to_chunks(all_chunks)

            self.retriever = create_hybrid_retriever(
                vector_store=self.vector_store,
                graph_store=self.graph_store,
                embedding_generator=self.embed_gen,
                graphrag_pipeline=self.graphrag_pipeline,
                graphrag_state=self.graphrag_state,
                llm_client=self.llm_client
            )
        
        # Save index state
        state = IndexState(
            sandbox_id=self.id,
            workspace_path=self.workspace_path,
            total_files=len(current_hashes),
            total_symbols=total_symbols, # This should ideally be aggregated across all files
            total_chunks=len(all_chunks),  # This should ideally be aggregated across all files
            embedding_model=self.embed_gen.config.model,
            file_states=current_hashes
        )
        await self.metadata_store.save_index_state(state)
        
        self.status = "indexed"
        return self.index_result
    
    def _link_nodes_to_chunks(self, chunks: List[Chunk]):
        """Link graph nodes to their corresponding chunks for bidirectional access."""
        if not self.graph_builder:
            return
        
        for chunk in chunks:
            chunk_id = chunk.id
            metadata = chunk.metadata
            
            # Symbol chunks have a direct node mapping
            symbol_name = metadata.get("name")
            file_path = metadata.get("file")
            
            if symbol_name and file_path:
                # Find the corresponding graph node
                # Node ID format: {repo}:{file}:{type}:{name}
                node_type = metadata.get("type", "function")
                potential_node_id = f"{self.id}:{file_path}:{node_type}:{symbol_name}"
                
                # Check if node exists
                node = self.graph_store.get_node(potential_node_id)
                if node:
                    self.graph_builder.link_node_to_chunk(node.id, chunk_id)
                else:
                    # Try searching for the node by name
                    from src.graph.schema import GraphQuery
                    query = GraphQuery(text=symbol_name, repos=[self.id], limit=5)
                    results = self.graph_store.search_nodes(query)
                    for result in results:
                        if result.node.name == symbol_name and result.node.file == file_path:
                            self.graph_builder.link_node_to_chunk(result.node.id, chunk_id)
                            break
    
    async def enrich_symbols(
        self, 
        symbols: List[Symbol],
        sample_rate: float = 1.0
    ) -> List[LSPEnrichment]:
        """
        Enrich symbols with LSP information.
        
        Args:
            symbols: Symbols to enrich
            sample_rate: Fraction of symbols to query (0.0-1.0)
            
        Returns:
            List of LSPEnrichment for each symbol
        """
        enrichments = []
        
        for i, symbol in enumerate(symbols):
            # Apply sampling
            if sample_rate < 1.0 and hash(symbol.id) % 100 >= sample_rate * 100:
                continue
            
            # Get appropriate LSP client
            lang = EXTENSION_TO_LANGUAGE.get(Path(symbol.file).suffix, None)
            client = self._lsp_clients.get(lang)
            
            if client:
                try:
                    enrichment = await client.enrich_symbol(symbol)
                    enrichments.append(enrichment)
                except Exception as e:
                    print(f"Warning: LSP enrichment failed for {symbol.name}: {e}")
            else:
                # Use mock enrichment
                mock_client = MockLSPClient()
                enrichment = await mock_client.enrich_symbol(symbol)
                enrichments.append(enrichment)
        
        return enrichments
    
    async def read_file(self, file_path: str) -> str:
        """Read a file from the workspace."""
        abs_path = os.path.join(self.workspace_path, file_path)
        with open(abs_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    async def write_file(self, file_path: str, content: str):
        """Write a file to the workspace."""
        abs_path = os.path.join(self.workspace_path, file_path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, 'w', encoding='utf-8') as f:
            f.write(content)
    
    async def execute(self, command: str) -> Dict[str, Any]:
        """
        Execute a command in the workspace.
        
        Args:
            command: Shell command to run
            
        Returns:
            Dict with stdout, stderr, and return code
        """
        import subprocess
        
        result = subprocess.run(
            command,
            shell=True,
            cwd=self.workspace_path,
            capture_output=True,
            text=True,
            timeout=60
        )
        
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get sandbox statistics."""
        stats = {
            "id": self.id,
            "workspace": self.workspace_path,
            "status": self.status,
            "created_at": self.created_at.isoformat(),
            "parser_cache": self.parser.get_cache_stats(),
            "lsp_clients": list(self._lsp_clients.keys()),
            "graph_enabled": self.config.enable_graph
        }
        
        if self.index_result:
            stats["index"] = {
                "file_count": self.index_result.file_count,
                "symbol_count": self.index_result.symbol_count,
                "import_count": self.index_result.import_count,
                "export_count": self.index_result.export_count,
                "errors": len(self.index_result.errors),
                "duration_ms": self.index_result.duration_ms
            }
        
        if self.graph_store:
            stats["graph"] = self.graph_store.get_stats()
        
        return stats
    
    # ============ Graph RAG Methods ============
    
    async def search(
        self,
        query: str,
        strategy: SearchStrategy = SearchStrategy.HYBRID,
        top_k: int = 10
    ) -> List[RetrievalResult]:
        if not self.retriever:
            raise RuntimeError("Graph not initialized. Run index() first or enable_graph=True")

        # 1. Sanitize query (returns str or raises SecurityError)
        try:
            safe_query = self._query_sanitizer.sanitize(query)
        except Exception as e:
            logger.warning(f"Query sanitization raised: {e}")
            safe_query = query.strip()

        # 2. Start trace
        trace = self._query_tracer.start_trace(safe_query)

        try:
            # 3. Classify intent
            span_intent = trace.create_span("intent_classification", kind=SpanKind.INTERNAL)
            intent_result = self._intent_classifier.classify(safe_query)
            span_intent.finish()

            # 4. Configure retrieval based on policy
            policy = self._policy_engine.get_policy(intent_result)
            
            # SEMANTIC ROUTING: Optimize strategy based on query intent and scope
            optimized_strategy = strategy
            if intent_result.scope in [QueryScope.FUNCTION, QueryScope.CLASS, QueryScope.FILE]:
                # Specific lookups: Use local graph search, skip global communities
                optimized_strategy = SearchStrategy.GRAPH_ONLY if strategy == SearchStrategy.AUTO else strategy
                policy.use_community_context = False
            elif intent_result.intent == QueryIntent.ARCHITECTURE:
                # Architecture questions: Use GraphRAG global search, skip fine-grained vector search
                optimized_strategy = SearchStrategy.GRAPHRAG_GLOBAL
                policy.use_community_context = True
            elif intent_result.intent in [QueryIntent.EXPLANATION, QueryIntent.DEBUGGING]:
                # Explanations/debugging: Hybrid approach with full context
                optimized_strategy = SearchStrategy.HYBRID
                policy.use_community_context = True
            
            config = HybridSearchConfig(
                top_k=top_k,
                repos=[self.id],
                include_community_context=(
                    policy.use_community_context
                    and self.graphrag_state is not None
                    and self.graphrag_state.communities is not None
                ),
                use_hyde=policy.use_hyde,
                decompose=policy.decompose
            )

            span_retrieval = trace.create_span("retrieval", kind=SpanKind.RETRIEVAL)
            try:
                results = await self._cb_vector.call(
                    self.retriever.retrieve,
                    safe_query, strategy=strategy, config=config
                )
            except Exception as e:
                logger.error(f"Vector retrieval failed (circuit breaker): {e}")
                self._metrics.increment("retrieval.failures")
                span_retrieval.finish(error=str(e))
                results = []
            else:
                span_retrieval.finish()

            # 5. Rerank results
            if results:
                span_rerank = trace.create_span("reranking", kind=SpanKind.INTERNAL)
                # Convert RetrievalResult list to dicts for reranker
                result_dicts = [
                    {"content": r.content, "score": r.score, "metadata": r.metadata}
                    for r in results
                ]
                reranked = self._context_reranker.rerank(
                    results=result_dicts,
                    query=safe_query,
                    classified_query=intent_result,
                    max_results=top_k
                )
                span_rerank.finish()
                # reranked is List[RankedResult]; we return original results in new order
                # Map back to original results by index
                results = [
                    results[rr.original_index]
                    for rr in reranked
                    if rr.original_index < len(results)
                ]

            # 6. Record metrics
            self._metrics.increment("queries.total")
            self._metrics.record("results.count", len(results))

            return results
        finally:
            self._query_tracer.finish_trace(trace.trace_id)
    
    def search_graph(
        self, 
        query: str, 
        node_types: Optional[List[NodeType]] = None,
        limit: int = 20
    ) -> List[GraphSearchResult]:
        """
        Search the code graph directly by text.
        
        Args:
            query: Text to search for (e.g., "AWS", "S3", "authentication")
            node_types: Filter by node types
            limit: Max results
            
        Returns:
            List of matching graph nodes
        """
        if not self.graph_store:
            raise RuntimeError("Graph not initialized. Run index() first or enable_graph=True")
        
        graph_query = GraphQuery(
            text=query,
            node_types=node_types,
            repos=[self.id],
            limit=limit
        )
        return self.graph_store.search_nodes(graph_query)
    
    def get_node(self, node_id: str) -> Optional[GraphNode]:
        """Get a graph node by ID."""
        if not self.graph_store:
            return None
        return self.graph_store.get_node(node_id)
    
    def get_neighbors(
        self, 
        node_id: str, 
        edge_types: Optional[List[EdgeType]] = None
    ) -> List[tuple]:
        """
        Get neighbors of a node in the graph.
        
        Args:
            node_id: Node to find neighbors for
            edge_types: Filter by edge types (e.g., [EdgeType.CALLS, EdgeType.IMPORTS])
            
        Returns:
            List of (neighbor_node, edge) tuples
        """
        if not self.graph_store:
            return []
        return self.graph_store.get_neighbors(node_id, edge_types=edge_types)
    
    async def find_related(
        self, 
        node_id: str, 
        max_depth: int = 2
    ) -> List[RetrievalResult]:
        """
        Find code related to a given node via graph traversal.
        
        Args:
            node_id: Starting node (e.g., function ID)
            max_depth: How far to traverse
            
        Returns:
            Related code as RetrievalResult
        """
        if not self.retriever:
            raise RuntimeError("Graph not initialized. Run index() first")
        
        return await self.retriever.find_related(node_id, max_depth=max_depth)
    
    async def find_callers(self, symbol_id: str) -> List[RetrievalResult]:
        """Find all code that calls a given function/method."""
        if not self.retriever:
            raise RuntimeError("Graph not initialized. Run index() first")
        return await self.retriever.find_callers(symbol_id)
    
    def add_api_endpoint(
        self,
        method: str,
        path: str,
        handler_symbol_id: Optional[str] = None
    ) -> GraphNode:
        """
        Register an API endpoint in the graph.
        
        Args:
            method: HTTP method (GET, POST, etc.)
            path: API path (/api/users, etc.)
            handler_symbol_id: Symbol ID of the handler function
            
        Returns:
            The created API endpoint node
        """
        if not self.graph_builder:
            raise RuntimeError("Graph not initialized. Run index() first")
        
        return self.graph_builder.add_api_endpoint(
            repo_id=self.id,
            method=method,
            path=path,
            handler_symbol_id=handler_symbol_id
        )
    
    def add_cross_repo_api_call(
        self,
        caller_symbol_id: str,
        method: str,
        endpoint_path: str
    ) -> None:
        """
        Record a cross-repository API call.
        
        Args:
            caller_symbol_id: Symbol making the API call
            method: HTTP method
            endpoint_path: API path being called
        """
        if not self.graph_builder:
            raise RuntimeError("Graph not initialized. Run index() first")
        
        self.graph_builder.add_cross_repo_api_call(
            caller_symbol_id=caller_symbol_id,
            method=method,
            endpoint_path=endpoint_path
        )
    
    # ============ Symbol Operations (Serena Feature Implementations) ============
    
    async def find_symbol(
        self,
        name: str,
        file_path: Optional[str] = None,
        symbol_type: Optional[str] = None,
        scope: str = "workspace",
        fuzzy: bool = False,
        limit: int = 50
    ) -> List[SymbolMatch]:
        """
        Find symbols by name across the workspace.
        
        This implements the Serena Feature gap: cross-file symbol search.
        
        Args:
            name: Symbol name to search for
            file_path: Restrict to specific file (optional)
            symbol_type: Filter by type (function, class, method, etc.)
            scope: Search scope (file, directory, workspace)
            fuzzy: Enable fuzzy matching
            limit: Maximum results
            
        Returns:
            List of SymbolMatch objects sorted by relevance
        """
        if not self.symbol_operator:
            raise RuntimeError("Symbol operator not initialized. Call initialize() first.")
        
        from src.models.symbols import SymbolType as SymType
        
        # Convert string type to enum
        sym_type = None
        if symbol_type:
            try:
                sym_type = SymType(symbol_type.lower())
            except ValueError:
                pass
        
        # Convert scope string to enum
        scope_enum = {
            "file": SymbolSearchScope.FILE,
            "directory": SymbolSearchScope.DIRECTORY,
            "workspace": SymbolSearchScope.WORKSPACE
        }.get(scope, SymbolSearchScope.WORKSPACE)
        
        return await self.symbol_operator.find_symbol(
            name=name,
            file_path=file_path,
            symbol_type=sym_type,
            scope=scope_enum,
            fuzzy=fuzzy,
            limit=limit
        )
    
    async def insert_after_symbol(
        self,
        symbol_id: str,
        code: str,
        preserve_indentation: bool = True,
        apply: bool = False
    ) -> Optional[CodeEdit]:
        """
        Insert code after a symbol.
        
        This implements the Serena Feature gap: code insertion capability.
        
        Args:
            symbol_id: Symbol ID (format: file:line:name)
            code: Code to insert
            preserve_indentation: Match symbol's indentation
            apply: Apply changes immediately (otherwise preview only)
            
        Returns:
            CodeEdit describing the change, or None if symbol not found
        """
        if not self.symbol_operator:
            raise RuntimeError("Symbol operator not initialized. Call initialize() first.")
        
        edit = await self.symbol_operator.insert_after_symbol(
            symbol_id=symbol_id,
            code=code,
            preserve_indentation=preserve_indentation
        )
        
        if edit and apply:
            await self.symbol_operator.apply_edit(edit)
            # Refresh symbol index after modification
            self.symbol_operator.clear_cache()
            await self.symbol_operator.initialize(self.workspace_path)
        
        return edit
    
    async def replace_symbol(
        self,
        symbol_id: str,
        new_code: str,
        preserve_docstring: bool = False,
        apply: bool = False
    ) -> Optional[CodeEdit]:
        """
        Replace a symbol's implementation with new code.
        
        This implements the Serena Feature gap: symbol replacement capability.
        
        Args:
            symbol_id: Symbol ID (format: file:line:name)
            new_code: New implementation code
            preserve_docstring: Keep existing docstring if present
            apply: Apply changes immediately (otherwise preview only)
            
        Returns:
            CodeEdit describing the change, or None if symbol not found
        """
        if not self.symbol_operator:
            raise RuntimeError("Symbol operator not initialized. Call initialize() first.")
        
        edit = await self.symbol_operator.replace_symbol(
            symbol_id=symbol_id,
            new_code=new_code,
            preserve_docstring=preserve_docstring
        )
        
        if edit and apply:
            await self.symbol_operator.apply_replacement(edit)
            # Refresh symbol index after modification
            self.symbol_operator.clear_cache()
            await self.symbol_operator.initialize(self.workspace_path)
        
        return edit
    
    async def find_referencing_symbols(
        self,
        symbol_id: str,
        include_imports: bool = True,
        include_calls: bool = True,
        include_inheritance: bool = True
    ) -> List[ReferencingSymbol]:
        """
        Find all symbols that reference a given symbol.
        
        Enhanced feature with deep reference analysis including imports,
        function calls, and inheritance relationships.
        
        Args:
            symbol_id: Target symbol ID
            include_imports: Include import statements
            include_calls: Include function/method calls
            include_inheritance: Include inheritance relationships
            
        Returns:
            List of ReferencingSymbol objects
        """
        if not self.symbol_operator:
            raise RuntimeError("Symbol operator not initialized. Call initialize() first.")
        
        return await self.symbol_operator.find_referencing_symbols(
            symbol_id=symbol_id,
            include_imports=include_imports,
            include_calls=include_calls,
            include_inheritance=include_inheritance
        )
    
    def get_symbol_stats(self) -> Dict[str, int]:
        """Get statistics about the symbol index."""
        if not self.symbol_operator:
            return {"indexed_files": 0, "total_symbols": 0}
        
        return {
            "indexed_files": self.symbol_operator.get_indexed_files_count(),
            "total_symbols": self.symbol_operator.get_symbol_count()
        }
    
    # ============ GraphRAG Pipeline Methods ============
    
    async def init_graphrag(
        self,
        llm_client: Any,
        config: Optional[GraphRAGConfig] = None
    ) -> None:
        """
        Initialize the GraphRAG pipeline.
        
        Must be called with an LLM client before using GraphRAG features.
        
        Args:
            llm_client: LLM client for entity extraction and summarization
            config: Optional GraphRAG configuration (uses SandboxConfig defaults if not provided)
        """
        if not self.config.enable_graph:
            raise RuntimeError("Graph must be enabled in SandboxConfig to use GraphRAG")
        
        # Use provided config or get from SandboxConfig defaults
        self.graphrag_config = config or self.config.get_graphrag_config()
        
        self.graphrag_pipeline = GraphRAGPipeline(
            llm_client=llm_client,
            graph_store=self.graph_store,
            vector_store=self.vector_store,
            embedding_generator=self.embed_gen,
            config=self.graphrag_config
        )
        
        logger.info(f"[GraphRAG] Pipeline initialized for {self.id}")
    
    async def process_graphrag(
        self,
        code_chunks: Optional[List[Dict[str, Any]]] = None
    ) -> GraphRAGState:
        """
        Process the repository through the full GraphRAG pipeline.
        
        Runs:
        1. LLM-based entity extraction
        2. Leiden community detection
        3. Hierarchical community summarization
        
        Args:
            code_chunks: Optional pre-chunked code (uses index_result if not provided)
            
        Returns:
            GraphRAGState with processing results
        """
        if not self.graphrag_pipeline:
            raise RuntimeError("GraphRAG not initialized. Call init_graphrag() first.")
        
        if not self.index_result and not code_chunks:
            raise RuntimeError("No index result available. Call index() first or provide code_chunks.")
        
        logger.info(f"[GraphRAG] Starting processing for {self.id}")
        
        try:
            self.graphrag_state = await self.graphrag_pipeline.process_repository(
                repo_id=self.id,
                index_result=self.index_result,
                code_chunks=code_chunks
            )

            if self.retriever:
                self.retriever.set_graphrag(self.graphrag_pipeline, self.graphrag_state)

            logger.info(
                f"[GraphRAG] Processing complete: "
                f"{self.graphrag_state.total_nodes} nodes, "
                f"{self.graphrag_state.total_communities} communities"
            )

            return self.graphrag_state

        except Exception as e:
            logger.error(f"[GraphRAG] Processing failed: {e}")
            raise
    
    async def graphrag_search(
        self,
        query: str,
        mode: str = "auto"
    ) -> Dict[str, Any]:
        """
        Search using GraphRAG (global, local, hybrid, or auto mode).
        
        Args:
            query: Natural language query
            mode: Search mode - 'global', 'local', 'hybrid', 'auto'
            
        Returns:
            Search results with answer, sources, and metadata
        """
        if not self.graphrag_pipeline:
            raise RuntimeError("GraphRAG not initialized. Call init_graphrag() first.")
        
        if not self.graphrag_state:
            raise RuntimeError("GraphRAG not processed. Call process_graphrag() first.")
        
        # Map mode string to enum
        mode_map = {
            "global": GraphRAGSearchMode.GLOBAL,
            "local": GraphRAGSearchMode.LOCAL,
            "hybrid": GraphRAGSearchMode.HYBRID,
            "auto": GraphRAGSearchMode.AUTO
        }
        search_mode = mode_map.get(mode.lower(), GraphRAGSearchMode.AUTO)
        
        return await self.graphrag_pipeline.search(
            query=query,
            repo_id=self.id,
            mode=search_mode
        )
    
    def get_graphrag_status(self) -> Dict[str, Any]:
        """Get GraphRAG processing status and statistics."""
        if not self.graphrag_pipeline:
            return {"status": "not_initialized", "repo_id": self.id}
        
        if not self.graphrag_state:
            return {"status": "initialized_not_processed", "repo_id": self.id}
        
        return {
            "status": "complete",
            "repo_id": self.id,
            "stats": {
                "total_nodes": self.graphrag_state.total_nodes,
                "total_edges": self.graphrag_state.total_edges,
                "total_communities": self.graphrag_state.total_communities,
                "community_levels": self.graphrag_state.communities.levels if self.graphrag_state.communities else 0,
                "summaries_generated": len(self.graphrag_state.summaries),
                "processing_time_sec": self.graphrag_state.processing_time_sec
            }
        }
    
    def get_communities(self, level: int = 0) -> List[Dict[str, Any]]:
        """
        Get communities at a specific level.
        
        Args:
            level: Community hierarchy level (0 = leaf level)
            
        Returns:
            List of community info dictionaries
        """
        if not self.graphrag_state or not self.graphrag_state.communities:
            return []
        
        communities = self.graphrag_state.communities.get_communities_at_level(level)
        
        return [
            {
                "id": c.id,
                "title": self.graphrag_state.summaries.get(c.id).title if c.id in self.graphrag_state.summaries else f"Community {c.id[:15]}",
                "summary": self.graphrag_state.summaries.get(c.id).summary if c.id in self.graphrag_state.summaries else "No summary",
                "node_count": c.node_count,
                "key_entities": self.graphrag_state.summaries[c.id].key_entities if c.id in self.graphrag_state.summaries else c.key_entities[:5]
            }
            for c in communities
        ]
    
    def get_community_detail(self, community_id: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a specific community.
        
        Args:
            community_id: Community identifier
            
        Returns:
            Community details or None if not found
        """
        if not self.graphrag_state or not self.graphrag_state.communities:
            return None
        
        if community_id not in self.graphrag_state.communities.communities:
            return None
        
        community = self.graphrag_state.communities.communities[community_id]
        summary = self.graphrag_state.summaries.get(community_id)
        
        return {
            "community_id": community_id,
            "level": community.level,
            "node_count": community.node_count,
            "node_ids": community.node_ids[:50],  # Limit for response size
            "parent_id": community.parent_id,
            "child_ids": community.child_ids,
            "summary": {
                "title": summary.title if summary else "Untitled",
                "summary": summary.summary if summary else "",
                "key_findings": summary.key_findings if summary else [],
                "key_entities": summary.key_entities if summary else [],
                "key_relationships": summary.key_relationships if summary else [],
                "report": summary.report if summary else ""
            } if summary else None
        }
    
    def get_graphrag_stats(self) -> Dict[str, Any]:
        """Get comprehensive GraphRAG statistics."""
        if not self.graphrag_state:
            return {"repo_id": self.id, "status": "not_processed"}
        
        return {
            "repo_id": self.id,
            "total_nodes": self.graphrag_state.total_nodes,
            "total_edges": self.graphrag_state.total_edges,
            "total_communities": self.graphrag_state.total_communities,
            "community_levels": self.graphrag_state.communities.levels if self.graphrag_state.communities else 0,
            "summaries_generated": len(self.graphrag_state.summaries),
            "processing_time_sec": self.graphrag_state.processing_time_sec,
            "extraction_results": len(self.graphrag_state.extraction_results)
        }
    
    def save_graph(self, path: Optional[str] = None) -> None:

        """Save the graph to a JSON file."""
        if self.graph_store:
            self.graph_store.save(path)


async def create_mock_sandbox(
    workspace_path: str,
    config: Optional[SandboxConfig] = None
) -> MockSandbox:
    """
    Factory function to create and initialize a mock sandbox.
    
    Args:
        workspace_path: Path to the code directory
        config: Optional sandbox configuration
        
    Returns:
        Initialized MockSandbox instance
    """
    sandbox = MockSandbox(workspace_path, config)
    await sandbox.initialize()
    return sandbox


# CLI entry point for testing
async def main():
    """CLI entry point for testing the mock sandbox with Graph RAG."""
    import sys
    import json
    
    if len(sys.argv) < 2:
        print("Usage: python -m src.sandbox.mock_sandbox <workspace_path> [search_query]")
        print("\nExample:")
        print("  python -m src.sandbox.mock_sandbox ./tests/test_repos/sample_typescript")
        print("  python -m src.sandbox.mock_sandbox ./tests/test_repos/sample_typescript 'authentication'")
        sys.exit(1)
    
    workspace_path = sys.argv[1]
    search_query = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not os.path.exists(workspace_path):
        print(f"Error: Path does not exist: {workspace_path}")
        sys.exit(1)
    
    print(f"Creating sandbox for: {workspace_path}")
    
    sandbox = await create_mock_sandbox(workspace_path)
    
    print(f"Indexing repository...")
    result = await sandbox.index()
    
    print(f"\n=== Index Results ===")
    print(f"Files: {result.file_count}")
    print(f"Symbols: {result.symbol_count}")
    print(f"Imports: {result.import_count}")
    print(f"Exports: {result.export_count}")
    print(f"Duration: {result.duration_ms:.2f}ms")
    
    if result.errors:
        print(f"\nErrors ({len(result.errors)}):")
        for err in result.errors[:5]:
            print(f"  - {err}")
    
    # Show graph stats
    stats = sandbox.get_stats()
    if "graph" in stats:
        print(f"\n=== Graph Stats ===")
        print(f"Nodes: {stats['graph']['node_count']}")
        print(f"Edges: {stats['graph']['edge_count']}")
        if stats['graph'].get('nodes_by_type'):
            print("Nodes by type:")
            for ntype, count in stats['graph']['nodes_by_type'].items():
                print(f"  - {ntype}: {count}")
    
    print(f"\n=== Files ===")
    for file_result in result.files:
        print(f"\n{file_result.file}:")
        print(f"  Language: {file_result.language}")
        print(f"  Hash: {file_result.hash[:16]}...")
        print(f"  Symbols: {len(file_result.symbols)}")
        
        for symbol in file_result.symbols[:5]:
            print(f"    - {symbol.type.value}: {symbol.name} (line {symbol.range.start.line})")
        
        if len(file_result.symbols) > 5:
            print(f"    ... and {len(file_result.symbols) - 5} more")
    
    # Perform search if query provided
    if search_query:
        print(f"\n=== Hybrid Search: '{search_query}' ===")
        try:
            results = await sandbox.search(search_query, top_k=5)
            for i, r in enumerate(results):
                print(f"\n{i+1}. {r.id}")
                print(f"   Score: {r.score:.4f} | Source: {r.source}")
                if r.file:
                    print(f"   File: {r.file}:{r.line or '?'}")
                if r.node and r.node.tags:
                    print(f"   Tags: {', '.join(r.node.tags[:5])}")
        except Exception as e:
            print(f"Search error: {e}")
    
    await sandbox.shutdown()
    print("\nSandbox shutdown complete.")


if __name__ == "__main__":
    asyncio.run(main())
