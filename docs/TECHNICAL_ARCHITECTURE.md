# Hybrid RAG System - Technical Architecture Documentation

> **Comprehensive technical documentation covering Tree-sitter parsing, LSP integration, GraphRAG knowledge graphs, and the vectorization pipeline.**

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Tree-sitter Parsing Engine](#tree-sitter-parsing-engine)
3. [LSP (Language Server Protocol) Integration](#lsp-language-server-protocol-integration)
4. [GraphRAG Knowledge Graph](#graphrag-knowledge-graph)
5. [Vectorization Pipeline](#vectorization-pipeline)
6. [Complete Retrieval Process](#complete-retrieval-process)
7. [Component Interaction Patterns](#component-interaction-patterns)

---

## System Overview

The Hybrid RAG system implements a sophisticated code understanding and retrieval pipeline that combines three powerful technologies:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          HYBRID RAG ARCHITECTURE                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   Source Code ──► Tree-sitter ──► Symbols ──► LSP Enrichment               │
│                       │              │              │                       │
│                       ▼              ▼              ▼                       │
│              AST Nodes      Function/Class    Type Info/Refs               │
│                       │              │              │                       │
│                       └──────────────┴──────────────┘                       │
│                                      │                                      │
│                                      ▼                                      │
│                    ┌─────────────────────────────────┐                      │
│                    │     GraphRAG Knowledge Graph     │                      │
│                    │  (Nodes + Edges + Relationships) │                      │
│                    └─────────────────────────────────┘                      │
│                                      │                                      │
│                                      ▼                                      │
│                    ┌─────────────────────────────────┐                      │
│                    │      Vector Embeddings           │                      │
│                    │   (Voyage AI / OpenAI / Mock)    │                      │
│                    └─────────────────────────────────┘                      │
│                                      │                                      │
│                                      ▼                                      │
│                    ┌─────────────────────────────────┐                      │
│                    │     Hybrid Search (RRF)          │                      │
│                    │  Vector + Graph + Keyword        │                      │
│                    └─────────────────────────────────┘                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Key Components

| Component | Purpose | Implementation |
|-----------|---------|----------------|
| **Tree-sitter** | Incremental parsing, AST generation, symbol extraction | `tree_sitter_parser.py` |
| **LSP Client** | Semantic enrichment (types, definitions, references) | `lsp_client.py` |
| **GraphRAG** | 3-tier hierarchical knowledge graph | `graph/builder.py`, `graph/store.py` |
| **Embeddings** | Vector representation of code chunks | `embedding_generator.py` |
| **Vector Store** | Similarity search on embeddings | `vector_store.py` |

---

## Tree-sitter Parsing Engine

### What is Tree-sitter?

Tree-sitter is an **incremental parsing library** that generates concrete syntax trees for source code. Unlike regex-based parsers, Tree-sitter:

- Produces **full AST (Abstract Syntax Tree)** representations
- Supports **incremental parsing** (only re-parses changed portions)
- Uses **S-expression queries** for pattern matching
- Handles **syntax errors gracefully** (error-tolerant parsing)

### Implementation Details

#### Core Parser Class

```python
# src/indexing/tree_sitter_parser.py

class TreeSitterParser:
    """
    Multi-language code parser using Tree-sitter.
    Extracts symbols (functions, classes, methods) from source code.
    """
    
    LANGUAGE_MAP = {
        '.py': 'python',
        '.js': 'javascript', 
        '.ts': 'typescript',
        '.jsx': 'javascript',
        '.tsx': 'typescript',
        '.go': 'go',
        '.rs': 'rust',
        '.java': 'java',
        '.cpp': 'cpp',
        '.c': 'c',
        '.rb': 'ruby'
    }
```

#### S-Expression Queries

Tree-sitter uses S-expression queries to match AST patterns. The system defines language-specific queries:

**Python Query:**
```scheme
(function_definition
  name: (identifier) @function.name
  parameters: (parameters) @function.params
  body: (block) @function.body) @function.def

(class_definition
  name: (identifier) @class.name
  body: (block) @class.body) @class.def
```

**TypeScript/JavaScript Query:**
```scheme
(function_declaration
  name: (identifier) @function.name
  parameters: (formal_parameters) @function.params
  body: (statement_block) @function.body) @function.def

(class_declaration
  name: (identifier) @class.name
  body: (class_body) @class.body) @class.def

(method_definition
  name: (property_identifier) @method.name
  parameters: (formal_parameters) @method.params
  body: (statement_block) @method.body) @method.def
```

#### Parsing Pipeline

```
Source Code (.py/.ts/.js)
         │
         ▼
┌─────────────────────┐
│  Language Detection │  ← File extension mapping
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│   Tree-sitter Parse │  ← Generates CST (Concrete Syntax Tree)
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│  S-Expression Query │  ← Pattern matching for symbols
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│   Symbol Extraction │  ← Creates ParsedSymbol objects
└─────────────────────┘
         │
         ▼
    List[ParsedSymbol]
```

#### Symbol Data Model

```python
# src/models/symbols.py

@dataclass
class ParsedSymbol:
    """Represents a code symbol extracted by Tree-sitter."""
    
    name: str                    # Symbol name (e.g., "calculate_total")
    symbol_type: SymbolType      # FUNCTION, CLASS, METHOD, VARIABLE
    file_path: str               # Absolute path to source file
    start_line: int              # 1-indexed start line
    end_line: int                # 1-indexed end line
    content: str                 # Raw source code of the symbol
    language: str                # Programming language
    parent: Optional[str]        # Parent class name (for methods)
    docstring: Optional[str]     # Extracted docstring/JSDoc
    parameters: List[str]        # Function/method parameters
    return_type: Optional[str]   # Return type annotation
    decorators: List[str]        # Python decorators / JS decorators
    imports: List[str]           # Import statements in scope
```

#### Supported Symbol Types

```python
class SymbolType(Enum):
    FUNCTION = "function"          # Top-level functions
    CLASS = "class"                # Class definitions
    METHOD = "method"              # Class methods
    VARIABLE = "variable"          # Module-level variables
    INTERFACE = "interface"        # TypeScript interfaces
    TYPE_ALIAS = "type_alias"      # TypeScript type aliases
    ENUM = "enum"                  # Enumerations
    CONSTANT = "constant"          # Constants (UPPER_CASE)
    IMPORT = "import"              # Import statements
    EXPORT = "export"              # Export statements
```

### Why Tree-sitter?

| Feature | Benefit |
|---------|---------|
| **Incremental Parsing** | Only re-parses changed code, enabling real-time updates |
| **Error Tolerance** | Continues parsing even with syntax errors |
| **Multi-language** | Single API for 40+ programming languages |
| **Query Language** | Declarative pattern matching via S-expressions |
| **Performance** | Written in C, extremely fast parsing |

---

## LSP (Language Server Protocol) Integration

### What is LSP?

The Language Server Protocol (LSP) is a **standardized protocol** for communication between code editors and language servers. It provides semantic understanding of code that goes beyond syntax:

```
┌─────────────────┐         JSON-RPC          ┌─────────────────┐
│                 │  ───────────────────────► │                 │
│   LSP Client    │                           │  Language Server │
│  (Our System)   │  ◄─────────────────────── │  (Pylsp/TSServer)│
│                 │                           │                 │
└─────────────────┘                           └─────────────────┘
```

### Capabilities Provided

| Capability | Method | Purpose |
|------------|--------|---------|
| **Hover** | `textDocument/hover` | Get type information at position |
| **Definition** | `textDocument/definition` | Find where symbol is defined |
| **References** | `textDocument/references` | Find all usages of symbol |
| **Completion** | `textDocument/completion` | Get autocomplete suggestions |
| **Signature** | `textDocument/signatureHelp` | Get function signatures |
| **Diagnostics** | `textDocument/publishDiagnostics` | Get errors/warnings |

### Implementation Architecture

#### LSP Client Classes

```python
# src/indexing/lsp_client.py

class BaseLSPClient(ABC):
    """Abstract base class for LSP clients."""
    
    @abstractmethod
    async def initialize(self, root_path: str) -> None:
        """Initialize the language server."""
        pass
    
    @abstractmethod
    async def get_hover(self, file_path: str, line: int, character: int) -> Optional[str]:
        """Get hover information (type info) at position."""
        pass
    
    @abstractmethod
    async def get_definition(self, file_path: str, line: int, character: int) -> Optional[Location]:
        """Get definition location for symbol at position."""
        pass
    
    @abstractmethod
    async def get_references(self, file_path: str, line: int, character: int) -> List[Location]:
        """Get all references to symbol at position."""
        pass


class StdioLSPClient(BaseLSPClient):
    """Real LSP client communicating via stdio."""
    
    async def initialize(self, root_path: str) -> None:
        # Spawn language server process
        self.process = await asyncio.create_subprocess_exec(
            self.server_cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        
        # Send initialize request
        await self._send_request('initialize', {
            'rootUri': f'file://{root_path}',
            'capabilities': self._client_capabilities()
        })


class MockLSPClient(BaseLSPClient):
    """Mock LSP client for testing without real language server."""
    
    async def get_hover(self, file_path: str, line: int, character: int) -> Optional[str]:
        # Return mock type information
        return f"(mock) Type information for {file_path}:{line}:{character}"
```

### LSP Enrichment Process

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        LSP ENRICHMENT PIPELINE                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ParsedSymbol (from Tree-sitter)                                           │
│        │                                                                    │
│        ▼                                                                    │
│  ┌─────────────────┐                                                       │
│  │ textDocument/   │  ──► Returns type signature, docstring                │
│  │ hover           │      e.g., "def process(data: List[Dict]) -> Result"  │
│  └─────────────────┘                                                       │
│        │                                                                    │
│        ▼                                                                    │
│  ┌─────────────────┐                                                       │
│  │ textDocument/   │  ──► Returns definition location                      │
│  │ definition      │      e.g., "src/models/user.py:45"                    │
│  └─────────────────┘                                                       │
│        │                                                                    │
│        ▼                                                                    │
│  ┌─────────────────┐                                                       │
│  │ textDocument/   │  ──► Returns all usage locations                      │
│  │ references      │      e.g., ["api.py:23", "tests.py:89", ...]          │
│  └─────────────────┘                                                       │
│        │                                                                    │
│        ▼                                                                    │
│  EnrichedSymbol (with semantic information)                                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Data Flow Example

**Input: ParsedSymbol from Tree-sitter**
```python
ParsedSymbol(
    name="validate_user",
    symbol_type=SymbolType.FUNCTION,
    file_path="/src/auth/validator.py",
    start_line=45,
    end_line=67,
    content="def validate_user(user_id: str, token: str): ...",
    parameters=["user_id", "token"]
)
```

**After LSP Enrichment:**
```python
EnrichedSymbol(
    # ... all ParsedSymbol fields plus:
    type_signature="(user_id: str, token: str) -> ValidationResult",
    defined_at=Location(uri="src/auth/validator.py", line=45),
    references=[
        Location(uri="src/api/routes.py", line=123),
        Location(uri="src/api/routes.py", line=189),
        Location(uri="tests/test_auth.py", line=34),
    ],
    calls=[
        "get_user_by_id",      # Functions this symbol calls
        "verify_token",
        "ValidationResult"
    ],
    called_by=[
        "login_handler",       # Functions that call this symbol
        "register_handler"
    ]
)
```

---

## GraphRAG Knowledge Graph

### What is GraphRAG?

GraphRAG (Graph Retrieval-Augmented Generation) combines **knowledge graphs** with **vector embeddings** to enable structure-aware retrieval. Unlike pure vector search, GraphRAG understands relationships between code entities.

### 3-Tier Hierarchical Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      GRAPHRAG 3-TIER HIERARCHY                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  TIER 1: REPOSITORY LEVEL                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Repository Node                                                     │   │
│  │  ├── name: "my-project"                                              │   │
│  │  ├── path: "/home/user/my-project"                                   │   │
│  │  ├── languages: ["python", "typescript"]                             │   │
│  │  └── dependencies: ["fastapi", "sqlalchemy", "react"]                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│           │                                                                 │
│           │ CONTAINS                                                        │
│           ▼                                                                 │
│  TIER 2: FILE/CLASS LEVEL                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  File Nodes                        Class Nodes                       │   │
│  │  ├── src/api/routes.py             ├── UserController                │   │
│  │  ├── src/models/user.py            ├── DatabaseManager               │   │
│  │  └── src/services/auth.py          └── AuthService                   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│           │                                                                 │
│           │ CONTAINS / DEFINES                                              │
│           ▼                                                                 │
│  TIER 3: FUNCTION/METHOD LEVEL                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Function/Method Nodes                                               │   │
│  │  ├── get_user()          ├── validate_token()                        │   │
│  │  ├── create_user()       ├── hash_password()                         │   │
│  │  └── delete_user()       └── check_permissions()                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Node Types

```python
class NodeType(Enum):
    REPOSITORY = "repository"    # Tier 1: Top-level container
    FILE = "file"                # Tier 2: Source file
    CLASS = "class"              # Tier 2: Class definition
    FUNCTION = "function"        # Tier 3: Standalone function
    METHOD = "method"            # Tier 3: Class method
    VARIABLE = "variable"        # Tier 3: Module-level variable
    INTERFACE = "interface"      # Tier 2: TypeScript interface
    MODULE = "module"            # Tier 2: Python module
```

### Edge Types (Relationships)

```python
class EdgeType(Enum):
    # Structural relationships
    CONTAINS = "contains"           # File contains Function
    DEFINES = "defines"             # Class defines Method
    IMPORTS = "imports"             # File imports Module
    EXPORTS = "exports"             # Module exports Symbol
    
    # Semantic relationships
    CALLS = "calls"                 # Function calls Function
    CALLED_BY = "called_by"         # Inverse of CALLS
    INHERITS = "inherits"           # Class inherits Class
    IMPLEMENTS = "implements"       # Class implements Interface
    USES = "uses"                   # Function uses Variable
    USED_BY = "used_by"             # Inverse of USES
    
    # Cross-repository relationships
    DEPENDS_ON = "depends_on"       # Repo depends on Repo
    SHARED_DEPENDENCY = "shared_dependency"  # Repos share dependency
    SIMILAR_TO = "similar_to"       # Semantic similarity
```

### Graph Construction Process

```python
# src/graph/builder.py

class GraphBuilder:
    """Builds knowledge graph from parsed symbols."""
    
    def build_graph(self, symbols: List[ParsedSymbol], repo_id: str) -> Graph:
        graph = Graph()
        
        # Step 1: Create repository node
        repo_node = Node(
            id=f"repo:{repo_id}",
            type=NodeType.REPOSITORY,
            properties={"name": repo_id, "path": repo_path}
        )
        graph.add_node(repo_node)
        
        # Step 2: Create file nodes
        for file_path in unique_files(symbols):
            file_node = Node(
                id=f"file:{file_path}",
                type=NodeType.FILE,
                properties={"path": file_path}
            )
            graph.add_node(file_node)
            graph.add_edge(Edge(
                source=repo_node.id,
                target=file_node.id,
                type=EdgeType.CONTAINS
            ))
        
        # Step 3: Create symbol nodes
        for symbol in symbols:
            symbol_node = Node(
                id=f"{symbol.symbol_type.value}:{symbol.file_path}:{symbol.name}",
                type=NodeType[symbol.symbol_type.name],
                properties={
                    "name": symbol.name,
                    "content": symbol.content,
                    "start_line": symbol.start_line,
                    "end_line": symbol.end_line
                }
            )
            graph.add_node(symbol_node)
            
            # Connect to file
            graph.add_edge(Edge(
                source=f"file:{symbol.file_path}",
                target=symbol_node.id,
                type=EdgeType.CONTAINS
            ))
        
        # Step 4: Add call relationships (from LSP data)
        for symbol in symbols:
            for called_func in symbol.calls:
                graph.add_edge(Edge(
                    source=symbol_node.id,
                    target=f"function:*:{called_func}",
                    type=EdgeType.CALLS
                ))
        
        return graph
```

### Graph Storage

```python
# src/graph/store.py

class GraphStore:
    """In-memory graph storage with traversal capabilities."""
    
    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.edges: List[Edge] = []
        self.adjacency: Dict[str, List[str]] = defaultdict(list)
        self.reverse_adjacency: Dict[str, List[str]] = defaultdict(list)
    
    def add_node(self, node: Node) -> None:
        self.nodes[node.id] = node
    
    def add_edge(self, edge: Edge) -> None:
        self.edges.append(edge)
        self.adjacency[edge.source].append(edge.target)
        self.reverse_adjacency[edge.target].append(edge.source)
    
    def get_neighbors(self, node_id: str, edge_type: Optional[EdgeType] = None) -> List[Node]:
        """Get all nodes connected to the given node."""
        neighbor_ids = self.adjacency.get(node_id, [])
        if edge_type:
            neighbor_ids = [
                nid for nid, e in zip(neighbor_ids, self.edges)
                if e.type == edge_type
            ]
        return [self.nodes[nid] for nid in neighbor_ids if nid in self.nodes]
    
    def traverse_bfs(self, start_id: str, max_depth: int = 3) -> List[Node]:
        """Breadth-first traversal from starting node."""
        visited = set()
        queue = [(start_id, 0)]
        result = []
        
        while queue:
            node_id, depth = queue.pop(0)
            if node_id in visited or depth > max_depth:
                continue
            
            visited.add(node_id)
            if node_id in self.nodes:
                result.append(self.nodes[node_id])
            
            for neighbor_id in self.adjacency.get(node_id, []):
                queue.append((neighbor_id, depth + 1))
        
        return result
```

### Cross-Repository Relationship Analysis

For organization-level analysis, the system builds **cross-repo relationships**:

```python
# src/graph/org_graph.py

class OrganizationGraphManager:
    """Manages cross-repository relationships at organization level."""
    
    def analyze_cross_repo_relationships(self) -> List[CrossRepoRelationship]:
        relationships = []
        
        # Find shared dependencies
        for dep, repos in self.dependency_to_repos.items():
            if len(repos) > 1:
                relationships.append(CrossRepoRelationship(
                    relationship_type="shared_dependency",
                    repos_involved=list(repos),
                    description=f"Shared dependency: {dep}",
                    strength=len(repos) / len(self.repos)
                ))
        
        # Find similar code patterns
        for repo1, repo2 in itertools.combinations(self.repos, 2):
            similarity = self.compute_similarity(repo1, repo2)
            if similarity > 0.7:
                relationships.append(CrossRepoRelationship(
                    relationship_type="similar_architecture",
                    repos_involved=[repo1, repo2],
                    description=f"Similar code patterns detected",
                    strength=similarity
                ))
        
        return relationships
```

---

## Vectorization Pipeline

### Overview

The vectorization pipeline transforms code symbols into dense vector representations for semantic similarity search.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      VECTORIZATION PIPELINE                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Source Code ──► Tree-sitter ──► Symbols ──► Chunks ──► Embeddings        │
│                                                                             │
│  ┌─────────┐    ┌───────────┐    ┌─────────┐    ┌───────┐    ┌──────────┐ │
│  │  .py    │    │  Parse &  │    │  1 per  │    │ 512   │    │  1024-   │ │
│  │  .ts    │───►│  Extract  │───►│ Symbol  │───►│ lines │───►│  3072    │ │
│  │  .js    │    │  Symbols  │    │         │    │ max   │    │  dims    │ │
│  └─────────┘    └───────────┘    └─────────┘    └───────┘    └──────────┘ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Stage 1: Chunking

The `FunctionLevelChunker` converts parsed symbols into embeddable chunks:

```python
# src/embeddings/chunker.py

@dataclass
class CodeChunk:
    """A chunk of code ready for embedding."""
    
    chunk_id: str           # Unique identifier
    content: str            # The actual code content
    file_path: str          # Source file path
    start_line: int         # Starting line number
    end_line: int           # Ending line number
    symbol_name: str        # Name of the symbol
    symbol_type: str        # function, class, method, etc.
    language: str           # Programming language
    metadata: Dict          # Additional metadata
    

class FunctionLevelChunker:
    """Creates one chunk per function/class/method."""
    
    def __init__(self, max_chunk_lines: int = 512, overlap_lines: int = 50):
        self.max_chunk_lines = max_chunk_lines
        self.overlap_lines = overlap_lines
    
    def chunk_symbols(self, symbols: List[ParsedSymbol]) -> List[CodeChunk]:
        chunks = []
        
        for symbol in symbols:
            # Skip non-essential symbols
            if symbol.symbol_type in [SymbolType.IMPORT, SymbolType.EXPORT, SymbolType.VARIABLE]:
                continue
            
            symbol_lines = symbol.end_line - symbol.start_line + 1
            
            if symbol_lines <= self.max_chunk_lines:
                # Single chunk for small symbols
                chunks.append(self._create_chunk(symbol))
            else:
                # Split large symbols with overlap
                chunks.extend(self._split_large_symbol(symbol))
        
        return chunks
```

**Chunking Strategy:**

| Symbol Size | Strategy | Example |
|-------------|----------|---------|
| ≤ 512 lines | Single chunk | Most functions/methods |
| > 512 lines | Split with 50-line overlap | Large classes, long functions |
| Imports/Variables | Skipped | Not chunked separately |

### Stage 2: Embedding Generation

The system supports multiple embedding providers:

```python
# src/embeddings/embedding_generator.py

class EmbeddingConfig:
    """Configuration for embedding generation."""
    
    provider: str = "voyage"           # voyage, openai, mock
    model: str = "voyage-code-2"       # Model name
    dimension: int = 1024              # Vector dimensions
    batch_size: int = 32               # Chunks per API call
    

class EmbeddingGenerator:
    """Generates embeddings using configured provider."""
    
    PROVIDERS = {
        "voyage": VoyageEmbeddingProvider,
        "openai": OpenAIEmbeddingProvider,
        "mock": MockEmbeddingProvider
    }
    
    def __init__(self, config: EmbeddingConfig):
        self.provider = self.PROVIDERS[config.provider](config)
        self.cache = EmbeddingCache()
    
    async def generate_embeddings(self, chunks: List[CodeChunk]) -> List[np.ndarray]:
        # Check cache first
        uncached_chunks = []
        cached_embeddings = {}
        
        for chunk in chunks:
            cache_key = self._compute_cache_key(chunk)
            if cached := self.cache.get(cache_key):
                cached_embeddings[chunk.chunk_id] = cached
            else:
                uncached_chunks.append(chunk)
        
        # Generate embeddings for uncached chunks
        if uncached_chunks:
            new_embeddings = await self.provider.embed_batch(uncached_chunks)
            
            # Update cache
            for chunk, embedding in zip(uncached_chunks, new_embeddings):
                cache_key = self._compute_cache_key(chunk)
                self.cache.set(cache_key, embedding)
                cached_embeddings[chunk.chunk_id] = embedding
        
        # Return in original order
        return [cached_embeddings[c.chunk_id] for c in chunks]
    
    def _compute_cache_key(self, chunk: CodeChunk) -> str:
        """SHA256 hash of content for deduplication."""
        return hashlib.sha256(chunk.content.encode()).hexdigest()
```

### Embedding Providers

#### Voyage AI Provider (Production)

```python
class VoyageEmbeddingProvider:
    """Voyage AI embeddings optimized for code."""
    
    MODEL = "voyage-code-2"
    DIMENSION = 1024
    MAX_TOKENS = 16000
    
    async def embed_batch(self, chunks: List[CodeChunk]) -> List[np.ndarray]:
        texts = [self._prepare_text(c) for c in chunks]
        
        response = await self.client.embed(
            texts=texts,
            model=self.MODEL,
            input_type="document"
        )
        
        return [np.array(e) for e in response.embeddings]
    
    def _prepare_text(self, chunk: CodeChunk) -> str:
        """Format chunk for embedding with metadata prefix."""
        return f"[{chunk.language}] {chunk.symbol_type}: {chunk.symbol_name}\n{chunk.content}"
```

#### OpenAI Provider

```python
class OpenAIEmbeddingProvider:
    """OpenAI embeddings using text-embedding-3 models."""
    
    MODELS = {
        "small": ("text-embedding-3-small", 1536),
        "large": ("text-embedding-3-large", 3072)
    }
    
    async def embed_batch(self, chunks: List[CodeChunk]) -> List[np.ndarray]:
        response = await self.client.embeddings.create(
            input=[c.content for c in chunks],
            model=self.model_name
        )
        return [np.array(e.embedding) for e in response.data]
```

#### Mock Provider (Development/Testing)

```python
class MockEmbeddingProvider:
    """Mock embeddings using keyword-based semantic similarity."""
    
    SEMANTIC_GROUPS = {
        "validation": ["validate", "check", "verify", "assert", "ensure"],
        "database": ["query", "insert", "update", "delete", "select", "db"],
        "auth": ["login", "logout", "authenticate", "authorize", "token", "password"],
        "http": ["request", "response", "get", "post", "put", "api", "endpoint"],
        "file": ["read", "write", "open", "close", "file", "path", "directory"],
        "error": ["error", "exception", "raise", "catch", "try", "handle"],
    }
    
    def embed(self, chunk: CodeChunk) -> np.ndarray:
        """Generate deterministic embedding based on content keywords."""
        embedding = np.zeros(1024)
        content_lower = chunk.content.lower()
        
        # Set dimensions based on keyword presence
        for i, (group, keywords) in enumerate(self.SEMANTIC_GROUPS.items()):
            for keyword in keywords:
                if keyword in content_lower:
                    # Activate dimensions for this semantic group
                    start_dim = i * 100
                    embedding[start_dim:start_dim + 50] += 0.1
        
        # Normalize to unit vector
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
```

### Stage 3: Vector Storage

```python
# src/storage/vector_store.py

class VectorStore(ABC):
    """Abstract base class for vector storage."""
    
    @abstractmethod
    async def upsert(self, vectors: List[VectorEntry]) -> None:
        """Insert or update vectors."""
        pass
    
    @abstractmethod
    async def search(
        self, 
        query_vector: np.ndarray, 
        top_k: int = 10,
        filter: Optional[Dict] = None
    ) -> List[SearchResult]:
        """Search for similar vectors."""
        pass


class InMemoryVectorStore(VectorStore):
    """In-memory vector store for development."""
    
    def __init__(self, similarity_threshold: float = 0.7):
        self.vectors: Dict[str, VectorEntry] = {}
        self.similarity_threshold = similarity_threshold
    
    async def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filter: Optional[Dict] = None
    ) -> List[SearchResult]:
        results = []
        
        for entry in self.vectors.values():
            # Apply metadata filters
            if filter and not self._matches_filter(entry, filter):
                continue
            
            # Compute cosine similarity
            similarity = self._cosine_similarity(query_vector, entry.vector)
            
            if similarity >= self.similarity_threshold:
                results.append(SearchResult(
                    chunk_id=entry.chunk_id,
                    score=similarity,
                    metadata=entry.metadata
                ))
        
        # Sort by score descending
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)


class QdrantVectorStore(VectorStore):
    """Production vector store using Qdrant."""
    
    async def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filter: Optional[Dict] = None
    ) -> List[SearchResult]:
        qdrant_filter = self._build_qdrant_filter(filter) if filter else None
        
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector.tolist(),
            limit=top_k,
            query_filter=qdrant_filter
        )
        
        return [
            SearchResult(
                chunk_id=r.id,
                score=r.score,
                metadata=r.payload
            )
            for r in results
        ]
```

### Complete Vectorization Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     COMPLETE VECTORIZATION FLOW                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  1. PARSE                                                                   │
│     source.py ──► Tree-sitter ──► [ParsedSymbol, ParsedSymbol, ...]        │
│                                                                             │
│  2. CHUNK                                                                   │
│     [ParsedSymbol...] ──► FunctionLevelChunker ──► [CodeChunk, ...]        │
│                                                                             │
│  3. CACHE CHECK                                                             │
│     [CodeChunk...] ──► SHA256 hash ──► Check cache ──► uncached chunks     │
│                                                                             │
│  4. EMBED                                                                   │
│     [uncached...] ──► Provider.embed_batch() ──► [np.ndarray, ...]         │
│                                                                             │
│  5. STORE                                                                   │
│     [embeddings...] ──► VectorStore.upsert() ──► Indexed & searchable      │
│                                                                             │
│  6. SEARCH                                                                  │
│     query ──► embed ──► cosine_similarity ──► top_k results                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Complete Retrieval Process

### Query-to-Results Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    HYBRID RETRIEVAL PIPELINE                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  User Query: "How does authentication work in this project?"               │
│       │                                                                     │
│       ▼                                                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    PARALLEL SEARCH EXECUTION                         │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │                                                                      │   │
│  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐             │   │
│  │  │   VECTOR    │    │    GRAPH    │    │   KEYWORD   │             │   │
│  │  │   SEARCH    │    │   SEARCH    │    │   SEARCH    │             │   │
│  │  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘             │   │
│  │         │                  │                  │                     │   │
│  │         ▼                  ▼                  ▼                     │   │
│  │   Embed query        Find "auth"        Text match:                │   │
│  │   → cosine sim       nodes → BFS        "authenticate"             │   │
│  │   → top 20           traverse           "login", etc.              │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│       │                      │                      │                       │
│       ▼                      ▼                      ▼                       │
│   [results_v]           [results_g]            [results_k]                 │
│       │                      │                      │                       │
│       └──────────────────────┴──────────────────────┘                       │
│                              │                                              │
│                              ▼                                              │
│              ┌───────────────────────────────────┐                          │
│              │    RECIPROCAL RANK FUSION (RRF)   │                          │
│              │                                   │                          │
│              │   RRF_score = Σ 1/(k + rank_i)    │                          │
│              │                                   │                          │
│              │   Combines rankings from all      │                          │
│              │   three search methods            │                          │
│              └───────────────────────────────────┘                          │
│                              │                                              │
│                              ▼                                              │
│              ┌───────────────────────────────────┐                          │
│              │       CONTEXT EXPANSION           │                          │
│              │                                   │                          │
│              │   For each result:                │                          │
│              │   1. Get graph neighbors          │                          │
│              │   2. Add file context             │                          │
│              │   3. Include callers/callees      │                          │
│              └───────────────────────────────────┘                          │
│                              │                                              │
│                              ▼                                              │
│              ┌───────────────────────────────────┐                          │
│              │        FINAL RESULTS              │                          │
│              │                                   │                          │
│              │   [RetrievalResult, ...]          │                          │
│              │   - chunk_id                      │                          │
│              │   - content                       │                          │
│              │   - score                         │                          │
│              │   - metadata                      │                          │
│              │   - related_symbols               │                          │
│              └───────────────────────────────────┘                          │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Reciprocal Rank Fusion (RRF)

```python
# src/graph/retriever.py

class HybridRetriever:
    """Combines vector, graph, and keyword search using RRF."""
    
    def __init__(self, k: int = 60):
        self.k = k  # RRF constant
    
    async def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        # Execute searches in parallel
        vector_results, graph_results, keyword_results = await asyncio.gather(
            self.vector_search(query),
            self.graph_search(query),
            self.keyword_search(query)
        )
        
        # Compute RRF scores
        rrf_scores = defaultdict(float)
        
        for rank, result in enumerate(vector_results):
            rrf_scores[result.chunk_id] += 1.0 / (self.k + rank + 1)
        
        for rank, result in enumerate(graph_results):
            rrf_scores[result.chunk_id] += 1.0 / (self.k + rank + 1)
        
        for rank, result in enumerate(keyword_results):
            rrf_scores[result.chunk_id] += 1.0 / (self.k + rank + 1)
        
        # Sort by combined score
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        
        # Build final results with context expansion
        final_results = []
        for chunk_id in sorted_ids[:top_k]:
            result = await self.expand_context(chunk_id)
            result.score = rrf_scores[chunk_id]
            final_results.append(result)
        
        return final_results
```

### Search Method Details

#### Vector Search
```python
async def vector_search(self, query: str) -> List[SearchResult]:
    """Semantic similarity search using embeddings."""
    query_embedding = await self.embedder.embed_query(query)
    return await self.vector_store.search(query_embedding, top_k=20)
```

#### Graph Search
```python
async def graph_search(self, query: str) -> List[SearchResult]:
    """Structure-aware search using knowledge graph."""
    # Extract entities from query
    entities = self.extract_entities(query)  # ["auth", "login", "user"]
    
    results = []
    for entity in entities:
        # Find matching nodes
        nodes = self.graph.find_nodes_by_name(entity)
        
        for node in nodes:
            # BFS traversal to get related nodes
            related = self.graph.traverse_bfs(node.id, max_depth=2)
            results.extend(related)
    
    return self.deduplicate_and_rank(results)
```

#### Keyword Search
```python
async def keyword_search(self, query: str) -> List[SearchResult]:
    """Traditional keyword matching search."""
    keywords = self.tokenize(query)
    
    results = []
    for chunk_id, chunk in self.chunks.items():
        score = self.compute_bm25(keywords, chunk.content)
        if score > 0:
            results.append(SearchResult(chunk_id=chunk_id, score=score))
    
    return sorted(results, key=lambda r: r.score, reverse=True)[:20]
```

---

## Component Interaction Patterns

### Data Flow Summary

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    COMPONENT INTERACTION DIAGRAM                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌────────────────┐                                                        │
│  │   Source Code   │                                                        │
│  │   Repository    │                                                        │
│  └───────┬────────┘                                                        │
│          │                                                                  │
│          ▼                                                                  │
│  ┌────────────────┐         ┌────────────────┐                             │
│  │  Tree-sitter   │────────►│      LSP       │                             │
│  │    Parser      │         │    Client      │                             │
│  │                │◄────────│                │                             │
│  │  - Parse AST   │         │  - Type info   │                             │
│  │  - S-queries   │         │  - References  │                             │
│  │  - Symbols     │         │  - Definitions │                             │
│  └───────┬────────┘         └────────────────┘                             │
│          │                                                                  │
│          │ ParsedSymbol[]                                                   │
│          ▼                                                                  │
│  ┌────────────────┐         ┌────────────────┐                             │
│  │    Chunker     │────────►│   Embedding    │                             │
│  │                │         │   Generator    │                             │
│  │  - Split code  │         │                │                             │
│  │  - Max 512 ln  │         │  - Voyage AI   │                             │
│  │  - Overlap 50  │         │  - OpenAI      │                             │
│  └───────┬────────┘         │  - Mock        │                             │
│          │                   └───────┬────────┘                             │
│          │ CodeChunk[]               │ np.ndarray[]                         │
│          │                           │                                      │
│          ▼                           ▼                                      │
│  ┌────────────────┐         ┌────────────────┐                             │
│  │  Graph Builder │         │  Vector Store  │                             │
│  │                │         │                │                             │
│  │  - Nodes       │         │  - Upsert      │                             │
│  │  - Edges       │         │  - Search      │                             │
│  │  - Relations   │         │  - Filter      │                             │
│  └───────┬────────┘         └───────┬────────┘                             │
│          │                           │                                      │
│          │                           │                                      │
│          └───────────┬───────────────┘                                      │
│                      │                                                      │
│                      ▼                                                      │
│          ┌────────────────────────┐                                        │
│          │    Hybrid Retriever    │                                        │
│          │                        │                                        │
│          │  - Vector search       │                                        │
│          │  - Graph traversal     │                                        │
│          │  - Keyword match       │                                        │
│          │  - RRF fusion          │                                        │
│          └───────────┬────────────┘                                        │
│                      │                                                      │
│                      ▼                                                      │
│          ┌────────────────────────┐                                        │
│          │    Retrieval Results   │                                        │
│          └────────────────────────┘                                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Technology Summary Table

| Component | Technology | Purpose | Key Features |
|-----------|------------|---------|--------------|
| **Parsing** | Tree-sitter | AST generation | Incremental, error-tolerant, multi-language |
| **Semantics** | LSP | Type enrichment | Definitions, references, hover info |
| **Graph** | Custom GraphRAG | Structure modeling | 3-tier hierarchy, edge types, traversal |
| **Embeddings** | Voyage/OpenAI | Vector representation | 1024-3072 dimensions, caching |
| **Storage** | In-Memory/Qdrant | Vector indexing | Cosine similarity, metadata filtering |
| **Retrieval** | Hybrid RRF | Result fusion | Vector + Graph + Keyword combined |

---

## Appendix: File Reference

| File | Purpose |
|------|---------|
| `src/indexing/tree_sitter_parser.py` | Tree-sitter parsing implementation |
| `src/indexing/lsp_client.py` | LSP client implementation |
| `src/models/symbols.py` | Data models for parsed symbols |
| `src/graph/builder.py` | Knowledge graph construction |
| `src/graph/store.py` | Graph storage and traversal |
| `src/graph/retriever.py` | Hybrid retrieval implementation |
| `src/graph/schema.py` | Node and edge type definitions |
| `src/embeddings/chunker.py` | Code chunking logic |
| `src/embeddings/embedding_generator.py` | Embedding generation |
| `src/storage/vector_store.py` | Vector storage backends |
| `src/storage/metadata_store.py` | Metadata storage |
| `api.py` | FastAPI endpoints |

---

*Documentation generated for Hybrid RAG System - February 2026*
