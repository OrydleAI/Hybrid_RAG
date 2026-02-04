# Language Server Protocol (LSP) Integration Documentation

## Overview

The Hybrid RAG system integrates Language Server Protocol (LSP) support to provide intelligent code analysis capabilities. This document details the LSP client implementation, capabilities, caching mechanisms, and integration patterns.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         LSP Integration Layer                            │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────────┐    ┌──────────────────┐    ┌─────────────────┐    │
│  │  BaseLSPClient   │    │   LSPCache       │    │  LSPEnrichment  │    │
│  │  (Abstract)      │    │   (TTL-based)    │    │  (Data Model)   │    │
│  └────────┬─────────┘    └──────────────────┘    └─────────────────┘    │
│           │                                                              │
│  ┌────────┴─────────┐    ┌──────────────────┐    ┌─────────────────┐    │
│  │ StdioLSPClient   │    │   MockLSPClient  │    │  SymbolOperator │    │
│  │ (Production)     │    │   (Testing)      │    │  (Code Editing) │    │
│  └──────────────────┘    └──────────────────┘    └─────────────────┘    │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## Module: `src/indexing/lsp_client.py`

### Data Classes

#### `LSPLocation`

Represents a location in source code returned by LSP operations.

```python
@dataclass
class LSPLocation:
    uri: str           # File URI (file:///path/to/file)
    line: int          # 1-indexed line number
    column: int        # 0-indexed column
    end_line: int = None   # End line (optional)
    end_column: int = None # End column (optional)
    
    def to_file_position(self) -> str:
        """Convert to human-readable format: 'file.py:10:5'"""
```

#### `HoverInfo`

Contains hover documentation information.

```python
@dataclass
class HoverInfo:
    contents: str           # Hover documentation text
    range: Optional[dict]   # Optional range
```

#### `LSPEnrichment`

Enrichment data for symbols from LSP queries.

```python
@dataclass
class LSPEnrichment:
    symbol_id: str               # Symbol identifier
    signature: Optional[str]     # Type signature
    definition_location: str     # Definition file:line
    references: List[str]        # List of reference locations
    hover_docs: Optional[str]    # Hover documentation
```

---

## LSP Cache

### Class: `LSPCache`

Time-based cache for LSP responses to reduce server load.

**Features:**

- **TTL (Time-To-Live)**: Default 600 seconds (10 minutes)
- **Automatic Expiration**: Stale entries are automatically pruned
- **File Invalidation**: Cache entries can be invalidated per-file
- **Key-based Storage**: Cache keys follow pattern `<operation>:<file>:<line>:<column>`

**Methods:**

| Method | Parameters | Description |
|--------|------------|-------------|
| `get(key)` | `key: str` | Retrieve cached value if not expired |
| `set(key, value)` | `key: str, value: Any` | Store value with current timestamp |
| `clear()` | None | Clear all cached entries |
| `invalidate_file(file_path)` | `file_path: str` | Remove all entries for a specific file |

**Cache Key Patterns:**

- Definition: `def:<file_path>:<line>:<column>`
- References: `refs:<file_path>:<line>:<column>`
- Hover: `hover:<file_path>:<line>:<column>`

---

## Base LSP Client

### Abstract Class: `BaseLSPClient`

Defines the interface all LSP client implementations must follow.

```python
class BaseLSPClient(ABC):
    @abstractmethod
    async def initialize(self, workspace_path: str) -> Any: ...
    
    @abstractmethod
    async def shutdown(self) -> None: ...
    
    @abstractmethod
    async def get_definition(self, file_path: str, position: Position) -> Optional[LSPLocation]: ...
    
    @abstractmethod
    async def get_references(self, file_path: str, position: Position) -> List[LSPLocation]: ...
    
    @abstractmethod
    async def get_hover(self, file_path: str, position: Position) -> Optional[HoverInfo]: ...
    
    @abstractmethod
    async def enrich_symbol(self, symbol: Symbol) -> LSPEnrichment: ...
```

---

## Production LSP Client

### Class: `StdioLSPClient`

Production implementation using stdio communication with language servers.

#### Supported Languages

| Language | Server | Command |
|----------|--------|---------|
| TypeScript | typescript-language-server | `typescript-language-server --stdio` |
| JavaScript | typescript-language-server | `typescript-language-server --stdio` |
| Python | pylsp | `pylsp` |
| Go | gopls | `gopls serve` |

#### Rate Limiting

- **Default**: 100 requests per minute
- **Implementation**: Rolling window with timestamps
- **Automatic Throttling**: Waits when limit reached

#### Server Discovery

The `_find_executable()` method searches multiple locations:

1. Python Scripts directory (`sys.prefix/Scripts`)
2. System PATH
3. NPM global installations (`%APPDATA%\npm`)

#### Methods

| Method | Parameters | Returns | Description |
|--------|------------|---------|-------------|
| `initialize()` | `workspace_path: str, timeout: float = 15.0` | `dict` | Start LSP server and initialize |
| `shutdown()` | None | None | Gracefully terminate server |
| `get_definition()` | `file_path: str, position: Position` | `LSPLocation` | Jump to definition |
| `get_references()` | `file_path: str, position: Position` | `List[LSPLocation]` | Find all references |
| `get_hover()` | `file_path: str, position: Position` | `HoverInfo` | Get hover documentation |
| `enrich_symbol()` | `symbol: Symbol` | `LSPEnrichment` | Full symbol enrichment |
| `open_file()` | `file_path: str` | None | Notify server of file open |

#### LSP Protocol Implementation

**Request/Response:**

- JSON-RPC 2.0 over stdio
- Content-Length headers
- Timeout: 30 seconds per request
- Async response handling

**Initialization Parameters:**

```json
{
    "processId": <pid>,
    "rootUri": "file:///workspace/path",
    "capabilities": {
        "textDocument": {
            "definition": {"dynamicRegistration": false},
            "references": {"dynamicRegistration": false},
            "hover": {"dynamicRegistration": false}
        }
    }
}
```

---

## Mock LSP Client

### Class: `MockLSPClient`

Testing implementation that provides simulated LSP responses without requiring a real language server.

**Use Cases:**

- Unit testing
- CI/CD pipelines
- Development without LSP servers installed

**Behavior:**

- `get_definition()`: Returns line 1 of the same file
- `get_references()`: Returns the input position
- `get_hover()`: Returns the line content
- `enrich_symbol()`: Returns mock signature

---

## Symbol Operations (NEW)

### Class: `SymbolOperator`

Advanced symbol manipulation capabilities for code editing.

#### Methods

| Method | Description | Priority |
|--------|-------------|----------|
| `find_symbol(name, file_path?, symbol_type?)` | Find symbol by name across workspace | HIGH |
| `insert_after_symbol(symbol_id, code)` | Insert code after a symbol | HIGH |
| `replace_symbol(symbol_id, new_code)` | Replace symbol implementation | HIGH |
| `find_referencing_symbols(symbol_id)` | Find all symbols that reference a symbol | MEDIUM |

---

## Factory Function

```python
def create_lsp_client(language: str, mock: bool = False) -> BaseLSPClient:
    """
    Create an LSP client instance.
    
    Args:
        language: Target language (python, typescript, javascript, go)
        mock: Use mock client for testing
        
    Returns:
        BaseLSPClient implementation
    """
```

---

## Integration with RAG Pipeline

### Symbol Enrichment Flow

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│ Tree-sitter │────>│ LSP Client   │────>│ Graph Store │
│   Parser    │     │ Enrichment   │     │   Nodes     │
└─────────────┘     └──────────────┘     └─────────────┘
      │                    │                    │
      │ Extract            │ Add type info     │ Store with
      │ symbols            │ + references      │ relationships
      └────────────────────┴────────────────────┘
```

### Usage Example

```python
from src.indexing.lsp_client import create_lsp_client, StdioLSPClient
from src.indexing.tree_sitter_parser import TreeSitterParser
from src.models.symbols import Position

async def enrich_codebase(workspace_path: str):
    # Initialize parser and LSP
    parser = TreeSitterParser()
    lsp = create_lsp_client("python")
    
    await lsp.initialize(workspace_path)
    
    try:
        # Parse file
        result = parser.parse_file("src/main.py")
        
        # Enrich each symbol
        for symbol in result.symbols:
            enrichment = await lsp.enrich_symbol(symbol)
            print(f"{symbol.name}: {enrichment.signature}")
    finally:
        await lsp.shutdown()
```

---

## Configuration

### Environment Variables

None required - LSP servers are discovered automatically.

### Dependencies

```
# requirements.txt
# LSP servers are installed separately:
# - npm install -g typescript-language-server typescript
# - pip install python-lsp-server
# - go install golang.org/x/tools/gopls@latest
```

---

## Error Handling

| Error | Cause | Solution |
|-------|-------|----------|
| `RuntimeError: LSP server not found` | Language server not installed | Install the appropriate LSP server |
| `TimeoutError: LSP initialization timed out` | Server took too long to start | Increase timeout or check server health |
| `ValueError: Unsupported language` | Language not in SERVER_COMMANDS | Add language support or use fallback |

---

## Performance Considerations

1. **Caching**: Enable caching for repeated queries (default: enabled)
2. **Rate Limiting**: Respects 100 req/min limit to prevent server overload
3. **Batch Operations**: Use `enrich_symbol()` to combine multiple queries
4. **Connection Reuse**: Single LSP instance per workspace
5. **Lazy Loading**: Parsers loaded on-demand per language

---

## Extension: Adding New Languages

To add support for a new language:

1. Add to `SERVER_COMMANDS`:

```python
SERVER_COMMANDS = {
    ...
    "rust": ["rust-analyzer"],
}
```

1. Add language detection in `tree_sitter_parser.py`:

```python
LANGUAGE_EXTENSIONS = {
    ...
    "rust": [".rs"],
}
```

1. Install the language server:

```bash
# Example for Rust
rustup component add rust-analyzer
```

---

## Serena Feature Comparison

| Feature | Status | Notes |
|---------|--------|-------|
| `get_definition` | ✅ Implemented | Full LSP support |
| `get_references` | ✅ Implemented | Full LSP support |
| `get_hover` | ✅ Implemented | Full LSP support |
| `find_symbol` (by name) | ✅ NEW | Cross-file symbol search |
| `insert_after_symbol` | ✅ NEW | Code insertion capability |
| `replace_symbol` | ✅ NEW | Symbol replacement |
| `find_referencing_symbols` | ✅ Enhanced | Deep reference analysis |
| Cross-file navigation | ✅ Implemented | Via LSP |
| Multi-language support | ✅ 4 languages | TypeScript, JavaScript, Python, Go |

---

## MockSandbox Integration

The `SymbolOperator` is fully integrated into `MockSandbox`, providing symbol operations through the sandbox interface:

### Using Symbol Operations via Sandbox

```python
from src.sandbox.mock_sandbox import create_mock_sandbox

async def example_usage():
    # Create and initialize sandbox
    sandbox = await create_mock_sandbox("./my_project")
    
    # Index the repository first
    await sandbox.index()
    
    # 1. Find symbols by name
    matches = await sandbox.find_symbol("UserManager", symbol_type="class")
    for match in matches:
        print(f"Found: {match.symbol.name} in {match.file_path}")
    
    # 2. Insert code after a symbol
    edit = await sandbox.insert_after_symbol(
        symbol_id=matches[0].symbol.id,
        code='def new_method(self):\n    """A new method."""\n    pass',
        apply=True  # Apply changes immediately
    )
    
    # 3. Replace a symbol's implementation
    edit = await sandbox.replace_symbol(
        symbol_id="main.py:10:greet",
        new_code='def greet(name: str) -> str:\n    return f"Hi, {name}!"',
        preserve_docstring=True,
        apply=True
    )
    
    # 4. Find all references to a symbol
    refs = await sandbox.find_referencing_symbols(
        symbol_id=matches[0].symbol.id,
        include_imports=True,
        include_calls=True,
        include_inheritance=True
    )
    for ref in refs:
        print(f"{ref.reference_type}: {ref.file_path}:{ref.line}")
    
    # 5. Get symbol statistics
    stats = sandbox.get_symbol_stats()
    print(f"Indexed: {stats['indexed_files']} files, {stats['total_symbols']} symbols")
```

### REST API Endpoints

Symbol operations are exposed via the FastAPI backend:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/symbols/{repo_id}/find` | POST | Search for symbols by name |
| `/api/symbols/{repo_id}/insert` | POST | Insert code after a symbol |
| `/api/symbols/{repo_id}/replace` | POST | Replace symbol implementation |
| `/api/symbols/{repo_id}/references` | POST | Find symbol references |
| `/api/symbols/{repo_id}/stats` | GET | Get symbol index statistics |
| `/api/symbols/{repo_id}/cache` | DELETE | Clear symbol cache |

---

## Changelog

### v2.1.0 (Current)

- Integrated `SymbolOperator` into `MockSandbox` class
- Added `find_symbol()`, `insert_after_symbol()`, `replace_symbol()`, `find_referencing_symbols()` methods to sandbox
- Added `get_symbol_stats()` method to sandbox
- Automatic symbol index refresh after code modifications
- Symbol operator cache cleared on sandbox shutdown

### v2.0.0
