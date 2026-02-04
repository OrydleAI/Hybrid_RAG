# Indexing module - Tree-sitter and LSP integration
from .tree_sitter_parser import TreeSitterParser, LANGUAGE_EXTENSIONS, EXTENSION_TO_LANGUAGE
from .lsp_client import (
    LSPLocation,
    HoverInfo,
    LSPEnrichment,
    LSPCache,
    BaseLSPClient,
    StdioLSPClient,
    MockLSPClient,
    create_lsp_client
)
from .symbol_operator import (
    SymbolOperator,
    SymbolMatch,
    CodeEdit,
    ReferencingSymbol,
    SymbolSearchScope,
    create_symbol_operator
)
from .incremental import (
    Edit,
    FileState,
    FileChange,
    ChangeType,
    FileTracker,
    IncrementalIndexer,
    compute_minimal_edits
)

__all__ = [
    # Parser
    "TreeSitterParser",
    "LANGUAGE_EXTENSIONS",
    "EXTENSION_TO_LANGUAGE",
    # LSP Client
    "LSPLocation",
    "HoverInfo",
    "LSPEnrichment",
    "LSPCache",
    "BaseLSPClient",
    "StdioLSPClient",
    "MockLSPClient",
    "create_lsp_client",
    # Symbol Operations
    "SymbolOperator",
    "SymbolMatch",
    "CodeEdit",
    "ReferencingSymbol",
    "SymbolSearchScope",
    "create_symbol_operator",
    # Incremental Parsing
    "Edit",
    "FileState",
    "FileChange",
    "ChangeType",
    "FileTracker",
    "IncrementalIndexer",
    "compute_minimal_edits",
]