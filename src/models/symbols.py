"""
Pydantic models for code symbols, parsing results, and LSP enrichments.
Used throughout the indexing pipeline.
"""
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime
import hashlib


class SymbolType(str, Enum):
    """Types of code symbols we can extract."""
    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    VARIABLE = "variable"
    CONSTANT = "constant"
    INTERFACE = "interface"
    TYPE_ALIAS = "type_alias"
    ENUM = "enum"
    MODULE = "module"
    IMPORT = "import"
    EXPORT = "export"


class Position(BaseModel):
    """Position in a file (1-indexed)."""
    line: int = Field(..., ge=1, description="Line number (1-indexed)")
    column: int = Field(..., ge=0, description="Column number (0-indexed)")
    
    def to_lsp_position(self) -> Dict[str, int]:
        """Convert to LSP position format (0-indexed line)."""
        return {"line": self.line - 1, "character": self.column}


class Range(BaseModel):
    """Range in a file with start and end positions."""
    start: Position
    end: Position
    
    @property
    def line_count(self) -> int:
        """Number of lines this range spans."""
        return self.end.line - self.start.line + 1


class Symbol(BaseModel):
    """
    Represents a code symbol extracted from source code.
    Core unit for the indexing pipeline.
    """
    id: str = Field(..., description="Unique identifier: file:line:name")
    name: str = Field(..., description="Symbol name (e.g., 'useAuth')")
    type: SymbolType = Field(..., description="Type of symbol")
    scope: str = Field(default="local", description="Scope: 'export' or 'local'")
    range: Range = Field(..., description="Position in source file")
    file: str = Field(..., description="File path relative to workspace")
    docstring: Optional[str] = Field(default=None, description="Docstring or JSDoc")
    signature: Optional[str] = Field(default=None, description="Type signature from LSP")
    parent: Optional[str] = Field(default=None, description="Parent symbol ID (for methods)")
    
    @classmethod
    def create_id(cls, file: str, line: int, name: str) -> str:
        """Generate unique symbol ID."""
        return f"{file}:{line}:{name}"


class ImportInfo(BaseModel):
    """Information about an import statement."""
    module: str = Field(..., description="Imported module/package")
    names: List[str] = Field(default_factory=list, description="Imported names")
    alias: Optional[str] = Field(default=None, description="Import alias")
    is_default: bool = Field(default=False, description="Is default import")
    line: int = Field(..., description="Line number of import")


class ExportInfo(BaseModel):
    """Information about an export statement."""
    name: str = Field(..., description="Exported name")
    is_default: bool = Field(default=False, description="Is default export")
    line: int = Field(..., description="Line number of export")


class FileParseResult(BaseModel):
    """
    Result of parsing a single file with Tree-sitter.
    Contains symbols, imports, exports, and file metadata.
    """
    file: str = Field(..., description="File path")
    hash: str = Field(..., description="SHA256 hash of file content")
    language: str = Field(..., description="Detected language")
    symbols: List[Symbol] = Field(default_factory=list)
    imports: List[ImportInfo] = Field(default_factory=list)
    exports: List[ExportInfo] = Field(default_factory=list)
    node_count: int = Field(default=0, description="Total AST nodes")
    parse_time_ms: float = Field(default=0, description="Parse time in milliseconds")
    errors: List[str] = Field(default_factory=list, description="Parse errors")
    
    @classmethod
    def compute_file_hash(cls, content: str) -> str:
        """Compute SHA256 hash of file content."""
        return hashlib.sha256(content.encode()).hexdigest()


class LSPEnrichment(BaseModel):
    """
    LSP-derived enrichment data for a symbol.
    Contains type information, definitions, and references.
    """
    symbol_id: str = Field(..., description="ID of the enriched symbol")
    signature: Optional[str] = Field(default=None, description="Full type signature")
    type_info: Optional[str] = Field(default=None, description="Inferred type")
    definition_location: Optional[str] = Field(default=None, description="Where defined")
    references: List[str] = Field(default_factory=list, description="Reference locations")
    hover_docs: Optional[str] = Field(default=None, description="Hover documentation")


class IndexResult(BaseModel):
    """Result of indexing a directory or repository."""
    sandbox_id: Optional[str] = Field(default=None, description="Sandbox ID if applicable")
    workspace_path: str = Field(..., description="Path to indexed workspace")
    file_count: int = Field(default=0, description="Number of files indexed")
    symbol_count: int = Field(default=0, description="Total symbols extracted")
    import_count: int = Field(default=0, description="Total imports detected")
    export_count: int = Field(default=0, description="Total exports detected")
    files: List[FileParseResult] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list, description="Any errors encountered")
    duration_ms: float = Field(default=0, description="Total indexing time")
    timestamp: datetime = Field(default_factory=datetime.now)
    
    @property
    def success(self) -> bool:
        """Check if indexing was successful."""
        return len(self.errors) == 0


class Chunk(BaseModel):
    """
    A chunk of code ready for embedding generation.
    Created from symbols for vector storage.
    """
    id: str = Field(..., description="Unique chunk ID")
    code: str = Field(..., description="Code content")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = Field(default=None, description="Vector embedding")
    
    @property
    def token_estimate(self) -> int:
        """Rough estimate of tokens (chars / 4)."""
        return len(self.code) // 4
