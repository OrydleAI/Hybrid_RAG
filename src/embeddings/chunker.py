"""
Code chunking strategies for embedding generation.
Creates semantic chunks from parsed symbols.
"""
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from pathlib import Path

from src.models.symbols import Symbol, FileParseResult, Chunk, SymbolType


@dataclass
class ChunkingConfig:
    """Configuration for code chunking."""
    max_chunk_lines: int = 512  # Max lines per chunk
    overlap_lines: int = 50     # Lines to overlap between chunks
    min_chunk_lines: int = 5    # Minimum lines to create a chunk
    include_docstrings: bool = True
    include_imports: bool = False  # Include import context
    context_lines_before: int = 2  # Lines of context before symbol
    context_lines_after: int = 2   # Lines of context after symbol


class FunctionLevelChunker:
    """
    Creates 1 embedding per function/class/module.
    For large functions (>512 lines), splits at logical boundaries.
    """
    
    def __init__(self, config: Optional[ChunkingConfig] = None):
        self.config = config or ChunkingConfig()
        self._file_content_cache: Dict[str, str] = {}
    
    def chunk_symbols(
        self, 
        symbols: List[Symbol], 
        file_contents: Optional[Dict[str, str]] = None
    ) -> List[Chunk]:
        """
        Create chunks from symbols.
        
        Args:
            symbols: List of symbols to create chunks for
            file_contents: Optional dict mapping file paths to content
            
        Returns:
            List of Chunk objects ready for embedding
        """
        if file_contents:
            self._file_content_cache.update(file_contents)
        
        chunks = []
        for symbol in symbols:
            # Skip certain symbol types
            if symbol.type in (SymbolType.IMPORT, SymbolType.EXPORT, SymbolType.VARIABLE):
                continue
            
            # Get code content for symbol
            code = self._extract_code(symbol)
            if not code or len(code.strip()) < 10:
                continue
            
            line_count = symbol.range.end.line - symbol.range.start.line
            
            if line_count <= self.config.max_chunk_lines:
                # Single chunk for small symbols
                chunks.append(self._create_chunk(symbol, code))
            else:
                # Split large symbols
                sub_chunks = self._split_large_symbol(symbol, code)
                chunks.extend(sub_chunks)
        
        return chunks
    
    def chunk_file(self, parse_result: FileParseResult, content: str) -> List[Chunk]:
        """
        Create chunks from a parsed file.
        
        Args:
            parse_result: Parsed file result with symbols
            content: File content
            
        Returns:
            List of chunks
        """
        # Cache content with both the parse result file path AND symbol file paths
        # This handles the case where parse_result.file is relative but symbols have absolute paths
        self._file_content_cache[parse_result.file] = content
        
        # Also cache with symbol file paths (which may be absolute)
        if parse_result.symbols:
            for symbol in parse_result.symbols:
                if symbol.file and symbol.file != parse_result.file:
                    self._file_content_cache[symbol.file] = content
                    break  # All symbols in the same file have the same path
        
        return self.chunk_symbols(parse_result.symbols)
    
    def _extract_code(self, symbol: Symbol) -> str:
        """Extract code content for a symbol."""
        content = self._file_content_cache.get(symbol.file)
        if not content:
            # Try to read file
            try:
                content = Path(symbol.file).read_text(encoding='utf-8')
                self._file_content_cache[symbol.file] = content
            except Exception:
                return ""
        
        lines = content.splitlines()
        
        # Calculate line range with context
        start_line = max(0, symbol.range.start.line - 1 - self.config.context_lines_before)
        end_line = min(len(lines), symbol.range.end.line + self.config.context_lines_after)
        
        return "\n".join(lines[start_line:end_line])
    
    def _create_chunk(self, symbol: Symbol, code: str) -> Chunk:
        """Create a chunk from a symbol and its code."""
        return Chunk(
            id=symbol.id,
            code=code,
            metadata={
                "file": symbol.file,
                "name": symbol.name,
                "type": symbol.type.value,
                "line_start": symbol.range.start.line,
                "line_end": symbol.range.end.line,
                "docstring": symbol.docstring or "",
                "scope": symbol.scope,
                "parent": symbol.parent,
            }
        )
    
    def _split_large_symbol(self, symbol: Symbol, code: str) -> List[Chunk]:
        """
        Split a large function/class into multiple chunks with overlap.
        Tries to split at logical boundaries (methods, nested functions).
        """
        lines = code.splitlines()
        total_lines = len(lines)
        chunks = []
        
        chunk_size = self.config.max_chunk_lines
        overlap = self.config.overlap_lines
        
        start = 0
        chunk_index = 0
        
        while start < total_lines:
            end = min(start + chunk_size, total_lines)
            chunk_lines = lines[start:end]
            chunk_code = "\n".join(chunk_lines)
            
            # Create chunk with modified ID for sub-chunks
            chunk_id = f"{symbol.id}:chunk_{chunk_index}"
            
            chunks.append(Chunk(
                id=chunk_id,
                code=chunk_code,
                metadata={
                    "file": symbol.file,
                    "name": symbol.name,
                    "type": symbol.type.value,
                    "line_start": symbol.range.start.line + start,
                    "line_end": symbol.range.start.line + end - 1,
                    "docstring": symbol.docstring if chunk_index == 0 else "",
                    "scope": symbol.scope,
                    "parent": symbol.parent,
                    "chunk_index": chunk_index,
                    "is_partial": True,
                }
            ))
            
            # Move start with overlap
            start = end - overlap if end < total_lines else total_lines
            chunk_index += 1
        
        return chunks
    
    def clear_cache(self):
        """Clear the file content cache."""
        self._file_content_cache.clear()


class FileChunker:
    """
    Creates chunks at the file level.
    Useful for configuration files, small modules, etc.
    """
    
    def __init__(self, max_chunk_size: int = 4000):
        self.max_chunk_size = max_chunk_size
    
    def chunk_file(self, file_path: str, content: str, language: str) -> List[Chunk]:
        """Create chunks from entire file content."""
        if len(content) <= self.max_chunk_size:
            return [Chunk(
                id=f"{file_path}:file",
                code=content,
                metadata={
                    "file": file_path,
                    "type": "file",
                    "language": language,
                    "line_start": 1,
                    "line_end": content.count("\n") + 1,
                }
            )]
        
        # Split into chunks
        chunks = []
        lines = content.splitlines()
        chunk_lines = []
        chunk_size = 0
        chunk_index = 0
        start_line = 1
        
        for i, line in enumerate(lines):
            chunk_lines.append(line)
            chunk_size += len(line) + 1  # +1 for newline
            
            if chunk_size >= self.max_chunk_size:
                chunks.append(Chunk(
                    id=f"{file_path}:file:chunk_{chunk_index}",
                    code="\n".join(chunk_lines),
                    metadata={
                        "file": file_path,
                        "type": "file",
                        "language": language,
                        "line_start": start_line,
                        "line_end": i + 1,
                        "chunk_index": chunk_index,
                    }
                ))
                chunk_lines = []
                chunk_size = 0
                start_line = i + 2
                chunk_index += 1
        
        # Add remaining lines
        if chunk_lines:
            chunks.append(Chunk(
                id=f"{file_path}:file:chunk_{chunk_index}",
                code="\n".join(chunk_lines),
                metadata={
                    "file": file_path,
                    "type": "file",
                    "language": language,
                    "line_start": start_line,
                    "line_end": len(lines),
                    "chunk_index": chunk_index,
                }
            ))
        
        return chunks
