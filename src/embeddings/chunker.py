from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from pathlib import Path

from src.models.symbols import Symbol, FileParseResult, Chunk, SymbolType


@dataclass
class ChunkingConfig:
    max_chunk_lines: int = 512
    overlap_lines: int = 50
    min_chunk_lines: int = 5
    include_docstrings: bool = True
    include_imports: bool = False
    context_lines_before: int = 2
    context_lines_after: int = 2


class FunctionLevelChunker:

    def __init__(self, config: Optional[ChunkingConfig] = None):
        self.config = config or ChunkingConfig()
        self._file_content_cache: Dict[str, str] = {}

    def chunk_symbols(
        self,
        symbols: List[Symbol],
        file_contents: Optional[Dict[str, str]] = None
    ) -> List[Chunk]:
        if file_contents:
            self._file_content_cache.update(file_contents)

        chunks = []
        for symbol in symbols:
            if symbol.type in (SymbolType.IMPORT, SymbolType.EXPORT, SymbolType.VARIABLE):
                continue

            code = self._extract_code(symbol)
            if not code or len(code.strip()) < 10:
                continue

            line_count = symbol.range.end.line - symbol.range.start.line

            if line_count <= self.config.max_chunk_lines:
                chunks.append(self._create_chunk(symbol, code))
            else:
                sub_chunks = self._split_large_symbol(symbol, code)
                chunks.extend(sub_chunks)

        return chunks

    def chunk_file(self, parse_result: FileParseResult, content: str) -> List[Chunk]:
        self._file_content_cache[parse_result.file] = content

        if parse_result.symbols:
            for symbol in parse_result.symbols:
                if symbol.file and symbol.file != parse_result.file:
                    self._file_content_cache[symbol.file] = content
                    break

        return self.chunk_symbols(parse_result.symbols)

    def _extract_code(self, symbol: Symbol) -> str:
        content = self._file_content_cache.get(symbol.file)
        if not content:
            try:
                content = Path(symbol.file).read_text(encoding='utf-8')
                self._file_content_cache[symbol.file] = content
            except Exception:
                return ""

        lines = content.splitlines()

        start_line = max(0, symbol.range.start.line - 1 - self.config.context_lines_before)
        end_line = min(len(lines), symbol.range.end.line + self.config.context_lines_after)

        return "\n".join(lines[start_line:end_line])

    def _create_chunk(self, symbol: Symbol, code: str) -> Chunk:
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

            start = end - overlap if end < total_lines else total_lines
            chunk_index += 1

        return chunks

    def clear_cache(self):
        self._file_content_cache.clear()


class FileChunker:

    def __init__(self, max_chunk_size: int = 4000):
        self.max_chunk_size = max_chunk_size

    def chunk_file(self, file_path: str, content: str, language: str) -> List[Chunk]:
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

        chunks = []
        lines = content.splitlines()
        chunk_lines = []
        chunk_size = 0
        chunk_index = 0
        start_line = 1

        for i, line in enumerate(lines):
            chunk_lines.append(line)
            chunk_size += len(line) + 1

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


class ParentAwareChunker:

    def __init__(self, config: Optional[ChunkingConfig] = None, max_file_summary_chars: int = 2000):
        self.config = config or ChunkingConfig()
        self._function_chunker = FunctionLevelChunker(self.config)
        self._file_chunker = FileChunker()
        self._max_file_summary_chars = max_file_summary_chars

    def chunk_file(self, parse_result: FileParseResult, content: str) -> List[Chunk]:
        chunks = []

        file_chunk = self._create_file_summary_chunk(parse_result, content)
        if file_chunk:
            chunks.append(file_chunk)

        glue_chunks = self._extract_glue_code(parse_result, content)
        chunks.extend(glue_chunks)

        symbol_chunks = self._function_chunker.chunk_file(parse_result, content)
        for chunk in symbol_chunks:
            chunk.metadata["parent_chunk_id"] = f"{parse_result.file}:file_summary"
            chunk.metadata["file_path"] = parse_result.file
        chunks.extend(symbol_chunks)

        return chunks

    def _create_file_summary_chunk(self, parse_result: FileParseResult, content: str) -> Optional[Chunk]:
        summary_parts = []

        lines = content.splitlines()
        for line in lines[:30]:
            stripped = line.strip()
            if stripped.startswith(("#", "//", "/*", "*", "\"\"\"", "'''")):
                summary_parts.append(stripped)
            elif not stripped:
                continue
            else:
                break

        import_lines = []
        for imp in parse_result.imports[:20]:
            import_lines.append(imp.source if hasattr(imp, 'source') else str(imp))

        if import_lines:
            summary_parts.append("Imports: " + ", ".join(import_lines))

        export_names = []
        for exp in parse_result.exports[:20]:
            export_names.append(exp.name if hasattr(exp, 'name') else str(exp))
        if export_names:
            summary_parts.append("Exports: " + ", ".join(export_names))

        symbol_signatures = []
        for s in parse_result.symbols[:30]:
            sig = f"{s.type.value} {s.name}"
            if s.signature:
                sig += f": {s.signature[:80]}"
            symbol_signatures.append(sig)
        if symbol_signatures:
            summary_parts.append("Symbols:\n" + "\n".join(f"  - {sig}" for sig in symbol_signatures))

        if not summary_parts:
            return None

        summary_content = "\n".join(summary_parts)
        if len(summary_content) > self._max_file_summary_chars:
            summary_content = summary_content[:self._max_file_summary_chars] + "\n... [truncated]"

        return Chunk(
            id=f"{parse_result.file}:file_summary",
            code=summary_content,
            metadata={
                "file": parse_result.file,
                "type": "file_summary",
                "language": parse_result.language,
                "line_start": 1,
                "line_end": len(lines),
                "symbol_count": len(parse_result.symbols),
                "import_count": len(parse_result.imports),
                "is_parent": True,
            }
        )

    def _extract_glue_code(self, parse_result: FileParseResult, content: str) -> List[Chunk]:
        lines = content.splitlines()
        if not lines:
            return []

        symbol_ranges = set()
        for s in parse_result.symbols:
            for line_num in range(s.range.start.line, s.range.end.line + 1):
                symbol_ranges.add(line_num)

        glue_lines = []
        glue_start = None
        chunks = []
        chunk_index = 0

        for i, line in enumerate(lines):
            line_num = i + 1
            if line_num not in symbol_ranges:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith(("import ", "from ", "#", "//", "/*")):
                    continue
                if glue_start is None:
                    glue_start = line_num
                glue_lines.append(line)
            else:
                if glue_lines and len(glue_lines) >= self.config.min_chunk_lines:
                    glue_code = "\n".join(glue_lines)
                    if len(glue_code.strip()) >= 20:
                        chunks.append(Chunk(
                            id=f"{parse_result.file}:glue_{chunk_index}",
                            code=glue_code,
                            metadata={
                                "file": parse_result.file,
                                "type": "glue_code",
                                "language": parse_result.language,
                                "line_start": glue_start,
                                "line_end": line_num - 1,
                                "parent_chunk_id": f"{parse_result.file}:file_summary",
                            }
                        ))
                        chunk_index += 1
                glue_lines = []
                glue_start = None

        if glue_lines and len(glue_lines) >= self.config.min_chunk_lines:
            glue_code = "\n".join(glue_lines)
            if len(glue_code.strip()) >= 20:
                chunks.append(Chunk(
                    id=f"{parse_result.file}:glue_{chunk_index}",
                    code=glue_code,
                    metadata={
                        "file": parse_result.file,
                        "type": "glue_code",
                        "language": parse_result.language,
                        "line_start": glue_start,
                        "line_end": len(lines),
                        "parent_chunk_id": f"{parse_result.file}:file_summary",
                    }
                ))

        return chunks

    def clear_cache(self):
        self._function_chunker.clear_cache()


class ControlFlowAwareChunker:

    CONTROL_FLOW_PATTERNS = [
        "if ", "elif ", "else:", "else ",
        "for ", "while ",
        "try:", "except ", "except:", "finally:",
        "with ", "match ", "case ",
    ]

    def __init__(self, config: Optional[ChunkingConfig] = None, merge_threshold: int = 5):
        self.config = config or ChunkingConfig()
        self.merge_threshold = merge_threshold
        self._function_chunker = FunctionLevelChunker(config)

    def chunk_symbols(
        self,
        symbols: List[Symbol],
        file_contents: Optional[Dict[str, str]] = None
    ) -> List[Chunk]:
        if file_contents:
            self._function_chunker._file_content_cache.update(file_contents)

        trivial: List[Symbol] = []
        normal: List[Symbol] = []

        for symbol in symbols:
            if symbol.type in (SymbolType.IMPORT, SymbolType.EXPORT, SymbolType.VARIABLE):
                continue
            line_count = symbol.range.end.line - symbol.range.start.line
            if line_count <= self.merge_threshold and symbol.type in (SymbolType.FUNCTION, SymbolType.METHOD):
                trivial.append(symbol)
            else:
                normal.append(symbol)

        chunks = []

        merged_groups = self._group_trivial_symbols(trivial)
        for group_file, group_symbols in merged_groups.items():
            if len(group_symbols) == 1:
                code = self._function_chunker._extract_code(group_symbols[0])
                if code and len(code.strip()) >= 10:
                    chunks.append(self._function_chunker._create_chunk(group_symbols[0], code))
                continue

            merged_codes = []
            first = group_symbols[0]
            last = group_symbols[-1]
            for s in group_symbols:
                code = self._function_chunker._extract_code(s)
                if code:
                    merged_codes.append(code)

            if merged_codes:
                merged = "\n\n".join(merged_codes)
                chunks.append(Chunk(
                    id=f"{group_file}:merged_{first.range.start.line}_{last.range.end.line}",
                    code=merged,
                    metadata={
                        "file": group_file,
                        "type": "merged_helpers",
                        "symbol_names": [s.name for s in group_symbols],
                        "symbol_count": len(group_symbols),
                        "language": first.language if hasattr(first, 'language') else "unknown",
                        "line_start": first.range.start.line,
                        "line_end": last.range.end.line,
                    }
                ))

        for symbol in normal:
            code = self._function_chunker._extract_code(symbol)
            if not code or len(code.strip()) < 10:
                continue

            line_count = symbol.range.end.line - symbol.range.start.line
            if line_count > self.config.max_chunk_lines:
                sub_chunks = self._split_by_control_flow(symbol, code)
                chunks.extend(sub_chunks)
            else:
                chunks.append(self._function_chunker._create_chunk(symbol, code))

        return chunks

    def _group_trivial_symbols(self, symbols: List[Symbol]) -> Dict[str, List[Symbol]]:
        groups: Dict[str, List[Symbol]] = {}
        for s in symbols:
            groups.setdefault(s.file, []).append(s)

        result: Dict[str, List[Symbol]] = {}
        for file_path, syms in groups.items():
            syms.sort(key=lambda s: s.range.start.line)
            current_group: List[Symbol] = []
            for s in syms:
                if not current_group:
                    current_group.append(s)
                    continue
                gap = s.range.start.line - current_group[-1].range.end.line
                if gap <= 3:
                    current_group.append(s)
                else:
                    key = f"{file_path}:{current_group[0].range.start.line}"
                    result[key] = current_group
                    current_group = [s]
            if current_group:
                key = f"{file_path}:{current_group[0].range.start.line}"
                result[key] = current_group

        return result

    def _split_by_control_flow(self, symbol: Symbol, code: str) -> List[Chunk]:
        lines = code.split("\n")
        blocks: List[Dict[str, Any]] = []
        current_block_start = 0
        current_block_indent = 0

        for i, line in enumerate(lines):
            stripped = line.lstrip()
            if not stripped:
                continue

            indent = len(line) - len(stripped)
            is_control = any(stripped.startswith(p) for p in self.CONTROL_FLOW_PATTERNS)

            if is_control and indent <= current_block_indent + 4 and i > 0:
                if i - current_block_start >= 3:
                    blocks.append({
                        "start": current_block_start,
                        "end": i,
                        "lines": lines[current_block_start:i]
                    })
                current_block_start = i
                current_block_indent = indent

        if len(lines) - current_block_start >= 3:
            blocks.append({
                "start": current_block_start,
                "end": len(lines),
                "lines": lines[current_block_start:]
            })

        if len(blocks) <= 1:
            return self._function_chunker._split_large_symbol(symbol, code)

        chunks = []
        for idx, block in enumerate(blocks):
            block_code = "\n".join(block["lines"])
            if len(block_code.strip()) < 10:
                continue
            chunks.append(Chunk(
                id=f"{symbol.id}:block_{idx}",
                code=block_code,
                metadata={
                    "file": symbol.file,
                    "type": "control_flow_block",
                    "symbol_name": symbol.name,
                    "block_index": idx,
                    "block_count": len(blocks),
                    "line_start": symbol.range.start.line + block["start"],
                    "line_end": symbol.range.start.line + block["end"],
                    "parent_symbol": symbol.id,
                }
            ))

        return chunks

    def clear_cache(self):
        self._function_chunker.clear_cache()

