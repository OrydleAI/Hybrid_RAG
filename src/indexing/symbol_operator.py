"""
Symbol Operations for Code Manipulation.

Provides advanced symbol lookup and code editing capabilities:
- find_symbol: Cross-file symbol search by name
- insert_after_symbol: Insert code after a symbol
- replace_symbol: Replace symbol implementations
- find_referencing_symbols: Deep reference analysis

These features close the Serena Feature comparison gaps.
"""
import os
import re
import asyncio
from pathlib import Path
from typing import Optional, List, Dict, Any, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
from venv import logger

from src.models.symbols import Symbol, SymbolType, Position, Range, FileParseResult
from src.indexing.tree_sitter_parser import TreeSitterParser
from src.indexing.lsp_client import BaseLSPClient, LSPLocation, create_lsp_client


class SymbolSearchScope(str, Enum):
    """Scope for symbol search operations."""
    FILE = "file"          # Single file only
    DIRECTORY = "directory" # Within a directory
    WORKSPACE = "workspace" # Entire workspace


@dataclass
class SymbolMatch:
    """Result of a symbol search operation."""
    symbol: Symbol
    file_path: str
    match_score: float = 1.0  # Relevance score (0-1)
    context_before: List[str] = field(default_factory=list)
    context_after: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol_id": self.symbol.id,
            "name": self.symbol.name,
            "type": self.symbol.type.value,
            "file": self.file_path,
            "line": self.symbol.range.start.line,
            "score": self.match_score,
            "context_before": self.context_before,
            "context_after": self.context_after
        }


@dataclass
class CodeEdit:
    """Represents a code edit operation."""
    file_path: str
    start_line: int
    end_line: int
    old_text: str
    new_text: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "old_text": self.old_text,
            "new_text": self.new_text
        }


@dataclass 
class ReferencingSymbol:
    """A symbol that references another symbol."""
    symbol: Symbol
    reference_type: str  # "call", "import", "inheritance", "type_annotation"
    file_path: str
    line: int
    context: str  # The line of code containing the reference


class SymbolOperator:
    """
    Advanced symbol operations for code manipulation.
    
    Capabilities:
    - Cross-file symbol search by name (find_symbol)
    - Code insertion after symbols (insert_after_symbol)
    - Symbol replacement (replace_symbol)
    - Deep reference analysis (find_referencing_symbols)
    
    This class addresses the Serena Feature capability gaps in the current system.
    """
    
    def __init__(
        self,
        parser: Optional[TreeSitterParser] = None,
        lsp_client: Optional[BaseLSPClient] = None,
        workspace_path: Optional[str] = None
    ):
        """
        Initialize the SymbolOperator.
        
        Args:
            parser: TreeSitterParser instance (created if not provided)
            lsp_client: LSP client for enhanced lookups (optional)
            workspace_path: Root path for workspace searches
        """
        self.parser = parser or TreeSitterParser()
        self.lsp_client = lsp_client
        self.workspace_path = workspace_path
        
        # Cache for parsed files
        self._symbol_index: Dict[str, List[Symbol]] = {}  # file -> symbols
        self._name_index: Dict[str, List[Symbol]] = {}    # name -> symbols
        self._indexed_files: Set[str] = set()
    
    async def initialize(self, workspace_path: str):
        """
        Initialize the operator and build symbol index.
        
        Args:
            workspace_path: Root directory to index
        """
        self.workspace_path = os.path.abspath(workspace_path)
        await self._build_index()
    
    async def _build_index(self):
        """Build the symbol index for the workspace."""
        if not self.workspace_path:
            return
        
        # Find all source files
        source_files = self._find_source_files(self.workspace_path)
        
        for file_path in source_files:
            await self._index_file(file_path)
    
    def _find_source_files(self, directory: str) -> List[str]:
        """Find all source files in directory."""
        extensions = {'.py', '.ts', '.tsx', '.js', '.jsx', '.go'}
        source_files = []
        
        for root, dirs, files in os.walk(directory):
            # Skip common non-source directories
            dirs[:] = [d for d in dirs if d not in {
                'node_modules', '.git', '__pycache__', '.venv', 
                'venv', 'dist', 'build', '.next'
            }]
            
            for file in files:
                if Path(file).suffix.lower() in extensions:
                    source_files.append(os.path.join(root, file))
        
        return source_files
    
    async def _index_file(self, file_path: str):
        """Index a single file."""
        if file_path in self._indexed_files:
            return
        
        try:
            result = self.parser.parse_file(file_path)
            
            # Store symbols by file
            self._symbol_index[file_path] = result.symbols
            
            # Index by name
            for symbol in result.symbols:
                if symbol.name not in self._name_index:
                    self._name_index[symbol.name] = []
                self._name_index[symbol.name].append(symbol)
            
            self._indexed_files.add(file_path)
            
        except Exception as e:
            print(f"Failed to index {file_path}: {e}")
    
    # =========================================================================
    # HIGH PRIORITY: find_symbol
    # =========================================================================
    
    async def find_symbol(
        self,
        name: str,
        file_path: Optional[str] = None,
        symbol_type: Optional[SymbolType] = None,
        scope: SymbolSearchScope = SymbolSearchScope.WORKSPACE,
        fuzzy: bool = False,
        limit: int = 50
    ) -> List[SymbolMatch]:
        """
        Find symbols by name across the workspace.
        
        This addresses the Serena Feature gap: "Currently has no cross-file 
        symbol search capability."
        
        Args:
            name: Symbol name to search for (exact or fuzzy)
            file_path: Restrict search to specific file (optional)
            symbol_type: Filter by symbol type (FUNCTION, CLASS, etc.)
            scope: Search scope (FILE, DIRECTORY, WORKSPACE)
            fuzzy: Enable fuzzy matching
            limit: Maximum results to return
            
        Returns:
            List of SymbolMatch objects sorted by relevance
        """
        matches: List[SymbolMatch] = []
        
        # Ensure index is built
        if not self._indexed_files and self.workspace_path:
            await self._build_index()
        
        # Determine search space
        if file_path:
            # Search specific file
            if file_path not in self._indexed_files:
                await self._index_file(file_path)
            symbols = self._symbol_index.get(file_path, [])
        elif scope == SymbolSearchScope.FILE and file_path:
            symbols = self._symbol_index.get(file_path, [])
        elif scope == SymbolSearchScope.DIRECTORY and file_path:
            # Search within directory
            dir_path = os.path.dirname(os.path.abspath(file_path))
            symbols = []
            for fp, syms in self._symbol_index.items():
                if fp.startswith(dir_path):
                    symbols.extend(syms)
        else:
            # Workspace-wide search
            if fuzzy:
                # For fuzzy search, check all symbols
                symbols = []
                for syms in self._symbol_index.values():
                    symbols.extend(syms)
            else:
                # For exact search, use name index
                symbols = self._name_index.get(name, [])
        
        # Filter and score matches
        for symbol in symbols:
            # Type filter
            if symbol_type and symbol.type != symbol_type:
                continue
            
            # Name matching
            if fuzzy:
                score = self._fuzzy_match_score(name, symbol.name)
                if score < 0.5:  # Minimum threshold
                    continue
            else:
                if symbol.name != name:
                    continue
                score = 1.0
            
            # Get context
            context_before, context_after = self._get_context(
                symbol.file, 
                symbol.range.start.line,
                symbol.range.end.line
            )
            
            matches.append(SymbolMatch(
                symbol=symbol,
                file_path=symbol.file,
                match_score=score,
                context_before=context_before,
                context_after=context_after
            ))
        
        # Sort by score (descending) and limit
        matches.sort(key=lambda m: m.match_score, reverse=True)
        return matches[:limit]
    
    def _fuzzy_match_score(self, query: str, target: str) -> float:
        """Calculate fuzzy match score between query and target."""
        query_lower = query.lower()
        target_lower = target.lower()
        
        # Exact match
        if query_lower == target_lower:
            return 1.0
        
        # Prefix match
        if target_lower.startswith(query_lower):
            return 0.9
        
        # Contains match
        if query_lower in target_lower:
            return 0.8
        
        # Subsequence match (camelCase/snake_case friendly)
        qi = 0
        for char in target_lower:
            if qi < len(query_lower) and char == query_lower[qi]:
                qi += 1
        
        if qi == len(query_lower):
            return 0.6 + 0.2 * (len(query) / len(target))
        
        return 0.0
    
    def _get_context(
        self, 
        file_path: str, 
        start_line: int, 
        end_line: int,
        context_lines: int = 2
    ) -> Tuple[List[str], List[str]]:
        """Get context lines around a symbol."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Get context before (1-indexed to 0-indexed)
            before_start = max(0, start_line - 1 - context_lines)
            before_end = start_line - 1
            context_before = [l.rstrip() for l in lines[before_start:before_end]]
            
            # Get context after
            after_start = end_line  # Already 0-indexed equivalent
            after_end = min(len(lines), end_line + context_lines)
            context_after = [l.rstrip() for l in lines[after_start:after_end]]
            
            return context_before, context_after
        except Exception:
            return [], []
    
    # =========================================================================
    # HIGH PRIORITY: insert_after_symbol
    # =========================================================================
    
    async def insert_after_symbol(
        self,
        symbol_id: str,
        code: str,
        preserve_indentation: bool = True
    ) -> Optional[CodeEdit]:
        """
        Insert code after a symbol.
        
        This addresses the Serena Feature gap: "Currently not implemented. 
        Add functionality to insert new code elements after a specified symbol."
        
        Args:
            symbol_id: Symbol ID (format: file:line:name)
            code: Code to insert
            preserve_indentation: Match the symbol's indentation
            
        Returns:
            CodeEdit describing the change, or None if symbol not found
        """
        # Find the symbol
        symbol = self._find_symbol_by_id(symbol_id)
        if not symbol:
            return None
        
        # Read the file
        try:
            with open(symbol.file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        except Exception:
            return None
        
        # Get insertion point (after symbol end)
        insert_line = symbol.range.end.line  # 1-indexed
        
        # Determine indentation
        if preserve_indentation and insert_line <= len(lines):
            # Use indentation of the symbol's first line
            symbol_line = lines[symbol.range.start.line - 1]
            indent = len(symbol_line) - len(symbol_line.lstrip())
            indent_str = symbol_line[:indent]
        else:
            indent_str = ""
        
        # Prepare code with proper indentation
        code_lines = code.split('\n')
        indented_code = '\n'.join(
            indent_str + line if line.strip() else line 
            for line in code_lines
        )
        
        # Add blank line separation
        new_text = '\n\n' + indented_code
        
        # Create the edit
        edit = CodeEdit(
            file_path=symbol.file,
            start_line=insert_line,
            end_line=insert_line,
            old_text="",
            new_text=new_text
        )
        
        return edit
    
    async def apply_edit(self, edit: CodeEdit) -> bool:
        """
        Apply a code edit to the file.
        
        Args:
            edit: CodeEdit to apply
            
        Returns:
            True if successful
        """
        try:
            with open(edit.file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Insert the new text after the specified line
            # Convert 1-indexed to 0-indexed
            insert_index = edit.end_line
            
            # Insert the new content
            new_content = edit.new_text
            if not new_content.endswith('\n'):
                new_content += '\n'
            
            lines.insert(insert_index, new_content)
            
            # Write back
            with open(edit.file_path, 'w', encoding='utf-8') as f:
                f.writelines(lines)
            
            # Invalidate cache for this file
            if edit.file_path in self._indexed_files:
                self._indexed_files.remove(edit.file_path)
                self._symbol_index.pop(edit.file_path, None)
            
            return True
        except Exception as e:
            print(f"Failed to apply edit: {e}")
            return False
    
    # =========================================================================
    # HIGH PRIORITY: replace_symbol
    # =========================================================================
    
    async def replace_symbol(
        self,
        symbol_id: str,
        new_code: str,
        preserve_docstring: bool = False
    ) -> Optional[CodeEdit]:
        """
        Replace a symbol's implementation with new code.
        
        This addresses the Serena Feature gap: "Currently not implemented. 
        Add functionality to replace existing symbols with new implementations."
        
        Args:
            symbol_id: Symbol ID (format: file:line:name)
            new_code: New implementation code
            preserve_docstring: Keep existing docstring if present
            
        Returns:
            CodeEdit describing the change, or None if symbol not found
        """
        # Find the symbol
        symbol = self._find_symbol_by_id(symbol_id)
        if not symbol:
            return None
        
        # Read the file
        try:
            with open(symbol.file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        except Exception:
            return None
        
        # Get symbol range (1-indexed)
        start_line = symbol.range.start.line
        end_line = symbol.range.end.line
        
        # Extract old text
        old_lines = lines[start_line - 1:end_line]
        old_text = ''.join(old_lines)
        
        # Preserve docstring if requested
        if preserve_docstring and symbol.docstring:
            # Find docstring in old code and prepend to new code
            docstring = self._extract_docstring_from_lines(old_lines, symbol.type)
            if docstring:
                # Indent docstring to match new code
                new_code = self._insert_docstring(new_code, docstring, symbol.type)
        
        # Get base indentation
        first_line = lines[start_line - 1]
        indent = len(first_line) - len(first_line.lstrip())
        indent_str = first_line[:indent]
        
        # Apply indentation to new code
        code_lines = new_code.split('\n')
        indented_lines = []
        for i, line in enumerate(code_lines):
            if i == 0:
                # First line may already have the signature
                indented_lines.append(indent_str + line.lstrip())
            elif line.strip():
                indented_lines.append(indent_str + line)
            else:
                indented_lines.append('')
        
        new_text = '\n'.join(indented_lines)
        if not new_text.endswith('\n'):
            new_text += '\n'
        
        return CodeEdit(
            file_path=symbol.file,
            start_line=start_line,
            end_line=end_line,
            old_text=old_text,
            new_text=new_text
        )
    
    async def apply_replacement(self, edit: CodeEdit) -> bool:
        """
        Apply a replacement edit to the file.
        
        Args:
            edit: CodeEdit to apply
            
        Returns:
            True if successful
        """
        try:
            with open(edit.file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Replace the lines
            new_lines = (
                lines[:edit.start_line - 1] +
                [edit.new_text] +
                lines[edit.end_line:]
            )
            
            with open(edit.file_path, 'w', encoding='utf-8') as f:
                f.writelines(new_lines)
            
            # Invalidate cache
            if edit.file_path in self._indexed_files:
                self._indexed_files.remove(edit.file_path)
                self._symbol_index.pop(edit.file_path, None)
            
            return True
        except Exception as e:
            print(f"Failed to apply replacement: {e}")
            return False
    
    def _extract_docstring_from_lines(
        self, 
        lines: List[str], 
        symbol_type: SymbolType
    ) -> Optional[str]:
        """Extract docstring from code lines."""
        text = ''.join(lines)
        
        # Python docstrings
        triple_quote_match = re.search(r'"""[\s\S]*?"""', text)
        if triple_quote_match:
            return triple_quote_match.group(0)
        
        single_quote_match = re.search(r"'''[\s\S]*?'''", text)
        if single_quote_match:
            return single_quote_match.group(0)
        
        # JSDoc comments
        jsdoc_match = re.search(r'/\*\*[\s\S]*?\*/', text)
        if jsdoc_match:
            return jsdoc_match.group(0)
        
        return None
    
    def _insert_docstring(
        self, 
        code: str, 
        docstring: str, 
        symbol_type: SymbolType
    ) -> str:
        """Insert docstring into code."""
        lines = code.split('\n')
        
        if symbol_type in {SymbolType.FUNCTION, SymbolType.METHOD, SymbolType.CLASS}:
            # Find the line after the signature (contains ':' for Python, '{' for JS/TS)
            for i, line in enumerate(lines):
                if ':' in line or '{' in line:
                    # Insert docstring after this line
                    indent = len(lines[i+1]) - len(lines[i+1].lstrip()) if i+1 < len(lines) else 4
                    indent_str = ' ' * indent
                    
                    doc_lines = docstring.split('\n')
                    indented_doc = '\n'.join(indent_str + l for l in doc_lines)
                    
                    return '\n'.join(lines[:i+1] + [indented_doc] + lines[i+1:])
        
        return code
    
    # =========================================================================
    # MEDIUM PRIORITY: find_referencing_symbols
    # =========================================================================
    
    async def find_referencing_symbols(
        self,
        symbol_id: str,
        include_imports: bool = True,
        include_calls: bool = True,
        include_inheritance: bool = True
    ) -> List[ReferencingSymbol]:
        """
        Find all symbols that reference a given symbol.
        
        Enhanced version addressing Serena Feature gap: "Add deep reference 
        analysis with semantic understanding."
        
        Args:
            symbol_id: Target symbol ID
            include_imports: Include import statements
            include_calls: Include function/method calls
            include_inheritance: Include inheritance relationships
            
        Returns:
            List of ReferencingSymbol objects
        """
        references: List[ReferencingSymbol] = []
        
        # Find the target symbol
        target = self._find_symbol_by_id(symbol_id)
        if not target:
            return references
        
        target_name = target.name
        
        # Search through all indexed files
        for file_path, symbols in self._symbol_index.items():
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    lines = content.split('\n')
            except Exception:
                continue
            
            # Find references in this file
            for i, line in enumerate(lines, 1):
                line_references = self._find_references_in_line(
                    line, i, target_name, file_path,
                    include_imports, include_calls, include_inheritance
                )
                references.extend(line_references)
        
        # If LSP is available, enhance with LSP references
        if self.lsp_client:
            try:
                lsp_refs = await self.lsp_client.get_references(
                    target.file,
                    target.range.start
                )
                
                for ref in lsp_refs:
                    # Add LSP-found references that aren't duplicates
                    ref_file = ref.uri.replace('file://', '')
                    if not any(
                        r.file_path == ref_file and r.line == ref.line 
                        for r in references
                    ):
                        references.append(ReferencingSymbol(
                            symbol=target,
                            reference_type="lsp_reference",
                            file_path=ref_file,
                            line=ref.line,
                            context=self._get_line_content(ref_file, ref.line)
                        ))
            except Exception:
                pass  # LSP reference lookup failed, continue with regex results
        
        return references
    
    def _find_references_in_line(
        self,
        line: str,
        line_num: int,
        target_name: str,
        file_path: str,
        include_imports: bool,
        include_calls: bool,
        include_inheritance: bool
    ) -> List[ReferencingSymbol]:
        """Find references to target in a line."""
        refs = []
        
        # Skip if target name not in line
        if target_name not in line:
            return refs
        
        # Create a dummy symbol for the reference
        dummy_symbol = Symbol(
            id=f"{file_path}:{line_num}:ref",
            name="reference",
            type=SymbolType.VARIABLE,
            range=Range(
                start=Position(line=line_num, column=0),
                end=Position(line=line_num, column=len(line))
            ),
            file=file_path
        )
        
        # Check import patterns
        if include_imports:
            import_patterns = [
                rf'from\s+\S+\s+import\s+.*\b{re.escape(target_name)}\b',
                rf'import\s+.*\b{re.escape(target_name)}\b',
                rf"import\s+\{{\s*[^}}]*\b{re.escape(target_name)}\b[^}}]*\}}\s+from",
            ]
            
            for pattern in import_patterns:
                if re.search(pattern, line):
                    refs.append(ReferencingSymbol(
                        symbol=dummy_symbol,
                        reference_type="import",
                        file_path=file_path,
                        line=line_num,
                        context=line.strip()
                    ))
                    break
        
        # Check call patterns
        if include_calls:
            call_patterns = [
                rf'\b{re.escape(target_name)}\s*\(',  # function call
                rf'\.\s*{re.escape(target_name)}\s*\(',  # method call
            ]
            
            for pattern in call_patterns:
                if re.search(pattern, line):
                    refs.append(ReferencingSymbol(
                        symbol=dummy_symbol,
                        reference_type="call",
                        file_path=file_path,
                        line=line_num,
                        context=line.strip()
                    ))
                    break
        
        # Check inheritance patterns
        if include_inheritance:
            inherit_patterns = [
                rf'class\s+\w+\s*\([^)]*\b{re.escape(target_name)}\b',  # Python
                rf'extends\s+{re.escape(target_name)}\b',  # JS/TS
                rf'implements\s+[^{{]*\b{re.escape(target_name)}\b',  # TS
            ]
            
            for pattern in inherit_patterns:
                if re.search(pattern, line):
                    refs.append(ReferencingSymbol(
                        symbol=dummy_symbol,
                        reference_type="inheritance",
                        file_path=file_path,
                        line=line_num,
                        context=line.strip()
                    ))
                    break
        
        return refs
    
    def _get_line_content(self, file_path: str, line_num: int) -> str:
        """Get content of a specific line."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            if 0 < line_num <= len(lines):
                return lines[line_num - 1].strip()
        except Exception:
            pass
        return ""
    
    # =========================================================================
    # Helper Methods
    # =========================================================================
    
    def _find_symbol_by_id(self, symbol_id: str) -> Optional[Symbol]:
        """Find a symbol by its ID."""
        if not symbol_id or not isinstance(symbol_id, str):
            logger.warning("empty or invalid symbol_id provided")
            return None
        
        # Parse ID format: file:line:name
        parts = symbol_id.split(':')

        if len(parts) < 3:
            logger.warning(f"invalid symbol_id format : {symbol_id}")
            return None
        
        # Handle Windows paths with drive letters (C:)
        try:
          if len(parts) > 3 and len(parts[0]) == 1:
            # Windows path: C:\path\file.py:10:name
            file_path = ':'.join(parts[:-2])
            line_num = int(parts[-2])
            name = parts[-1]
          else:
            file_path = parts[0]
            line_part = parts[1]
            name = parts[2]

            line_num = int(line_part)

            if line_num < 0:
                logger.error(f" Negative line number in symbol_id: {symbol_id}")
                return None
        except ValueError:
            logger.error(f" Invalid line number in symbol_id: {symbol_id}")
            return None
        
        except Exception:
            logger.error(f" Error parsing symbol_id: {symbol_id}")
            return None
            
        
        # Search in symbol index
        symbols = self._symbol_index.get(file_path, [])
        for symbol in symbols:
            if symbol.name == name and symbol.range.start.line == line_num:
                return symbol
        
        # Try to index the file if not found
        if file_path not in self._indexed_files and os.path.exists(file_path):
            try:
                result = self.parser.parse_file(file_path)
                self._symbol_index[file_path] = result.symbols
                self._indexed_files.add(file_path)
                
                for symbol in result.symbols:
                    if symbol.name == name and symbol.range.start.line == line_num:
                        return symbol
            except Exception:
                pass
        
        return None
    
    def get_indexed_files_count(self) -> int:
        """Return the number of indexed files."""
        return len(self._indexed_files)
    
    def get_symbol_count(self) -> int:
        """Return the total number of indexed symbols."""
        return sum(len(syms) for syms in self._symbol_index.values())
    
    def clear_cache(self):
        """Clear all cached data."""
        self._symbol_index.clear()
        self._name_index.clear()
        self._indexed_files.clear()


async def create_symbol_operator(
    workspace_path: str,
    use_lsp: bool = False,
    language: str = "python"
) -> SymbolOperator:
    """
    Factory function to create an initialized SymbolOperator.
    
    Args:
        workspace_path: Root directory to index
        use_lsp: Enable LSP integration for enhanced lookups
        language: Primary language for LSP client
        
    Returns:
        Initialized SymbolOperator instance
    """
    parser = TreeSitterParser()
    lsp_client = None
    
    if use_lsp:
        lsp_client = create_lsp_client(language)
        await lsp_client.initialize(workspace_path)
    
    operator = SymbolOperator(
        parser=parser,
        lsp_client=lsp_client,
        workspace_path=workspace_path
    )
    
    await operator.initialize(workspace_path)
    
    return operator
