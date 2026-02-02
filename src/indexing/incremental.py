"""
Incremental Parsing Support for Tree-sitter Parser.

This module provides efficient incremental parsing capabilities that track
file changes and update parse trees without full re-parsing. This significantly
improves performance for large files with small edits.

Features:
- File change tracking with content hashing
- Edit computation from old/new content
- Incremental tree updates using Tree-sitter's built-in support
- Index consistency maintenance
- Batch update support for multiple files
"""
import hashlib
import time
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Set, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class ChangeType(str, Enum):
    """Type of file change."""
    CREATED = "created"
    MODIFIED = "modified"
    DELETED = "deleted"
    RENAMED = "renamed"


@dataclass
class Edit:
    """
    Represents an edit for incremental parsing.
    
    This class encapsulates all the information needed by Tree-sitter
    to perform an incremental parse after a text edit.
    
    Attributes:
        start_byte: Starting byte position of the edit
        old_end_byte: Ending byte position in the old source
        new_end_byte: Ending byte position in the new source
        start_point: Starting (row, col) position of the edit
        old_end_point: Ending (row, col) position in the old source
        new_end_point: Ending (row, col) position in the new source
    """
    start_byte: int
    old_end_byte: int
    new_end_byte: int
    start_point: Tuple[int, int]  # (row, column)
    old_end_point: Tuple[int, int]
    new_end_point: Tuple[int, int]
    
    @classmethod
    def from_change(
        cls,
        old_content: str,
        new_content: str,
        change_start: int,
        change_end: int,
        replacement: str
    ) -> "Edit":
        """
        Create an Edit from change parameters.
        
        Args:
            old_content: Original file content
            new_content: New file content after edit
            change_start: Byte offset where change starts
            change_end: Byte offset where change ends (in old content)
            replacement: The replacement text
            
        Returns:
            Edit object with all necessary information
        """
        def byte_to_point(content: str, byte_offset: int) -> Tuple[int, int]:
            """Convert byte offset to (row, column) point."""
            text = content[:byte_offset]
            lines = text.split('\n')
            row = len(lines) - 1
            col = len(lines[-1]) if lines else 0
            return (row, col)
        
        start_point = byte_to_point(old_content, change_start)
        old_end_point = byte_to_point(old_content, change_end)
        new_end_byte = change_start + len(replacement.encode('utf-8'))
        new_end_point = byte_to_point(new_content, new_end_byte)
        
        return cls(
            start_byte=change_start,
            old_end_byte=change_end,
            new_end_byte=new_end_byte,
            start_point=start_point,
            old_end_point=old_end_point,
            new_end_point=new_end_point
        )
    
    @classmethod
    def compute_from_diff(cls, old_content: str, new_content: str) -> "Edit":
        """
        Compute an Edit by finding the difference between old and new content.
        
        Uses a simple algorithm to find the first and last differing positions.
        
        Args:
            old_content: Original content
            new_content: New content
            
        Returns:
            Edit representing the change
        """
        # Find first differing byte
        start_byte = 0
        min_len = min(len(old_content), len(new_content))
        
        while start_byte < min_len and old_content[start_byte] == new_content[start_byte]:
            start_byte += 1
        
        # Find last differing byte (from end)
        old_end_offset = len(old_content)
        new_end_offset = len(new_content)
        
        while (old_end_offset > start_byte and 
               new_end_offset > start_byte and
               old_content[old_end_offset - 1] == new_content[new_end_offset - 1]):
            old_end_offset -= 1
            new_end_offset -= 1
        
        return cls.from_change(
            old_content=old_content,
            new_content=new_content,
            change_start=start_byte,
            change_end=old_end_offset,
            replacement=new_content[start_byte:new_end_offset]
        )


@dataclass
class FileState:
    """
    Tracks the state of a file for change detection.
    
    Attributes:
        path: File path
        hash: Content hash (SHA-256)
        size: File size in bytes
        mtime: Last modification time
        content: Cached content (optional)
        tree: Cached parse tree (optional)
    """
    path: str
    hash: str
    size: int
    mtime: float
    content: Optional[str] = None
    tree: Optional[Any] = None  # tree_sitter.Tree
    
    @classmethod
    def from_file(cls, path: str, cache_content: bool = False) -> "FileState":
        """
        Create FileState from a file path.
        
        Args:
            path: Path to the file
            cache_content: Whether to cache the file content
            
        Returns:
            FileState with current file information
        """
        file_path = Path(path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        content = file_path.read_text(encoding='utf-8')
        file_hash = hashlib.sha256(content.encode()).hexdigest()
        stat = file_path.stat()
        
        return cls(
            path=str(path),
            hash=file_hash,
            size=stat.st_size,
            mtime=stat.st_mtime,
            content=content if cache_content else None
        )
    
    @classmethod
    def from_content(cls, path: str, content: str) -> "FileState":
        """
        Create FileState from content (for unsaved buffers).
        
        Args:
            path: File path (may not exist on disk)
            content: File content
            
        Returns:
            FileState with content hash
        """
        return cls(
            path=str(path),
            hash=hashlib.sha256(content.encode()).hexdigest(),
            size=len(content.encode('utf-8')),
            mtime=time.time(),
            content=content
        )
    
    def has_changed(self, new_hash: str) -> bool:
        """Check if file has changed based on content hash."""
        return self.hash != new_hash


@dataclass
class FileChange:
    """
    Represents a detected file change.
    
    Attributes:
        path: File path
        change_type: Type of change (created, modified, deleted, renamed)
        old_state: Previous file state (if applicable)
        new_state: New file state (if applicable)
        edit: Computed edit for incremental parsing (if applicable)
    """
    path: str
    change_type: ChangeType
    old_state: Optional[FileState] = None
    new_state: Optional[FileState] = None
    edit: Optional[Edit] = None


class FileTracker:
    """
    Tracks file states for change detection.
    
    Maintains a registry of file states and detects changes
    by comparing content hashes.
    """
    
    def __init__(self, cache_content: bool = True):
        """
        Initialize the file tracker.
        
        Args:
            cache_content: Whether to cache file content for edit computation
        """
        self.cache_content = cache_content
        self._states: Dict[str, FileState] = {}
    
    def track(self, path: str, content: Optional[str] = None) -> FileState:
        """
        Start tracking a file or update its state.
        
        Args:
            path: File path to track
            content: Optional content (for unsaved buffers)
            
        Returns:
            Current FileState
        """
        if content is not None:
            state = FileState.from_content(path, content)
        else:
            state = FileState.from_file(path, cache_content=self.cache_content)
        
        self._states[path] = state
        return state
    
    def untrack(self, path: str) -> Optional[FileState]:
        """
        Stop tracking a file.
        
        Args:
            path: File path to stop tracking
            
        Returns:
            The removed FileState, or None if not tracked
        """
        return self._states.pop(path, None)
    
    def get_state(self, path: str) -> Optional[FileState]:
        """Get the current tracked state for a file."""
        return self._states.get(path)
    
    def check_changes(self, paths: Optional[List[str]] = None) -> List[FileChange]:
        """
        Check for changes in tracked files.
        
        Args:
            paths: Optional list of paths to check (defaults to all tracked)
            
        Returns:
            List of detected FileChange objects
        """
        changes = []
        paths_to_check = paths or list(self._states.keys())
        
        for path in paths_to_check:
            change = self._check_file_change(path)
            if change:
                changes.append(change)
        
        return changes
    
    def _check_file_change(self, path: str) -> Optional[FileChange]:
        """Check if a single file has changed."""
        old_state = self._states.get(path)
        file_path = Path(path)
        
        # File was deleted
        if not file_path.exists():
            if old_state:
                self.untrack(path)
                return FileChange(
                    path=path,
                    change_type=ChangeType.DELETED,
                    old_state=old_state
                )
            return None
        
        # Get current state
        try:
            new_state = FileState.from_file(path, cache_content=self.cache_content)
        except Exception as e:
            logger.warning(f"Failed to read file {path}: {e}")
            return None
        
        # File was created (not previously tracked)
        if not old_state:
            self._states[path] = new_state
            return FileChange(
                path=path,
                change_type=ChangeType.CREATED,
                new_state=new_state
            )
        
        # File was modified
        if old_state.has_changed(new_state.hash):
            # Compute edit if we have cached content
            edit = None
            if old_state.content and new_state.content:
                edit = Edit.compute_from_diff(old_state.content, new_state.content)
            
            self._states[path] = new_state
            
            return FileChange(
                path=path,
                change_type=ChangeType.MODIFIED,
                old_state=old_state,
                new_state=new_state,
                edit=edit
            )
        
        return None
    
    def update_content(self, path: str, content: str) -> Optional[FileChange]:
        """
        Update file content (for unsaved buffer changes).
        
        Args:
            path: File path
            content: New content
            
        Returns:
            FileChange if content changed, None otherwise
        """
        old_state = self._states.get(path)
        new_state = FileState.from_content(path, content)
        
        if not old_state:
            self._states[path] = new_state
            return FileChange(
                path=path,
                change_type=ChangeType.CREATED,
                new_state=new_state
            )
        
        if old_state.has_changed(new_state.hash):
            edit = None
            if old_state.content:
                edit = Edit.compute_from_diff(old_state.content, content)
            
            new_state.content = content
            self._states[path] = new_state
            
            return FileChange(
                path=path,
                change_type=ChangeType.MODIFIED,
                old_state=old_state,
                new_state=new_state,
                edit=edit
            )
        
        return None
    
    @property
    def tracked_files(self) -> List[str]:
        """Get list of all tracked file paths."""
        return list(self._states.keys())
    
    def clear(self) -> None:
        """Clear all tracked files."""
        self._states.clear()


class IncrementalIndexer:
    """
    Manages incremental indexing of a codebase.
    
    Combines file tracking with incremental parsing to efficiently
    update the index when files change.
    """
    
    def __init__(
        self,
        parser: Any,  # TreeSitterParser
        on_file_indexed: Optional[Callable[[str, Any], None]] = None,
        on_file_removed: Optional[Callable[[str], None]] = None
    ):
        """
        Initialize the incremental indexer.
        
        Args:
            parser: TreeSitterParser instance for parsing files
            on_file_indexed: Callback when a file is indexed/updated
            on_file_removed: Callback when a file is removed
        """
        self.parser = parser
        self.tracker = FileTracker(cache_content=True)
        self.on_file_indexed = on_file_indexed
        self.on_file_removed = on_file_removed
        
        # Index state
        self._indexed_files: Dict[str, Any] = {}  # path -> FileParseResult
        self._last_index_time: Dict[str, float] = {}
    
    def index_file(self, path: str, content: Optional[str] = None) -> Any:
        """
        Index a single file.
        
        Args:
            path: File path to index
            content: Optional content (for unsaved buffers)
            
        Returns:
            FileParseResult from parsing
        """
        # Track the file
        state = self.tracker.track(path, content)
        
        # Parse the file
        if content:
            result = self.parser.parse_code(content, path)
        else:
            result = self.parser.parse_file(path)
        
        # Store result
        self._indexed_files[path] = result
        self._last_index_time[path] = time.time()
        
        # Notify callback
        if self.on_file_indexed:
            self.on_file_indexed(path, result)
        
        return result
    
    def update_file(self, path: str, content: str) -> Optional[Any]:
        """
        Update index for a file with new content.
        
        Uses incremental parsing if possible.
        
        Args:
            path: File path
            content: New content
            
        Returns:
            Updated FileParseResult, or None if unchanged
        """
        change = self.tracker.update_content(path, content)
        
        if not change:
            return None  # Content unchanged
        
        # Use incremental parsing if we have an edit
        if change.edit and path in self._indexed_files:
            result = self.parser.parse_incremental(path, content, change.edit)
        else:
            result = self.parser.parse_code(content, path)
        
        self._indexed_files[path] = result
        self._last_index_time[path] = time.time()
        
        if self.on_file_indexed:
            self.on_file_indexed(path, result)
        
        return result
    
    def remove_file(self, path: str) -> bool:
        """
        Remove a file from the index.
        
        Args:
            path: File path to remove
            
        Returns:
            True if file was removed, False if not in index
        """
        self.tracker.untrack(path)
        
        if path in self._indexed_files:
            del self._indexed_files[path]
            del self._last_index_time[path]
            
            if self.on_file_removed:
                self.on_file_removed(path)
            
            return True
        
        return False
    
    def check_and_update(self, paths: Optional[List[str]] = None) -> List[FileChange]:
        """
        Check for file changes and update index accordingly.
        
        Args:
            paths: Optional list of paths to check
            
        Returns:
            List of FileChange objects for changes processed
        """
        changes = self.tracker.check_changes(paths)
        
        for change in changes:
            if change.change_type == ChangeType.DELETED:
                self.remove_file(change.path)
            elif change.change_type == ChangeType.CREATED:
                self.index_file(change.path)
            elif change.change_type == ChangeType.MODIFIED:
                if change.new_state and change.new_state.content:
                    self.update_file(change.path, change.new_state.content)
                else:
                    self.index_file(change.path)
        
        return changes
    
    def get_indexed_result(self, path: str) -> Optional[Any]:
        """Get the cached parse result for a file."""
        return self._indexed_files.get(path)
    
    def get_all_symbols(self) -> List[Any]:
        """Get all symbols from all indexed files."""
        symbols = []
        for result in self._indexed_files.values():
            if hasattr(result, 'symbols'):
                symbols.extend(result.symbols)
        return symbols
    
    @property
    def indexed_files(self) -> List[str]:
        """Get list of all indexed file paths."""
        return list(self._indexed_files.keys())
    
    def clear(self) -> None:
        """Clear all indexed data."""
        self.tracker.clear()
        self._indexed_files.clear()
        self._last_index_time.clear()
    
    def stats(self) -> Dict[str, Any]:
        """Get indexer statistics."""
        return {
            "indexed_files": len(self._indexed_files),
            "tracked_files": len(self.tracker.tracked_files),
            "total_symbols": len(self.get_all_symbols()),
            "last_update": max(self._last_index_time.values()) if self._last_index_time else None
        }


def compute_minimal_edits(old_content: str, new_content: str) -> List[Edit]:
    """
    Compute a list of minimal edits to transform old content to new content.
    
    Uses a simple line-based diff algorithm. For more complex scenarios,
    consider using difflib or similar.
    
    Args:
        old_content: Original content
        new_content: New content
        
    Returns:
        List of Edit objects representing the changes
    """
    # For simplicity, we compute a single edit covering all changes
    # A more sophisticated implementation would use line-by-line diff
    if old_content == new_content:
        return []
    
    edit = Edit.compute_from_diff(old_content, new_content)
    return [edit]
