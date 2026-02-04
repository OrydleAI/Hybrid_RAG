"""
Metadata storage for file hashes, index state, and incremental updates.
Provides persistence for the indexing pipeline.
"""
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod


@dataclass
class FileMetadata:
    """Metadata for an indexed file."""
    file_path: str
    file_hash: str
    language: str
    symbol_count: int
    import_count: int
    export_count: int
    chunk_count: int
    indexed_at: datetime = field(default_factory=datetime.now)
    embedding_model: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "file_path": self.file_path,
            "file_hash": self.file_hash,
            "language": self.language,
            "symbol_count": self.symbol_count,
            "import_count": self.import_count,
            "export_count": self.export_count,
            "chunk_count": self.chunk_count,
            "indexed_at": self.indexed_at.isoformat(),
            "embedding_model": self.embedding_model,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FileMetadata":
        """Create from dictionary."""
        data["indexed_at"] = datetime.fromisoformat(data["indexed_at"])
        return cls(**data)


@dataclass
class IndexState:
    """State of a repository index."""
    sandbox_id: Optional[str]
    workspace_path: str
    total_files: int
    total_symbols: int
    total_chunks: int
    embedding_model: str
    last_indexed: datetime = field(default_factory=datetime.now)
    file_states: Dict[str, str] = field(default_factory=dict)  # file_path -> file_hash
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "sandbox_id": self.sandbox_id,
            "workspace_path": self.workspace_path,
            "total_files": self.total_files,
            "total_symbols": self.total_symbols,
            "total_chunks": self.total_chunks,
            "embedding_model": self.embedding_model,
            "last_indexed": self.last_indexed.isoformat(),
            "file_states": self.file_states,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IndexState":
        data["last_indexed"] = datetime.fromisoformat(data["last_indexed"])
        return cls(**data)


class MetadataStore(ABC):
    """Abstract base class for metadata storage."""
    
    @abstractmethod
    async def get_file_hash(self, workspace: str, file_path: str) -> Optional[str]:
        """Get stored hash for a file."""
        pass
    
    @abstractmethod
    async def set_file_metadata(self, workspace: str, metadata: FileMetadata) -> None:
        """Store file metadata."""
        pass
    
    @abstractmethod
    async def get_file_metadata(self, workspace: str, file_path: str) -> Optional[FileMetadata]:
        """Get file metadata."""
        pass
    
    @abstractmethod
    async def get_changed_files(
        self, 
        workspace: str, 
        current_hashes: Dict[str, str]
    ) -> List[str]:
        """Get list of files that have changed since last index."""
        pass
    
    @abstractmethod
    async def save_index_state(self, state: IndexState) -> None:
        """Save complete index state."""
        pass
    
    @abstractmethod
    async def get_index_state(self, workspace: str) -> Optional[IndexState]:
        """Get index state for a workspace."""
        pass
    
    @abstractmethod
    async def delete_file_metadata(self, workspace: str, file_path: str) -> None:
        """Delete metadata for a file."""
        pass


class InMemoryMetadataStore(MetadataStore):
    """In-memory metadata store for testing."""
    
    def __init__(self):
        self._file_metadata: Dict[str, Dict[str, FileMetadata]] = {}  # workspace -> file_path -> metadata
        self._index_states: Dict[str, IndexState] = {}  # workspace -> state
    
    async def get_file_hash(self, workspace: str, file_path: str) -> Optional[str]:
        ws_data = self._file_metadata.get(workspace, {})
        metadata = ws_data.get(file_path)
        return metadata.file_hash if metadata else None
    
    async def set_file_metadata(self, workspace: str, metadata: FileMetadata) -> None:
        if workspace not in self._file_metadata:
            self._file_metadata[workspace] = {}
        self._file_metadata[workspace][metadata.file_path] = metadata
    
    async def get_file_metadata(self, workspace: str, file_path: str) -> Optional[FileMetadata]:
        return self._file_metadata.get(workspace, {}).get(file_path)
    
    async def get_changed_files(
        self, 
        workspace: str, 
        current_hashes: Dict[str, str]
    ) -> List[str]:
        changed = []
        ws_data = self._file_metadata.get(workspace, {})
        
        for file_path, current_hash in current_hashes.items():
            stored = ws_data.get(file_path)
            if not stored or stored.file_hash != current_hash:
                changed.append(file_path)
        
        return changed
    
    async def save_index_state(self, state: IndexState) -> None:
        self._index_states[state.workspace_path] = state
    
    async def get_index_state(self, workspace: str) -> Optional[IndexState]:
        return self._index_states.get(workspace)
    
    async def delete_file_metadata(self, workspace: str, file_path: str) -> None:
        if workspace in self._file_metadata:
            self._file_metadata[workspace].pop(file_path, None)
    
    def clear(self):
        """Clear all stored data."""
        self._file_metadata.clear()
        self._index_states.clear()


class FileBasedMetadataStore(MetadataStore):
    """File-based metadata store using JSON files."""
    
    def __init__(self, storage_dir: str = ".orydle"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_workspace_dir(self, workspace: str) -> Path:
        """Get storage directory for a workspace."""
        # Create a safe directory name from workspace path
        safe_name = workspace.replace("/", "_").replace("\\", "_").replace(":", "_")
        ws_dir = self.storage_dir / safe_name
        ws_dir.mkdir(parents=True, exist_ok=True)
        return ws_dir
    
    def _metadata_file(self, workspace: str) -> Path:
        return self._get_workspace_dir(workspace) / "file_metadata.json"
    
    def _state_file(self, workspace: str) -> Path:
        return self._get_workspace_dir(workspace) / "index_state.json"
    
    def _load_metadata(self, workspace: str) -> Dict[str, FileMetadata]:
        meta_file = self._metadata_file(workspace)
        if not meta_file.exists():
            return {}
        
        with open(meta_file, "r") as f:
            data = json.load(f)
        
        return {k: FileMetadata.from_dict(v) for k, v in data.items()}
    
    def _save_metadata(self, workspace: str, metadata: Dict[str, FileMetadata]) -> None:
        meta_file = self._metadata_file(workspace)
        data = {k: v.to_dict() for k, v in metadata.items()}
        
        with open(meta_file, "w") as f:
            json.dump(data, f, indent=2)
    
    async def get_file_hash(self, workspace: str, file_path: str) -> Optional[str]:
        metadata = self._load_metadata(workspace).get(file_path)
        return metadata.file_hash if metadata else None
    
    async def set_file_metadata(self, workspace: str, metadata: FileMetadata) -> None:
        all_metadata = self._load_metadata(workspace)
        all_metadata[metadata.file_path] = metadata
        self._save_metadata(workspace, all_metadata)
    
    async def get_file_metadata(self, workspace: str, file_path: str) -> Optional[FileMetadata]:
        return self._load_metadata(workspace).get(file_path)
    
    async def get_changed_files(
        self, 
        workspace: str, 
        current_hashes: Dict[str, str]
    ) -> List[str]:
        stored_metadata = self._load_metadata(workspace)
        changed = []
        
        for file_path, current_hash in current_hashes.items():
            stored = stored_metadata.get(file_path)
            if not stored or stored.file_hash != current_hash:
                changed.append(file_path)
        
        return changed
    
    async def save_index_state(self, state: IndexState) -> None:
        state_file = self._state_file(state.workspace_path)
        with open(state_file, "w") as f:
            json.dump(state.to_dict(), f, indent=2)
    
    async def get_index_state(self, workspace: str) -> Optional[IndexState]:
        state_file = self._state_file(workspace)
        if not state_file.exists():
            return None
        
        with open(state_file, "r") as f:
            data = json.load(f)
        
        return IndexState.from_dict(data)
    
    async def delete_file_metadata(self, workspace: str, file_path: str) -> None:
        all_metadata = self._load_metadata(workspace)
        all_metadata.pop(file_path, None)
        self._save_metadata(workspace, all_metadata)
