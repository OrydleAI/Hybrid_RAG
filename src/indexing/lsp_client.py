"""
LSP (Language Server Protocol) client for enriching symbols with type information.
Provides definition, references, and hover information.
"""
import asyncio
import json
import os
import subprocess
import time
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod

from src.models.symbols import Symbol, Position, LSPEnrichment
from src.reliability import retry_with_backoff, CircuitBreaker
from src.errors import LSPError, LSPTimeoutError, LSPUnavailableError, ErrorSeverity, ParseError

logger = logging.getLogger(__name__)

@dataclass
class LSPLocation:
    """A location in a document."""
    uri: str
    line: int
    column: int
    end_line: Optional[int] = None
    end_column: Optional[int] = None
    
    def to_file_position(self) -> str:
        """Convert to file:line:col format."""
        file_path = self.uri.replace("file://", "")
        return f"{file_path}:{self.line}:{self.column}"


@dataclass 
class HoverInfo:
    """Hover information from LSP."""
    contents: str
    range: Optional[Tuple[int, int, int, int]] = None  # start_line, start_col, end_line, end_col


class LSPCache:
    """In-memory cache for LSP results."""
    
    def __init__(self, ttl_seconds: int = 600):
        self.ttl = ttl_seconds
        self._cache: Dict[str, Tuple[Any, float]] = {}
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache if not expired."""
        if key in self._cache:
            value, timestamp = self._cache[key]
            if time.time() - timestamp < self.ttl:
                return value
            else:
                del self._cache[key]
        return None
    
    def set(self, key: str, value: Any):
        """Set value in cache with current timestamp."""
        self._cache[key] = (value, time.time())
    
    def clear(self):
        """Clear all cached values."""
        self._cache.clear()
    
    def invalidate_file(self, file_path: str):
        """Invalidate all cache entries for a file."""
        keys_to_remove = [k for k in self._cache if file_path in k]
        for key in keys_to_remove:
            del self._cache[key]


class BaseLSPClient(ABC):
    """Abstract base class for LSP clients."""
    
    @abstractmethod
    async def initialize(self, workspace_path: str) -> Dict[str, Any]:
        """Initialize the LSP connection."""
        pass
    
    @abstractmethod
    async def shutdown(self):
        """Shutdown the LSP connection."""
        pass
    
    @abstractmethod
    async def get_definition(self, file_path: str, position: Position) -> Optional[LSPLocation]:
        """Get definition location for symbol at position."""
        pass
    
    @abstractmethod
    async def get_references(self, file_path: str, position: Position) -> List[LSPLocation]:
        """Get all references to symbol at position."""
        pass
    
    @abstractmethod
    async def get_hover(self, file_path: str, position: Position) -> Optional[HoverInfo]:
        """Get hover information for symbol at position."""
        pass


class StdioLSPClient(BaseLSPClient):
    """
    LSP client that communicates with language servers via stdio.
    
    Supports:
    - TypeScript (typescript-language-server)
    - Python (pylsp)
    - Go (gopls)
    """
    
    # Server command configurations
    SERVER_COMMANDS = {
        "typescript": ["typescript-language-server", "--stdio"],
        "javascript": ["typescript-language-server", "--stdio"],
        "python": ["pylsp"],
        "go": ["gopls", "serve"],
    }
    
    def __init__(
        self, 
        language: str, 
        cache_enabled: bool = True,
        cache_ttl: int = 600
    ):
        """
        Initialize LSP client.
        
        Args:
            language: Language for the LSP server
            cache_enabled: Enable result caching
            cache_ttl: Cache TTL in seconds
        """
        self.language = language
        self.workspace_path: Optional[str] = None
        self.process: Optional[subprocess.Popen] = None
        self._request_id = 0
        self._initialized = False
        self._pending: Dict[int, asyncio.Future] = {}
        self._reader_task: Optional[asyncio.Task] = None
        
        self.cache = LSPCache(cache_ttl) if cache_enabled else None
        
        # Rate limiting state
        self._requests_per_minute = 100
        self._request_timestamps: List[float] = []
    
    def _find_executable(self, name: str) -> Optional[str]:
        """
        Find executable in PATH or common locations.
        
        Args:
            name: Name of the executable to find
            
        Returns:
            Full path to executable or None if not found
        """
        import sys
        import shutil
        
        # First check if it's in the current Python environment's Scripts folder
        if sys.prefix:
            if os.name == 'nt':  # Windows
                scripts_path = os.path.join(sys.prefix, 'Scripts', f'{name}.exe')
                if os.path.exists(scripts_path):
                    return scripts_path
                scripts_path = os.path.join(sys.prefix, 'Scripts', name)
                if os.path.exists(scripts_path):
                    return scripts_path
            else:  # Unix
                bin_path = os.path.join(sys.prefix, 'bin', name)
                if os.path.exists(bin_path):
                    return bin_path
        
        # Fall back to shutil.which (checks PATH)
        found = shutil.which(name)
        if found:
            return found
        
        # Check common npm global locations for Node-based tools
        if name in ['typescript-language-server', 'tsserver']:
            npm_paths = []
            if os.name == 'nt':
                npm_paths = [
                    os.path.expandvars(r'%APPDATA%\npm'),
                    os.path.expandvars(r'%LOCALAPPDATA%\npm'),
                    os.path.expanduser(r'~\AppData\Roaming\npm'),
                ]
            else:
                npm_paths = [
                    '/usr/local/bin',
                    os.path.expanduser('~/.npm-global/bin'),
                    '/usr/bin',
                ]
            
            for npm_path in npm_paths:
                if os.name == 'nt':
                    exe_path = os.path.join(npm_path, f'{name}.cmd')
                else:
                    exe_path = os.path.join(npm_path, name)
                if os.path.exists(exe_path):
                    return exe_path
        
        return None
    
    async def _apply_rate_limit(self):
        """Apply rate limiting for LSP requests."""
        now = time.time()
        # Remove timestamps older than 60 seconds
        self._request_timestamps = [t for t in self._request_timestamps if now - t < 60]
        
        if len(self._request_timestamps) >= self._requests_per_minute:
            # Wait until the oldest request is older than 60 seconds
            wait_time = 60 - (now - self._request_timestamps[0])
            if wait_time > 0:
                await asyncio.sleep(wait_time)
        
        self._request_timestamps.append(time.time())
    
    async def initialize(self, workspace_path: str, timeout: float = 15.0):
        """Start LSP server and initialize connection.
        
        Args:
            workspace_path: Path to the workspace
            timeout: Maximum time to wait for initialization (default: 15s)
        """
        if self.language not in self.SERVER_COMMANDS:
            raise ValueError(f"Unsupported language: {self.language}")
        
        self.workspace_path = os.path.abspath(workspace_path)
        command_template = self.SERVER_COMMANDS[self.language]
        
        # Find the executable
        exe_name = command_template[0]
        exe_path = self._find_executable(exe_name)
        
        if not exe_path:
            raise RuntimeError(
                f"LSP server not found: {exe_name}. "
                f"Please install it first."
            )
        
        # Build the full command with resolved executable path
        command = [exe_path] + command_template[1:]
        
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self.workspace_path
            )
        except FileNotFoundError:
            raise RuntimeError(
                f"LSP server not found: {exe_path}. "
                f"Please install it first."
            )
        
        # Start response reader
        self._reader_task = asyncio.create_task(self._read_responses())
        
        # Send initialize request with timeout
        try:
            init_params = {
                "processId": os.getpid(),
                "rootUri": f"file://{self.workspace_path}",
                "capabilities": {
                    "textDocument": {
                        "definition": {"dynamicRegistration": False},
                        "references": {"dynamicRegistration": False},
                        "hover": {"dynamicRegistration": False},
                    }
                }
            }
            
            result = await asyncio.wait_for(
                self._send_request("initialize", init_params),
                timeout=timeout
            )
            
            # Send initialized notification
            await self._send_notification("initialized", {})
            
            self._initialized = True
            return result
        except asyncio.TimeoutError:
            # Clean up on timeout
            await self.shutdown()
            raise TimeoutError(f"LSP initialization timed out after {timeout}s for {self.language}")
        except Exception as e:
            # Clean up on any error
            await self.shutdown()
            raise
    
    async def shutdown(self):
        """Shutdown the LSP server."""
        # Clear pending requests
        self._pending.clear()
        
        # Send shutdown with timeout
        if self._initialized:
            try:
                await asyncio.wait_for(
                    self._send_request("shutdown", None), 
                    timeout=5.0
                )
            except asyncio.TimeoutError:
                logger.warning("LSP shutdown timed out")
        
        # Use non-blocking process termination
        if self.process:
            self.process.terminate()
            try:
                await asyncio.wait_for(
                    asyncio.get_event_loop().run_in_executor(
                        None, self.process.wait
                    ),
                    timeout=5.0
                )
            except asyncio.TimeoutError:
                self.process.kill()
            finally:
                # Explicitly close pipes
                for pipe in [self.process.stdin, self.process.stdout, self.process.stderr]:
                    if pipe:
                        pipe.close()
    
    async def get_definition(self, file_path: str, position: Position) -> Optional[LSPLocation]:
        """Get definition location."""
        # Check cache
        cache_key = f"def:{file_path}:{position.line}:{position.column}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached
        
        params = {
            "textDocument": {"uri": f"file://{os.path.abspath(file_path)}"},
            "position": position.to_lsp_position()
        }
        
        result = await self._send_request("textDocument/definition", params)
        
        location = self._parse_location(result)
        
        if self.cache:
            self.cache.set(cache_key, location)
        
        return location
    
    async def get_references(self, file_path: str, position: Position) -> List[LSPLocation]:
        """Get all references."""
        # Check cache
        cache_key = f"refs:{file_path}:{position.line}:{position.column}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached
        
        params = {
            "textDocument": {"uri": f"file://{os.path.abspath(file_path)}"},
            "position": position.to_lsp_position(),
            "context": {"includeDeclaration": True}
        }
        
        result = await self._send_request("textDocument/references", params)
        
        locations = self._parse_locations(result)
        
        if self.cache:
            self.cache.set(cache_key, locations)
        
        return locations
    
    @retry_with_backoff(max_attempts=2, base_delay=0.2)
    async def get_hover(self, file_path: str, position: Position) -> Optional[HoverInfo]:
        """Get hover information for symbol at position with retry."""
        # Check cache
        cache_key = f"hover:{file_path}:{position.line}:{position.column}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached
        
        params = {
            "textDocument": {"uri": f"file://{os.path.abspath(file_path)}"},
            "position": position.to_lsp_position()
        }
        
        try:
            result = await self._send_request("textDocument/hover", params)
            hover = self._parse_hover(result)
            
            if self.cache:
                self.cache.set(cache_key, hover)
            
            return hover
        except Exception as e:
            raise LSPError(
                message=f"Hover request failed: {str(e)}",
                severity=ErrorSeverity.MEDIUM,
                component="lsp_client",
                retryable=True
            )
    
    async def enrich_symbol(self, symbol: Symbol) -> LSPEnrichment:
        """
        Enrich a symbol with LSP information.
        
        Args:
            symbol: Symbol to enrich
            
        Returns:
            LSPEnrichment with type info, definition, and references
        """
        position = symbol.range.start
        
        # Get hover for type signature
        hover = await self.get_hover(symbol.file, position)
        signature = hover.contents if hover else None
        
        # Get definition
        definition = await self.get_definition(symbol.file, position)
        def_location = definition.to_file_position() if definition else None
        
        # Get references (only for exported symbols to reduce load)
        references = []
        if symbol.scope == "export":
            refs = await self.get_references(symbol.file, position)
            references = [r.to_file_position() for r in refs[:10]]  # Limit to 10
        
        return LSPEnrichment(
            symbol_id=symbol.id,
            signature=signature,
            definition_location=def_location,
            references=references,
            hover_docs=signature
        )
    
    async def open_file(self, file_path: str):
        """Notify LSP that a file is opened."""
        abs_path = os.path.abspath(file_path)
        
        try:
            with open(abs_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except:
            return
        
        # Detect language ID
        ext = Path(file_path).suffix.lower()
        lang_id = {
            '.py': 'python',
            '.ts': 'typescript',
            '.tsx': 'typescriptreact',
            '.js': 'javascript',
            '.jsx': 'javascriptreact',
            '.go': 'go',
        }.get(ext, 'plaintext')
        
        params = {
            "textDocument": {
                "uri": f"file://{abs_path}",
                "languageId": lang_id,
                "version": 1,
                "text": content
            }
        }
        
        await self._send_notification("textDocument/didOpen", params)
    
    async def _send_request(self, method: str, params: Any) -> Any:
        """Send LSP request and wait for response."""
        if not self.process or not self.process.stdin:
            raise RuntimeError("LSP server not running")
        
        # Apply rate limit
        await self._apply_rate_limit()
        
        self._request_id += 1
        request_id = self._request_id
        
        message = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params
        }
        
        future = asyncio.get_event_loop().create_future()
        self._pending[request_id] = future
        
        content = json.dumps(message)
        header = f"Content-Length: {len(content)}\r\n\r\n"
        
        self.process.stdin.write((header + content).encode())
        self.process.stdin.flush()
        
        try:
            result = await asyncio.wait_for(future, timeout=30)
            return result
        except asyncio.TimeoutError:
            self._pending.pop(request_id, None)
            raise TimeoutError(f"LSP request timed out: {method}")
    
    async def _send_notification(self, method: str, params: Any):
        """Send LSP notification (no response expected)."""
        if not self.process or not self.process.stdin:
            return
        
        message = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        }
        
        content = json.dumps(message)
        header = f"Content-Length: {len(content)}\r\n\r\n"
        
        self.process.stdin.write((header + content).encode())
        self.process.stdin.flush()
    
    async def _read_responses(self):
        """Background task to read LSP responses (buffered and timeout protected)."""
        if not self.process or not self.process.stdout:
            return
        
        buffer = b""
        loop = asyncio.get_event_loop()
        
        while True:
            try:
                # Read in 4KB chunks for efficiency
                try:
                    if not self.process or not self.process.stdout:
                        break
                    chunk = await asyncio.wait_for(
                        loop.run_in_executor(
                            None,
                            lambda: self.process.stdout.read(4096) if self.process.stdout else b''
                        ),
                        timeout=30.0
                    )
                except asyncio.TimeoutError:
                    logger.warning("LSP response read timed out")
                    break
                
                if not chunk:
                    break
                
                buffer += chunk
                
                # Check for header completion
                if b"\r\n\r\n" in buffer:
                    header, buffer = buffer.split(b"\r\n\r\n", 1)
                    
                    # Parse content length
                    content_length = 0
                    for line in header.decode().split("\r\n"):
                        if line.startswith("Content-Length:"):
                            content_length = int(line.split(":")[1].strip())
                    
                    # Read content
                    while len(buffer) < content_length:
                        if not self.process or not self.process.stdout:
                            break
                        chunk = await asyncio.get_event_loop().run_in_executor(
                            None,
                            lambda n=content_length - len(buffer): self.process.stdout.read(n) if self.process.stdout else b''
                        )
                        if not chunk:
                            break
                        buffer += chunk
                    
                    content = buffer[:content_length]
                    buffer = buffer[content_length:]
                    
                    # Parse message
                    try:
                        message = json.loads(content.decode())
                        self._handle_message(message)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse LSP message: {e}")
                    
            except Exception as e:
                logger.error(f"LSP response reader error: {e}")
                break
    
    def _handle_message(self, message: Dict):
        """Handle incoming LSP message."""
        if "id" in message and message["id"] in self._pending:
            future = self._pending.pop(message["id"])
            if "error" in message:
                future.set_exception(Exception(message["error"].get("message", "LSP error")))
            else:
                future.set_result(message.get("result"))
    
    def _parse_location(self, result: Any) -> Optional[LSPLocation]:
        """Parse LSP location result."""
        if not result:
            return None
        
        # Handle list of locations
        if isinstance(result, list):
            result = result[0] if result else None
        
        if not result or "uri" not in result:
            return None
        
        # Handle Location vs LocationLink
        if "targetUri" in result:
            uri = result["targetUri"]
            range_obj = result.get("targetRange", {})
        else:
            uri = result["uri"]
            range_obj = result.get("range", {})
        
        start = range_obj.get("start", {})
        end = range_obj.get("end", {})
        
        return LSPLocation(
            uri=uri,
            line=start.get("line", 0) + 1,
            column=start.get("character", 0),
            end_line=end.get("line", 0) + 1 if end else None,
            end_column=end.get("character", 0) if end else None
        )
    
    def _parse_locations(self, result: Any) -> List[LSPLocation]:
        """Parse list of LSP locations."""
        if not result:
            return []
        
        if not isinstance(result, list):
            result = [result]
        
        locations = []
        for item in result:
            loc = self._parse_location(item)
            if loc:
                locations.append(loc)
        
        return locations
    
    def _parse_hover(self, result: Any) -> Optional[HoverInfo]:
        """Parse LSP hover result."""
        if not result:
            return None
        
        contents = result.get("contents")
        if not contents:
            return None
        
        # Handle different content formats
        if isinstance(contents, str):
            text = contents
        elif isinstance(contents, dict):
            text = contents.get("value", str(contents))
        elif isinstance(contents, list):
            parts = []
            for item in contents:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(item.get("value", ""))
            text = "\n".join(parts)
        else:
            text = str(contents)
        
        return HoverInfo(contents=text.strip())


class MockLSPClient(BaseLSPClient):
    """
    Mock LSP client for testing without a real language server.
    Returns simulated responses based on file content analysis.
    """
    
    def __init__(self):
        self.workspace_path: Optional[str] = None
        self._files: Dict[str, str] = {}
    
    async def initialize(self, workspace_path: str):
        """Initialize with workspace path."""
        self.workspace_path = os.path.abspath(workspace_path)
        return {"capabilities": {}}
    
    async def shutdown(self):
        """No-op for mock client."""
        pass
    
    async def get_definition(self, file_path: str, position: Position) -> Optional[LSPLocation]:
        """Return mock definition (same file for simplicity)."""
        return LSPLocation(
            uri=f"file://{os.path.abspath(file_path)}",
            line=1,
            column=0
        )
    
    async def get_references(self, file_path: str, position: Position) -> List[LSPLocation]:
        """Return mock references (just the position itself)."""
        return [LSPLocation(
            uri=f"file://{os.path.abspath(file_path)}",
            line=position.line,
            column=position.column
        )]
    
    async def get_hover(self, file_path: str, position: Position) -> Optional[HoverInfo]:
        """Return mock hover (line content from file)."""
        try:
            with open(file_path, 'r') as f:
                lines = f.readlines()
                if 0 < position.line <= len(lines):
                    return HoverInfo(contents=lines[position.line - 1].strip())
        except:
            pass
        return None
    
    async def enrich_symbol(self, symbol: Symbol) -> LSPEnrichment:
        """Return mock enrichment."""
        return LSPEnrichment(
            symbol_id=symbol.id,
            signature=f"mock: {symbol.name}",
            definition_location=f"{symbol.file}:{symbol.range.start.line}",
            references=[]
        )


def create_lsp_client(language: str, mock: bool = False) -> BaseLSPClient:
    """
    Factory function to create an LSP client.
    
    Args:
        language: Target language
        mock: Use mock client instead of real LSP
        
    Returns:
        LSP client instance
    """
    if mock:
        return MockLSPClient()
    return StdioLSPClient(language)
