"""
FastAPI backend for the Hybrid RAG system UI.
Provides endpoints for repo management, indexing, search, and graph visualization.

Integrated with advanced contextual memory system for:
- Episodic memory (conversation history)
- Working memory (active context tracking)
- Knowledge graph (cross-session learning)
"""
import os
import stat
import asyncio
import shutil
import subprocess
import tempfile
import re
import json
import aiohttp
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime
from contextlib import asynccontextmanager

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()  # Loads .env from current directory

from fastapi import FastAPI, HTTPException, BackgroundTasks, Header
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field

from src.sandbox.mock_sandbox import MockSandbox, SandboxConfig, create_mock_sandbox
from src.embeddings.embedding_generator import EmbeddingProvider
from src.graph.schema import NodeType, EdgeType
from src.graph.retriever import SearchStrategy, RetrievalResult
from src.llm.client import LLMClient, LLMConfig, LLMResponse, create_llm_client
from src.research.web_search import WebResearchAgent, create_web_research_agent
from src.graph.org_graph import OrganizationGraphManager, create_org_graph_manager
from src.memory.manager import MemoryManager, create_memory_manager

# GraphRAG components
from src.graph.graphrag import (
    GraphRAGPipeline, GraphRAGConfig, GraphRAGState, SearchMode as GraphRAGSearchMode
)
from src.graph.community import LeidenCommunityDetector, CommunityStructure
from src.graph.summarization import CommunitySummarizer, CommunitySummary

# Symbol operations (Serena Feature gaps)
from src.indexing.symbol_operator import (
    SymbolOperator, SymbolMatch, CodeEdit, ReferencingSymbol,
    SymbolSearchScope, create_symbol_operator
)
from src.models.symbols import SymbolType


# ============ Helpers ============

def remove_readonly(func, path, excinfo):
    """Error handler for shutil.rmtree to handle read-only files on Windows."""
    # Change file permissions and retry
    os.chmod(path, stat.S_IWRITE)
    func(path)

def safe_rmtree(path):
    """Safely remove a directory tree, handling Windows permission issues."""
    if os.path.exists(path):
        shutil.rmtree(path, onerror=remove_readonly)


def is_github_org_url(url: str) -> bool:
    """Check if URL is a GitHub organization page."""
    patterns = [
        r'github\.com/orgs/[^/]+/?$',
        r'github\.com/orgs/[^/]+/repositories/?$',
        r'github\.com/[^/]+/?$',  # Could be org or user
    ]
    return any(re.search(p, url) for p in patterns)


def extract_org_name(url: str) -> Optional[str]:
    """Extract organization/user name from GitHub URL."""
    # Match org URL patterns
    match = re.search(r'github\.com/orgs/([^/]+)', url)
    if match:
        return match.group(1)
    
    # Match user/org direct URL (github.com/username)
    match = re.search(r'github\.com/([^/]+)/?$', url)
    if match:
        return match.group(1)
    
    return None


async def fetch_org_repos(org_name: str, max_repos: int = 50) -> List[Dict[str, str]]:
    """Fetch repository list from a GitHub organization."""
    repos = []
    page = 1
    per_page = min(100, max_repos)
    
    # GitHub API headers (optional token for higher rate limits)
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "Hybrid-RAG-System"
    }
    github_token = os.environ.get("GITHUB_TOKEN")
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
        print("Using GitHub token for API requests")
    else:
        print("Warning: No GITHUB_TOKEN set - rate limits will be restrictive (60 requests/hour)")
    
    # Try as org first, then as user
    async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=30)) as session:
        while len(repos) < max_repos:
            data = None
            
            # Try organization endpoint
            url = f"https://api.github.com/orgs/{org_name}/repos?per_page={per_page}&page={page}&sort=updated"
            
            async with session.get(url) as resp:
                if resp.status == 200:
                    data = await resp.json()
                elif resp.status == 403:
                    error_text = await resp.text()
                    if "rate limit" in error_text.lower():
                        raise Exception("GitHub API rate limit exceeded. Set GITHUB_TOKEN in .env for higher limits.")
                    raise Exception(f"GitHub API forbidden: {error_text[:200]}")
                elif resp.status == 404:
                    # Try user endpoint instead
                    user_url = f"https://api.github.com/users/{org_name}/repos?per_page={per_page}&page={page}&sort=updated"
                    async with session.get(user_url) as user_resp:
                        if user_resp.status == 200:
                            data = await user_resp.json()
                        elif user_resp.status == 403:
                            error_text = await user_resp.text()
                            if "rate limit" in error_text.lower():
                                raise Exception("GitHub API rate limit exceeded. Set GITHUB_TOKEN in .env for higher limits.")
                            raise Exception(f"GitHub API forbidden: {error_text[:200]}")
                        else:
                            error_text = await user_resp.text()
                            print(f"GitHub API error (user): {user_resp.status} - {error_text[:200]}")
                            break
                else:
                    error_text = await resp.text()
                    print(f"GitHub API error (org): {resp.status} - {error_text[:200]}")
                    break
            
            if not data:
                break
            
            for repo in data:
                if len(repos) >= max_repos:
                    break
                repos.append({
                    "name": repo["name"],
                    "clone_url": repo["clone_url"],
                    "html_url": repo["html_url"],
                    "description": repo.get("description") or "",
                    "language": repo.get("language") or "Unknown",
                    "size": repo.get("size", 0)
                })
            
            page += 1
            if len(data) < per_page:
                break
    
    return repos


# ============ Models ============

class RepoImportRequest(BaseModel):
    """Request to import a repository."""
    github_url: Optional[str] = None
    local_path: Optional[str] = None
    name: Optional[str] = None

class SearchRequest(BaseModel):
    """Search request."""
    query: str
    repo_id: Optional[str] = None
    strategy: str = "hybrid"  # hybrid, vector, graph, keyword
    top_k: int = 10

class QuestionRequest(BaseModel):
    """Ask a question about the codebase."""
    question: str
    repo_id: Optional[str] = None
    include_web_search: bool = False
    max_retrievals: int = 8
    model_preference: Optional[str] = None
    session_id: Optional[str] = None  # For memory context tracking


class QuestionResponse(BaseModel):
    """Response from question answering."""
    answer: str
    used_retrievals: List[Dict[str, Any]]
    llm_provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cached: bool = False
    web_results: Optional[List[Dict[str, Any]]] = None
    session_id: Optional[str] = None  # Session ID for memory tracking
    memory_context_used: bool = False  # Whether memory context was included

class GraphQueryRequest(BaseModel):
    """Graph exploration request."""
    node_id: Optional[str] = None
    query: Optional[str] = None
    node_types: Optional[List[str]] = None
    depth: int = 2


class OrgImportRequest(BaseModel):
    """Request to import a GitHub organization."""
    org_url: str
    max_repos: int = 20


class OrgImportResponse(BaseModel):
    """Response from organization import."""
    org_name: str
    repos_found: int
    repos_imported: List[Dict[str, Any]]
    errors: List[str]


# GraphRAG Request Models
class GraphRAGProcessRequest(BaseModel):
    """Request to process a repository with GraphRAG."""
    repo_id: str
    enable_llm_extraction: bool = True
    generate_reports: bool = True


class GraphRAGSearchRequest(BaseModel):
    """Request for GraphRAG search (global/local/hybrid)."""
    query: str
    repo_id: Optional[str] = None
    mode: str = "auto"  # auto, global, local, hybrid
    include_sources: bool = True


class GraphRAGCommunityRequest(BaseModel):
    """Request for community details."""
    repo_id: str
    community_id: Optional[str] = None
    level: int = 0

# ============ State Management ============

# Persistence file for sandbox metadata
SANDBOX_STATE_FILE = Path(__file__).parent / ".sandbox_state.json"

class SandboxManager:
    """Manages multiple sandbox instances."""
    
    def __init__(self, workspaces_dir: str = "./workspaces"):
        self.workspaces_dir = Path(workspaces_dir)
        self.workspaces_dir.mkdir(exist_ok=True)
        self.sandboxes: Dict[str, MockSandbox] = {}
        self.indexing_tasks: Dict[str, asyncio.Task] = {}
        self.indexing_status: Dict[str, Dict[str, Any]] = {}
        self.org_sandboxes: Dict[str, List[str]] = {}  # org_name -> [sandbox_ids]
        self.org_graph_managers: Dict[str, OrganizationGraphManager] = {}  # org_name -> graph manager
        
        # GraphRAG state per repository
        self.graphrag_pipelines: Dict[str, GraphRAGPipeline] = {}
        self.graphrag_states: Dict[str, GraphRAGState] = {}
    
    def save_state(self):
        """Persist sandbox metadata to disk."""
        state = {
            "sandboxes": {
                sid: {
                    "id": s.id,
                    "workspace_path": s.workspace_path,
                    "use_lsp": s.config.use_real_lsp,
                    "org_name": getattr(s, 'org_name', None)
                }
                for sid, s in self.sandboxes.items()
            },
            "org_sandboxes": self.org_sandboxes,
            "indexing_status": {
                sid: {
                    k: v for k, v in status.items() 
                    if k != "files"  # Don't persist large file lists to keep state file small
                }
                for sid, status in self.indexing_status.items()
            }
        }
        try:
            with open(SANDBOX_STATE_FILE, 'w') as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not save sandbox state: {e}")
    
    async def load_state(self):
        """Restore sandboxes from persisted state."""
        if not SANDBOX_STATE_FILE.exists():
            print("No previous sandbox state found.")
            return
        
        try:
            with open(SANDBOX_STATE_FILE, 'r') as f:
                state = json.load(f)
            
            print(f"Restoring {len(state.get('sandboxes', {}))} sandboxes from previous session...")
            
            # Restore indexing_status first (provides immediate stats while reindexing)
            self.indexing_status = state.get("indexing_status", {})
            
            for sid, sdata in state.get("sandboxes", {}).items():
                workspace_path = Path(sdata["workspace_path"])
                if not workspace_path.exists():
                    print(f"  ⚠ Skipping {sid}: workspace path no longer exists")
                    continue
                
                try:
                    config = SandboxConfig(
                        use_real_lsp=sdata.get("use_lsp", False),
                        enable_graph=True
                    )
                    sandbox = await create_mock_sandbox(str(workspace_path), config)
                    sandbox.org_name = sdata.get("org_name")
                    self.sandboxes[sid] = sandbox
                    print(f"  ✓ Restored sandbox: {sid}")
                    
                    # Re-index in background
                    asyncio.create_task(self._reindex_sandbox(sid))
                except Exception as e:
                    print(f"  ⚠ Failed to restore {sid}: {e}")
            
            self.org_sandboxes = state.get("org_sandboxes", {})
            print(f"Sandbox restoration complete. {len(self.sandboxes)} active.")
            
        except Exception as e:
            print(f"Warning: Could not load sandbox state: {e}")
    
    async def _reindex_sandbox(self, sandbox_id: str):
        """Re-index a restored sandbox."""
        sandbox = self.sandboxes.get(sandbox_id)
        if not sandbox:
            return
        try:
            self.indexing_status[sandbox_id] = {"status": "indexing", "progress": 0}
            result = await sandbox.index()
            # Store full stats in indexing_status for use when index_result isn't available
            self.indexing_status[sandbox_id] = {
                "status": "completed",
                "progress": 100,
                "file_count": result.file_count,
                "symbol_count": result.symbol_count,
                "import_count": result.import_count,
                "duration_ms": result.duration_ms,
                "files": [f.file for f in result.files]  # Store file paths for file tree
            }
            # Persist state so stats survive restarts
            self.save_state()
            print(f"  ✓ Re-indexed: {sandbox_id}")
        except Exception as e:
            self.indexing_status[sandbox_id] = {"status": "error", "error": str(e)}
            print(f"  ⚠ Re-index failed for {sandbox_id}: {e}")
    
    async def import_repo(
        self, 
        github_url: Optional[str] = None,
        local_path: Optional[str] = None,
        name: Optional[str] = None,
        org_name: Optional[str] = None,
        use_lsp: bool = False  # Disable LSP by default for faster imports
    ) -> Dict[str, Any]:
        """Import a repository from GitHub or local path."""
        
        if github_url:
            # Check if it's an org URL
            if is_github_org_url(github_url):
                raise HTTPException(
                    400, 
                    f"This appears to be a GitHub organization URL. Use POST /api/org/import instead, "
                    f"or provide a specific repository URL like: https://github.com/{extract_org_name(github_url) or 'org'}/repository-name"
                )
            
            # Extract repo name from URL
            repo_name = name or github_url.rstrip("/").split("/")[-1].replace(".git", "")
            workspace_path = self.workspaces_dir / repo_name
            
            # Check if already exists and has content
            if workspace_path.exists() and any(workspace_path.iterdir()):
                print(f"Repository {repo_name} already exists locally, skipping clone")
            else:
                if workspace_path.exists():
                    safe_rmtree(workspace_path)
                
                # Clone repository
                try:
                    print(f"Cloning {github_url}...")
                    result = subprocess.run(
                        ["git", "clone", "--depth", "1", github_url, str(workspace_path)],
                        capture_output=True,
                        text=True,
                        timeout=180  # 3 minute timeout per repo
                    )
                    if result.returncode != 0:
                        raise HTTPException(400, f"Git clone failed: {result.stderr}")
                except subprocess.TimeoutExpired:
                    raise HTTPException(408, f"Git clone timed out for {repo_name}")
                except FileNotFoundError:
                    raise HTTPException(500, "Git not installed")
                
        elif local_path:
            repo_name = name or Path(local_path).name
            workspace_path = Path(local_path)
            
            if not workspace_path.exists():
                raise HTTPException(404, f"Path not found: {local_path}")
        else:
            raise HTTPException(400, "Provide github_url or local_path")
        
        # Create sandbox
        config = SandboxConfig(
            languages=["python", "typescript", "javascript", "go"],
            use_real_lsp=use_lsp,  # Disable LSP for faster imports
            embedding_provider=EmbeddingProvider.MOCK,
            enable_graph=True
        )
        
        try:
            sandbox = await create_mock_sandbox(str(workspace_path), config)
            await sandbox.vector_store.initialize()
        except Exception as e:
            print(f"Warning: Sandbox creation had issues: {e}")
            # Create with minimal config as fallback
            config.use_real_lsp = False
            sandbox = await create_mock_sandbox(str(workspace_path), config)
            await sandbox.vector_store.initialize()
        
        self.sandboxes[sandbox.id] = sandbox
        self.indexing_status[sandbox.id] = {"status": "created", "progress": 0}
        
        # Track organization membership
        if org_name:
            if org_name not in self.org_sandboxes:
                self.org_sandboxes[org_name] = []
            self.org_sandboxes[org_name].append(sandbox.id)
        
        # Auto-index the repository after import (direct call, not via task)
        try:
            print(f"  Auto-indexing {repo_name}...")
            self.indexing_status[sandbox.id] = {"status": "indexing", "progress": 0}
            result = await sandbox.index(incremental=False)
            self.indexing_status[sandbox.id] = {
                "status": "completed",
                "progress": 100,
                "file_count": result.file_count,
                "symbol_count": result.symbol_count,
                "duration_ms": result.duration_ms
            }
            print(f"  ✓ Indexed {repo_name} ({result.file_count} files, {result.symbol_count} symbols)")
        except Exception as e:
            print(f"  ⚠ Indexing warning for {repo_name}: {e}")
            self.indexing_status[sandbox.id] = {"status": "error", "error": str(e)}
        
        # Persist state after successful import
        self.save_state()
        
        return {
            "repo_id": sandbox.id,
            "name": repo_name,
            "path": str(workspace_path),
            "status": "indexed",
            "org": org_name
        }
    
    async def import_organization(self, org_url: str, max_repos: int = 20) -> OrgImportResponse:
        """Import all repositories from a GitHub organization."""
        org_name = extract_org_name(org_url)
        if not org_name:
            raise HTTPException(400, f"Could not extract organization name from URL: {org_url}")
        
        # Fetch repos from GitHub API
        print(f"Fetching repos for organization: {org_name}")
        try:
            repos = await fetch_org_repos(org_name, max_repos)
        except Exception as e:
            print(f"Failed to fetch repos: {e}")
            raise HTTPException(500, f"Failed to fetch repositories: {str(e)}")
        
        if not repos:
            raise HTTPException(404, f"No repositories found for organization: {org_name}")
        
        print(f"Found {len(repos)} repositories")
        
        # Create OrganizationGraphManager for this org
        self.org_graph_managers[org_name] = create_org_graph_manager(org_name)
        
        imported = []
        errors = []
        
        for i, repo in enumerate(repos):
            print(f"Importing {i+1}/{len(repos)}: {repo['name']}")
            try:
                result = await self.import_repo(
                    github_url=repo["clone_url"],
                    name=repo["name"],
                    org_name=org_name,
                    use_lsp=False  # Disable LSP for org imports - too slow
                )
                imported.append({
                    "name": repo["name"],
                    "repo_id": result["repo_id"],
                    "language": repo["language"],
                    "description": repo["description"][:100] if repo["description"] else ""
                })
                print(f"  ✓ Imported {repo['name']}")
            except HTTPException as e:
                error_msg = f"{repo['name']}: {e.status_code}: {e.detail}"
                errors.append(error_msg)
                print(f"  ✗ Failed: {error_msg}")
                # Clean up partial clone if exists
                partial_path = self.workspaces_dir / repo["name"]
                if partial_path.exists():
                    try:
                        safe_rmtree(partial_path)
                    except:
                        pass
            except Exception as e:
                error_msg = f"{repo['name']}: {str(e)}"
                errors.append(error_msg)
                print(f"  ✗ Failed: {error_msg}")
        
        print(f"Import complete: {len(imported)} imported, {len(errors)} errors")
        
        return OrgImportResponse(
            org_name=org_name,
            repos_found=len(repos),
            repos_imported=imported,
            errors=errors
        )
    
    async def index_organization(self, org_name: str) -> Dict[str, Any]:
        """Index all repositories in an organization and build cross-repo graph."""
        if org_name not in self.org_sandboxes:
            raise HTTPException(404, f"Organization not found: {org_name}")
        
        # Get or create org graph manager
        if org_name not in self.org_graph_managers:
            self.org_graph_managers[org_name] = create_org_graph_manager(org_name)
        
        org_graph = self.org_graph_managers[org_name]
        results = []
        
        # Index each repository
        for sandbox_id in self.org_sandboxes[org_name]:
            try:
                result = await self.index_repo(sandbox_id, wait=True)
                results.append({"repo_id": sandbox_id, "status": result.get("status", "unknown")})
                
                # Add repo graph to org-level graph - use sandbox.graph_store, not index_result
                sandbox = self.sandboxes.get(sandbox_id)
                if sandbox and sandbox.graph_store:
                    # Extract repo name from sandbox_id
                    repo_name = sandbox_id.replace("mock_sandbox_", "")
                    org_graph.add_repo_graph(
                        repo_id=repo_name,
                        graph_store=sandbox.graph_store
                    )
                    print(f"  ✓ Added {repo_name} to org graph")
            except Exception as e:
                results.append({"repo_id": sandbox_id, "error": str(e)})
                print(f"  ✗ Failed to index {sandbox_id}: {e}")
        
        # Build cross-repository relationships
        cross_repo_count = org_graph.build_cross_repo_relationships()
        stats = org_graph.get_stats()
        
        # Save state after indexing
        self.save_state()
        
        return {
            "org_name": org_name,
            "repos_indexed": len(results),
            "results": results,
            "cross_repo_relationships": len(cross_repo_count) if isinstance(cross_repo_count, list) else cross_repo_count,
            "stats": {
                "total_nodes": stats.total_nodes,
                "total_edges": stats.total_edges,
                "cross_repo_edges": stats.cross_repo_edges,
                "shared_dependencies": len(stats.shared_dependencies),
                "repos_count": stats.repos_count
            }
        }
    
    async def search_organization(
        self, 
        org_name: str, 
        query: str, 
        strategy: SearchStrategy = SearchStrategy.HYBRID,
        top_k: int = 20,
        include_cross_repo: bool = True
    ) -> Dict[str, Any]:
        """Search across all repositories in an organization with cross-repo context."""
        if org_name not in self.org_sandboxes:
            raise HTTPException(404, f"Organization not found: {org_name}")
        
        all_results = []
        repo_result_map = {}  # Track results by repo
        
        for sandbox_id in self.org_sandboxes[org_name]:
            sandbox = self.sandboxes.get(sandbox_id)
            if sandbox and sandbox.index_result:
                try:
                    results = await sandbox.search(query, strategy=strategy, top_k=top_k)
                    repo_name = sandbox_id.split("/")[-1] if "/" in sandbox_id else sandbox_id
                    repo_result_map[repo_name] = results
                    all_results.extend(results)
                except Exception:
                    continue
        
        # Sort by score and deduplicate
        all_results.sort(key=lambda x: x.score, reverse=True)
        top_results = all_results[:top_k]
        
        # Get cross-repo relationships if available
        cross_repo_context = []
        if include_cross_repo and org_name in self.org_graph_managers:
            org_graph = self.org_graph_managers[org_name]
            
            # Get related nodes from org graph
            org_results = org_graph.search_organization(query, top_k=top_k)
            
            # Get cross-repo relationships for top results
            for result in top_results[:5]:  # Check top 5 results
                if hasattr(result, 'metadata') and result.metadata:
                    node_id = result.metadata.get('node_id') or result.metadata.get('id')
                    if node_id:
                        related = org_graph.get_cross_repo_relationships(node_id)
                        if related:
                            cross_repo_context.extend([
                                {
                                    "from_node": r.from_node,
                                    "to_node": r.to_node,
                                    "from_repo": r.from_repo,
                                    "to_repo": r.to_repo,
                                    "relationship_type": r.relationship_type,
                                    "confidence": r.confidence
                                }
                                for r in related[:3]  # Limit per result
                            ])
        
        return {
            "results": top_results,
            "repos_searched": len(repo_result_map),
            "cross_repo_relationships": cross_repo_context[:10],  # Limit total
            "total_results": len(all_results)
        }
    
    async def index_repo(self, repo_id: str, wait: bool = False) -> Dict[str, Any]:
        """Start indexing a repository.
        
        Args:
            repo_id: Repository sandbox ID
            wait: If True, wait for indexing to complete before returning
        """
        if repo_id not in self.sandboxes:
            raise HTTPException(404, f"Repository not found: {repo_id}")
        
        sandbox = self.sandboxes[repo_id]
        
        # Check if already indexing
        if repo_id in self.indexing_tasks and not self.indexing_tasks[repo_id].done():
            if wait:
                await self.indexing_tasks[repo_id]
                return self.indexing_status[repo_id]
            return {"status": "already_indexing", "repo_id": repo_id}
        
        # Start indexing
        self.indexing_status[repo_id] = {"status": "indexing", "progress": 0, "started_at": datetime.now().isoformat()}
        
        async def do_index():
            try:
                result = await sandbox.index(incremental=False)
                self.indexing_status[repo_id] = {
                    "status": "completed",
                    "progress": 100,
                    "file_count": result.file_count,
                    "symbol_count": result.symbol_count,
                    "duration_ms": result.duration_ms,
                    "completed_at": datetime.now().isoformat()
                }
                return result
            except Exception as e:
                self.indexing_status[repo_id] = {
                    "status": "error",
                    "error": str(e)
                }
                raise
        
        task = asyncio.create_task(do_index())
        self.indexing_tasks[repo_id] = task
        
        if wait:
            try:
                await task
            except Exception as e:
                # Exception already logged in do_index, just pass
                pass
            return self.indexing_status[repo_id]
        
        return {"status": "started", "repo_id": repo_id}
    
    def get_sandbox(self, repo_id: str) -> MockSandbox:
        """Get a sandbox by ID."""
        if repo_id not in self.sandboxes:
            raise HTTPException(404, f"Repository not found: {repo_id}")
        return self.sandboxes[repo_id]
    
    def list_repos(self) -> List[Dict[str, Any]]:
        """List all repositories."""
        repos = []
        for repo_id, sandbox in self.sandboxes.items():
            stats = sandbox.get_stats()
            indexing_status = self.indexing_status.get(repo_id, {})
            
            # Use indexing_status as fallback for index stats
            index_stats = stats.get("index", {})
            if not index_stats and indexing_status.get("file_count"):
                index_stats = {
                    "file_count": indexing_status.get("file_count", 0),
                    "symbol_count": indexing_status.get("symbol_count", 0),
                    "import_count": indexing_status.get("import_count", 0),
                    "duration_ms": indexing_status.get("duration_ms", 0)
                }
            
            repos.append({
                "repo_id": repo_id,
                "workspace": sandbox.workspace_path,
                "status": indexing_status.get("status", "unknown"),
                "stats": index_stats,
                "graph_stats": stats.get("graph", {})
            })
        return repos


# Global state
manager = SandboxManager()
memory_manager = create_memory_manager(persistence_dir="./memory_data")
llm_client = create_llm_client(cache_enabled=True, memory_manager=memory_manager)


# ============ Lifespan ============

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup - restore saved sandboxes
    print("Starting Hybrid RAG System...")
    await manager.load_state()
    print(f"Ready with {len(manager.sandboxes)} repositories loaded.")
    yield
    # Shutdown - cleanup sandboxes
    print("Shutting down...")
    for sandbox in manager.sandboxes.values():
        await sandbox.shutdown()
    print("Cleanup complete.")


# ============ FastAPI App ============

app = FastAPI(
    title="Hybrid RAG System",
    description="Multi-repo code intelligence with Tree-sitter, LSP, and Graph RAG",
    version="0.1.0",
    lifespan=lifespan
)


# ============ API Endpoints ============

# Get the absolute path to static directory
STATIC_DIR = Path(__file__).parent / "static"

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse(content="<h1>UI not found</h1><p>Static files not configured. Please check static/index.html exists.</p>", status_code=404)
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health():
    """Health check."""
    return {"status": "ok", "repos_loaded": len(manager.sandboxes)}


@app.get("/api/workspaces")
async def list_workspaces():
    """List available workspaces that can be quickly imported."""
    workspaces_dir = Path(__file__).parent / "workspaces"
    workspaces = []
    
    if workspaces_dir.exists():
        for item in workspaces_dir.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                # Quick file count - only count top-level items to avoid slow scans
                try:
                    file_count = sum(1 for _ in item.iterdir())
                except:
                    file_count = 0
                workspaces.append({
                    "name": item.name,
                    "path": str(item.absolute()),
                    "file_count": file_count
                })
    
    return {"workspaces": workspaces}


# Repository Management
@app.post("/api/repos/import")
async def import_repo(request: RepoImportRequest):
    """Import a repository from GitHub or local path."""
    return await manager.import_repo(
        github_url=request.github_url,
        local_path=request.local_path,
        name=request.name
    )


# Organization Import
@app.post("/api/org/import")
async def import_organization(request: OrgImportRequest):
    """
    Import all repositories from a GitHub organization.
    
    This endpoint:
    1. Fetches the list of repositories from the GitHub API
    2. Clones each repository
    3. Creates sandbox instances for each
    
    Use POST /api/org/{org_name}/index to index all repos after importing.
    """
    return await manager.import_organization(request.org_url, request.max_repos)


@app.post("/api/org/{org_name}/index")
async def index_organization(org_name: str):
    """Index all repositories in an organization."""
    return await manager.index_organization(org_name)


@app.get("/api/org/{org_name}/search")
async def search_organization(org_name: str, query: str, top_k: int = 20, include_cross_repo: bool = True):
    """Search across all repositories in an organization with cross-repo context."""
    search_result = await manager.search_organization(
        org_name, query, top_k=top_k, include_cross_repo=include_cross_repo
    )
    return {
        "org": org_name,
        "query": query,
        "repos_searched": search_result["repos_searched"],
        "total_results": search_result["total_results"],
        "cross_repo_relationships": search_result["cross_repo_relationships"],
        "results": [
            {
                "id": r.id,
                "file": r.file,
                "line": r.line,
                "content": r.content[:300],
                "score": r.score,
                "repo": r.repo,
                "source": r.source
            }
            for r in search_result["results"]
        ]
    }


@app.get("/api/org/{org_name}/graph")
async def get_org_graph(org_name: str, max_nodes: int = 500):
    """Get the organization-level graph for visualization (vis-network format)."""
    if org_name not in manager.org_graph_managers:
        raise HTTPException(404, f"Organization graph not found: {org_name}. Make sure to index the organization first.")
    
    org_graph = manager.org_graph_managers[org_name]
    vis_data = org_graph.get_visualization_data(max_nodes=max_nodes)
    
    return {
        "org_name": org_name,
        "nodes": vis_data["nodes"],
        "edges": vis_data["edges"],
        "repos": vis_data["repos"],
        "stats": {
            "total_nodes": len(vis_data["nodes"]),
            "total_edges": len(vis_data["edges"]),
            "repos_count": len(vis_data["repos"])
        }
    }


@app.get("/api/org/{org_name}/relationships")
async def get_org_relationships(org_name: str, relationship_type: Optional[str] = None):
    """Get cross-repository relationships."""
    if org_name not in manager.org_graph_managers:
        raise HTTPException(404, f"Organization graph not found: {org_name}")
    
    org_graph = manager.org_graph_managers[org_name]
    relationships = org_graph.get_all_cross_repo_relationships()
    
    # Filter by type if specified
    if relationship_type:
        relationships = [r for r in relationships if r.relationship_type == relationship_type]
    
    return {
        "org_name": org_name,
        "relationship_count": len(relationships),
        "relationships": [
            {
                "relationship_type": r.relationship_type,
                "repos_involved": r.repos_involved,
                "description": r.description,
                "strength": r.strength,
                "from_repo": r.repos_involved[0] if len(r.repos_involved) > 0 else None,
                "to_repo": r.repos_involved[1] if len(r.repos_involved) > 1 else None,
                "metadata": r.metadata
            }
            for r in relationships[:100]  # Limit response size
        ]
    }


@app.get("/api/org/{org_name}/dependencies")
async def get_org_dependencies(org_name: str):
    """Get shared dependencies across repositories."""
    if org_name not in manager.org_graph_managers:
        raise HTTPException(404, f"Organization graph not found: {org_name}")
    
    org_graph = manager.org_graph_managers[org_name]
    stats = org_graph.get_stats()
    
    # Get dependency details
    shared_deps = []
    for dep_name, repos in stats.shared_dependencies.items():
        dep_info = org_graph.dependencies.get(dep_name)
        shared_deps.append({
            "name": dep_name,
            "repos": repos,
            "repo_count": len(repos),
            "version": dep_info.version if dep_info else None,
            "dep_type": dep_info.dep_type if dep_info else "unknown"
        })
    
    # Sort by number of repos using dependency
    shared_deps.sort(key=lambda x: x["repo_count"], reverse=True)
    
    return {
        "org_name": org_name,
        "total_dependencies": len(org_graph.dependencies),
        "shared_dependencies": shared_deps,
        "dependency_graph": {
            dep_name: list(repos)
            for dep_name, repos in stats.shared_dependencies.items()
        }
    }


@app.get("/api/org/{org_name}/stats")
async def get_org_stats(org_name: str):
    """Get comprehensive statistics for an organization."""
    # Check if organization exists
    if org_name not in manager.org_sandboxes:
        raise HTTPException(404, f"Organization not found: {org_name}")
    
    sandbox_count = len(manager.org_sandboxes[org_name])
    
    # Check if graph manager exists and has been populated
    if org_name not in manager.org_graph_managers:
        return {
            "org_name": org_name,
            "repos_count": sandbox_count,
            "graph_indexed": False,
            "total_nodes": 0,
            "total_edges": 0,
            "cross_repo_edges": 0,
            "message": "Organization imported but not indexed. Click 'Index Organization' to build the graph."
        }
    
    org_graph = manager.org_graph_managers[org_name]
    stats = org_graph.get_stats()
    
    # If graph manager exists but has no repos, it means indexing hasn't completed
    if stats.total_repos == 0:
        return {
            "org_name": org_name,
            "repos_count": sandbox_count,
            "graph_indexed": False,
            "total_nodes": 0,
            "total_edges": 0,
            "cross_repo_edges": 0,
            "message": "Organization imported but graph is empty. Click 'Index Organization' to build the graph."
        }
    
    return {
        "org_name": org_name,
        "graph_indexed": True,
        "repos_count": stats.repos_count,
        "repos": stats.repos,
        "total_nodes": stats.total_nodes,
        "total_edges": stats.total_edges,
        "cross_repo_edges": stats.cross_repo_edges,
        "nodes_by_type": stats.nodes_by_type,
        "edges_by_type": stats.edges_by_type,
        "shared_dependencies_count": len(stats.shared_dependencies),
        "top_shared_dependencies": dict(list(stats.shared_dependencies.items())[:10])
    }


@app.get("/api/org")
async def list_organizations():
    """List all imported organizations."""
    return {
        "organizations": [
            {
                "name": org_name,
                "repo_count": len(sandbox_ids),
                "sandbox_ids": sandbox_ids,
                "graph_available": org_name in manager.org_graph_managers
            }
            for org_name, sandbox_ids in manager.org_sandboxes.items()
        ]
    }


@app.get("/api/repos")
async def list_repos():
    """List all imported repositories."""
    return {"repos": manager.list_repos()}


@app.get("/api/repos/{repo_id}")
async def get_repo(repo_id: str):
    """Get repository details."""
    sandbox = manager.get_sandbox(repo_id)
    stats = sandbox.get_stats()
    indexing_status = manager.indexing_status.get(repo_id, {})
    
    # If index stats are missing but we have cached indexing_status, use those
    if "index" not in stats and indexing_status.get("file_count"):
        stats["index"] = {
            "file_count": indexing_status.get("file_count", 0),
            "symbol_count": indexing_status.get("symbol_count", 0),
            "import_count": indexing_status.get("import_count", 0),
            "duration_ms": indexing_status.get("duration_ms", 0)
        }
    
    return {
        "repo_id": repo_id,
        "workspace": sandbox.workspace_path,
        "status": sandbox.status,
        "indexing": indexing_status,
        "stats": stats
    }


@app.delete("/api/repos/{repo_id}")
async def delete_repo(repo_id: str):
    """Delete a repository."""
    sandbox = manager.get_sandbox(repo_id)
    await sandbox.shutdown()
    del manager.sandboxes[repo_id]
    
    # Update persisted state
    manager.save_state()
    
    return {"status": "deleted", "repo_id": repo_id}


# Indexing
@app.post("/api/repos/{repo_id}/index")
async def index_repo(repo_id: str):
    """Start indexing a repository."""
    return await manager.index_repo(repo_id)


@app.get("/api/repos/{repo_id}/index/status")
async def get_index_status(repo_id: str):
    """Get indexing status."""
    return manager.indexing_status.get(repo_id, {"status": "unknown"})


# Question Answering (LLM Integration)
@app.post("/api/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    Ask a question about the codebase using RAG + LLM.
    
    This endpoint:
    1. Searches the indexed repositories for relevant context
    2. Optionally augments with web search (docs, Stack Overflow)
    3. Sends context + question to LLM for answer generation
    4. Returns the answer with citations and metadata
    """
    # Get target sandboxes
    if request.repo_id:
        sandboxes = [manager.get_sandbox(request.repo_id)]
    else:
        sandboxes = list(manager.sandboxes.values())
    
    if not sandboxes:
        raise HTTPException(400, "No repositories available. Import a repository first.")
    
    # Collect retrieval results from all sandboxes
    all_results: List[RetrievalResult] = []
    for sandbox in sandboxes:
        try:
            results = await sandbox.search(
                request.question, 
                strategy=SearchStrategy.HYBRID, 
                top_k=request.max_retrievals * 2  # Fetch more, filter later
            )
            all_results.extend(results)
        except Exception as e:
            # Skip repos that aren't indexed yet
            continue
    
    if not all_results:
        raise HTTPException(
            400, 
            "No indexed content found. Please index a repository first using POST /api/repos/{repo_id}/index"
        )
    
    # Sort by score and take top results
    all_results.sort(key=lambda x: x.score, reverse=True)
    top_results = all_results[:request.max_retrievals]
    
    # Optional web search augmentation
    web_results = None
    if request.include_web_search:
        try:
            web_agent = create_web_research_agent()
            web_search_results = await web_agent.search(request.question, max_results=3)
            web_results = [
                {
                    "title": r.title,
                    "url": r.url,
                    "content": r.content[:500],
                    "source": r.source
                }
                for r in web_search_results
            ]
        except Exception as e:
            # Web search is optional, don't fail the request
            web_results = [{"error": str(e)}]
    
    # Generate session ID if not provided
    session_id = request.session_id or str(uuid.uuid4())
    
    # Generate answer using LLM with memory integration
    try:
        response = await llm_client.generate_response(
            user_query=request.question,
            context=top_results,
            model_preference=request.model_preference,
            max_tokens=1600,
            explain=True,  # Get full response with metadata
            session_id=session_id  # Pass session for memory tracking
        )
        
        return QuestionResponse(
            answer=response.answer,
            used_retrievals=response.used_retrievals or [],
            llm_provider=response.provider,
            model=response.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            latency_ms=response.latency_ms,
            cached=response.cached,
            web_results=web_results,
            session_id=session_id,
            memory_context_used=llm_client.memory_manager is not None
        )
        
    except RuntimeError as e:
        if "No LLM provider configured" in str(e):
            raise HTTPException(
                500,
                "LLM not configured. Set ANTHROPIC_API_KEY, OPENAI_API_KEY, or GOOGLE_API_KEY environment variable."
            )
        raise HTTPException(500, f"LLM error: {str(e)}")
    except Exception as e:
        raise HTTPException(500, f"Error generating answer: {str(e)}")


@app.post("/api/org/{org_name}/ask")
async def ask_organization_question(org_name: str, request: QuestionRequest):
    """
    Ask a question about code across all repositories in an organization.
    
    This endpoint provides cross-repository context to the LLM, including:
    - Code from multiple repositories
    - Cross-repository relationships (shared dependencies, API calls)
    - Unified search results ranked by relevance
    """
    if org_name not in manager.org_sandboxes:
        raise HTTPException(404, f"Organization not found: {org_name}")
    
    # Search across organization
    search_result = await manager.search_organization(
        org_name, 
        request.question, 
        top_k=request.max_retrievals * 2,
        include_cross_repo=True
    )
    
    top_results = search_result["results"]
    cross_repo_context = search_result.get("cross_repo_relationships", [])
    
    if not top_results:
        raise HTTPException(
            400, 
            f"No indexed content found in organization {org_name}. Please index the organization first."
        )
    
    # Build cross-repo context string for LLM
    cross_repo_str = ""
    if cross_repo_context:
        cross_repo_str = "\n\n## Cross-Repository Relationships:\n"
        for rel in cross_repo_context[:5]:
            cross_repo_str += f"- {rel.get('from_repo', 'unknown')} → {rel.get('to_repo', 'unknown')}: {rel.get('relationship_type', 'related')}\n"
    
    # Get shared dependencies context
    deps_str = ""
    if org_name in manager.org_graph_managers:
        org_graph = manager.org_graph_managers[org_name]
        shared_deps = org_graph.get_shared_dependencies()
        if shared_deps:
            deps_str = "\n\n## Shared Dependencies:\n"
            for dep, repos in list(shared_deps.items())[:5]:
                deps_str += f"- {dep}: used by {', '.join(repos)}\n"
    
    # Generate session ID if not provided
    session_id = request.session_id or str(uuid.uuid4())
    
    # Generate answer using LLM with enhanced context and memory
    try:
        # Add cross-repo context to the user query
        enhanced_query = request.question
        if cross_repo_str or deps_str:
            enhanced_query = f"""Question: {request.question}

{cross_repo_str}{deps_str}

Please consider the cross-repository context above when answering. This question is about code across multiple repositories in the {org_name} organization."""
        
        response = await llm_client.generate_response(
            user_query=enhanced_query,
            context=top_results[:request.max_retrievals],
            model_preference=request.model_preference,
            max_tokens=1600,
            explain=True,
            session_id=session_id
        )
        
        return {
            "answer": response.answer,
            "org_name": org_name,
            "repos_searched": search_result["repos_searched"],
            "total_results": search_result["total_results"],
            "cross_repo_relationships": cross_repo_context,
            "used_retrievals": response.used_retrievals or [],
            "llm_provider": response.provider,
            "model": response.model,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "latency_ms": response.latency_ms,
            "cached": response.cached,
            "session_id": session_id,
            "memory_context_used": llm_client.memory_manager is not None
        }
        
    except RuntimeError as e:
        if "No LLM provider configured" in str(e):
            raise HTTPException(
                500,
                "LLM not configured. Set ANTHROPIC_API_KEY, OPENAI_API_KEY, or GOOGLE_API_KEY environment variable."
            )
        raise HTTPException(500, f"LLM error: {str(e)}")
    except Exception as e:
        raise HTTPException(500, f"Error generating answer: {str(e)}")


@app.get("/api/llm/status")
async def get_llm_status():
    """Check LLM configuration status."""
    import os
    providers = []
    
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY"):
        providers.append({"name": "Anthropic/Claude", "status": "configured", "priority": 1})
    else:
        providers.append({"name": "Anthropic/Claude", "status": "not configured", "priority": 1})
    
    if os.environ.get("OPENAI_API_KEY"):
        providers.append({"name": "OpenAI", "status": "configured", "priority": 2})
    else:
        providers.append({"name": "OpenAI", "status": "not configured", "priority": 2})
    
    if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        providers.append({"name": "Google Gemini", "status": "configured", "priority": 3})
    else:
        providers.append({"name": "Google Gemini", "status": "not configured", "priority": 3})
    
    configured = any(p["status"] == "configured" for p in providers)
    
    return {
        "llm_available": configured,
        "providers": providers,
        "web_search_available": bool(os.environ.get("TAVILY_API_KEY")),
        "memory_enabled": memory_manager is not None
    }


# ============ Memory Endpoints ============

@app.get("/api/memory/status")
async def get_memory_status():
    """Get memory system status and statistics."""
    if not memory_manager:
        return {"enabled": False, "message": "Memory system not initialized"}
    
    stats = memory_manager.get_stats()
    return {
        "enabled": True,
        "stats": stats
    }


@app.post("/api/memory/session/new")
async def create_new_session():
    """Create a new session for conversation tracking."""
    session_id = str(uuid.uuid4())
    
    if memory_manager:
        # Start tracking this session in episodic memory
        memory_manager.episodic.start_session(session_id)
    
    return {"session_id": session_id}


@app.get("/api/memory/session/{session_id}/history")
async def get_session_history(session_id: str, limit: int = 20):
    """Get conversation history for a session."""
    if not memory_manager:
        return {"error": "Memory system not initialized", "history": []}
    
    try:
        context = memory_manager.episodic.get_conversation_context(session_id, max_turns=limit)
        return {
            "session_id": session_id,
            "history": [
                {
                    "id": ep.id,
                    "type": ep.episode_type.value,
                    "content": ep.content,
                    "timestamp": ep.timestamp.isoformat(),
                    "metadata": ep.metadata
                }
                for ep in context
            ]
        }
    except Exception as e:
        return {"error": str(e), "history": []}


@app.post("/api/memory/feedback")
async def record_feedback(
    session_id: str,
    query: str,
    response_id: str,
    helpful: bool,
    feedback_text: Optional[str] = None
):
    """
    Record user feedback on a response for learning.
    This helps the memory system improve over time.
    """
    if not memory_manager:
        return {"success": False, "message": "Memory system not initialized"}
    
    try:
        # Record feedback in episodic memory
        success_score = 1.0 if helpful else 0.0
        
        # Find and update the response episode
        if session_id in memory_manager.episodic.sessions:
            for ep in memory_manager.episodic.sessions[session_id]:
                if ep.id == response_id:
                    ep.success_score = success_score
                    break
        
        # Learn from feedback in knowledge graph
        memory_manager.knowledge_graph.learn_from_interaction(
            query=query,
            response="",
            retrievals=[],
            success_score=success_score
        )
        
        return {"success": True, "message": "Feedback recorded"}
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.get("/api/memory/knowledge/concepts")
async def get_knowledge_concepts(limit: int = 50):
    """Get learned concepts from the knowledge graph."""
    if not memory_manager:
        return {"error": "Memory system not initialized", "concepts": []}
    
    try:
        concepts = list(memory_manager.knowledge_graph.concepts.values())
        concepts.sort(key=lambda c: c.access_count, reverse=True)
        
        return {
            "concepts": [
                {
                    "id": c.id,
                    "name": c.name,
                    "type": c.concept_type.value,
                    "access_count": c.access_count,
                    "success_rate": c.success_rate,
                    "examples": c.examples[:3]
                }
                for c in concepts[:limit]
            ]
        }
    except Exception as e:
        return {"error": str(e), "concepts": []}


@app.delete("/api/memory/session/{session_id}")
async def clear_session(session_id: str):
    """Clear memory for a specific session."""
    if not memory_manager:
        return {"success": False, "message": "Memory system not initialized"}
    
    try:
        # Clear from episodic memory
        if session_id in memory_manager.episodic.sessions:
            del memory_manager.episodic.sessions[session_id]
        
        # Clear from working memory
        if session_id in memory_manager.working.sessions:
            del memory_manager.working.sessions[session_id]
        
        return {"success": True, "message": f"Session {session_id} cleared"}
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.post("/api/memory/persist")
async def persist_memory():
    """Persist memory state to disk."""
    if not memory_manager:
        return {"success": False, "message": "Memory system not initialized"}
    
    try:
        memory_manager.persist()
        return {"success": True, "message": "Memory persisted successfully"}
    except Exception as e:
        return {"success": False, "message": str(e)}


# Search
@app.post("/api/search")
async def search(request: SearchRequest):
    """Search across repositories."""
    # Get target sandboxes
    if request.repo_id:
        sandboxes = [manager.get_sandbox(request.repo_id)]
    else:
        sandboxes = list(manager.sandboxes.values())
    
    if not sandboxes:
        raise HTTPException(400, "No repositories available")
    
    # Map strategy string to enum
    strategy_map = {
        "hybrid": SearchStrategy.HYBRID,
        "vector": SearchStrategy.VECTOR_ONLY,
        "graph": SearchStrategy.GRAPH_ONLY,
        "keyword": SearchStrategy.KEYWORD
    }
    strategy = strategy_map.get(request.strategy, SearchStrategy.HYBRID)
    
    all_results = []
    for sandbox in sandboxes:
        try:
            results = await sandbox.search(request.query, strategy=strategy, top_k=request.top_k)
            for r in results:
                all_results.append({
                    "id": r.id,
                    "score": r.score,
                    "source": r.source,
                    "file": r.file,
                    "line": r.line,
                    "repo": r.repo or sandbox.id,
                    "content": r.content[:500] if r.content else None,
                    "tags": r.node.tags if r.node else [],
                    "type": r.node.type.value if r.node else None
                })
        except Exception as e:
            # Skip repos that aren't indexed yet
            continue
    
    # Sort by score
    all_results.sort(key=lambda x: x["score"], reverse=True)
    
    return {
        "query": request.query,
        "strategy": request.strategy,
        "results": all_results[:request.top_k]
    }


# Graph Exploration
@app.post("/api/graph/query")
async def query_graph(request: GraphQueryRequest):
    """Query the code graph."""
    if not manager.sandboxes:
        raise HTTPException(400, "No repositories available")
    
    results = []
    
    for sandbox in manager.sandboxes.values():
        if not sandbox.graph_store:
            continue
        
        if request.node_id:
            # Get specific node and neighbors
            node = sandbox.get_node(request.node_id)
            if node:
                neighbors = sandbox.get_neighbors(request.node_id)
                results.append({
                    "node": {
                        "id": node.id,
                        "name": node.name,
                        "type": node.type.value,
                        "file": node.file,
                        "line": node.line,
                        "tags": node.tags,
                        "docstring": node.docstring,
                        "signature": node.signature
                    },
                    "neighbors": [
                        {
                            "node": {"id": n.id, "name": n.name, "type": n.type.value},
                            "edge_type": e.type.value
                        }
                        for n, e in neighbors[:20]
                    ]
                })
        elif request.query:
            # Text search
            node_types = [NodeType(t) for t in request.node_types] if request.node_types else None
            search_results = sandbox.search_graph(request.query, node_types=node_types, limit=20)
            results.extend([
                {
                    "id": r.node.id,
                    "name": r.node.name,
                    "type": r.node.type.value,
                    "file": r.node.file,
                    "line": r.node.line,
                    "score": r.score,
                    "tags": r.node.tags
                }
                for r in search_results
            ])
    
    return {"results": results}


@app.get("/api/graph/{repo_id}/stats")
async def get_graph_stats(repo_id: str):
    """Get graph statistics."""
    sandbox = manager.get_sandbox(repo_id)
    if not sandbox.graph_store:
        raise HTTPException(400, "Graph not available")
    
    return sandbox.graph_store.get_stats()


@app.get("/api/graph/{repo_id}/nodes")
async def get_graph_nodes(repo_id: str, node_type: Optional[str] = None, limit: int = 100):
    """Get graph nodes for visualization."""
    sandbox = manager.get_sandbox(repo_id)
    if not sandbox.graph_store:
        raise HTTPException(400, "Graph not available. Please index the repository first.")
    
    stats = sandbox.graph_store.get_stats()
    if stats.get("node_count", 0) == 0:
        # Try to auto-index if graph is empty
        try:
            print(f"Graph empty for {repo_id}, auto-indexing...")
            await manager.index_repo(repo_id, wait=True)
            stats = sandbox.graph_store.get_stats()
        except Exception as e:
            print(f"Auto-index failed: {e}")
        
        if stats.get("node_count", 0) == 0:
            # Return empty graph instead of error for better UX
            return {"nodes": [], "edges": [], "stats": stats, "message": "No symbols found. Ensure the repository has supported source files."}
    
    from src.graph.schema import GraphQuery
    
    node_types = [NodeType(node_type)] if node_type else None
    query = GraphQuery(node_types=node_types, repos=[repo_id], limit=limit)
    results = sandbox.graph_store.search_nodes(query)
    
    nodes = []
    edges = []
    seen_edges = set()
    
    for r in results:
        node = r.node
        # Generate a proper label for display
        label = node.label or node.name
        if len(label) > 25:
            label = label[:22] + "..."
            
        nodes.append({
            "id": node.id,
            "name": node.name,
            "label": label,
            "type": node.type.value,
            "file": node.file,
            "line": node.line,
            "tier": node.tier,
            "tags": node.tags[:5] if node.tags else []
        })
        
        # Get edges for this node
        neighbors = sandbox.get_neighbors(node.id)
        for neighbor, edge in neighbors[:10]:  # Limit edges per node
            edge_key = f"{edge.source}->{edge.target}"
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                edges.append({
                    "source": edge.source,
                    "target": edge.target,
                    "type": edge.type.value
                })
    
    return {"nodes": nodes, "edges": edges, "stats": stats}


@app.get("/api/repos/{repo_id}/files")
async def list_repo_files(repo_id: str):
    """List all indexed files in a repository."""
    sandbox = manager.get_sandbox(repo_id)
    
    # First try: use index_result if available
    if sandbox.index_result and sandbox.index_result.files:
        return {"files": [f.file for f in sandbox.index_result.files]}
    
    # Second try: use cached file list from indexing_status
    indexing_status = manager.indexing_status.get(repo_id, {})
    if indexing_status.get("files"):
        return {"files": indexing_status["files"]}
    
    # Third fallback: scan directory for supported file types
    from src.indexing.tree_sitter_parser import EXTENSION_TO_LANGUAGE
    files = []
    for root, _, filenames in os.walk(sandbox.workspace_path):
        if any(p in root for p in sandbox.config.exclude_patterns):
            continue
        for f in filenames:
            # Only include files with supported extensions
            ext = os.path.splitext(f)[1].lower()
            if ext in EXTENSION_TO_LANGUAGE:
                rel_path = os.path.relpath(os.path.join(root, f), sandbox.workspace_path)
                files.append(rel_path)
    return {"files": files}


# Code Reading
@app.get("/api/repos/{repo_id}/file")
async def read_file(repo_id: str, path: str):
    """Read a file from a repository."""
    sandbox = manager.get_sandbox(repo_id)
    
    # Normalize path separators and remove leading slashes
    normalized_path = path.replace("\\", "/").lstrip("/")
    
    try:
        content = await sandbox.read_file(normalized_path)
        return {"path": normalized_path, "content": content}
    except FileNotFoundError:
        raise HTTPException(404, f"File not found: {normalized_path}")
    except Exception as e:
        raise HTTPException(500, f"Could not read file: {normalized_path} - {str(e)}")


# ============ GraphRAG Endpoints ============

@app.post("/api/graphrag/process")
async def graphrag_process(request: GraphRAGProcessRequest, background_tasks: BackgroundTasks):
    """
    Process a repository with the GraphRAG pipeline.
    
    This runs:
    1. LLM-based entity extraction
    2. Leiden community detection
    3. Hierarchical community summarization
    """
    sandbox = manager.get_sandbox(request.repo_id)
    
    # Initialize GraphRAG on sandbox if not already done
    if not sandbox.graphrag_pipeline:
        if not llm_client:
            raise HTTPException(400, "LLM client not initialized. Set ANTHROPIC_API_KEY or OPENAI_API_KEY")
        
        config = GraphRAGConfig(
            enable_llm_extraction=request.enable_llm_extraction,
            generate_reports=request.generate_reports
        )
        
        await sandbox.init_graphrag(llm_client, config)
    
    # Also store pipeline reference in manager for backward compatibility
    if request.repo_id not in manager.graphrag_pipelines:
        manager.graphrag_pipelines[request.repo_id] = sandbox.graphrag_pipeline
    
    # Process in background
    async def run_graphrag():
        try:
            state = await sandbox.process_graphrag()
            manager.graphrag_states[request.repo_id] = state
            print(f"[GraphRAG] Processing complete for {request.repo_id}")
        except Exception as e:
            print(f"[GraphRAG] Error processing {request.repo_id}: {e}")
            import traceback
            traceback.print_exc()
    
    background_tasks.add_task(run_graphrag)

    
    return {
        "status": "processing",
        "message": f"GraphRAG processing started for {request.repo_id}",
        "repo_id": request.repo_id
    }


@app.get("/api/graphrag/{repo_id}/status")
async def graphrag_status(repo_id: str):
    """Get GraphRAG processing status for a repository."""
    manager.get_sandbox(repo_id)  # Validate repo exists
    
    if repo_id in manager.graphrag_states:
        state = manager.graphrag_states[repo_id]
        return {
            "status": "complete",
            "repo_id": repo_id,
            "stats": {
                "total_nodes": state.total_nodes,
                "total_edges": state.total_edges,
                "total_communities": state.total_communities,
                "community_levels": state.communities.levels if state.communities else 0,
                "summaries_generated": len(state.summaries),
                "processing_time_sec": state.processing_time_sec
            }
        }
    elif repo_id in manager.graphrag_pipelines:
        return {
            "status": "processing",
            "repo_id": repo_id,
            "message": "GraphRAG pipeline is running"
        }
    else:
        # Also check sandbox's graphrag_state
        sandbox = manager.get_sandbox(repo_id)
        if sandbox.graphrag_state:
            return sandbox.get_graphrag_status()
        return {
            "status": "not_started",
            "repo_id": repo_id,
            "message": "GraphRAG processing not started. Use POST /api/graphrag/process"
        }


@app.post("/api/graphrag/search")
async def graphrag_search(request: GraphRAGSearchRequest):
    """
    Search using GraphRAG (global, local, or hybrid mode).
    
    - global: Map-reduce over community summaries for holistic answers
    - local: Entity-focused search with graph expansion
    - hybrid: Combines global and local results
    - auto: Automatically selects based on query type
    """
    sandbox = manager.get_sandbox(request.repo_id) if request.repo_id else None
    
    # Find appropriate pipeline - check both manager and sandbox
    if request.repo_id:
        # Check sandbox first
        if sandbox and sandbox.graphrag_state:
            try:
                result = await sandbox.graphrag_search(
                    query=request.query,
                    mode=request.mode
                )
                
                return {
                    "query": request.query,
                    "mode": result.get("mode", request.mode),
                    "answer": result.get("answer", ""),
                    "sources": result.get("sources", []) if request.include_sources else [],
                    "metadata": result.get("metadata", {})
                }
            except Exception as e:
                raise HTTPException(500, f"GraphRAG search failed: {str(e)}")
        
        # Fall back to manager state
        if request.repo_id not in manager.graphrag_states:
            raise HTTPException(400, f"GraphRAG not processed for {request.repo_id}. Run POST /api/graphrag/process first")
        pipeline = manager.graphrag_pipelines.get(request.repo_id)
    else:
        # Use first available
        if not manager.graphrag_states:
            raise HTTPException(400, "No GraphRAG-processed repositories available")
        request.repo_id = next(iter(manager.graphrag_states.keys()))
        pipeline = manager.graphrag_pipelines.get(request.repo_id)
    
    if not pipeline:
        raise HTTPException(400, "GraphRAG pipeline not available")
    
    # Map mode string to enum
    mode_map = {
        "global": GraphRAGSearchMode.GLOBAL,
        "local": GraphRAGSearchMode.LOCAL,
        "hybrid": GraphRAGSearchMode.HYBRID,
        "auto": GraphRAGSearchMode.AUTO
    }
    mode = mode_map.get(request.mode, GraphRAGSearchMode.AUTO)
    
    try:
        result = await pipeline.search(
            query=request.query,
            repo_id=request.repo_id,
            mode=mode
        )
        
        return {
            "query": request.query,
            "mode": result.get("mode", request.mode),
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []) if request.include_sources else [],
            "metadata": result.get("metadata", {})
        }
    except Exception as e:
        raise HTTPException(500, f"GraphRAG search failed: {str(e)}")


@app.get("/api/graphrag/{repo_id}/communities")
async def graphrag_communities(repo_id: str, level: int = 0):
    """Get all communities at a specific level."""
    sandbox = manager.get_sandbox(repo_id)  # Validate
    
    # Check sandbox's graphrag_state first
    if sandbox.graphrag_state:
        communities = sandbox.get_communities(level)
        return {
            "repo_id": repo_id,
            "level": level,
            "total_levels": sandbox.graphrag_state.communities.levels if sandbox.graphrag_state.communities else 0,
            "communities": communities
        }
    
    # Fall back to manager state
    if repo_id not in manager.graphrag_states:
        raise HTTPException(400, f"GraphRAG not processed for {repo_id}")
    
    state = manager.graphrag_states[repo_id]
    if not state.communities:
        return {"communities": [], "level": level}
    
    communities = state.communities.get_communities_at_level(level)
    
    return {
        "repo_id": repo_id,
        "level": level,
        "total_levels": state.communities.levels,
        "communities": [
            {
                "id": c.id,
                "title": state.summaries.get(c.id, CommunitySummary(
                    community_id=c.id, level=level, title=f"Community {c.id[:15]}",
                    summary="", key_findings=[], key_entities=[], key_relationships=[], report=""
                )).title,
                "summary": state.summaries.get(c.id, CommunitySummary(
                    community_id=c.id, level=level, title="",
                    summary="No summary available", key_findings=[], key_entities=[], key_relationships=[], report=""
                )).summary,
                "node_count": c.node_count,
                "key_entities": state.summaries[c.id].key_entities if c.id in state.summaries else c.key_entities[:5]
            }
            for c in communities
        ]
    }


@app.get("/api/graphrag/{repo_id}/community/{community_id}")
async def graphrag_community_detail(repo_id: str, community_id: str):
    """Get detailed information about a specific community."""
    sandbox = manager.get_sandbox(repo_id)  # Validate
    
    # Check sandbox's graphrag_state first
    if sandbox.graphrag_state:
        detail = sandbox.get_community_detail(community_id)
        if detail:
            return detail
        raise HTTPException(404, f"Community {community_id} not found")
    
    # Fall back to manager state
    if repo_id not in manager.graphrag_states:
        raise HTTPException(400, f"GraphRAG not processed for {repo_id}")
    
    state = manager.graphrag_states[repo_id]
    
    if community_id not in state.communities.communities:
        raise HTTPException(404, f"Community {community_id} not found")
    
    community = state.communities.communities[community_id]
    summary = state.summaries.get(community_id)
    
    return {
        "community_id": community_id,
        "level": community.level,
        "node_count": community.node_count,
        "node_ids": community.node_ids[:50],  # Limit for response size
        "parent_id": community.parent_id,
        "child_ids": community.child_ids,
        "summary": {
            "title": summary.title if summary else "Untitled",
            "summary": summary.summary if summary else "",
            "key_findings": summary.key_findings if summary else [],
            "key_entities": summary.key_entities if summary else [],
            "key_relationships": summary.key_relationships if summary else [],
            "report": summary.report if summary else ""
        } if summary else None
    }


@app.get("/api/graphrag/{repo_id}/stats")
async def graphrag_stats(repo_id: str):
    """Get GraphRAG statistics for a repository."""
    sandbox = manager.get_sandbox(repo_id)  # Validate
    
    # Check sandbox's graphrag state first
    if sandbox.graphrag_state:
        return sandbox.get_graphrag_stats()
    
    # Fall back to pipeline stats
    pipeline = manager.graphrag_pipelines.get(repo_id)
    if pipeline:
        return pipeline.get_stats(repo_id)
    
    # Fall back to manager state
    if repo_id in manager.graphrag_states:
        state = manager.graphrag_states[repo_id]
        return {
            "repo_id": repo_id,
            "total_nodes": state.total_nodes,
            "total_edges": state.total_edges,
            "total_communities": state.total_communities,
            "community_levels": state.communities.levels if state.communities else 0,
            "summaries_generated": len(state.summaries),
            "processing_time_sec": state.processing_time_sec
        }
    
    return {"repo_id": repo_id, "status": "not_processed"}


# ============ Symbol Operations API (Serena Feature Gaps) ============

class SymbolSearchRequest(BaseModel):
    """Request model for symbol search."""
    name: str = Field(..., description="Symbol name to search for")
    file_path: Optional[str] = Field(None, description="Restrict to specific file")
    symbol_type: Optional[str] = Field(None, description="Filter by type (function, class, etc)")
    scope: str = Field("workspace", description="Search scope: file, directory, workspace")
    fuzzy: bool = Field(False, description="Enable fuzzy matching")
    limit: int = Field(50, ge=1, le=200, description="Maximum results")


class InsertCodeRequest(BaseModel):
    """Request model for inserting code after a symbol."""
    symbol_id: str = Field(..., description="Symbol ID (format: file:line:name)")
    code: str = Field(..., description="Code to insert")
    preserve_indentation: bool = Field(True, description="Match symbol indentation")
    apply: bool = Field(False, description="Apply changes (otherwise preview only)")


class ReplaceSymbolRequest(BaseModel):
    """Request model for replacing a symbol."""
    symbol_id: str = Field(..., description="Symbol ID (format: file:line:name)")
    new_code: str = Field(..., description="New implementation code")
    preserve_docstring: bool = Field(False, description="Keep existing docstring")
    apply: bool = Field(False, description="Apply changes (otherwise preview only)")


class FindReferencesRequest(BaseModel):
    """Request model for finding symbol references."""
    symbol_id: str = Field(..., description="Symbol ID (format: file:line:name)")
    include_imports: bool = Field(True, description="Include import statements")
    include_calls: bool = Field(True, description="Include function calls")
    include_inheritance: bool = Field(True, description="Include inheritance relationships")


# Symbol operator instances per repo
_symbol_operators: Dict[str, SymbolOperator] = {}


async def get_symbol_operator(repo_id: str) -> SymbolOperator:
    """Get or create a SymbolOperator for a repository."""
    if repo_id not in _symbol_operators:
        sandbox = manager.get_sandbox(repo_id)
        operator = SymbolOperator(workspace_path=sandbox.workspace_path)
        await operator.initialize(sandbox.workspace_path)
        _symbol_operators[repo_id] = operator
    return _symbol_operators[repo_id]


@app.post("/api/symbols/{repo_id}/find")
async def find_symbol(repo_id: str, request: SymbolSearchRequest):

    operator = await get_symbol_operator(repo_id)
    
    # Convert string symbol type to enum
    symbol_type = None
    if request.symbol_type:
        try:
            symbol_type = SymbolType(request.symbol_type.lower())
        except ValueError:
            pass
    
    # Convert scope string to enum
    scope_map = {
        "file": SymbolSearchScope.FILE,
        "directory": SymbolSearchScope.DIRECTORY,
        "workspace": SymbolSearchScope.WORKSPACE
    }
    scope = scope_map.get(request.scope, SymbolSearchScope.WORKSPACE)
    
    matches = await operator.find_symbol(
        name=request.name,
        file_path=request.file_path,
        symbol_type=symbol_type,
        scope=scope,
        fuzzy=request.fuzzy,
        limit=request.limit
    )
    
    return {
        "query": request.name,
        "count": len(matches),
        "matches": [m.to_dict() for m in matches]
    }


@app.post("/api/symbols/{repo_id}/insert")
async def insert_after_symbol(repo_id: str, request: InsertCodeRequest):
    """
    Insert code after a symbol.
    
    Addresses Serena Feature gap: Code insertion capability.
    """
    operator = await get_symbol_operator(repo_id)
    
    edit = await operator.insert_after_symbol(
        symbol_id=request.symbol_id,
        code=request.code,
        preserve_indentation=request.preserve_indentation
    )
    
    if not edit:
        raise HTTPException(404, f"Symbol not found: {request.symbol_id}")
    
    result = {
        "symbol_id": request.symbol_id,
        "edit": edit.to_dict(),
        "applied": False
    }
    
    if request.apply:
        success = await operator.apply_edit(edit)
        if not success:
            raise HTTPException(500, "Failed to apply edit")
        result["applied"] = True
        
        # Invalidate operator cache to reflect changes
        if repo_id in _symbol_operators:
            _symbol_operators[repo_id].clear_cache()
    
    return result


@app.post("/api/symbols/{repo_id}/replace")
async def replace_symbol(repo_id: str, request: ReplaceSymbolRequest):
    """
    Replace a symbol's implementation.
    
    Addresses Serena Feature gap: Symbol replacement capability.
    """
    operator = await get_symbol_operator(repo_id)
    
    edit = await operator.replace_symbol(
        symbol_id=request.symbol_id,
        new_code=request.new_code,
        preserve_docstring=request.preserve_docstring
    )
    
    if not edit:
        raise HTTPException(404, f"Symbol not found: {request.symbol_id}")
    
    result = {
        "symbol_id": request.symbol_id,
        "edit": edit.to_dict(),
        "applied": False
    }
    
    if request.apply:
        success = await operator.apply_replacement(edit)
        if not success:
            raise HTTPException(500, "Failed to apply replacement")
        result["applied"] = True
        
        # Invalidate operator cache
        if repo_id in _symbol_operators:
            _symbol_operators[repo_id].clear_cache()
    
    return result


@app.post("/api/symbols/{repo_id}/references")
async def find_referencing_symbols(repo_id: str, request: FindReferencesRequest):

    operator = await get_symbol_operator(repo_id)
    
    references = await operator.find_referencing_symbols(
        symbol_id=request.symbol_id,
        include_imports=request.include_imports,
        include_calls=request.include_calls,
        include_inheritance=request.include_inheritance
    )
    
    return {
        "symbol_id": request.symbol_id,
        "count": len(references),
        "references": [
            {
                "reference_type": ref.reference_type,
                "file_path": ref.file_path,
                "line": ref.line,
                "context": ref.context
            }
            for ref in references
        ]
    }


@app.get("/api/symbols/{repo_id}/stats")
async def symbol_operator_stats(repo_id: str):
    """Get symbol index statistics for a repository."""
    operator = await get_symbol_operator(repo_id)
    
    return {
        "repo_id": repo_id,
        "indexed_files": operator.get_indexed_files_count(),
        "total_symbols": operator.get_symbol_count()
    }


@app.delete("/api/symbols/{repo_id}/cache")
async def clear_symbol_cache(repo_id: str):
    """Clear the symbol operator cache for a repository."""
    if repo_id in _symbol_operators:
        _symbol_operators[repo_id].clear_cache()
        del _symbol_operators[repo_id]
        return {"status": "cleared", "repo_id": repo_id}
    
    return {"status": "not_found", "repo_id": repo_id}


# Mount static files
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ============ CLI Entry ============

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
