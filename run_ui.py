"""
Start script for the Hybrid RAG UI.
Run with: python run_ui.py

This script:
1. Loads environment variables from .env
2. Validates system configuration
3. Checks available LLM providers and web search
4. Optionally auto-imports workspace projects
5. Launches the FastAPI server
"""
import os
import sys
import asyncio
import webbrowser
from pathlib import Path
from typing import Dict, Any, List, Optional

# Load environment variables first
from dotenv import load_dotenv
load_dotenv()


def check_environment() -> Dict[str, Any]:
    """Check system environment and available features."""
    status = {
        "llm_providers": {},
        "web_search": False,
        "workspaces": [],
        "issues": []
    }
    
    # Check LLM providers
    providers = [
        ("Anthropic/Claude", ["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"]),
        ("OpenAI", ["OPENAI_API_KEY"]),
        ("Google Gemini", ["GOOGLE_API_KEY", "GEMINI_API_KEY"]),
    ]
    
    for name, env_vars in providers:
        configured = any(os.environ.get(var) for var in env_vars)
        status["llm_providers"][name] = configured
    
    # Check web search
    status["web_search"] = bool(os.environ.get("TAVILY_API_KEY"))
    
    # Check for workspaces
    workspaces_dir = Path(__file__).parent / "workspaces"
    if workspaces_dir.exists():
        for item in workspaces_dir.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                status["workspaces"].append({
                    "name": item.name,
                    "path": str(item.absolute())
                })
    
    # Collect issues
    if not any(status["llm_providers"].values()):
        status["issues"].append("No LLM provider configured. Set GOOGLE_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY")
    
    return status


def print_banner(status: Dict[str, Any]):
    """Print startup banner with system status."""
    print()
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 15 + "🧠 HYBRID RAG SYSTEM" + " " * 23 + "║")
    print("║" + " " * 9 + "Multi-Repo Code Intelligence Platform" + " " * 12 + "║")
    print("╠" + "═" * 58 + "╣")
    
    # LLM Status
    print("║  LLM Providers:" + " " * 42 + "║")
    for provider, configured in status["llm_providers"].items():
        icon = "✅" if configured else "⬜"
        padding = " " * (44 - len(provider))
        print(f"║    {icon} {provider}{padding}║")
    
    # Web Search
    web_icon = "✅" if status["web_search"] else "⬜"
    print(f"║    {web_icon} Web Search (Tavily)" + " " * 30 + "║")
    
    # Workspaces
    print("╠" + "═" * 58 + "╣")
    print("║  Available Workspaces:" + " " * 35 + "║")
    if status["workspaces"]:
        for ws in status["workspaces"][:5]:  # Show first 5
            name = ws["name"][:40]
            padding = " " * (44 - len(name))
            print(f"║    📁 {name}{padding}║")
        if len(status["workspaces"]) > 5:
            print(f"║    ... and {len(status['workspaces']) - 5} more" + " " * 35 + "║")
    else:
        print("║    No workspaces found in ./workspaces" + " " * 14 + "║")
    
    # Issues
    if status["issues"]:
        print("╠" + "═" * 58 + "╣")
        print("║  ⚠️  Configuration Notes:" + " " * 32 + "║")
        for issue in status["issues"]:
            # Wrap long issues
            words = issue.split()
            line = ""
            for word in words:
                if len(line) + len(word) + 1 <= 50:
                    line += (" " + word if line else word)
                else:
                    padding = " " * (54 - len(line))
                    print(f"║    {line}{padding}║")
                    line = word
            if line:
                padding = " " * (54 - len(line))
                print(f"║    {line}{padding}║")
    
    print("╠" + "═" * 58 + "╣")
    print("║" + " " * 58 + "║")
    print("║  🌐 Starting server at: http://localhost:8000" + " " * 12 + "║")
    print("║  📖 API Docs at: http://localhost:8000/docs" + " " * 14 + "║")
    print("║" + " " * 58 + "║")
    print("║  Press Ctrl+C to stop the server" + " " * 24 + "║")
    print("╚" + "═" * 58 + "╝")
    print()


def open_browser(url: str, delay: float = 1.5):
    """Open browser after a short delay to let server start."""
    import threading
    import time
    
    def _open():
        time.sleep(delay)
        webbrowser.open(url)
    
    threading.Thread(target=_open, daemon=True).start()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Hybrid RAG System UI")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", default=True, help="Enable auto-reload")
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open browser")
    parser.add_argument("--no-banner", action="store_true", help="Skip startup banner")
    args = parser.parse_args()
    
    # Check environment
    status = check_environment()
    
    # Print banner
    if not args.no_banner:
        print_banner(status)
    
    # Auto-open browser
    if not args.no_browser:
        open_browser(f"http://localhost:{args.port}")
    
    # Start server
    import uvicorn
    
    # Exclude workspaces folder from file watcher to prevent reloads during repo operations
    reload_excludes = ["workspaces/*", "workspaces/**/*", "*.pyc", "__pycache__/*"]
    
    uvicorn.run(
        "api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        reload_excludes=reload_excludes if args.reload else None,
        log_level="info"
    )
