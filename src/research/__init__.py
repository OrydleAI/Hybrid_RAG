"""
Web Research Module for Hybrid RAG System.
Augments local code search with web documentation and Stack Overflow.
"""

from src.research.web_search import WebResearchAgent, WebSearchResult, SearchProvider

__all__ = ["WebResearchAgent", "WebSearchResult", "SearchProvider"]
