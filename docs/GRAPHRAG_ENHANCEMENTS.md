# GraphRAG Enhancement - Phase 1 Complete

## Overview

Phase 1 of the GraphRAG Enhancement has been implemented, providing comprehensive global/local search functionality and enhanced community detection capabilities.

## Enhanced Components

### 1. Global Search (`src/graph/global_search.py`)

**New Features:**
- **Query Intent Classification**: Automatically detects query intent (OVERVIEW, ARCHITECTURE, SPECIFIC, COMPARISON, LIST)
- **Multiple Search Modes**:
  - `MAP_REDUCE`: Full map-reduce over all communities
  - `TOP_K`: Query only top-k most relevant communities  
  - `HIERARCHICAL`: Start from top-level, drill down for detail
  - `SEMANTIC`: Use vector similarity for community selection
  - `HYBRID`: Combine semantic and structural approaches
- **Workspace-wide Search**: `search_workspace()` method for cross-repository queries
- **Confidence Scoring**: Calculate confidence scores from partial answers
- **Enhanced Configuration**: Semantic threshold, repo filtering, streaming support

**Key Classes:**
- `GlobalSearch`: Main search engine class
- `GlobalSearchConfig`: Configuration dataclass with new options
- `GlobalSearchMode`: Enum with 5 search modes
- `QueryIntent`: Enum for query classification
- `GlobalSearchResult`: Result with confidence scores and metadata

### 2. Local Search (`src/graph/local_search.py`)

**New Features:**
- **Multiple Traversal Strategies**:
  - `BFS`: Breadth-first expansion (closer neighbors first)
  - `DFS`: Depth-first expansion (full paths first)
  - `RELEVANCE`: Relevance-weighted traversal
  - `HYBRID`: Mix of BFS and relevance
- **Explicit Entity Extraction**: Extract named entities from queries using LLM
- **Enhanced Entity Matching**: Match explicitly named entities in the graph
- **Metadata Enrichment**: Enrich entities with file context
- **Confidence Calculation**: Multi-factor confidence scoring
- **Cross-repository Support**: Search across multiple repositories

**Key Classes:**
- `LocalSearch`: Enhanced search engine class
- `LocalSearchConfig`: Extended configuration
- `LocalSearchMode`: Search modes (ENTITY_FOCUSED, RELATIONSHIP_FOCUSED, MIXED, DEEP, BREADTH)
- `TraversalStrategy`: Graph traversal strategies
- `LocalSearchEntity`: Entity with rank, confidence, and code snippet
- `LocalSearchResult`: Result with traversal stats and confidence

### 3. Community Detection (`src/graph/community.py`)

**New Features:**
- **Quality Metrics**:
  - `calculate_modularity()`: Overall partition quality
  - `calculate_conductance()`: Community separation
  - `calculate_all_quality_metrics()`: Comprehensive metrics
- **Incremental Updates**: `IncrementalCommunityUpdater` for efficient updates
- **Enhanced Community Structure**:
  - `get_community_members()`: Get all nodes including nested
  - `get_community_path()`: Path from leaf to root
  - `iter_communities()`: Iterator with level filtering
  - `to_dict()`: API-friendly serialization
- **Multiple Algorithms**: Support for Leiden, Louvain, Label Propagation

**Key Classes:**
- `Community`: Enhanced with quality metrics (modularity, conductance)
- `CommunityStructure`: Enhanced with overall metrics and iterators
- `LeidenCommunityDetector`: Multi-algorithm support
- `ClusteringAlgorithm`: Algorithm selection enum
- `IncrementalCommunityUpdater`: Efficient incremental updates

## API Additions

### GlobalSearch API
```python
# Basic search
result = await global_search.search("What are the main patterns?")

# Workspace-wide search
answer = await global_search.search_workspace(
    query="How does authentication work?",
    search_type="hybrid",
    top_k=10
)

# With custom config
config = GlobalSearchConfig(
    mode=GlobalSearchMode.SEMANTIC,
    use_embeddings=True,
    cross_repo=True
)
result = await global_search.search(query, config)
```

### LocalSearch API
```python
# Entity search
entities = await local_search.search_entities("UserService", top_k=10)

# Full search with traversal strategy
config = LocalSearchConfig(
    mode=LocalSearchMode.DEEP,
    traversal=TraversalStrategy.RELEVANCE,
    expansion_depth=3
)
result = await local_search.search("How does user auth work?", config)
```

### Community Quality Metrics
```python
from src.graph.community import (
    calculate_modularity,
    calculate_conductance,
    calculate_all_quality_metrics
)

# Calculate overall modularity
modularity = calculate_modularity(community_structure, graph_store)

# Calculate individual community conductance
conductance = calculate_conductance(community, graph_store)

# Get all metrics
metrics = calculate_all_quality_metrics(community_structure, graph_store)
# Returns: {modularity, avg_conductance, coverage, avg_density, num_communities}
```

### Incremental Updates
```python
from src.graph.community import IncrementalCommunityUpdater

updater = IncrementalCommunityUpdater(structure, graph_store, detector)
updater.add_node(new_node)
updater.add_edge(source_id, target_id, EdgeType.CALLS)
updated_structure = updater.apply_updates()
```

## Test Results

- **160 tests passing** (up from 159)
- All GraphRAG tests passing
- All enhanced components tested

## Exports

All new components are exported from `src/graph/__init__.py`:

```python
from src.graph import (
    # Global Search
    GlobalSearch, GlobalSearchConfig, GlobalSearchMode, 
    GlobalSearchResult, PartialAnswer, QueryIntent, global_search,
    
    # Local Search  
    LocalSearch, LocalSearchConfig, LocalSearchMode,
    LocalSearchResult, LocalSearchEntity, TraversalStrategy, local_search,
    
    # Community Detection
    Community, CommunityStructure, LeidenCommunityDetector,
    ClusteringAlgorithm, IncrementalCommunityUpdater,
    calculate_community_importance, calculate_modularity,
    calculate_conductance, calculate_all_quality_metrics,
)
```

## Architecture

```
Global Search Flow:
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│   Query     │───▶│Intent Classify│───▶│ Mode Select  │
└─────────────┘    └──────────────┘    └──────────────┘
                                              │
                   ┌──────────────────────────┼──────────────────────────┐
                   ▼                          ▼                          ▼
            ┌──────────┐              ┌──────────┐              ┌──────────┐
            │MAP_REDUCE│              │ SEMANTIC │              │HIERARCHIC│
            └──────────┘              └──────────┘              └──────────┘
                   │                          │                          │
                   └──────────────────────────┼──────────────────────────┘
                                              ▼
                                    ┌─────────────────┐
                                    │ Reduce & Score  │
                                    └─────────────────┘

Local Search Flow:
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│   Query     │───▶│Entity Extract│───▶│ Vector Search│
└─────────────┘    └──────────────┘    └──────────────┘
                                              │
                                              ▼
                                    ┌─────────────────┐
                                    │ Graph Expansion │
                                    │(BFS/DFS/Relevance)│
                                    └─────────────────┘
                                              │
                   ┌──────────────────────────┼──────────────────────────┐
                   ▼                          ▼                          ▼
            ┌──────────┐              ┌──────────┐              ┌──────────┐
            │Text Match│              │Community │              │ Metadata │
            │  Boost   │              │ Context  │              │  Enrich  │
            └──────────┘              └──────────┘              └──────────┘
                   │                          │                          │
                   └──────────────────────────┼──────────────────────────┘
                                              ▼
                                    ┌─────────────────┐
                                    │Rank & Synthesize│
                                    └─────────────────┘
```

## Next Steps (Phase 2)

1. **LSP Integration**: Connect GraphRAG with Language Server Protocol
2. **Streaming Responses**: Implement async streaming for large results
3. **Caching Layer**: Add caching for expensive computations
4. **Multi-modal Search**: Support for code + documentation search
5. **Evaluation Framework**: Add benchmarks and quality metrics
