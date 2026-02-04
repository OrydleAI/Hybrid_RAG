"""
Tests for Microsoft GraphRAG-style components.

Tests cover:
- Entity extraction
- Community detection
- Community summarization
- Global search
- Local search
- Pipeline integration
"""
import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from typing import List, Dict, Any

from src.graph.schema import GraphNode, GraphEdge, NodeType, EdgeType
from src.graph.store import InMemoryGraphStore
from src.graph.extraction import (
    EntityExtractor, EntityType, RelationType,
    ExtractedEntity, ExtractedRelationship,
    ExtractionResult, convert_to_graph_nodes, convert_to_graph_edges
)
from src.graph.community import (
    Community, CommunityStructure, LeidenCommunityDetector,
    calculate_community_importance
)
from src.graph.summarization import CommunitySummary, CommunitySummarizer
from src.graph.global_search import (
    GlobalSearch, GlobalSearchConfig, GlobalSearchMode, GlobalSearchResult
)
from src.graph.local_search import LocalSearch, LocalSearchConfig, LocalSearchResult
from src.graph.graphrag import (
    GraphRAGPipeline, GraphRAGConfig, GraphRAGState, SearchMode
)


# ============== Fixtures ==============

@pytest.fixture
def mock_llm_client():
    """Create a mock LLM client."""
    client = Mock()
    client.generate = AsyncMock(return_value='{"entities": [], "relationships": [], "claims": []}')
    return client


@pytest.fixture
def sample_graph_store():
    """Create a sample graph store with test data."""
    store = InMemoryGraphStore()
    
    # Add repository node
    repo_node = GraphNode(
        id="repo:test_repo",
        type=NodeType.REPOSITORY,
        name="test_repo",
        repo="test_repo",
        tier=1
    )
    store.add_node(repo_node)
    
    # Add file nodes
    files = ["src/main.py", "src/utils.py", "src/models.py"]
    for f in files:
        file_node = GraphNode(
            id=f"test_repo:{f}:file",
            type=NodeType.FILE,
            name=f,
            file=f,
            repo="test_repo",
            tier=2
        )
        store.add_node(file_node)
        
        # CONTAINS edge from repo to file
        edge = GraphEdge(
            id=GraphEdge.create_id("repo:test_repo", file_node.id, EdgeType.CONTAINS),
            source="repo:test_repo",
            target=file_node.id,
            type=EdgeType.CONTAINS
        )
        store.add_edge(edge)
    
    # Add function nodes
    functions = [
        ("main", "src/main.py", "Entry point function"),
        ("process_data", "src/main.py", "Processes input data"),
        ("helper_func", "src/utils.py", "Helper utility function"),
        ("validate", "src/utils.py", "Validates input"),
        ("User", "src/models.py", "User model class"),
        ("Order", "src/models.py", "Order model class"),
    ]
    
    for name, file, doc in functions:
        func_node = GraphNode(
            id=f"test_repo:{file}:{name}",
            type=NodeType.FUNCTION if name[0].islower() else NodeType.CLASS,
            name=name,
            file=file,
            repo="test_repo",
            tier=3,
            docstring=doc
        )
        store.add_node(func_node)
        
        # CONTAINS edge from file to function
        file_id = f"test_repo:{file}:file"
        edge = GraphEdge(
            id=GraphEdge.create_id(file_id, func_node.id, EdgeType.CONTAINS),
            source=file_id,
            target=func_node.id,
            type=EdgeType.CONTAINS
        )
        store.add_edge(edge)
    
    # Add some CALLS relationships
    calls = [
        ("test_repo:src/main.py:main", "test_repo:src/main.py:process_data"),
        ("test_repo:src/main.py:process_data", "test_repo:src/utils.py:helper_func"),
        ("test_repo:src/main.py:process_data", "test_repo:src/utils.py:validate"),
    ]
    
    for source, target in calls:
        edge = GraphEdge(
            id=GraphEdge.create_id(source, target, EdgeType.CALLS),
            source=source,
            target=target,
            type=EdgeType.CALLS
        )
        store.add_edge(edge)
    
    return store


@pytest.fixture
def sample_community_structure():
    """Create a sample community structure."""
    communities = {
        "community:0:abc123": Community(
            id="community:0:abc123",
            level=0,
            node_ids=["test_repo:src/main.py:main", "test_repo:src/main.py:process_data"],
            node_count=2,
            title="Main Processing Community"
        ),
        "community:0:def456": Community(
            id="community:0:def456",
            level=0,
            node_ids=["test_repo:src/utils.py:helper_func", "test_repo:src/utils.py:validate"],
            node_count=2,
            title="Utility Functions Community"
        ),
        "community:0:ghi789": Community(
            id="community:0:ghi789",
            level=0,
            node_ids=["test_repo:src/models.py:User", "test_repo:src/models.py:Order"],
            node_count=2,
            title="Data Models Community"
        ),
    }
    
    node_to_community = {
        "test_repo:src/main.py:main": "community:0:abc123",
        "test_repo:src/main.py:process_data": "community:0:abc123",
        "test_repo:src/utils.py:helper_func": "community:0:def456",
        "test_repo:src/utils.py:validate": "community:0:def456",
        "test_repo:src/models.py:User": "community:0:ghi789",
        "test_repo:src/models.py:Order": "community:0:ghi789",
    }
    
    return CommunityStructure(
        communities=communities,
        node_to_community=node_to_community,
        levels=1
    )


@pytest.fixture
def sample_summaries():
    """Create sample community summaries."""
    return {
        "community:0:abc123": CommunitySummary(
            community_id="community:0:abc123",
            level=0,
            title="Main Processing Community",
            summary="This community handles the main application logic and data processing.",
            key_findings=["Entry point for application", "Orchestrates data flow"],
            key_entities=["main", "process_data"],
            key_relationships=["main calls process_data"],
            report="Detailed report..."
        ),
        "community:0:def456": CommunitySummary(
            community_id="community:0:def456",
            level=0,
            title="Utility Functions Community",
            summary="This community provides helper utilities and validation functions.",
            key_findings=["Reusable utilities", "Input validation"],
            key_entities=["helper_func", "validate"],
            key_relationships=["validate is called by main"],
            report="Detailed report..."
        ),
        "community:0:ghi789": CommunitySummary(
            community_id="community:0:ghi789",
            level=0,
            title="Data Models Community",
            summary="This community defines the core data models for the application.",
            key_findings=["User management", "Order handling"],
            key_entities=["User", "Order"],
            key_relationships=["Order references User"],
            report="Detailed report..."
        ),
    }


# ============== Entity Extraction Tests ==============

class TestEntityExtraction:
    """Tests for LLM-based entity extraction."""
    
    @pytest.mark.asyncio
    async def test_extraction_basic(self, mock_llm_client):
        """Test basic entity extraction."""
        mock_llm_client.generate = AsyncMock(return_value='''
        {
            "entities": [
                {"name": "UserService", "type": "class", "description": "Handles user operations"}
            ],
            "relationships": [
                {"source": "UserService", "target": "Database", "type": "uses", "description": "Uses database"}
            ],
            "claims": []
        }
        ''')
        
        extractor = EntityExtractor(mock_llm_client)
        
        result = await extractor.extract_from_chunk(
            code="class UserService:\n    pass",
            file_path="src/services.py",
            language="python",
            chunk_id="chunk_1"
        )
        
        assert result.file == "src/services.py"
        assert len(result.entities) == 1
        assert result.entities[0].name == "UserService"
        assert result.entities[0].type == EntityType.CLASS
    
    @pytest.mark.asyncio
    async def test_extraction_multiple_chunks(self, mock_llm_client):
        """Test extraction from multiple chunks."""
        mock_llm_client.generate = AsyncMock(return_value='{"entities": [{"name": "TestEntity", "type": "function", "description": "Test"}], "relationships": [], "claims": []}')
        
        extractor = EntityExtractor(mock_llm_client)
        
        chunks = [
            {"id": "1", "code": "def func1(): pass", "file": "a.py", "language": "python"},
            {"id": "2", "code": "def func2(): pass", "file": "b.py", "language": "python"},
        ]
        
        results = await extractor.extract_from_chunks(chunks)
        
        assert len(results) == 2
        assert all(r.file in ["a.py", "b.py"] for r in results)
    
    def test_merge_results(self, mock_llm_client):
        """Test merging extraction results."""
        extractor = EntityExtractor(mock_llm_client)
        
        results = [
            ExtractionResult(
                entities=[
                    ExtractedEntity(name="Entity1", type=EntityType.CLASS, description=""),
                    ExtractedEntity(name="Entity2", type=EntityType.FUNCTION, description=""),
                ],
                relationships=[
                    ExtractedRelationship(source="Entity1", target="Entity2", type=RelationType.CALLS, description="")
                ],
                claims=[],
                chunk_id="1",
                file="a.py"
            ),
            ExtractionResult(
                entities=[
                    ExtractedEntity(name="Entity1", type=EntityType.CLASS, description=""),  # Duplicate
                    ExtractedEntity(name="Entity3", type=EntityType.CLASS, description=""),
                ],
                relationships=[],
                claims=[],
                chunk_id="2",
                file="b.py"
            ),
        ]
        
        entities, relationships, claims = extractor.merge_extraction_results(results)
        
        # Should deduplicate Entity1
        assert len(entities) == 3
        assert len(relationships) == 1
    
    def test_convert_to_graph_nodes(self):
        """Test converting entities to graph nodes."""
        entities = [
            ExtractedEntity(
                name="TestClass",
                type=EntityType.CLASS,
                description="A test class",
                source_file="test.py"
            )
        ]
        
        nodes = convert_to_graph_nodes(entities, "repo_1")
        
        assert len(nodes) == 1
        assert nodes[0].name == "TestClass"
        assert nodes[0].type == NodeType.CLASS
        assert "llm_extracted" in nodes[0].tags


# ============== Community Detection Tests ==============

class TestCommunityDetection:
    """Tests for community detection."""
    
    def test_leiden_detector_basic(self, sample_graph_store):
        """Test basic Leiden community detection."""
        detector = LeidenCommunityDetector(
            resolution=1.0,
            max_levels=2,
            min_community_size=1
        )
        
        structure = detector.detect_communities(sample_graph_store, "test_repo")
        
        assert structure is not None
        assert structure.levels >= 1
        assert len(structure.communities) > 0
    
    def test_community_importance_calculation(self, sample_graph_store, sample_community_structure):
        """Test community importance calculation."""
        community = sample_community_structure.communities["community:0:abc123"]
        
        importance = calculate_community_importance(community, sample_graph_store)
        
        assert importance >= 0
    
    def test_get_communities_at_level(self, sample_community_structure):
        """Test getting communities at specific level."""
        level_0 = sample_community_structure.get_communities_at_level(0)
        
        assert len(level_0) == 3
        assert all(c.level == 0 for c in level_0)
    
    def test_get_node_community(self, sample_community_structure):
        """Test getting community for a node."""
        comm_id = sample_community_structure.get_node_community("test_repo:src/main.py:main", 0)
        
        assert comm_id == "community:0:abc123"


# ============== Community Summarization Tests ==============

class TestCommunitySummarization:
    """Tests for community summarization."""
    
    @pytest.mark.asyncio
    async def test_summarizer_basic(self, mock_llm_client, sample_graph_store, sample_community_structure):
        """Test basic community summarization."""
        mock_llm_client.generate = AsyncMock(return_value='''
        {
            "title": "Test Community",
            "summary": "This is a test community summary.",
            "key_findings": ["Finding 1", "Finding 2"],
            "key_entities": ["Entity1", "Entity2"],
            "key_relationships": ["Entity1 -> Entity2"]
        }
        ''')
        
        summarizer = CommunitySummarizer(mock_llm_client, sample_graph_store)
        
        summaries = await summarizer.summarize_community_structure(
            sample_community_structure,
            generate_reports=False
        )
        
        assert len(summaries) > 0
        for summary in summaries.values():
            assert summary.title
            assert summary.community_id


# ============== Global Search Tests ==============

class TestGlobalSearch:
    """Tests for global search."""
    
    @pytest.mark.asyncio
    async def test_global_search_map_reduce(
        self, mock_llm_client, sample_graph_store, 
        sample_community_structure, sample_summaries
    ):
        """Test map-reduce global search."""
        # Need extra responses for intent classification and relevance scoring
        mock_llm_client.generate = AsyncMock(side_effect=[
            "ARCHITECTURE",  # Intent classification
            "8",  # Relevance score 1
            "6",  # Relevance score 2
            "4",  # Relevance score 3
            "This community handles main processing. Relevance: high.",
            "This community provides utilities. Relevance: medium.",
            "This community defines data models. Relevance: low.",
            "Final synthesized answer combining all community insights."
        ])
        
        searcher = GlobalSearch(
            llm_client=mock_llm_client,
            graph_store=sample_graph_store,
            community_structure=sample_community_structure,
            community_summaries=sample_summaries
        )
        
        result = await searcher.search(
            "What are the main architectural patterns?",
            config=GlobalSearchConfig(mode=GlobalSearchMode.MAP_REDUCE, community_level=0)
        )
        
        assert result.query == "What are the main architectural patterns?"
        assert result.answer
        assert result.communities_queried > 0


# ============== Local Search Tests ==============

class TestLocalSearch:
    """Tests for local search."""
    
    @pytest.mark.asyncio
    async def test_local_search_basic(
        self, mock_llm_client, sample_graph_store,
        sample_community_structure, sample_summaries
    ):
        """Test basic local search."""
        # Mock vector store and embedding generator
        mock_vector_store = Mock()
        mock_vector_store.search = AsyncMock(return_value=[])
        
        mock_embedding_gen = Mock()
        mock_embedding_gen.embed_single = AsyncMock(return_value=Mock(embedding=[0.1]*384, error=None))
        
        mock_llm_client.generate = AsyncMock(return_value="Answer based on context.")
        
        searcher = LocalSearch(
            vector_store=mock_vector_store,
            graph_store=sample_graph_store,
            embedding_generator=mock_embedding_gen,
            community_structure=sample_community_structure,
            community_summaries=sample_summaries,
            llm_client=mock_llm_client
        )
        
        result = await searcher.search("What does process_data do?")
        
        assert result.query == "What does process_data do?"


# ============== Pipeline Integration Tests ==============

class TestGraphRAGPipeline:
    """Tests for the complete GraphRAG pipeline."""
    
    def test_pipeline_initialization(self, mock_llm_client):
        """Test pipeline initialization."""
        mock_vector_store = Mock()
        mock_embedding_gen = Mock()
        
        pipeline = GraphRAGPipeline(
            llm_client=mock_llm_client,
            graph_store=InMemoryGraphStore(),
            vector_store=mock_vector_store,
            embedding_generator=mock_embedding_gen
        )
        
        assert pipeline.config is not None
        assert pipeline.llm_client == mock_llm_client
    
    def test_search_mode_detection(self, mock_llm_client):
        """Test automatic search mode detection."""
        mock_vector_store = Mock()
        mock_embedding_gen = Mock()
        
        pipeline = GraphRAGPipeline(
            llm_client=mock_llm_client,
            graph_store=InMemoryGraphStore(),
            vector_store=mock_vector_store,
            embedding_generator=mock_embedding_gen
        )
        
        # Global queries
        assert pipeline._detect_search_mode("What is the overall architecture?") == SearchMode.GLOBAL
        assert pipeline._detect_search_mode("Give me an overview of the system") == SearchMode.GLOBAL
        
        # Local queries
        assert pipeline._detect_search_mode("What does the validate function do?") == SearchMode.LOCAL
        assert pipeline._detect_search_mode("Show me the User class") == SearchMode.LOCAL
    
    def test_get_stats_empty(self, mock_llm_client):
        """Test getting stats with no processed repos."""
        mock_vector_store = Mock()
        mock_embedding_gen = Mock()
        
        pipeline = GraphRAGPipeline(
            llm_client=mock_llm_client,
            graph_store=InMemoryGraphStore(),
            vector_store=mock_vector_store,
            embedding_generator=mock_embedding_gen
        )
        
        stats = pipeline.get_stats()
        
        assert stats["repositories_processed"] == 0


# ============== Integration Test ==============

class TestFullIntegration:
    """Full integration tests."""
    
    @pytest.mark.asyncio
    async def test_end_to_end_workflow(self, mock_llm_client, sample_graph_store):
        """Test complete workflow from graph to search."""
        # Setup mocks
        mock_llm_client.generate = AsyncMock(return_value='''
        {
            "title": "Test Community",
            "summary": "Test summary",
            "key_findings": ["Finding"],
            "key_entities": ["main"],
            "key_relationships": []
        }
        ''')
        
        mock_vector_store = Mock()
        mock_vector_store.search = AsyncMock(return_value=[])
        
        mock_embedding_gen = Mock()
        mock_embedding_gen.embed_single = AsyncMock(return_value=Mock(embedding=[0.1]*384, error=None))
        
        # Detect communities
        detector = LeidenCommunityDetector(min_community_size=1)
        community_structure = detector.detect_communities(sample_graph_store, "test_repo")
        
        assert community_structure.levels >= 1
        
        # Generate summaries
        summarizer = CommunitySummarizer(mock_llm_client, sample_graph_store)
        summaries = await summarizer.summarize_community_structure(
            community_structure, generate_reports=False
        )
        
        assert len(summaries) > 0
        
        # Perform local search
        local_searcher = LocalSearch(
            vector_store=mock_vector_store,
            graph_store=sample_graph_store,
            embedding_generator=mock_embedding_gen,
            community_structure=community_structure,
            community_summaries=summaries,
            llm_client=mock_llm_client
        )
        
        local_result = await local_searcher.search("test query", synthesize_answer=False)
        assert local_result.query == "test query"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
