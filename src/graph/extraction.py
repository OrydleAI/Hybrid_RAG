"""
LLM-based Entity and Relationship Extraction for Microsoft GraphRAG-style processing.

This module implements intelligent entity extraction using LLMs to identify:
- Semantic entities (concepts, patterns, algorithms)
- Relationships between entities (uses, depends_on, similar_to, etc.)
- Claims and assertions from code documentation

Unlike pure AST-based extraction, this captures semantic meaning and inferred relationships.
"""
import json
import re
import asyncio
from typing import Optional, List, Dict, Any, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum

from src.graph.schema import NodeType, EdgeType, GraphNode, GraphEdge


class EntityType(str, Enum):
    """Extended entity types for LLM extraction."""
    # Code structural (from AST)
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    VARIABLE = "variable"
    MODULE = "module"
    
    # Semantic entities (from LLM)
    CONCEPT = "concept"              # Design patterns, algorithms, paradigms
    TECHNOLOGY = "technology"        # Frameworks, libraries, tools
    DATA_STRUCTURE = "data_structure"
    ALGORITHM = "algorithm"
    PATTERN = "pattern"              # Design patterns
    DOMAIN_CONCEPT = "domain"        # Business/domain concepts
    API = "api"                      # External APIs
    CONFIGURATION = "config"
    

class RelationType(str, Enum):
    """Extended relationship types for LLM extraction."""
    # Structural (from AST)
    CONTAINS = "contains"
    IMPORTS = "imports"
    CALLS = "calls"
    EXTENDS = "extends"
    IMPLEMENTS = "implements"
    
    # Semantic (from LLM)
    USES = "uses"                    # General usage relationship
    DEPENDS_ON = "depends_on"        # Dependency relationship
    SIMILAR_TO = "similar_to"        # Similarity relationship
    RELATED_TO = "related_to"        # General relation
    IMPLEMENTS_PATTERN = "implements_pattern"
    FOLLOWS_CONVENTION = "follows_convention"
    HANDLES = "handles"              # Error/event handling
    TRANSFORMS = "transforms"        # Data transformation
    VALIDATES = "validates"          # Validation relationship


@dataclass
class ExtractedEntity:
    """Entity extracted by LLM."""
    name: str
    type: EntityType
    description: str
    source_file: Optional[str] = None
    source_line: Optional[int] = None
    confidence: float = 0.8
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedRelationship:
    """Relationship extracted by LLM."""
    source: str                      # Source entity name
    target: str                      # Target entity name
    type: RelationType
    description: str
    strength: float = 1.0            # Relationship strength 0-1
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedClaim:
    """Claim/assertion extracted from code documentation."""
    subject: str                     # Entity the claim is about
    claim: str                       # The assertion
    source_file: str
    source_line: int
    confidence: float = 0.8


@dataclass
class ExtractionResult:
    """Result of LLM entity extraction."""
    entities: List[ExtractedEntity]
    relationships: List[ExtractedRelationship]
    claims: List[ExtractedClaim]
    chunk_id: str
    file: str
    error: Optional[str] = None


class EntityExtractor:
    """
    LLM-based entity and relationship extractor.
    
    Uses structured prompts to extract semantic entities and relationships
    from code chunks, going beyond what pure AST analysis can provide.
    """
    
    ENTITY_EXTRACTION_PROMPT = '''Analyze the following code and extract entities and relationships.

CODE:
```{language}
{code}
```

FILE: {file_path}

Extract the following:

1. ENTITIES: Identify key entities including:
   - Code elements (classes, functions, methods)
   - Concepts (design patterns, algorithms, paradigms)
   - Technologies (frameworks, libraries, tools)
   - Domain concepts (business logic, data models)

2. RELATIONSHIPS: Identify relationships between entities:
   - Structural (contains, imports, calls)
   - Semantic (uses, depends_on, implements_pattern, similar_to)

3. CLAIMS: Extract assertions from docstrings/comments about:
   - Performance characteristics
   - Limitations/constraints
   - Best practices/usage patterns

Respond in this exact JSON format:
{{
  "entities": [
    {{"name": "EntityName", "type": "class|function|concept|technology|pattern|domain|api|config", "description": "Brief description"}}
  ],
  "relationships": [
    {{"source": "SourceEntity", "target": "TargetEntity", "type": "uses|depends_on|calls|extends|implements_pattern|related_to", "description": "Why this relationship exists"}}
  ],
  "claims": [
    {{"subject": "EntityName", "claim": "Specific assertion about the entity"}}
  ]
}}

Important:
- Only include entities that are actually present or directly referenced
- Be specific in descriptions
- Include confidence-relevant relationships
- Extract claims only from explicit documentation'''

    def __init__(
        self,
        llm_client: Any,  # LLMClient from src.llm.client
        max_concurrent: int = 3,
        extraction_model: Optional[str] = None
    ):
        """
        Initialize the entity extractor.
        
        Args:
            llm_client: LLM client for making extraction calls
            max_concurrent: Maximum concurrent extraction calls
            extraction_model: Specific model to use for extraction
        """
        self.llm_client = llm_client
        self.max_concurrent = max_concurrent
        self.extraction_model = extraction_model
        self._semaphore = asyncio.Semaphore(max_concurrent)
    
    async def extract_from_chunk(
        self,
        code: str,
        file_path: str,
        language: str,
        chunk_id: str
    ) -> ExtractionResult:
        """
        Extract entities and relationships from a single code chunk.
        
        Args:
            code: Code content
            file_path: Source file path
            language: Programming language
            chunk_id: Unique chunk identifier
            
        Returns:
            ExtractionResult with extracted entities, relationships, claims
        """
        async with self._semaphore:
            try:
                prompt = self.ENTITY_EXTRACTION_PROMPT.format(
                    language=language,
                    code=code,
                    file_path=file_path
                )
                
                response = await self.llm_client.generate(
                    prompt=prompt,
                    max_tokens=1500,
                    temperature=0.1  # Low temperature for structured extraction
                )
                
                return self._parse_extraction_response(
                    response, chunk_id, file_path
                )
                
            except Exception as e:
                return ExtractionResult(
                    entities=[],
                    relationships=[],
                    claims=[],
                    chunk_id=chunk_id,
                    file=file_path,
                    error=str(e)
                )
    
    async def extract_from_chunks(
        self,
        chunks: List[Dict[str, Any]]
    ) -> List[ExtractionResult]:
        """
        Extract entities from multiple chunks in parallel.
        
        Args:
            chunks: List of chunk dicts with keys: code, file, language, id
            
        Returns:
            List of ExtractionResult for each chunk
        """
        tasks = [
            self.extract_from_chunk(
                code=chunk["code"],
                file_path=chunk["file"],
                language=chunk.get("language", "python"),
                chunk_id=chunk["id"]
            )
            for chunk in chunks
        ]
        
        return await asyncio.gather(*tasks)
    
    def _parse_extraction_response(
        self,
        response: str,
        chunk_id: str,
        file_path: str
    ) -> ExtractionResult:
        """Parse LLM response into structured extraction result."""
        try:
            # Find JSON in response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if not json_match:
                raise ValueError("No JSON found in response")
            
            data = json.loads(json_match.group())
            
            # Parse entities
            entities = []
            for e in data.get("entities", []):
                entity_type = self._map_entity_type(e.get("type", "concept"))
                entities.append(ExtractedEntity(
                    name=e["name"],
                    type=entity_type,
                    description=e.get("description", ""),
                    source_file=file_path,
                    metadata={"chunk_id": chunk_id}
                ))
            
            # Parse relationships
            relationships = []
            for r in data.get("relationships", []):
                rel_type = self._map_relation_type(r.get("type", "related_to"))
                relationships.append(ExtractedRelationship(
                    source=r["source"],
                    target=r["target"],
                    type=rel_type,
                    description=r.get("description", ""),
                    metadata={"chunk_id": chunk_id}
                ))
            
            # Parse claims
            claims = []
            for c in data.get("claims", []):
                claims.append(ExtractedClaim(
                    subject=c["subject"],
                    claim=c["claim"],
                    source_file=file_path,
                    source_line=0
                ))
            
            return ExtractionResult(
                entities=entities,
                relationships=relationships,
                claims=claims,
                chunk_id=chunk_id,
                file=file_path
            )
            
        except Exception as e:
            return ExtractionResult(
                entities=[],
                relationships=[],
                claims=[],
                chunk_id=chunk_id,
                file=file_path,
                error=f"Parse error: {str(e)}"
            )
    
    def _map_entity_type(self, type_str: str) -> EntityType:
        """Map string type to EntityType enum."""
        type_map = {
            "class": EntityType.CLASS,
            "function": EntityType.FUNCTION,
            "method": EntityType.METHOD,
            "variable": EntityType.VARIABLE,
            "module": EntityType.MODULE,
            "concept": EntityType.CONCEPT,
            "technology": EntityType.TECHNOLOGY,
            "data_structure": EntityType.DATA_STRUCTURE,
            "algorithm": EntityType.ALGORITHM,
            "pattern": EntityType.PATTERN,
            "domain": EntityType.DOMAIN_CONCEPT,
            "api": EntityType.API,
            "config": EntityType.CONFIGURATION,
        }
        return type_map.get(type_str.lower(), EntityType.CONCEPT)
    
    def _map_relation_type(self, type_str: str) -> RelationType:
        """Map string type to RelationType enum."""
        type_map = {
            "contains": RelationType.CONTAINS,
            "imports": RelationType.IMPORTS,
            "calls": RelationType.CALLS,
            "extends": RelationType.EXTENDS,
            "implements": RelationType.IMPLEMENTS,
            "uses": RelationType.USES,
            "depends_on": RelationType.DEPENDS_ON,
            "similar_to": RelationType.SIMILAR_TO,
            "related_to": RelationType.RELATED_TO,
            "implements_pattern": RelationType.IMPLEMENTS_PATTERN,
            "follows_convention": RelationType.FOLLOWS_CONVENTION,
            "handles": RelationType.HANDLES,
            "transforms": RelationType.TRANSFORMS,
            "validates": RelationType.VALIDATES,
        }
        return type_map.get(type_str.lower(), RelationType.RELATED_TO)
    
    def merge_extraction_results(
        self,
        results: List[ExtractionResult]
    ) -> Tuple[List[ExtractedEntity], List[ExtractedRelationship], List[ExtractedClaim]]:
        """
        Merge extraction results from multiple chunks, deduplicating entities.
        
        Args:
            results: List of extraction results
            
        Returns:
            Tuple of (merged_entities, merged_relationships, merged_claims)
        """
        # Deduplicate entities by name
        entity_map: Dict[str, ExtractedEntity] = {}
        for result in results:
            for entity in result.entities:
                key = f"{entity.type.value}:{entity.name.lower()}"
                if key not in entity_map:
                    entity_map[key] = entity
        
        # Collect all relationships (may have duplicates representing multiple occurrences)
        all_relationships = []
        rel_seen: Set[str] = set()
        for result in results:
            for rel in result.relationships:
                rel_key = f"{rel.source}:{rel.target}:{rel.type.value}"
                if rel_key not in rel_seen:
                    all_relationships.append(rel)
                    rel_seen.add(rel_key)
        
        # Collect all claims
        all_claims = []
        for result in results:
            all_claims.extend(result.claims)
        
        return list(entity_map.values()), all_relationships, all_claims


def convert_to_graph_nodes(
    entities: List[ExtractedEntity],
    repo_id: str
) -> List[GraphNode]:
    """Convert extracted entities to GraphNode objects."""
    entity_to_node_type = {
        EntityType.CLASS: NodeType.CLASS,
        EntityType.FUNCTION: NodeType.FUNCTION,
        EntityType.METHOD: NodeType.METHOD,
        EntityType.VARIABLE: NodeType.VARIABLE,
        EntityType.MODULE: NodeType.MODULE,
        EntityType.CONCEPT: NodeType.EXTERNAL_SERVICE,  # Reuse for concepts
        EntityType.TECHNOLOGY: NodeType.EXTERNAL_SERVICE,
        EntityType.API: NodeType.API_ENDPOINT,
        EntityType.PATTERN: NodeType.EXTERNAL_SERVICE,
        EntityType.DOMAIN_CONCEPT: NodeType.EXTERNAL_SERVICE,
    }
    
    nodes = []
    for entity in entities:
        node_type = entity_to_node_type.get(entity.type, NodeType.EXTERNAL_SERVICE)
        
        node = GraphNode(
            id=f"{repo_id}:entity:{entity.type.value}:{entity.name}",
            type=node_type,
            name=entity.name,
            label=entity.name,
            file=entity.source_file,
            line=entity.source_line,
            repo=repo_id,
            tier=2 if entity.type in [EntityType.CLASS, EntityType.MODULE] else 3,
            tags=[entity.type.value, "llm_extracted"],
            docstring=entity.description,
            metadata={
                "entity_type": entity.type.value,
                "confidence": entity.confidence,
                "extraction_method": "llm"
            }
        )
        nodes.append(node)
    
    return nodes


def convert_to_graph_edges(
    relationships: List[ExtractedRelationship],
    repo_id: str
) -> List[GraphEdge]:
    """Convert extracted relationships to GraphEdge objects."""
    relation_to_edge_type = {
        RelationType.CONTAINS: EdgeType.CONTAINS,
        RelationType.IMPORTS: EdgeType.IMPORTS,
        RelationType.CALLS: EdgeType.CALLS,
        RelationType.EXTENDS: EdgeType.EXTENDS,
        RelationType.IMPLEMENTS: EdgeType.IMPLEMENTS,
        RelationType.USES: EdgeType.REFERENCES,
        RelationType.DEPENDS_ON: EdgeType.DEPENDS_ON,
        RelationType.SIMILAR_TO: EdgeType.REFERENCES,
        RelationType.RELATED_TO: EdgeType.REFERENCES,
        RelationType.IMPLEMENTS_PATTERN: EdgeType.IMPLEMENTS,
        RelationType.FOLLOWS_CONVENTION: EdgeType.REFERENCES,
        RelationType.HANDLES: EdgeType.REFERENCES,
        RelationType.TRANSFORMS: EdgeType.REFERENCES,
        RelationType.VALIDATES: EdgeType.REFERENCES,
    }
    
    edges = []
    for rel in relationships:
        edge_type = relation_to_edge_type.get(rel.type, EdgeType.REFERENCES)
        
        # Create edge IDs based on entity names (will need resolution)
        source_id = f"{repo_id}:entity:{rel.source}"
        target_id = f"{repo_id}:entity:{rel.target}"
        
        edge = GraphEdge(
            id=GraphEdge.create_id(source_id, target_id, edge_type),
            source=source_id,
            target=target_id,
            type=edge_type,
            weight=rel.strength,
            metadata={
                "relation_type": rel.type.value,
                "description": rel.description,
                "extraction_method": "llm"
            }
        )
        edges.append(edge)
    
    return edges
