"""
Community Summarization for Microsoft GraphRAG-style hierarchical summaries.

This module generates summaries at each community level using LLMs,
enabling global search through community-level understanding.

Key features:
- Hierarchical summarization (leaf -> parent communities)
- Report generation with key findings
- Entity and relationship highlighting
"""
import asyncio
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass

from src.graph.schema import GraphNode, GraphEdge, NodeType
from src.graph.store import GraphStore
from src.graph.community import Community, CommunityStructure


@dataclass
class CommunitySummary:
    """Summary of a community."""
    community_id: str
    level: int
    title: str
    summary: str
    key_findings: List[str]
    key_entities: List[str]
    key_relationships: List[str]
    report: str  # Full detailed report
    token_count: int = 0


class CommunitySummarizer:
    """
    LLM-based community summarizer.
    
    Generates hierarchical summaries starting from leaf communities
    and propagating up through the hierarchy.
    """
    
    COMMUNITY_SUMMARY_PROMPT = '''You are analyzing a community of related code entities.

COMMUNITY MEMBERS:
{members}

RELATIONSHIPS WITHIN COMMUNITY:
{relationships}

Generate a comprehensive summary of this code community:

1. TITLE: A brief descriptive title (5-10 words)

2. SUMMARY: A 2-3 sentence overview of what this community represents

3. KEY FINDINGS: 3-5 important observations about:
   - Primary purpose/functionality
   - Design patterns used
   - Dependencies and integrations
   - Notable code characteristics

4. KEY ENTITIES: The 3-5 most important entities and their roles

5. KEY RELATIONSHIPS: The most significant relationships/connections

Respond in this JSON format:
{{
  "title": "Community title",
  "summary": "Brief summary paragraph",
  "key_findings": ["Finding 1", "Finding 2", "Finding 3"],
  "key_entities": ["Entity1: role", "Entity2: role"],
  "key_relationships": ["Entity1 -> Entity2: relationship type"]
}}'''

    COMMUNITY_REPORT_PROMPT = '''Generate a detailed report about this code community.

TITLE: {title}
SUMMARY: {summary}

MEMBERS:
{members}

RELATIONSHIPS:
{relationships}

Create a structured report with the following sections:

# {title}

## Overview
[2-3 paragraph description of what this community does]

## Architecture
[Description of how components interact]

## Key Components
[List and describe the main entities]

## Dependencies
[External dependencies and integrations]

## Technical Details
[Notable implementation patterns, algorithms, or approaches]

## Recommendations
[Potential improvements or areas of concern]

Be specific and reference actual entities from the community.'''

    HIERARCHICAL_SUMMARY_PROMPT = '''Summarize these related code sub-communities into a higher-level overview.

SUB-COMMUNITIES:
{sub_communities}

Create a unified summary that:
1. Identifies the overarching purpose
2. Explains how sub-communities relate
3. Highlights cross-cutting concerns

Respond in this JSON format:
{{
  "title": "Higher-level title",
  "summary": "Unified summary paragraph",
  "key_findings": ["Cross-cutting finding 1", "Finding 2"],
  "key_entities": ["Most important entities across all sub-communities"],
  "key_relationships": ["Inter-community relationships"]
}}'''

    def __init__(
        self,
        llm_client: Any,  # LLMClient
        graph_store: GraphStore,
        max_concurrent: int = 3
    ):
        """
        Initialize the community summarizer.
        
        Args:
            llm_client: LLM client for generating summaries
            graph_store: Graph store containing node/edge data
            max_concurrent: Maximum concurrent LLM calls
        """
        self.llm_client = llm_client
        self.graph_store = graph_store
        self._semaphore = asyncio.Semaphore(max_concurrent)
    
    async def summarize_community_structure(
        self,
        community_structure: CommunityStructure,
        generate_reports: bool = True
    ) -> Dict[str, CommunitySummary]:
        """
        Summarize all communities in the hierarchy.
        
        Processes bottom-up: leaf communities first, then parents.
        
        Args:
            community_structure: Hierarchical community structure
            generate_reports: Whether to generate detailed reports
            
        Returns:
            Dict mapping community_id to CommunitySummary
        """
        summaries = {}
        
        # Process level by level, bottom up
        for level in range(community_structure.levels):
            level_communities = community_structure.get_communities_at_level(level)
            
            if level == 0:
                # Leaf communities: summarize from actual nodes
                tasks = [
                    self._summarize_leaf_community(comm, generate_reports)
                    for comm in level_communities
                ]
            else:
                # Higher levels: summarize from child summaries
                tasks = [
                    self._summarize_parent_community(
                        comm, summaries, generate_reports
                    )
                    for comm in level_communities
                ]
            
            level_summaries = await asyncio.gather(*tasks)
            
            for summary in level_summaries:
                if summary:
                    summaries[summary.community_id] = summary
        
        return summaries
    
    async def _summarize_leaf_community(
        self,
        community: Community,
        generate_report: bool = True
    ) -> Optional[CommunitySummary]:
        """Summarize a leaf community from its member nodes."""
        async with self._semaphore:
            try:
                # Get member nodes
                members_text = self._format_members(community.node_ids)
                relationships_text = self._format_relationships(community.node_ids)
                
                # Generate summary
                prompt = self.COMMUNITY_SUMMARY_PROMPT.format(
                    members=members_text,
                    relationships=relationships_text
                )
                
                response = await self.llm_client.generate(
                    prompt=prompt,
                    max_tokens=800,
                    temperature=0.2
                )
                
                summary_data = self._parse_summary_response(response)
                
                # Generate report if requested
                report = ""
                if generate_report:
                    report = await self._generate_report(
                        community, summary_data, members_text, relationships_text
                    )
                
                return CommunitySummary(
                    community_id=community.id,
                    level=community.level,
                    title=summary_data.get("title", f"Community {community.id}"),
                    summary=summary_data.get("summary", ""),
                    key_findings=summary_data.get("key_findings", []),
                    key_entities=summary_data.get("key_entities", []),
                    key_relationships=summary_data.get("key_relationships", []),
                    report=report
                )
                
            except Exception as e:
                # Return minimal summary on error
                return CommunitySummary(
                    community_id=community.id,
                    level=community.level,
                    title=f"Community {community.id[:20]}",
                    summary=f"Community with {community.node_count} members",
                    key_findings=[],
                    key_entities=community.key_entities[:5],
                    key_relationships=[],
                    report=""
                )
    
    async def _summarize_parent_community(
        self,
        community: Community,
        child_summaries: Dict[str, CommunitySummary],
        generate_report: bool = True
    ) -> Optional[CommunitySummary]:
        """Summarize a parent community from its children's summaries."""
        async with self._semaphore:
            try:
                # Gather child summaries
                sub_communities_text = []
                for child_id in community.child_ids:
                    if child_id in child_summaries:
                        child = child_summaries[child_id]
                        sub_communities_text.append(
                            f"## {child.title}\n"
                            f"{child.summary}\n"
                            f"Key entities: {', '.join(child.key_entities[:3])}"
                        )
                
                if not sub_communities_text:
                    return None
                
                prompt = self.HIERARCHICAL_SUMMARY_PROMPT.format(
                    sub_communities="\n\n".join(sub_communities_text)
                )
                
                response = await self.llm_client.generate(
                    prompt=prompt,
                    max_tokens=600,
                    temperature=0.2
                )
                
                summary_data = self._parse_summary_response(response)
                
                # Generate aggregated report
                report = ""
                if generate_report:
                    report = self._aggregate_reports(community, child_summaries)
                
                return CommunitySummary(
                    community_id=community.id,
                    level=community.level,
                    title=summary_data.get("title", f"Community {community.id}"),
                    summary=summary_data.get("summary", ""),
                    key_findings=summary_data.get("key_findings", []),
                    key_entities=summary_data.get("key_entities", []),
                    key_relationships=summary_data.get("key_relationships", []),
                    report=report
                )
                
            except Exception as e:
                return CommunitySummary(
                    community_id=community.id,
                    level=community.level,
                    title=f"Parent Community {community.id[:20]}",
                    summary=f"Aggregates {len(community.child_ids)} sub-communities",
                    key_findings=[],
                    key_entities=[],
                    key_relationships=[],
                    report=""
                )
    
    def _format_members(self, node_ids: List[str]) -> str:
        """Format community members for prompt."""
        members = []
        
        for node_id in node_ids[:20]:  # Limit to 20 for prompt size
            node = self.graph_store.get_node(node_id)
            if node:
                member_text = f"- {node.name} ({node.type.value})"
                if node.file:
                    member_text += f" in {node.file}"
                if node.docstring:
                    member_text += f"\n  Description: {node.docstring[:100]}"
                members.append(member_text)
        
        if len(node_ids) > 20:
            members.append(f"... and {len(node_ids) - 20} more members")
        
        return "\n".join(members) if members else "No members found"
    
    def _format_relationships(self, node_ids: List[str]) -> str:
        """Format relationships within community for prompt."""
        node_set = set(node_ids)
        relationships = []
        seen = set()
        
        for node_id in node_ids[:15]:
            neighbors = self.graph_store.get_neighbors(node_id)
            for neighbor_node, edge in neighbors:
                neighbor_id = neighbor_node.id
                if neighbor_id in node_set:
                    edge_key = tuple(sorted([node_id, neighbor_id])) + (edge.type,)
                    if edge_key not in seen:
                        source_node = self.graph_store.get_node(node_id)
                        target_node = neighbor_node
                        
                        source_name = source_node.name if source_node else node_id
                        target_name = target_node.name if target_node else neighbor_id
                        
                        relationships.append(
                            f"- {source_name} --[{edge.type.value}]--> {target_name}"
                        )
                        seen.add(edge_key)
        
        return "\n".join(relationships[:15]) if relationships else "No internal relationships found"
    
    async def _generate_report(
        self,
        community: Community,
        summary_data: Dict[str, Any],
        members_text: str,
        relationships_text: str
    ) -> str:
        """Generate detailed report for a community."""
        try:
            prompt = self.COMMUNITY_REPORT_PROMPT.format(
                title=summary_data.get("title", "Code Community"),
                summary=summary_data.get("summary", ""),
                members=members_text,
                relationships=relationships_text
            )
            
            response = await self.llm_client.generate(
                prompt=prompt,
                max_tokens=1200,
                temperature=0.3
            )
            
            return response
            
        except Exception:
            return ""
    
    def _aggregate_reports(
        self,
        community: Community,
        child_summaries: Dict[str, CommunitySummary]
    ) -> str:
        """Aggregate child reports into parent report."""
        sections = [f"# Community Overview\n\n"]
        
        for child_id in community.child_ids:
            if child_id in child_summaries:
                child = child_summaries[child_id]
                sections.append(f"## {child.title}\n\n{child.summary}\n")
                
                if child.key_findings:
                    sections.append("Key findings:\n")
                    for finding in child.key_findings[:3]:
                        sections.append(f"- {finding}\n")
                sections.append("\n")
        
        return "".join(sections)
    
    def _parse_summary_response(self, response: str) -> Dict[str, Any]:
        """Parse LLM response into summary dict."""
        import json
        import re
        
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
        
        return {
            "title": "Code Community",
            "summary": response[:500] if response else "",
            "key_findings": [],
            "key_entities": [],
            "key_relationships": []
        }


async def generate_all_summaries(
    llm_client: Any,
    graph_store: GraphStore,
    community_structure: CommunityStructure
) -> Dict[str, CommunitySummary]:
    """
    Convenience function to generate all community summaries.
    
    Args:
        llm_client: LLM client
        graph_store: Graph store
        community_structure: Community structure from detection
        
    Returns:
        Dict of community_id -> CommunitySummary
    """
    summarizer = CommunitySummarizer(llm_client, graph_store)
    return await summarizer.summarize_community_structure(community_structure)
