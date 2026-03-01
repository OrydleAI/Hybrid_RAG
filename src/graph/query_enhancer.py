"""
Multi-Query Fusion with Query Rewriting for Enhanced Retrieval.

This module implements query expansion and multi-query retrieval to improve
recall by generating semantic variations of user queries and fusing results
using Reciprocal Rank Fusion (RRF).

Key Features:
- LLM-based query expansion (synonyms, paraphrases, reformulations)
- Parallel multi-query retrieval
- RRF fusion across query variations
- Configurable expansion strategies
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Set
from enum import Enum

from src.graph.retriever import HybridRetriever, RetrievalResult, HybridSearchConfig

logger = logging.getLogger(__name__)


class ExpansionStrategy(str, Enum):
    """Query expansion strategy."""
    SYNONYMS = "synonyms"  # Generate synonym variations
    PARAPHRASE = "paraphrase"  # Rephrase the query
    DECOMPOSE = "decompose"  # Break into sub-queries
    TECHNICAL = "technical"  # Add technical variations
    HYBRID = "hybrid"  # Combine multiple strategies


@dataclass
class QueryExpansionConfig:
    """Configuration for query expansion."""
    num_variations: int = 3  # Number of query variations to generate
    strategy: ExpansionStrategy = ExpansionStrategy.HYBRID
    include_original: bool = True  # Include original query in results
    min_variation_length: int = 3  # Minimum words in variation
    max_expansion_time_ms: float = 2000  # Timeout for LLM expansion
    deduplicate: bool = True  # Remove duplicate variations
    rrf_k: int = 60  # RRF constant for fusion


@dataclass
class MultiQueryMetrics:
    """Metrics for multi-query retrieval."""
    original_query: str = ""
    num_variations: int = 0
    expansion_time_ms: float = 0.0
    retrieval_time_ms: float = 0.0
    fusion_time_ms: float = 0.0
    total_time_ms: float = 0.0
    variations_generated: List[str] = field(default_factory=list)
    unique_results_per_query: Dict[str, int] = field(default_factory=dict)
    final_result_count: int = 0
    errors: List[str] = field(default_factory=list)


class QueryEnhancer:
    """
    Enhances retrieval through multi-query fusion.
    
    Generates semantic variations of user queries using LLM, retrieves results
    for each variation in parallel, and fuses them using Reciprocal Rank Fusion.
    
    Example:
        Query: "login function"
        Variations: ["authentication method", "sign in implementation", 
                     "user login handler", "auth flow logic"]
        
        Each variation is searched, results are merged with RRF weighting.
    """
    
    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: Optional[Any] = None,
        expansion_config: Optional[QueryExpansionConfig] = None
    ):
        """
        Initialize QueryEnhancer.
        
        Args:
            retriever: HybridRetriever instance for executing searches
            llm_client: LLMClient for query expansion (optional, falls back to original query)
            expansion_config: Configuration for query expansion
        """
        self.retriever = retriever
        self.llm_client = llm_client
        self.config = expansion_config or QueryExpansionConfig()
        self._last_metrics: Optional[MultiQueryMetrics] = None
    
    async def expand_query(self, query: str) -> List[str]:
        """
        Generate semantic variations of the query using LLM.
        
        Args:
            query: Original user query
            
        Returns:
            List of query variations (includes original if configured)
            
        Example:
            Input: "login function"
            Output: ["login function", "authentication", "sign in", 
                     "user login", "auth flow"]
        """
        start_time = time.time()
        variations = []
        
        # Always include original query if configured
        if self.config.include_original:
            variations.append(query)
        
        # If no LLM client, return just the original query
        if not self.llm_client:
            logger.warning("No LLM client available, using original query only")
            return variations
        
        try:
            # Build expansion prompt based on strategy
            prompt = self._build_expansion_prompt(query)
            
            # Generate variations with timeout
            try:
                response = await asyncio.wait_for(
                    self.llm_client.complete(
                        prompt=prompt,
                        max_tokens=200
                    ),
                    timeout=self.config.max_expansion_time_ms / 1000.0
                )
            except asyncio.TimeoutError:
                logger.warning(f"Query expansion timeout after {self.config.max_expansion_time_ms}ms")
                return variations
            
            # Parse variations from response
            parsed_variations = self._parse_variations(response)
            
            # Filter and validate variations
            valid_variations = self._filter_variations(parsed_variations, query)
            
            variations.extend(valid_variations[:self.config.num_variations])
            
            # Deduplicate if configured
            if self.config.deduplicate:
                variations = self._deduplicate_variations(variations)
            
            elapsed_ms = (time.time() - start_time) * 1000
            logger.info(f"Expanded query '{query}' to {len(variations)} variations in {elapsed_ms:.1f}ms")
            
        except Exception as e:
            logger.error(f"Query expansion failed: {e}", exc_info=True)
            # Return at least the original query
            if not variations:
                variations = [query]
        
        return variations
    
    def _build_expansion_prompt(self, query: str) -> str:
        """Build LLM prompt based on expansion strategy."""
        base_instruction = f"""Generate {self.config.num_variations} semantic variations of this search query for code retrieval.
Original query: "{query}"

"""
        
        if self.config.strategy == ExpansionStrategy.SYNONYMS:
            instruction = base_instruction + """Generate synonym-based variations using different terminology for the same concept.
Focus on technical synonyms (e.g., "function" → "method", "login" → "authentication").
"""
        elif self.config.strategy == ExpansionStrategy.PARAPHRASE:
            instruction = base_instruction + """Generate paraphrased variations that express the same intent differently.
Rephrase using different sentence structures and wording.
"""
        elif self.config.strategy == ExpansionStrategy.DECOMPOSE:
            instruction = base_instruction + """Break down the query into more specific sub-queries.
Each variation should focus on a different aspect of the original query.
"""
        elif self.config.strategy == ExpansionStrategy.TECHNICAL:
            instruction = base_instruction + """Generate technical variations using programming terminology.
Add specificity with language features, patterns, or implementation details.
"""
        else:  # HYBRID
            instruction = base_instruction + """Generate diverse variations combining:
1. Synonyms (different terminology)
2. Paraphrases (different phrasing)
3. Technical specificity (implementation details)

Examples:
Query: "login function"
Variations:
- "authentication method implementation"
- "user sign in handler"
- "auth flow logic"
"""
        
        instruction += """
Return ONLY a JSON array of strings, no explanation.
Format: ["variation1", "variation2", "variation3"]
"""
        return instruction
    
    def _parse_variations(self, response: str) -> List[str]:
        """Parse query variations from LLM response."""
        try:
            # Look for JSON array in response
            start = response.find('[')
            end = response.rfind(']') + 1
            
            if start >= 0 and end > start:
                variations = json.loads(response[start:end])
                if isinstance(variations, list):
                    return [str(v).strip() for v in variations if v]
            
            # Fallback: split by newlines
            lines = [line.strip() for line in response.split('\n')]
            variations = [
                line.strip('- "\'') 
                for line in lines 
                if line and not line.startswith(('Query:', 'Original:', 'Variations:'))
            ]
            return variations[:self.config.num_variations]
            
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON variations, using fallback parsing")
            # Extract quoted strings
            import re
            quoted = re.findall(r'["\']([^"\']{5,})["\']', response)
            return quoted[:self.config.num_variations]
        except Exception as e:
            logger.error(f"Error parsing variations: {e}")
            return []
    
    def _filter_variations(self, variations: List[str], original_query: str) -> List[str]:
        """Filter and validate query variations."""
        filtered = []
        
        for var in variations:
            # Skip empty or too short
            if len(var.split()) < self.config.min_variation_length:
                continue
            
            # Skip if identical to original (case-insensitive)
            if var.lower() == original_query.lower():
                continue
            
            # Skip if too similar (simple check)
            if self._is_too_similar(var, original_query):
                continue
            
            filtered.append(var)
        
        return filtered
    
    def _is_too_similar(self, var: str, original: str, threshold: float = 0.9) -> bool:
        """Check if variation is too similar to original query."""
        # Simple word overlap check
        var_words = set(var.lower().split())
        orig_words = set(original.lower().split())
        
        if not orig_words:
            return False
        
        overlap = len(var_words & orig_words) / len(orig_words)
        return overlap > threshold
    
    def _deduplicate_variations(self, variations: List[str]) -> List[str]:
        """Remove duplicate variations (case-insensitive)."""
        seen = set()
        unique = []
        
        for var in variations:
            var_lower = var.lower()
            if var_lower not in seen:
                seen.add(var_lower)
                unique.append(var)
        
        return unique
    
    async def multi_query_retrieve(
        self,
        query: str,
        config: Optional[HybridSearchConfig] = None
    ) -> List[RetrievalResult]:
        """
        Retrieve using multiple query variations and fuse results.
        
        This is the main entry point for enhanced retrieval:
        1. Expand query into variations
        2. Retrieve results for each variation in parallel
        3. Merge results using Reciprocal Rank Fusion (RRF)
        
        Args:
            query: Original user query
            config: Optional search configuration
            
        Returns:
            Fused list of RetrievalResult, ranked by RRF score
            
        Example:
            query = "login function"
            # Generates: ["login function", "authentication", "sign in"]
            # Retrieves for each, fuses results
            # Returns: Top 10 most relevant across all variations
        """
        metrics = MultiQueryMetrics(original_query=query)
        start_time = time.time()
        
        # Use provided config or default
        search_config = config or HybridSearchConfig()
        
        try:
            # Step 1: Expand query
            expansion_start = time.time()
            variations = await self.expand_query(query)
            metrics.expansion_time_ms = (time.time() - expansion_start) * 1000
            metrics.num_variations = len(variations)
            metrics.variations_generated = variations
            
            logger.info(f"Retrieving with {len(variations)} query variations")
            
            # Step 2: Parallel retrieval for all variations
            retrieval_start = time.time()
            retrieval_tasks = [
                self._retrieve_with_error_handling(var, search_config)
                for var in variations
            ]
            all_results = await asyncio.gather(*retrieval_tasks)
            metrics.retrieval_time_ms = (time.time() - retrieval_start) * 1000
            
            # Track unique results per query
            for i, results in enumerate(all_results):
                query_key = variations[i] if i < len(variations) else f"query_{i}"
                metrics.unique_results_per_query[query_key] = len(results)
            
            # Step 3: Fuse results using RRF
            fusion_start = time.time()
            fused_results = self._fusion_merge(all_results)
            metrics.fusion_time_ms = (time.time() - fusion_start) * 1000
            metrics.final_result_count = len(fused_results)
            
            # Return top-k
            final_results = fused_results[:search_config.top_k]
            
            metrics.total_time_ms = (time.time() - start_time) * 1000
            self._last_metrics = metrics
            
            logger.info(
                f"Multi-query retrieval: {len(variations)} queries → "
                f"{metrics.final_result_count} unique results → "
                f"top {len(final_results)} in {metrics.total_time_ms:.1f}ms"
            )
            
            return final_results
            
        except Exception as e:
            logger.error(f"Multi-query retrieval failed: {e}", exc_info=True)
            metrics.errors.append(str(e))
            metrics.total_time_ms = (time.time() - start_time) * 1000
            self._last_metrics = metrics
            
            # Fallback to single query
            try:
                return await self.retriever.retrieve(query, top_k=search_config.top_k)
            except Exception as fallback_error:
                logger.error(f"Fallback retrieval failed: {fallback_error}")
                return []
    
    async def _retrieve_with_error_handling(
        self,
        query: str,
        config: HybridSearchConfig
    ) -> List[RetrievalResult]:
        """Retrieve with error handling to prevent one failure from breaking all."""
        try:
            results = await self.retriever.retrieve(query, top_k=config.vector_k or 20)
            return results
        except Exception as e:
            logger.warning(f"Retrieval failed for query '{query}': {e}")
            return []
    
    def _fusion_merge(self, result_lists: List[List[RetrievalResult]]) -> List[RetrievalResult]:
        """
        Merge multiple result lists using Reciprocal Rank Fusion (RRF).
        
        RRF Formula: score(doc) = Σ(1 / (k + rank(doc)))
        where k is a constant (typically 60) and rank is 0-based position.
        
        Args:
            result_lists: List of result lists from different query variations
            
        Returns:
            Merged and ranked results
            
        Algorithm:
            - For each document appearing in any list
            - Calculate RRF score based on its rank in each list
            - Sort by total RRF score (higher is better)
        """
        # Track scores and results by ID
        scores: Dict[str, float] = {}
        results_by_id: Dict[str, RetrievalResult] = {}
        appearances: Dict[str, int] = {}  # Track how many queries returned this result
        
        k = self.config.rrf_k  # RRF constant (typically 60)
        
        # Process each result list
        for result_list in result_lists:
            for rank, result in enumerate(result_list):
                # RRF score: 1 / (k + rank)
                # rank is 0-based (first result has rank=0)
                rrf_score = 1.0 / (k + rank)
                
                # Accumulate score if result already seen
                if result.id in scores:
                    scores[result.id] += rrf_score
                    appearances[result.id] += 1
                else:
                    scores[result.id] = rrf_score
                    results_by_id[result.id] = result
                    appearances[result.id] = 1
        
        # Sort by RRF score (descending)
        sorted_ids = sorted(
            scores.keys(),
            key=lambda x: (scores[x], appearances[x]),  # Break ties by appearance count
            reverse=True
        )
        
        # Build fused result list with updated scores
        fused_results = []
        for result_id in sorted_ids:
            result = results_by_id[result_id]
            # Update score to RRF score
            result.score = scores[result_id]
            # Add metadata about multi-query fusion
            if not result.metadata:
                result.metadata = {}
            result.metadata['rrf_score'] = scores[result_id]
            result.metadata['query_appearances'] = appearances[result_id]
            result.metadata['fusion_method'] = 'multi_query_rrf'
            
            fused_results.append(result)
        
        return fused_results
    
    def get_last_metrics(self) -> Optional[MultiQueryMetrics]:
        """Get metrics from the last multi-query retrieval."""
        return self._last_metrics
    
    def print_metrics(self) -> None:
        """Print formatted metrics from last retrieval."""
        if not self._last_metrics:
            print("No metrics available")
            return
        
        m = self._last_metrics
        print(f"\n{'='*60}")
        print("Multi-Query Retrieval Metrics")
        print(f"{'='*60}")
        print(f"Original Query: {m.original_query}")
        print(f"Query Variations ({m.num_variations}):")
        for i, var in enumerate(m.variations_generated, 1):
            count = m.unique_results_per_query.get(var, 0)
            print(f"  {i}. '{var}' → {count} results")
        print(f"\nTiming:")
        print(f"  Expansion:  {m.expansion_time_ms:6.1f}ms")
        print(f"  Retrieval:  {m.retrieval_time_ms:6.1f}ms")
        print(f"  Fusion:     {m.fusion_time_ms:6.1f}ms")
        print(f"  Total:      {m.total_time_ms:6.1f}ms")
        print(f"\nResults:")
        print(f"  Final Count: {m.final_result_count}")
        if m.errors:
            print(f"  Errors: {len(m.errors)}")
            for err in m.errors:
                print(f"    - {err}")
        print(f"{'='*60}\n")
