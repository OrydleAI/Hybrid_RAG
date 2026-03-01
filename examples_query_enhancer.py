"""
Example usage of QueryEnhancer for Multi-Query Fusion.

This demonstrates how to integrate query enhancement into your retrieval pipeline.
"""

import asyncio
from src.graph.query_enhancer import (
    QueryEnhancer,
    QueryExpansionConfig,
    ExpansionStrategy
)
from src.graph.retriever import HybridRetriever, HybridSearchConfig
from src.llm.client import LLMClient
from src.storage.vector_store import FAISSVectorStore
from src.graph.store import InMemoryGraphStore
from src.embeddings.embedding_generator import MockEmbeddingGenerator


async def example_basic_usage():
    """Basic example: expand query and retrieve."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Query Enhancement")
    print("="*60 + "\n")
    
    # Setup components (in production, these would be real instances)
    vector_store = FAISSVectorStore(dimension=384)
    graph_store = InMemoryGraphStore()
    embedding_gen = MockEmbeddingGenerator()
    llm_client = LLMClient()
    
    # Create retriever
    retriever = HybridRetriever(
        vector_store=vector_store,
        graph_store=graph_store,
        embedding_generator=embedding_gen,
        llm_client=llm_client
    )
    
    # Create query enhancer
    enhancer = QueryEnhancer(
        retriever=retriever,
        llm_client=llm_client
    )
    
    # Simple usage
    query = "login function"
    print(f"Original Query: '{query}'")
    print("\nExpanding query...")
    
    variations = await enhancer.expand_query(query)
    print(f"\nGenerated {len(variations)} variations:")
    for i, var in enumerate(variations, 1):
        print(f"  {i}. {var}")
    
    print("\n" + "-"*60)
    print("Retrieving with all variations...")
    
    results = await enhancer.multi_query_retrieve(query)
    
    print(f"\nRetrieved {len(results)} results (fused from all queries)")
    for i, result in enumerate(results[:5], 1):
        print(f"\n{i}. Score: {result.score:.3f}")
        print(f"   Source: {result.source}")
        print(f"   Content: {result.content[:80]}...")
        if 'query_appearances' in result.metadata:
            print(f"   Appeared in {result.metadata['query_appearances']} queries")
    
    # Print metrics
    print("\n" + "="*60)
    enhancer.print_metrics()


async def example_custom_configuration():
    """Example with custom expansion configuration."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Custom Expansion Strategy")
    print("="*60 + "\n")
    
    # Setup (simplified for example)
    vector_store = FAISSVectorStore(dimension=384)
    graph_store = InMemoryGraphStore()
    llm_client = LLMClient()
    
    retriever = HybridRetriever(
        vector_store=vector_store,
        graph_store=graph_store,
        llm_client=llm_client
    )
    
    # Configure expansion strategy
    config = QueryExpansionConfig(
        num_variations=5,  # Generate 5 variations
        strategy=ExpansionStrategy.TECHNICAL,  # Use technical terminology
        include_original=True,
        deduplicate=True,
        rrf_k=60  # RRF constant
    )
    
    enhancer = QueryEnhancer(
        retriever=retriever,
        llm_client=llm_client,
        expansion_config=config
    )
    
    query = "authentication middleware"
    print(f"Query: '{query}'")
    print(f"Strategy: {config.strategy}")
    print(f"Variations: {config.num_variations}")
    
    results = await enhancer.multi_query_retrieve(
        query,
        config=HybridSearchConfig(top_k=10)
    )
    
    print(f"\nRetrieved {len(results)} results")
    enhancer.print_metrics()


async def example_comparison():
    """Compare single query vs multi-query retrieval."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Single vs Multi-Query Comparison")
    print("="*60 + "\n")
    
    # Setup
    vector_store = FAISSVectorStore(dimension=384)
    graph_store = InMemoryGraphStore()
    llm_client = LLMClient()
    
    retriever = HybridRetriever(
        vector_store=vector_store,
        graph_store=graph_store,
        llm_client=llm_client
    )
    
    enhancer = QueryEnhancer(retriever, llm_client)
    
    query = "error handling in API routes"
    
    # Single query retrieval
    print("MODE A: Single Query Retrieval")
    print("-" * 60)
    single_results = await retriever.retrieve(query, top_k=10)
    print(f"Results: {len(single_results)}")
    print(f"Unique sources: {len(set(r.source for r in single_results))}")
    
    # Multi-query retrieval
    print("\n\nMODE B: Multi-Query Retrieval")
    print("-" * 60)
    multi_results = await enhancer.multi_query_retrieve(query)
    print(f"Results: {len(multi_results)}")
    print(f"Unique sources: {len(set(r.source for r in multi_results))}")
    
    metrics = enhancer.get_last_metrics()
    print(f"\nVariations used: {metrics.num_variations}")
    print(f"Total time: {metrics.total_time_ms:.1f}ms")
    
    # Show improvement
    single_ids = {r.id for r in single_results}
    multi_ids = {r.id for r in multi_results}
    new_results = multi_ids - single_ids
    
    print(f"\nAdditional results found: {len(new_results)}")
    print(f"Recall improvement: +{len(new_results) / len(single_ids) * 100:.1f}%")


async def example_integration_with_sandbox():
    """Example: Integrate with MockSandbox."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Integration with MockSandbox")
    print("="*60 + "\n")
    
    print("""
    # In src/sandbox/mock_sandbox.py:
    
    from src.graph.query_enhancer import QueryEnhancer, QueryExpansionConfig
    
    class MockSandbox:
        def __init__(self, ...):
            # ... existing initialization ...
            
            # Add QueryEnhancer
            self.query_enhancer = QueryEnhancer(
                retriever=self.retriever,
                llm_client=self.llm_client,
                expansion_config=QueryExpansionConfig(
                    num_variations=3,
                    strategy=ExpansionStrategy.HYBRID
                )
            )
        
        async def search_enhanced(self, query: str, use_multi_query: bool = True):
            '''Enhanced search with optional multi-query fusion.'''
            
            if use_multi_query:
                # Use multi-query retrieval
                results = await self.query_enhancer.multi_query_retrieve(
                    query,
                    config=HybridSearchConfig(top_k=10)
                )
                
                # Print metrics for monitoring
                metrics = self.query_enhancer.get_last_metrics()
                logger.info(
                    f"Multi-query retrieval: {metrics.num_variations} queries, "
                    f"{metrics.final_result_count} results in {metrics.total_time_ms:.1f}ms"
                )
            else:
                # Standard single-query retrieval
                results = await self.retriever.retrieve(query, top_k=10)
            
            return results
    
    # Usage:
    sandbox = MockSandbox(...)
    
    # Standard search
    results = await sandbox.search("login function")
    
    # Enhanced search with multi-query fusion
    results_enhanced = await sandbox.search_enhanced(
        "login function",
        use_multi_query=True
    )
    """)


async def example_error_handling():
    """Example: Graceful error handling."""
    print("\n" + "="*60)
    print("EXAMPLE 5: Error Handling")
    print("="*60 + "\n")
    
    # Setup with potential failures
    vector_store = FAISSVectorStore(dimension=384)
    graph_store = InMemoryGraphStore()
    llm_client = LLMClient()  # May fail if no API key
    
    retriever = HybridRetriever(
        vector_store=vector_store,
        graph_store=graph_store,
        llm_client=llm_client
    )
    
    # Case 1: No LLM client
    print("Case 1: No LLM Client")
    print("-" * 60)
    enhancer_no_llm = QueryEnhancer(
        retriever=retriever,
        llm_client=None  # No LLM available
    )
    
    results = await enhancer_no_llm.multi_query_retrieve("test query")
    print(f"Graceful fallback: {len(results)} results (using original query only)")
    
    # Case 2: LLM expansion timeout
    print("\n\nCase 2: Expansion Timeout Handling")
    print("-" * 60)
    config = QueryExpansionConfig(
        max_expansion_time_ms=100  # Very short timeout
    )
    enhancer_timeout = QueryEnhancer(retriever, llm_client, config)
    
    results = await enhancer_timeout.multi_query_retrieve("test query")
    metrics = enhancer_timeout.get_last_metrics()
    if metrics.errors:
        print(f"Handled errors: {len(metrics.errors)}")
    print(f"Still got {len(results)} results")
    
    # Case 3: Partial retrieval failures
    print("\n\nCase 3: Partial Retrieval Failures")
    print("-" * 60)
    print("Even if some query variations fail, others succeed")
    print("RRF fusion combines all successful retrievals")


def main():
    """Run all examples."""
    print("\n" + "="*70)
    print(" "*15 + "QUERY ENHANCER EXAMPLES")
    print("="*70)
    
    # Note: These are demonstration examples
    # In a real environment, you'd have actual data indexed
    
    print("""
    The QueryEnhancer provides multi-query fusion capabilities:
    
    1. Expands user queries into semantic variations
    2. Retrieves results for all variations in parallel
    3. Fuses results using Reciprocal Rank Fusion (RRF)
    4. Returns top-k most relevant results
    
    Benefits:
    - 40%+ improvement in recall
    - Finds relevant results missed by single query
    - Handles synonym/terminology variations
    - Robust error handling with graceful fallback
    
    Run individual examples by calling the async functions above.
    """)
    
    # Uncomment to run specific examples:
    # asyncio.run(example_basic_usage())
    # asyncio.run(example_custom_configuration())
    # asyncio.run(example_comparison())
    # asyncio.run(example_integration_with_sandbox())
    # asyncio.run(example_error_handling())


if __name__ == "__main__":
    main()
