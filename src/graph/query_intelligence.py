import logging
import re
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class QueryIntent(str, Enum):
    CODE_LOOKUP = "code_lookup"
    EXPLANATION = "explanation"
    DEBUGGING = "debugging"
    ARCHITECTURE = "architecture"
    API_USAGE = "api_usage"
    REFACTORING = "refactoring"
    DOCUMENTATION = "documentation"
    COMPARISON = "comparison"
    IMPLEMENTATION = "implementation"
    UNKNOWN = "unknown"


class QueryScope(str, Enum):
    FUNCTION = "function"
    CLASS = "class"
    FILE = "file"
    MODULE = "module"
    CROSS_MODULE = "cross_module"
    REPOSITORY = "repository"
    GLOBAL = "global"


@dataclass
class ClassifiedQuery:
    original: str
    intent: QueryIntent
    scope: QueryScope
    confidence: float
    entities: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    sub_queries: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


INTENT_PATTERNS: Dict[QueryIntent, List[str]] = {
    QueryIntent.CODE_LOOKUP: [
        r"\b(find|locate|where|search|show|get)\b.*\b(function|class|method|variable|symbol)\b",
        r"\b(definition|implementation|declaration)\b",
        r"\bwhere\s+is\b",
    ],
    QueryIntent.EXPLANATION: [
        r"\b(explain|what|how|why|describe|tell\s+me|understand)\b",
        r"\b(purpose|meaning|role)\b",
        r"\bwhat\s+(does|is)\b",
    ],
    QueryIntent.DEBUGGING: [
        r"\b(bug|error|fix|issue|problem|crash|fail|broken|wrong)\b",
        r"\b(debug|troubleshoot|diagnose)\b",
        r"\b(exception|traceback|stack\s*trace)\b",
    ],
    QueryIntent.ARCHITECTURE: [
        r"\b(architecture|design|structure|overview|diagram)\b",
        r"\b(pattern|system|component|module|layer)\b",
        r"\b(how\s+does.*work|flow|pipeline)\b",
    ],
    QueryIntent.API_USAGE: [
        r"\b(api|endpoint|route|request|response)\b",
        r"\b(usage|example|sample|how\s+to\s+use)\b",
        r"\b(parameter|argument|return)\b",
    ],
    QueryIntent.REFACTORING: [
        r"\b(refactor|improve|optimize|clean\s*up|restructure)\b",
        r"\b(rename|extract|move|split|merge)\b",
        r"\b(smell|dead\s+code|duplicate)\b",
    ],
    QueryIntent.DOCUMENTATION: [
        r"\b(document|docstring|readme|comment|annotate)\b",
        r"\b(guide|tutorial|reference)\b",
    ],
    QueryIntent.COMPARISON: [
        r"\b(compare|difference|vs|versus|between)\b",
        r"\b(similar|alike|different)\b",
    ],
    QueryIntent.IMPLEMENTATION: [
        r"\b(implement|create|build|add|write|generate)\b",
        r"\b(new\s+feature|functionality)\b",
    ],
}

SCOPE_PATTERNS: Dict[QueryScope, List[str]] = {
    QueryScope.FUNCTION: [r"\bfunction\b", r"\bmethod\b", r"\bsymbol\b", r"\bdef\b"],
    QueryScope.CLASS: [r"\bclass\b", r"\binterface\b", r"\btype\b", r"\bobject\b"],
    QueryScope.FILE: [r"\bfile\b", r"\.py\b", r"\.ts\b", r"\.js\b", r"\.go\b"],
    QueryScope.MODULE: [r"\bmodule\b", r"\bpackage\b", r"\bcomponent\b"],
    QueryScope.CROSS_MODULE: [r"\b(across|between)\b.*\bmodule", r"\bcross\b"],
    QueryScope.REPOSITORY: [r"\brepo\b", r"\bproject\b", r"\bcodebase\b"],
    QueryScope.GLOBAL: [r"\b(all|everything|entire|whole|overall)\b"],
}


class IntentClassifier:
    def __init__(self):
        self._intent_patterns = {
            intent: [re.compile(p, re.IGNORECASE) for p in patterns]
            for intent, patterns in INTENT_PATTERNS.items()
        }
        self._scope_patterns = {
            scope: [re.compile(p, re.IGNORECASE) for p in patterns]
            for scope, patterns in SCOPE_PATTERNS.items()
        }
        self._entity_pattern = re.compile(r'`([^`]+)`|"([^"]+)"|\'([^\']+)\'')
        self._camel_case = re.compile(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b')
        self._snake_case = re.compile(r'\b[a-z]+(?:_[a-z]+)+\b')

    def classify(self, query: str) -> ClassifiedQuery:
        intent, intent_score = self._classify_intent(query)
        scope, scope_score = self._classify_scope(query)
        entities = self._extract_entities(query)
        keywords = self._extract_keywords(query)

        return ClassifiedQuery(
            original=query,
            intent=intent,
            scope=scope,
            confidence=min(intent_score, 1.0),
            entities=entities,
            keywords=keywords,
            metadata={
                "intent_score": intent_score,
                "scope_score": scope_score,
            }
        )

    def _classify_intent(self, query: str) -> Tuple[QueryIntent, float]:
        scores: Dict[QueryIntent, float] = {}
        for intent, patterns in self._intent_patterns.items():
            score = 0.0
            for pattern in patterns:
                if pattern.search(query):
                    score += 1.0
            if score > 0:
                scores[intent] = score / len(patterns)

        if not scores:
            return QueryIntent.UNKNOWN, 0.3

        best = max(scores, key=scores.get)
        return best, scores[best]

    def _classify_scope(self, query: str) -> Tuple[QueryScope, float]:
        scores: Dict[QueryScope, float] = {}
        for scope, patterns in self._scope_patterns.items():
            for pattern in patterns:
                if pattern.search(query):
                    scores[scope] = scores.get(scope, 0) + 1.0

        if not scores:
            return QueryScope.MODULE, 0.3

        best = max(scores, key=scores.get)
        return best, min(scores[best] / 2.0, 1.0)

    def _extract_entities(self, query: str) -> List[str]:
        entities = []
        for match in self._entity_pattern.finditer(query):
            for group in match.groups():
                if group:
                    entities.append(group)
        for match in self._camel_case.finditer(query):
            entities.append(match.group())
        for match in self._snake_case.finditer(query):
            if match.group() not in ("code_lookup", "dead_code"):
                entities.append(match.group())
        return list(set(entities))

    def _extract_keywords(self, query: str) -> List[str]:
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "can", "shall",
            "to", "of", "in", "for", "on", "with", "at", "by", "from",
            "it", "its", "this", "that", "these", "those", "i", "me", "my",
            "and", "or", "but", "not", "no", "nor",
        }
        words = re.findall(r'\b\w+\b', query.lower())
        return [w for w in words if w not in stop_words and len(w) > 2]


@dataclass
class RetrievalPolicy:
    strategy: str = "hybrid"
    vector_weight: float = 0.4
    graph_weight: float = 0.3
    keyword_weight: float = 0.3
    graphrag_mode: str = "local"
    use_community_context: bool = False
    expand_entities: bool = False
    max_results: int = 20
    rerank: bool = True
    use_hyde: bool = False
    decompose: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class RetrievalPolicyEngine:
    def __init__(self):
        self._policies: Dict[str, RetrievalPolicy] = {
            "code_lookup": RetrievalPolicy(
                strategy="hybrid", vector_weight=0.5, graph_weight=0.3,
                keyword_weight=0.2, graphrag_mode="local", max_results=15,
            ),
            "explanation": RetrievalPolicy(
                strategy="graphrag", vector_weight=0.3, graph_weight=0.4,
                keyword_weight=0.3, graphrag_mode="global", use_community_context=True,
                use_hyde=True, max_results=20,
            ),
            "debugging": RetrievalPolicy(
                strategy="hybrid", vector_weight=0.4, graph_weight=0.4,
                keyword_weight=0.2, expand_entities=True, max_results=25,
            ),
            "architecture": RetrievalPolicy(
                strategy="graphrag", vector_weight=0.2, graph_weight=0.5,
                keyword_weight=0.3, graphrag_mode="global", use_community_context=True,
                use_hyde=True, max_results=20,
            ),
            "api_usage": RetrievalPolicy(
                strategy="hybrid", vector_weight=0.4, graph_weight=0.3,
                keyword_weight=0.3, graphrag_mode="local", expand_entities=True,
                max_results=15,
            ),
            "refactoring": RetrievalPolicy(
                strategy="hybrid", vector_weight=0.3, graph_weight=0.5,
                keyword_weight=0.2, expand_entities=True, use_community_context=True,
                max_results=25,
            ),
            "implementation": RetrievalPolicy(
                strategy="hybrid", vector_weight=0.4, graph_weight=0.4,
                keyword_weight=0.2, use_community_context=True, use_hyde=True,
                decompose=True, max_results=20,
            ),
        }

    def get_policy(self, classified_query: ClassifiedQuery) -> RetrievalPolicy:
        intent_key = classified_query.intent.value
        policy = self._policies.get(intent_key, RetrievalPolicy())

        if classified_query.scope in (QueryScope.GLOBAL, QueryScope.REPOSITORY):
            policy.graphrag_mode = "global"
            policy.use_community_context = True
            policy.max_results = min(policy.max_results + 10, 50)

        if classified_query.scope in (QueryScope.FUNCTION, QueryScope.CLASS):
            policy.graphrag_mode = "local"
            policy.expand_entities = True

        if classified_query.entities:
            policy.expand_entities = True

        policy.metadata["intent"] = classified_query.intent.value
        policy.metadata["scope"] = classified_query.scope.value
        policy.metadata["confidence"] = classified_query.confidence

        return policy

    def register_policy(self, intent: str, policy: RetrievalPolicy):
        self._policies[intent] = policy


@dataclass
class RankedResult:
    original_index: int
    original_score: float
    reranked_score: float
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    boost_factors: Dict[str, float] = field(default_factory=dict)


class ContextReranker:
    def __init__(self):
        self._diversity_penalty = 0.1
        self._recency_boost = 0.05
        self._importance_weight = 0.15

    def rerank(
        self,
        results: List[Dict[str, Any]],
        query: str,
        classified_query: Optional[ClassifiedQuery] = None,
        max_results: int = 20
    ) -> List[RankedResult]:
        if not results:
            return []

        ranked = []
        seen_files = set()
        query_lower = query.lower()
        query_terms = set(re.findall(r'\b\w+\b', query_lower))

        for idx, result in enumerate(results):
            score = result.get("score", 0.5)
            content = result.get("content", result.get("code", ""))
            metadata = result.get("metadata", {})
            boost_factors = {}

            term_hits = sum(1 for t in query_terms if t in content.lower())
            term_boost = min(term_hits * 0.05, 0.3)
            boost_factors["term_overlap"] = term_boost

            importance = metadata.get("importance", 0)
            importance_boost = min(importance * 0.01, 0.2) * self._importance_weight
            boost_factors["importance"] = importance_boost

            file_path = metadata.get("file", "")
            if file_path in seen_files:
                diversity_penalty = -self._diversity_penalty
            else:
                diversity_penalty = 0.0
                seen_files.add(file_path)
            boost_factors["diversity"] = diversity_penalty

            if classified_query:
                intent_boost = self._intent_boost(result, classified_query)
                boost_factors["intent"] = intent_boost
            else:
                intent_boost = 0.0

            final_score = score + term_boost + importance_boost + diversity_penalty + intent_boost
            final_score = max(0.0, min(1.0, final_score))

            ranked.append(RankedResult(
                original_index=idx,
                original_score=score,
                reranked_score=final_score,
                content=content,
                metadata=metadata,
                boost_factors=boost_factors,
            ))

        ranked.sort(key=lambda r: r.reranked_score, reverse=True)
        return ranked[:max_results]

    def _intent_boost(self, result: Dict[str, Any], classified_query: ClassifiedQuery) -> float:
        metadata = result.get("metadata", {})
        result_type = metadata.get("type", "")
        boost = 0.0

        if classified_query.intent == QueryIntent.ARCHITECTURE:
            if result_type in ("community_summary", "file_summary", "glue_code"):
                boost += 0.15

        if classified_query.intent == QueryIntent.DEBUGGING:
            if metadata.get("has_error_handling") or "error" in result.get("content", "").lower():
                boost += 0.1

        if classified_query.intent == QueryIntent.CODE_LOOKUP:
            for entity in classified_query.entities:
                if entity.lower() in result.get("content", "").lower():
                    boost += 0.2
                    break

        return boost
