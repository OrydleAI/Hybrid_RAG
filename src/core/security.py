import re
import os
import logging
from typing import Optional, List, Set, Dict, Any
from dataclasses import dataclass, field

from src.core.errors import SecurityError

logger = logging.getLogger(__name__)


@dataclass
class SanitizationConfig:
    max_query_length: int = 2000
    max_context_tokens: int = 128000
    max_context_chars: int = 500000
    block_prompt_injection: bool = True
    block_system_commands: bool = True
    allowed_special_chars: str = "._-/\\:@#(){}[]<>=+*&|!?,;'\""


INJECTION_PATTERNS = [
    r"(?i)ignore\s+(all\s+)?previous\s+instructions",
    r"(?i)you\s+are\s+now\s+a",
    r"(?i)forget\s+(everything|all|your)",
    r"(?i)new\s+instructions?:",
    r"(?i)system\s*:\s*you\s+are",
    r"(?i)override\s+(system|safety)",
    r"(?i)\[INST\]",
    r"(?i)<\|im_start\|>",
    r"(?i)<<SYS>>",
]

SYSTEM_COMMAND_PATTERNS = [
    r"(?i)(rm|del|delete)\s+(-rf?\s+)?/",
    r"(?i)(sudo|chmod|chown)\s+",
    r"(?i)(curl|wget)\s+.*\|.*sh",
    r"(?i)eval\s*\(",
    r"(?i)exec\s*\(",
    r"(?i)os\.(system|popen|exec)",
    r"(?i)subprocess\.(run|call|Popen)",
    r"(?i)__import__",
]


class QuerySanitizer:
    def __init__(self, config: Optional[SanitizationConfig] = None):
        self.config = config or SanitizationConfig()
        self._injection_patterns = [re.compile(p) for p in INJECTION_PATTERNS]
        self._command_patterns = [re.compile(p) for p in SYSTEM_COMMAND_PATTERNS]

    def sanitize(self, query: str) -> str:
        if not query or not query.strip():
            raise SecurityError("Empty query", violation_type="empty_query")

        if len(query) > self.config.max_query_length:
            raise SecurityError(
                f"Query exceeds maximum length ({len(query)} > {self.config.max_query_length})",
                violation_type="query_too_long"
            )

        if self.config.block_prompt_injection:
            for pattern in self._injection_patterns:
                if pattern.search(query):
                    raise SecurityError(
                        "Potential prompt injection detected",
                        violation_type="prompt_injection"
                    )

        if self.config.block_system_commands:
            for pattern in self._command_patterns:
                if pattern.search(query):
                    raise SecurityError(
                        "Potential system command injection detected",
                        violation_type="command_injection"
                    )

        sanitized = query.strip()
        sanitized = re.sub(r'\x00', '', sanitized)
        sanitized = re.sub(r'[\x01-\x08\x0b\x0c\x0e-\x1f]', '', sanitized)

        return sanitized

    def is_safe(self, query: str) -> bool:
        try:
            self.sanitize(query)
            return True
        except SecurityError:
            return False


class PathValidator:
    def __init__(self, allowed_roots: Optional[List[str]] = None):
        self._allowed_roots: List[str] = []
        if allowed_roots:
            self._allowed_roots = [os.path.abspath(r) for r in allowed_roots]

    def add_root(self, root: str):
        self._allowed_roots.append(os.path.abspath(root))

    def validate(self, path: str) -> str:
        normalized = os.path.normpath(path)
        abs_path = os.path.abspath(normalized)

        if ".." in normalized.split(os.sep):
            raise SecurityError(
                f"Path traversal detected: {path}",
                violation_type="path_traversal"
            )

        if self._allowed_roots:
            if not any(abs_path.startswith(root) for root in self._allowed_roots):
                raise SecurityError(
                    f"Path outside allowed roots: {path}",
                    violation_type="path_outside_root"
                )

        return abs_path

    def is_valid(self, path: str) -> bool:
        try:
            self.validate(path)
            return True
        except SecurityError:
            return False


class ContextSizeLimiter:
    def __init__(self, max_tokens: int = 128000, max_chars: int = 500000, chars_per_token: float = 4.0):
        self.max_tokens = max_tokens
        self.max_chars = max_chars
        self.chars_per_token = chars_per_token

    def estimate_tokens(self, text: str) -> int:
        return int(len(text) / self.chars_per_token)

    def truncate(self, text: str) -> str:
        if len(text) <= self.max_chars:
            return text
        truncated = text[:self.max_chars]
        logger.warning(f"Context truncated from {len(text)} to {self.max_chars} chars")
        return truncated

    def check(self, text: str) -> Dict[str, Any]:
        char_count = len(text)
        estimated_tokens = self.estimate_tokens(text)
        return {
            "chars": char_count,
            "estimated_tokens": estimated_tokens,
            "within_char_limit": char_count <= self.max_chars,
            "within_token_limit": estimated_tokens <= self.max_tokens,
            "ok": char_count <= self.max_chars and estimated_tokens <= self.max_tokens,
        }


class RepoNamespaceIsolator:
    def __init__(self):
        self._namespaces: Dict[str, Set[str]] = {}
        self._cross_repo_allowed: Set[tuple] = set()

    def register_namespace(self, repo_id: str, allowed_paths: List[str]):
        self._namespaces[repo_id] = {os.path.abspath(p) for p in allowed_paths}

    def allow_cross_repo(self, source_repo: str, target_repo: str):
        self._cross_repo_allowed.add((source_repo, target_repo))

    def validate_access(self, repo_id: str, path: str) -> bool:
        if repo_id not in self._namespaces:
            return True
        abs_path = os.path.abspath(path)
        return any(abs_path.startswith(ns) for ns in self._namespaces[repo_id])

    def validate_cross_repo(self, source_repo: str, target_repo: str) -> bool:
        if source_repo == target_repo:
            return True
        return (source_repo, target_repo) in self._cross_repo_allowed

    def check_access(self, repo_id: str, path: str):
        if not self.validate_access(repo_id, path):
            raise SecurityError(
                f"Access denied: repo '{repo_id}' cannot access '{path}'",
                violation_type="namespace_violation"
            )
