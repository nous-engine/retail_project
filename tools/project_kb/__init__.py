"""Standalone Project Knowledge Base package for Team 29 Retail CV & BI."""

from tools.project_kb.config import (
    CORPUS_GLOBS,
    DAILY_REQUEST_CAP,
    DEFAULT_MODEL,
    GITHUB_BASE_URL,
    MAX_OUTPUT_TOKENS,
    MAX_QUERY_CHARS,
    POV_OPTIONS,
    POV_PROMPTS,
    SESSION_RATE_LIMIT,
)
from tools.project_kb.engine import ProjectKBEngine
from tools.project_kb.guardrails import (
    Citation,
    KBResponse,
    should_abstain_empty,
    validate_query,
    verify_and_sanitize,
)
from tools.project_kb.indexer import (
    BaseRetriever,
    Chunk,
    FTS5Retriever,
    load_corpus_chunks,
    sanitize_fts5_query,
)

__all__ = [
    "BaseRetriever",
    "CORPUS_GLOBS",
    "Chunk",
    "Citation",
    "DAILY_REQUEST_CAP",
    "DEFAULT_MODEL",
    "FTS5Retriever",
    "GITHUB_BASE_URL",
    "KBResponse",
    "MAX_OUTPUT_TOKENS",
    "MAX_QUERY_CHARS",
    "POV_OPTIONS",
    "POV_PROMPTS",
    "ProjectKBEngine",
    "SESSION_RATE_LIMIT",
    "load_corpus_chunks",
    "sanitize_fts5_query",
    "should_abstain_empty",
    "validate_query",
    "verify_and_sanitize",
]
