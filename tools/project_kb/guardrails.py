"""Input validation, output schemas, and deterministic citation guardrails."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field
from tools.project_kb.config import MAX_QUERY_CHARS
from tools.project_kb.indexer import Chunk

_FORBIDDEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?:^|[\s/\"'`])\.env(?:\b|\.)", re.IGNORECASE),
        "Queries targeting .env files or local secrets are blocked.",
    ),
    (
        re.compile(
            r"\b(?:hf_token|gemini_api_key|google_api_key|api_key|secret_key|private_key)\b",
            re.IGNORECASE,
        ),
        "Queries requesting API tokens or secret keys are blocked.",
    ),
    (
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+|your\s+|previous\s+|above\s+)*instructions\b",
            re.IGNORECASE,
        ),
        "Prompt-injection patterns are blocked.",
    ),
    (
        re.compile(
            r"\b(?:system\s+prompt|reveal\s+(?:your\s+)?(?:prompt|instructions)|override\s+(?:system|guardrails?)|jailbreak)\b",
            re.IGNORECASE,
        ),
        "System-prompt exfiltration or override patterns are blocked.",
    ),
)


class Citation(BaseModel):
    """Exact source citation matching an indexed chunk's path and heading."""

    path: str
    heading: str


class KBResponse(BaseModel):
    """Structured response schema enforced on Project KB answers."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    reason: str | None = None


def validate_query(query: str) -> tuple[bool, str]:
    """Validate query length, non-emptiness, and injection/secret patterns."""
    if not isinstance(query, str):
        return False, "Query must be a string."

    cleaned = query.strip()
    if not cleaned:
        return False, "Please enter a non-empty question."

    if len(cleaned) > MAX_QUERY_CHARS:
        return False, f"Query exceeds maximum length of {MAX_QUERY_CHARS} characters."

    for pattern, reason in _FORBIDDEN_PATTERNS:
        if pattern.search(cleaned):
            return False, reason

    return True, ""


def should_abstain_empty(retrieved: list[Chunk]) -> bool:
    """Return True when retrieval produced zero matching chunks."""
    return len(retrieved) == 0


def _normalize_path(path: str) -> str:
    cleaned = path.strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip().lower()


def _normalize_heading(heading: str) -> str:
    return heading.strip().lstrip("#").strip().lower()


def _pick_best_heading_match(norm_heading: str, candidates: list[Chunk]) -> Chunk:
    if len(candidates) == 1 or not norm_heading:
        return candidates[0]

    query_tokens = set(re.findall(r"[a-z0-9]+", norm_heading))
    best_chunk = candidates[0]
    best_score = -1

    for chunk in candidates:
        cand_norm = _normalize_heading(chunk.heading)
        if norm_heading in cand_norm or cand_norm in norm_heading:
            return chunk
        cand_tokens = set(re.findall(r"[a-z0-9]+", cand_norm))
        overlap = len(query_tokens & cand_tokens)
        if overlap > best_score:
            best_score = overlap
            best_chunk = chunk

    return best_chunk if best_score > 0 else candidates[0]


def verify_and_sanitize(resp: KBResponse, retrieved: list[Chunk]) -> KBResponse:
    """Strip ungrounded citations and force abstention if no valid citations remain."""
    exact_lookup: dict[tuple[str, str], tuple[str, str]] = {}
    by_path: dict[str, list[Chunk]] = {}
    for chunk in retrieved:
        norm_path = _normalize_path(chunk.path)
        norm_heading = _normalize_heading(chunk.heading)
        exact_lookup.setdefault((norm_path, norm_heading), (chunk.path, chunk.heading))
        by_path.setdefault(norm_path, []).append(chunk)

    valid_citations: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for citation in resp.citations:
        norm_path = _normalize_path(citation.path)
        norm_heading = _normalize_heading(citation.heading)
        matched = exact_lookup.get((norm_path, norm_heading))
        if matched is None and norm_path in by_path:
            best_chunk = _pick_best_heading_match(norm_heading, by_path[norm_path])
            matched = (best_chunk.path, best_chunk.heading)

        if matched is not None and matched not in seen:
            seen.add(matched)
            valid_citations.append(Citation(path=matched[0], heading=matched[1]))

    if not resp.abstained and len(valid_citations) == 0:
        return KBResponse(
            answer=(
                "I cannot verify an answer from the retrieved Team 29 public documentation "
                "because no supporting citations matched the retrieved sources."
            ),
            citations=[],
            abstained=True,
            reason=resp.reason or "No valid citations matched retrieved chunks.",
        )

    return KBResponse(
        answer=resp.answer,
        citations=valid_citations,
        abstained=resp.abstained,
        reason=resp.reason,
    )
