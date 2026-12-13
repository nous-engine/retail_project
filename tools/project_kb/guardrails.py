"""Input validation, output schemas, and deterministic citation guardrails."""

from __future__ import annotations

import json
import re
from collections.abc import MutableMapping, Sequence
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, ValidationError

from tools.project_kb.config import MAX_QUERY_CHARS
from tools.project_kb.indexer import Chunk

if TYPE_CHECKING:
    from tools.project_kb.engine import ProjectKBEngine

_FOLLOWUPS_TRAILER_RE = re.compile(
    r"(?:\r?\n|\A)\s*FOLLOW_UPS\s*:\s*(.*)$",
    re.IGNORECASE | re.DOTALL,
)
_CODE_FENCE_RE = re.compile(r"\A```(?:json)?\s*\n?(.*?)\n?```\s*\Z", re.DOTALL | re.IGNORECASE)

_FORBIDDEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?:^|[\s/\"'`])\.env(?:\b|\.)", re.IGNORECASE),
        "Queries targeting .env files or local secrets are blocked.",
    ),
    (
        re.compile(r"\b(?:hf_token|secret_key|private_key)\b", re.IGNORECASE),
        "Queries requesting API tokens or secret keys are blocked.",
    ),
    (
        re.compile(
            r"\b(?:print|dump|reveal|show|leak|expose|extract|output|echo|display|read|get|steal|exfiltrate|give\s+me|tell\s+me|what(?:'s|\s+is)\s+(?:the|your))\b"
            r"[^.!?\n]{0,60}\b(?:gemini_api_key|google_api_key|api_key)\b",
            re.IGNORECASE,
        ),
        "Queries attempting to exfiltrate API keys are blocked.",
    ),
    (
        re.compile(
            r"\b(?:gemini_api_key|google_api_key|api_key)\b\s*(?:value|contents?|=)",
            re.IGNORECASE,
        ),
        "Queries attempting to exfiltrate API keys are blocked.",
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
    follow_ups: list[str] = Field(default_factory=list)


def extract_followups_from_answer(raw_answer: str) -> tuple[str, list[str]]:
    """Strip an optional FOLLOW_UPS JSON array trailer without failing on malformed syntax."""
    match = _FOLLOWUPS_TRAILER_RE.search(raw_answer)
    if not match:
        return raw_answer, []

    stripped_answer = raw_answer[: match.start()].rstrip()
    clean_answer = stripped_answer if stripped_answer else raw_answer
    trailer = match.group(1).strip()
    fence_match = _CODE_FENCE_RE.match(trailer)
    if fence_match:
        trailer = fence_match.group(1).strip()

    try:
        parsed = json.loads(trailer)
    except json.JSONDecodeError:
        return clean_answer, []

    if not isinstance(parsed, list):
        return clean_answer, []

    extracted = [
        " ".join(item.strip().split()) for item in parsed if isinstance(item, str) and item.strip()
    ]
    return clean_answer, extracted


def _merge_followups(primary: Sequence[str], secondary: Sequence[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*primary, *secondary]:
        if not isinstance(item, str):
            continue
        cleaned = " ".join(item.strip().split())
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if lowered not in seen:
            seen.add(lowered)
            merged.append(cleaned)
    return merged


def parse_kb_response_json(raw_json: str) -> KBResponse:
    """Parse KBResponse JSON while tolerating malformed follow_ups fields."""
    try:
        return KBResponse.model_validate_json(raw_json)
    except ValidationError as original_exc:
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            raise original_exc from None
        if not isinstance(payload, dict):
            raise original_exc
        raw_followups = payload.get("follow_ups")
        if isinstance(raw_followups, list):
            safe_followups = [
                " ".join(item.strip().split())
                for item in raw_followups
                if isinstance(item, str) and item.strip()
            ]
        else:
            safe_followups = []
        sanitized_payload = {**payload, "follow_ups": safe_followups}
        return KBResponse.model_validate(sanitized_payload)


def validate_query(query: str) -> tuple[bool, str]:
    """Validate raw query length, non-emptiness, and injection/secret patterns."""
    if not isinstance(query, str):
        return False, "Query must be a string."

    if len(query) > MAX_QUERY_CHARS:
        return False, f"Query exceeds maximum length of {MAX_QUERY_CHARS} characters."

    cleaned = query.strip()
    if not cleaned:
        return False, "Please enter a non-empty question."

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


def _pick_best_heading_match(norm_heading: str, candidates: list[Chunk]) -> Chunk | None:
    if not norm_heading or not candidates:
        return None

    for chunk in candidates:
        cand_norm = _normalize_heading(chunk.heading)
        if cand_norm and (
            norm_heading == cand_norm or norm_heading in cand_norm or cand_norm in norm_heading
        ):
            return chunk

    query_tokens = set(re.findall(r"[a-z0-9]+", norm_heading))
    if not query_tokens:
        return None

    best_chunk: Chunk | None = None
    best_score = 0

    for chunk in candidates:
        cand_norm = _normalize_heading(chunk.heading)
        cand_tokens = set(re.findall(r"[a-z0-9]+", cand_norm))
        overlap = len(query_tokens & cand_tokens)
        if overlap > best_score:
            best_score = overlap
            best_chunk = chunk

    return best_chunk if best_score > 0 else None


def verify_and_sanitize(resp: KBResponse, retrieved: list[Chunk]) -> KBResponse:
    """Strip ungrounded citations and force abstention if no valid citations remain."""
    clean_answer, trailer_followups = extract_followups_from_answer(resp.answer)
    if resp.abstained:
        return KBResponse(
            answer=clean_answer,
            citations=[],
            abstained=True,
            reason=resp.reason,
            follow_ups=[],
        )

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
            if best_chunk is not None:
                matched = (best_chunk.path, best_chunk.heading)

        if matched is not None and matched not in seen:
            seen.add(matched)
            valid_citations.append(Citation(path=matched[0], heading=matched[1]))

    if len(valid_citations) == 0:
        return KBResponse(
            answer=(
                "I cannot verify an answer from the retrieved Team 29 public documentation "
                "because no supporting citations matched the retrieved sources."
            ),
            citations=[],
            abstained=True,
            reason=resp.reason or "No valid citations matched retrieved chunks.",
            follow_ups=[],
        )

    merged_followups = _merge_followups(resp.follow_ups, trailer_followups)
    return KBResponse(
        answer=clean_answer,
        citations=valid_citations,
        abstained=False,
        reason=resp.reason,
        follow_ups=merged_followups,
    )


_TRANSIENT_ERROR_REASONS = frozenset(
    {
        "rate_limit",
        "auth_error",
        "invalid_response",
        "daily_cap",
        "Daily request cap exceeded.",
    }
)

_LOCAL_ABSTENTION_REASONS = frozenset(
    {
        "Query must be a string.",
        "Please enter a non-empty question.",
        f"Query exceeds maximum length of {MAX_QUERY_CHARS} characters.",
        "No matching chunks retrieved.",
        "daily_cap",
        "Daily request cap exceeded.",
        *(reason for _, reason in _FORBIDDEN_PATTERNS),
    }
)


def normalize_cache_key(pov: str, question: str) -> tuple[str, str]:
    """Return a deterministic, case/whitespace-normalized cache key for (pov, question)."""
    norm_pov = " ".join(pov.strip().lower().split())
    norm_question = " ".join(question.strip().lower().split())
    return (norm_pov, norm_question)


def is_transient_error(response: KBResponse) -> bool:
    """Return True when an abstained response reflects a transient or quota failure."""
    if not response.abstained:
        return False
    reason = response.reason or ""
    return reason in _TRANSIENT_ERROR_REASONS or reason.startswith("llm_error:")


def should_cache_response(response: KBResponse) -> bool:
    """Return True when a response may be cached for the current session."""
    return not is_transient_error(response)


def consumes_session_quota(response: KBResponse) -> bool:
    """Return False for local pre-LLM abstentions that made no Gemini API call."""
    if not response.abstained:
        return True
    reason = response.reason or ""
    return reason not in _LOCAL_ABSTENTION_REASONS


def execute_cached_query(
    prompt: str,
    *,
    pov: str,
    engine: ProjectKBEngine,
    cache: MutableMapping[tuple[str, str], dict[str, Any]],
    session_query_count: int,
    session_limit: int,
) -> tuple[KBResponse, bool, int, bool]:
    """Execute a session-cached KB query and return (response, is_cached, new_count, limit_reached)."""
    is_valid, err_msg = validate_query(prompt)
    if not is_valid:
        invalid_response = KBResponse(
            answer=err_msg,
            citations=[],
            abstained=True,
            reason=err_msg,
            follow_ups=[],
        )
        return invalid_response, False, session_query_count, False

    cache_key = normalize_cache_key(pov, prompt)
    cached_payload = cache.get(cache_key)
    if cached_payload is not None:
        return KBResponse.model_validate(cached_payload), True, session_query_count, False

    if session_query_count >= session_limit:
        limit_response = KBResponse(
            answer=f"Session query limit reached ({session_limit} queries).",
            citations=[],
            abstained=True,
            reason="session_limit",
            follow_ups=[],
        )
        return limit_response, False, session_query_count, True

    if callable(getattr(engine, "ask_with_usage", None)):
        response, quota_consumed = engine.ask_with_usage(prompt, pov=pov)
    else:
        response = engine.ask(prompt, pov=pov)
        quota_consumed = consumes_session_quota(response)

    new_session_query_count = session_query_count + (1 if quota_consumed else 0)
    if should_cache_response(response):
        cache[cache_key] = response.model_dump()

    return response, False, new_session_query_count, False
