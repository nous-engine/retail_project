"""Grounded query engine orchestrating retrieval, Gemini JSON generation, and guardrails."""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Sequence
from datetime import UTC, date, datetime

from pydantic import ValidationError

from tools.project_kb.config import (
    DAILY_REQUEST_CAP,
    MAX_OUTPUT_TOKENS,
    POV_OPTIONS,
    POV_PROMPTS,
    get_gemini_model,
)
from tools.project_kb.guardrails import (
    KBResponse,
    parse_kb_response_json,
    should_abstain_empty,
    validate_query,
    verify_and_sanitize,
)
from tools.project_kb.indexer import BaseRetriever, Chunk
from tools.project_kb.suggestions import (
    PromptsCatalog,
    filter_retrievable_followups,
    load_prompts_catalog,
)

logger = logging.getLogger(__name__)


class ProjectKBEngine:
    """Orchestrates query validation, FTS5 retrieval, Gemini synthesis, and citation checks."""

    def __init__(
        self,
        retriever: BaseRetriever,
        api_key: str | None = None,
        model: str | None = None,
        daily_cap: int = DAILY_REQUEST_CAP,
        catalog: PromptsCatalog | None = None,
    ) -> None:
        self.retriever = retriever
        self._api_key = api_key
        self._model = model
        self.daily_cap = daily_cap
        self.catalog = catalog if catalog is not None else load_prompts_catalog()
        self._lock = threading.Lock()
        self._usage_date: date = datetime.now(UTC).date()
        self._daily_requests = 0

    @property
    def daily_requests(self) -> int:
        """Return the number of LLM requests made on the current UTC date."""
        with self._lock:
            self._reset_if_new_day()
            return self._daily_requests

    def _reset_if_new_day(self) -> None:
        today = datetime.now(UTC).date()
        if today != self._usage_date:
            self._usage_date = today
            self._daily_requests = 0

    def _consume_daily_quota(self) -> bool:
        with self._lock:
            self._reset_if_new_day()
            if self._daily_requests >= self.daily_cap:
                return False
            self._daily_requests += 1
            return True

    @staticmethod
    def _format_context(chunks: Sequence[Chunk]) -> str:
        blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            blocks.append(
                f"[Source {idx}] [CHUNK_PATH: {chunk.path} | CHUNK_HEADING: {chunk.heading}]\n"
                f"{chunk.content}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _classify_llm_error(exc: Exception) -> tuple[str, str]:
        message = str(exc)
        lowered = message.lower()
        if (
            "429" in message
            or "resource_exhausted" in lowered
            or "rate limit" in lowered
            or "quota" in lowered
        ):
            return "Rate limit hit—wait 15 seconds and retry.", "rate_limit"
        if (
            "not configured" in lowered
            or "gemini_api_key" in lowered
            or "google_api_key" in lowered
            or "api key" in lowered
            or "401" in message
            or "403" in message
        ):
            return (
                "Gemini API key is missing or unauthorized. "
                "Verify GEMINI_API_KEY (or GOOGLE_API_KEY) is configured.",
                "auth_error",
            )
        if isinstance(exc, (ValidationError, json.JSONDecodeError)) or any(
            token in lowered for token in ("json", "empty response", "truncated", "validation")
        ):
            return (
                "Model returned an invalid or truncated JSON response. "
                "Please retry or ask a narrower question.",
                "invalid_response",
            )
        return (
            f"Gemini API request failed ({type(exc).__name__}). Please retry.",
            f"llm_error:{type(exc).__name__}",
        )

    @classmethod
    def _format_llm_error(cls, exc: Exception) -> str:
        return cls._classify_llm_error(exc)[0]

    def _call_llm(self, system_instruction: str, user_prompt: str) -> KBResponse:
        api_key = (
            self._api_key
            or os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        )
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not configured.")

        from google import genai
        from google.genai import types

        model_name = self._model or get_gemini_model()
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=KBResponse,
                temperature=0.0,
                max_output_tokens=MAX_OUTPUT_TOKENS,
            ),
        )
        if isinstance(response.parsed, KBResponse):
            return response.parsed
        if not response.text:
            raise RuntimeError("Empty response received from Gemini model.")
        return parse_kb_response_json(response.text)

    def ask_with_usage(
        self,
        query: str,
        *,
        pov: str = POV_OPTIONS[0],
        allowed_scopes: set[str] | None = None,
        top_k: int = 10,
    ) -> tuple[KBResponse, bool]:
        """Answer a grounded query and report whether this request acquired daily quota."""
        top_k = max(1, min(top_k, 20))
        if pov not in POV_PROMPTS:
            logger.warning("Unknown Project KB PoV %r; falling back to %r.", pov, POV_OPTIONS[0])
            pov = POV_OPTIONS[0]

        ok, error_reason = validate_query(query)
        if not ok:
            return (
                KBResponse(
                    answer=error_reason,
                    citations=[],
                    abstained=True,
                    reason=error_reason,
                ),
                False,
            )

        scopes = allowed_scopes if allowed_scopes is not None else {"public"}
        retrieved = self.retriever.search(query, allowed_scopes=scopes, top_k=top_k)
        if should_abstain_empty(retrieved):
            return (
                KBResponse(
                    answer=(
                        "I could not find relevant information in the indexed Team 29 public "
                        "documentation to answer this question."
                    ),
                    citations=[],
                    abstained=True,
                    reason="No matching chunks retrieved.",
                ),
                False,
            )

        if not self._consume_daily_quota():
            return (
                KBResponse(
                    answer="Daily Project KB request cap reached. Please try again tomorrow.",
                    citations=[],
                    abstained=True,
                    reason="Daily request cap exceeded.",
                ),
                False,
            )

        system_instruction = POV_PROMPTS[pov]
        context_block = self._format_context(retrieved)
        user_prompt = (
            f"Question: {query.strip()}\n\n"
            f"Retrieved Context Chunks:\n{context_block}\n\n"
            "Return JSON matching KBResponse. For every citation, copy the exact CHUNK_PATH "
            "and CHUNK_HEADING strings from the [CHUNK_PATH: ... | CHUNK_HEADING: ...] tags above. "
            "When abstained is false, include 2-3 concise follow-up questions in follow_ups that "
            "can be answered from the retrieved context; when abstained is true, set follow_ups=[]."
        )

        try:
            raw_resp = self._call_llm(
                system_instruction=system_instruction, user_prompt=user_prompt
            )
        except Exception as exc:
            logger.exception("Project KB LLM call failed")
            answer_msg, error_category = self._classify_llm_error(exc)
            return (
                KBResponse(
                    answer=answer_msg,
                    citations=[],
                    abstained=True,
                    reason=error_category,
                    follow_ups=[],
                ),
                True,
            )

        verified = verify_and_sanitize(raw_resp, retrieved)
        if verified.abstained:
            return verified, True

        cited_paths = [citation.path for citation in verified.citations]
        filtered_followups = filter_retrievable_followups(
            verified.follow_ups,
            self.retriever,
            current_question=query,
            cited_paths=cited_paths,
            catalog=self.catalog,
            allowed_scopes=scopes,
            max_items=3,
        )
        return verified.model_copy(update={"follow_ups": filtered_followups}), True

    def ask(
        self,
        query: str,
        pov: str = POV_OPTIONS[0],
        allowed_scopes: set[str] | None = None,
        top_k: int = 10,
    ) -> KBResponse:
        """Answer a user query grounded strictly in retrieved public documentation."""
        response, _ = self.ask_with_usage(
            query,
            pov=pov,
            allowed_scopes=allowed_scopes,
            top_k=top_k,
        )
        return response
