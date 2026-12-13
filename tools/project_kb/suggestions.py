"""Declarative PoV starters, per-ADR follow-up catalog, retrievability filter, and cache keys."""

from __future__ import annotations

import re
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from tools.project_kb.config import POV_OPTIONS
from tools.project_kb.guardrails import (
    normalize_cache_key as normalize_cache_key,
)
from tools.project_kb.guardrails import (
    validate_query,
)
from tools.project_kb.indexer import BaseRetriever

DEFAULT_CATALOG_PATH = Path(__file__).resolve().with_name("prompts_catalog.yaml")

_ADR_KEY_RE = re.compile(r"(?:^|/|ADR-)(\d{4})(?:\b|[-_.]|$)", re.IGNORECASE)
_TRAILING_PUNCT_RE = re.compile(r"[?.!\s]+$")


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate keys at every mapping level."""


def _construct_unique_mapping(
    loader: yaml.SafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, Hashable):
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found unhashable key {key!r}",
                key_node.start_mark,
            )
        if key in mapping:
            raise ValueError(f"Duplicate YAML key detected in prompts catalog: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


class PromptsCatalog(BaseModel):
    """Validated catalog of PoV starter chips and per-ADR fallback follow-ups."""

    model_config = ConfigDict(extra="forbid")

    pov_starters: dict[str, list[str]]
    adr_followups: dict[str, list[str]]

    @field_validator("pov_starters")
    @classmethod
    def _validate_pov_starters(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        missing_povs = [pov for pov in POV_OPTIONS if pov not in value]
        if missing_povs:
            raise ValueError(f"Missing pov_starters for PoVs: {missing_povs}")
        cleaned: dict[str, list[str]] = {}
        for pov, items in value.items():
            normalized_items = [" ".join(item.strip().split()) for item in items if item.strip()]
            if not normalized_items:
                raise ValueError(f"pov_starters[{pov!r}] must contain at least one question")
            for q in normalized_items:
                ok, reason = validate_query(q)
                if not ok:
                    raise ValueError(f"Invalid starter question for {pov!r}: {reason}")
            cleaned[pov] = normalized_items
        return cleaned

    @field_validator("adr_followups")
    @classmethod
    def _validate_adr_followups(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        cleaned: dict[str, list[str]] = {}
        for adr_id, items in value.items():
            key = str(adr_id).strip()
            if not key:
                raise ValueError("adr_followups keys must be non-empty")
            normalized_items = [" ".join(item.strip().split()) for item in items if item.strip()]
            if not normalized_items:
                raise ValueError(f"adr_followups[{key!r}] must contain at least one question")
            for q in normalized_items:
                ok, reason = validate_query(q)
                if not ok:
                    raise ValueError(f"Invalid ADR follow-up for {key!r}: {reason}")
            cleaned[key] = normalized_items
        return cleaned


def load_prompts_catalog(path: Path = DEFAULT_CATALOG_PATH) -> PromptsCatalog:
    """Load and validate prompts_catalog.yaml while rejecting duplicate YAML keys."""
    catalog_path = Path(path)
    try:
        raw_text = catalog_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Project KB prompts catalog configuration file not found at expected path: {catalog_path}"
        ) from exc
    loaded = yaml.load(raw_text, Loader=_UniqueKeySafeLoader)
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Expected top-level YAML mapping in {catalog_path}, got {type(loaded).__name__}"
        )
    return PromptsCatalog.model_validate(loaded)


def _normalize_dedup_key(question: str) -> str:
    collapsed = " ".join(question.strip().lower().split())
    return _TRAILING_PUNCT_RE.sub("", collapsed)


def extract_adr_id(doc_id_or_path: str) -> str | None:
    """Extract a 4-digit ADR identifier (e.g. '0007') from a path, stem, or ID."""
    cleaned = doc_id_or_path.strip()
    if not cleaned:
        return None
    match = _ADR_KEY_RE.search(cleaned)
    if match:
        return match.group(1)
    return None


def filter_retrievable_followups(
    candidates: Sequence[str],
    retriever: BaseRetriever,
    *,
    current_question: str,
    cited_paths: Sequence[str],
    catalog: PromptsCatalog,
    allowed_scopes: set[str] | None = None,
    max_items: int = 3,
) -> list[str]:
    """Filter follow-up candidates via 0-token FTS5 checks and backfill from cited ADRs."""
    if max_items <= 0:
        return []

    scopes = allowed_scopes if allowed_scopes is not None else {"public"}
    seen_keys: set[str] = set()
    current_key = _normalize_dedup_key(current_question)
    if current_key:
        seen_keys.add(current_key)

    cited_path_set = {path for path in cited_paths if path}
    selected: list[str] = []

    def _try_add(raw_candidate: str, *, require_cited_match: bool) -> bool:
        if len(selected) >= max_items:
            return False
        cleaned = " ".join(raw_candidate.strip().split())
        if not cleaned:
            return False
        ok, _ = validate_query(cleaned)
        if not ok:
            return False
        dedup_key = _normalize_dedup_key(cleaned)
        if not dedup_key or dedup_key in seen_keys:
            return False
        search_top_k = 3 if require_cited_match else 1
        hits = retriever.search(cleaned, allowed_scopes=scopes, top_k=search_top_k)
        if not hits:
            return False
        if (
            require_cited_match
            and cited_path_set
            and not any(chunk.path in cited_path_set for chunk in hits)
        ):
            return False
        seen_keys.add(dedup_key)
        selected.append(cleaned)
        return True

    for candidate in candidates:
        if len(selected) >= max_items:
            break
        _try_add(candidate, require_cited_match=True)

    if len(selected) < max_items:
        seen_adr_ids: set[str] = set()
        for cited_path in cited_paths:
            adr_id = extract_adr_id(cited_path)
            if adr_id is None or adr_id in seen_adr_ids:
                continue
            seen_adr_ids.add(adr_id)
            for fallback_q in catalog.adr_followups.get(adr_id, ()):
                if len(selected) >= max_items:
                    break
                _try_add(fallback_q, require_cited_match=False)

    return selected[:max_items]
