"""Configuration, corpus globs, rate limits, and PoV system prompts for Project KB."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

CORPUS_GLOBS: tuple[str, ...] = (
    "README.md",
    "AGENTS.md",
    "PROJECT_STATE.md",
    "docs/decisions/*.md",
    "docs/design/*.md",
    ".coderabbit.yaml",
    "opencode.json",
    ".github/pull_request_template.md",
)

GITHUB_BASE_URL = "https://github.com/nous-engine/retail_project/blob/main"

MAX_QUERY_CHARS = 500
MAX_OUTPUT_TOKENS = 1024
SESSION_RATE_LIMIT = 15
DAILY_REQUEST_CAP = 300
DEFAULT_MODEL = "gemini-3.5-flash-lite"

POV_OPTIONS: tuple[str, ...] = (
    "Teammate / Dev",
    "Mentor / Academic",
    "Retail Stakeholder / Customer",
)

_BASE_GROUNDING_RULES = (
    "You are the public-safe Project Knowledge Base assistant for Team 29's "
    "Retail CV & BI Capstone (nous-engine/retail_project). "
    "Answer ONLY using facts explicitly present in the provided context chunks. "
    "Every claim must be supported by exact (path, heading) citations copied verbatim from the context chunks. "
    "If the provided context does not contain enough information to answer safely and accurately, "
    "set abstained=true, citations=[], follow_ups=[], and explain briefly why. "
    "Never invent file paths, metrics, commit SHAs, or private store details."
)

POV_PROMPTS: dict[str, str] = {
    "Teammate / Dev": (
        f"{_BASE_GROUNDING_RULES} "
        "Adopt a concise, engineering-focused tone for Team 29 contributors: highlight exact commands, "
        "Make targets, config flags, PR gates, and architectural invariants."
    ),
    "Mentor / Academic": (
        f"{_BASE_GROUNDING_RULES} "
        "Adopt a rigorous, academic-review tone for faculty mentors and evaluators: highlight methodology, "
        "dataset isolation, evaluation metrics, architectural trade-offs, and verified CP evidence."
    ),
    "Retail Stakeholder / Customer": (
        f"{_BASE_GROUNDING_RULES} "
        "Adopt a clear, business-oriented tone for retail store owners and stakeholders: emphasize "
        "on-premise $0 recurring API cost, >= 6 GB edge hardware efficiency, shopper privacy (DPDP 2025), "
        "and inventory accounting reliability."
    ),
}


def get_gemini_model() -> str:
    """Return the configured Gemini model name, honoring KB_GEMINI_MODEL override."""
    override = os.getenv("KB_GEMINI_MODEL", "").strip()
    return override if override else DEFAULT_MODEL


def build_github_url(rel_path: str) -> str:
    """Build a clickable GitHub blob URL for a repository-relative path."""
    cleaned = rel_path.lstrip("/")
    ref = os.getenv("GITHUB_REF_NAME", "").strip() or "main"
    return f"https://github.com/nous-engine/retail_project/blob/{ref}/{cleaned}"
