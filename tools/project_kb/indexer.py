"""Corpus chunking, YAML frontmatter parsing, and SQLite FTS5 BM25 retriever."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import subprocess
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, Field

from tools.project_kb.config import CORPUS_GLOBS

logger = logging.getLogger(__name__)

_ALLOWED_VISIBILITY = frozenset({"public", "internal"})

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
_FRONTMATTER_START_RE = re.compile(r"\A---[ \t]*(?:\r?\n|$)")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "done",
        "during",
        "explain",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "our",
        "s",
        "should",
        "taken",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


class Chunk(BaseModel):
    """A single indexed documentation or configuration chunk."""

    chunk_id: str
    path: str
    heading: str
    content: str
    visibility: str = "public"
    audience: list[str] = Field(default_factory=lambda: ["dev", "mentor", "customer"])


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Extract YAML frontmatter metadata and return (metadata, remaining_body)."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        if _FRONTMATTER_START_RE.match(text):
            logger.warning("Unterminated YAML frontmatter; defaulting visibility to 'internal'.")
            return {"visibility": "internal"}, text
        return {}, text
    raw_yaml = match.group(1)
    body = text[match.end() :]
    try:
        loaded = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        logger.warning("Malformed YAML frontmatter; defaulting visibility to 'internal': %s", exc)
        return {"visibility": "internal"}, body
    if not isinstance(loaded, dict):
        logger.warning("Non-dict YAML frontmatter; defaulting visibility to 'internal'.")
        return {"visibility": "internal"}, body

    if "visibility" in loaded:
        raw_vis = loaded["visibility"]
        vis = raw_vis.strip().lower() if isinstance(raw_vis, str) else ""
        if vis not in _ALLOWED_VISIBILITY:
            logger.warning(
                "Unrecognized frontmatter visibility %r; defaulting to 'internal'.",
                raw_vis,
            )
            loaded = {**loaded, "visibility": "internal"}
        else:
            loaded = {**loaded, "visibility": vis}
    return loaded, body


def _normalize_audience(raw: Any) -> list[str]:
    if isinstance(raw, list):
        items = [str(item).strip() for item in raw if str(item).strip()]
        return items or ["dev", "mentor", "customer"]
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    return ["dev", "mentor", "customer"]


def split_markdown_chunks(rel_path: str, text: str) -> list[Chunk]:
    """Parse frontmatter and split a Markdown document strictly by ## / ### headings."""
    meta, body = parse_frontmatter(text)
    if "visibility" in meta:
        raw_vis = meta["visibility"]
        visibility = raw_vis.strip().lower() if isinstance(raw_vis, str) else ""
        if visibility not in _ALLOWED_VISIBILITY:
            logger.warning(
                "Unrecognized visibility %r in %s; defaulting to 'internal'.",
                raw_vis,
                rel_path,
            )
            visibility = "internal"
    else:
        visibility = "public"
    audience = _normalize_audience(meta.get("audience"))

    doc_id = str(meta.get("id") or "").strip()
    doc_title = str(meta.get("title") or "").strip()
    if doc_id and doc_title:
        meta_header = f"{doc_id}: {doc_title}"
    elif doc_id:
        meta_header = doc_id
    elif doc_title:
        meta_header = doc_title
    else:
        meta_header = ""

    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []
    seen_sub_heading = False
    in_fence = False

    for line in body.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        if not in_fence:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                if level == 1 and not seen_sub_heading and not current_lines:
                    current_heading = title
                    current_lines.append(line)
                    continue
                if level in (2, 3):
                    if any(ln.strip() for ln in current_lines):
                        sections.append((current_heading, current_lines))
                    current_heading = title
                    current_lines = [line]
                    seen_sub_heading = True
                    continue

        current_lines.append(line)

    if any(ln.strip() for ln in current_lines):
        sections.append((current_heading, current_lines))

    chunks: list[Chunk] = []
    for idx, (heading, lines) in enumerate(sections):
        content = "\n".join(lines).strip()
        if not content:
            continue
        if not chunks and meta_header:
            content = f"{meta_header}\n\n{content}"
        chunks.append(
            Chunk(
                chunk_id=f"{rel_path}::{idx}::{heading}",
                path=rel_path,
                heading=heading,
                content=content,
                visibility=visibility,
                audience=audience,
            )
        )
    return chunks


def chunk_file(repo_root: Path, file_path: Path) -> list[Chunk]:
    """Convert a single Markdown, YAML, or JSON file into indexed Chunk records."""
    rel_path = file_path.relative_to(repo_root).as_posix()
    text = file_path.read_text(encoding="utf-8")
    if not text.strip():
        return []

    suffix = file_path.suffix.lower()
    if suffix in {".yaml", ".yml", ".json"}:
        return [
            Chunk(
                chunk_id=f"{rel_path}::0::{file_path.name}",
                path=rel_path,
                heading=file_path.name,
                content=text.strip(),
                visibility="public",
                audience=["dev", "mentor", "customer"],
            )
        ]

    return split_markdown_chunks(rel_path, text)


def _get_git_tracked_paths(root: Path) -> set[str] | None:
    """Return POSIX relative paths tracked by git under root, or None if unavailable."""
    if not (root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Unable to inspect git-tracked files under %s: %s", root, exc)
        return None

    tracked: set[str] = set()
    for raw_entry in proc.stdout.split(b"\x00"):
        if not raw_entry:
            continue
        try:
            tracked.add(raw_entry.decode("utf-8"))
        except UnicodeDecodeError as exc:
            logger.warning("Non-UTF-8 git path under %s: %s", root, exc)
            return None
    return tracked


def load_corpus_chunks(
    repo_root: Path | str,
    globs: Sequence[str] = CORPUS_GLOBS,
) -> tuple[list[Chunk], int]:
    """Load and chunk all matching corpus files relative to repo_root."""
    root = Path(repo_root).resolve()
    tracked_paths = _get_git_tracked_paths(root)
    seen_paths: set[Path] = set()
    files: list[Path] = []
    for pattern in globs:
        for match in sorted(root.glob(pattern)):
            resolved = match.resolve()
            if resolved.is_file() and resolved not in seen_paths:
                seen_paths.add(resolved)
                files.append(resolved)

    all_chunks: list[Chunk] = []
    for file_path in files:
        file_chunks = chunk_file(root, file_path)
        if tracked_paths is not None:
            rel_path = file_path.relative_to(root).as_posix()
            if rel_path not in tracked_paths:
                logger.warning(
                    "Untracked corpus file %s; overriding visibility to 'internal'.",
                    rel_path,
                )
                file_chunks = [
                    chunk.model_copy(update={"visibility": "internal"}) for chunk in file_chunks
                ]
        all_chunks.extend(file_chunks)
    return all_chunks, len(files)


def sanitize_fts5_query(query: str) -> str:
    """Convert an arbitrary user query into a safe FTS5 MATCH expression."""
    raw_tokens = _TOKEN_RE.findall(query)
    if not raw_tokens:
        return ""

    filtered = [tok for tok in raw_tokens if tok.lower() not in _STOPWORDS]
    tokens = filtered if filtered else raw_tokens

    unique_tokens: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        lowered = tok.lower()
        if lowered not in seen:
            seen.add(lowered)
            unique_tokens.append(tok)

    return " OR ".join(f'"{tok}"' for tok in unique_tokens)


class BaseRetriever(ABC):
    """Abstract retriever interface for Project KB backends."""

    @abstractmethod
    def search(self, query: str, allowed_scopes: set[str], top_k: int = 10) -> list[Chunk]:
        """Return up to top_k matching chunks permitted within allowed_scopes."""


class FTS5Retriever(BaseRetriever):
    """In-memory SQLite FTS5 BM25 retriever with SQL-level visibility enforcement."""

    def __init__(self, chunks: Sequence[Chunk] | None = None) -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._closed = False
        self._init_schema()
        self._paths: set[str] = set()
        self._chunk_count = 0
        if chunks:
            self.add_chunks(chunks)

    def __enter__(self) -> Self:
        """Enter context manager returning this retriever instance."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Close the underlying SQLite connection on context exit."""
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection if still open."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE chunks (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT UNIQUE NOT NULL,
                    path TEXT NOT NULL,
                    heading TEXT NOT NULL,
                    content TEXT NOT NULL,
                    visibility TEXT NOT NULL,
                    audience TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    path,
                    heading,
                    content,
                    content='chunks',
                    content_rowid='rowid',
                    tokenize='unicode61'
                )
                """
            )

    @classmethod
    def from_repo(
        cls,
        repo_root: Path | str,
        globs: Sequence[str] = CORPUS_GLOBS,
    ) -> FTS5Retriever:
        """Build an FTS5Retriever directly from files matching corpus globs."""
        chunks, _ = load_corpus_chunks(repo_root=repo_root, globs=globs)
        return cls(chunks=chunks)

    @property
    def file_count(self) -> int:
        """Number of distinct repository files indexed."""
        return len(self._paths)

    @property
    def chunk_count(self) -> int:
        """Total number of chunks indexed."""
        return self._chunk_count

    def add_chunk(self, chunk: Chunk) -> None:
        """Insert a single Chunk into the SQLite metadata and FTS5 index."""
        self.add_chunks([chunk])

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Insert multiple Chunks into the SQLite metadata and FTS5 index."""
        if not chunks:
            return
        with self._lock, self._conn:
            for chunk in chunks:
                cursor = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO chunks (chunk_id, path, heading, content, visibility, audience)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.path,
                        chunk.heading,
                        chunk.content,
                        chunk.visibility.strip().lower(),
                        json.dumps(chunk.audience),
                    ),
                )
                if cursor.rowcount == 0:
                    continue
                rowid = cursor.lastrowid
                self._conn.execute(
                    """
                    INSERT INTO chunks_fts (rowid, path, heading, content)
                    VALUES (?, ?, ?, ?)
                    """,
                    (rowid, chunk.path, chunk.heading, chunk.content),
                )
                self._paths.add(chunk.path)
                self._chunk_count += 1

    def search(self, query: str, allowed_scopes: set[str], top_k: int = 10) -> list[Chunk]:
        """Search indexed chunks using BM25, filtering visibility inside SQL."""
        if top_k <= 0 or not allowed_scopes:
            return []

        fts_query = sanitize_fts5_query(query)
        if not fts_query:
            return []

        normalized_scopes = sorted(
            {scope.strip().lower() for scope in allowed_scopes if scope.strip()}
        )
        if not normalized_scopes:
            return []

        placeholders = ", ".join("?" for _ in normalized_scopes)
        sql = f"""
            SELECT c.chunk_id, c.path, c.heading, c.content, c.visibility, c.audience
            FROM chunks_fts
            JOIN chunks c ON chunks_fts.rowid = c.rowid
            WHERE chunks_fts MATCH ?
              AND c.visibility IN ({placeholders})
            ORDER BY bm25(chunks_fts, 1.5, 2.0, 1.0)
            LIMIT ?
        """
        params: list[Any] = [fts_query, *normalized_scopes, top_k]

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        results: list[Chunk] = []
        for chunk_id, path, heading, content, visibility, audience_json in rows:
            results.append(
                Chunk(
                    chunk_id=chunk_id,
                    path=path,
                    heading=heading,
                    content=content,
                    visibility=visibility,
                    audience=json.loads(audience_json),
                )
            )
        return results
