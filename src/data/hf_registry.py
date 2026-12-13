"""Team 29 Private Hugging Face Hub Artifact Registry Helper.

Handles pushing and pulling heavy binary artifacts (YOLO weights, FAISS
indices, calibrated threshold JSONs) pinned to exact commit SHAs so Git stays
clean and Kaggle/local training runs remain reproducible across all 4 laptops.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_HF_REPO_ID = "nous-engine/retail-cv-bi-artifacts"
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _resolve_token(token: str | None) -> str:
    """Resolve HF token from explicit argument or HF_TOKEN env var, failing fast if blank."""
    resolved = token if token is not None else os.getenv("HF_TOKEN")
    if resolved is None or not resolved.strip():
        raise ValueError(
            "HF_TOKEN is missing or blank. Set HF_TOKEN in .env/environment or pass token explicitly."
        )
    return resolved.strip()


def _validate_path_in_repo(path_in_repo: str) -> str:
    """Reject blank, leading-slash, or path-traversal repository paths."""
    if not path_in_repo or not path_in_repo.strip():
        raise ValueError("path_in_repo must be a non-empty relative path.")
    cleaned = path_in_repo.strip()
    if cleaned.startswith("/") or cleaned.startswith("\\"):
        raise ValueError(f"path_in_repo must be relative (cannot start with '/'): {path_in_repo!r}")
    if ".." in cleaned:
        raise ValueError(f"path_in_repo must not contain '..': {path_in_repo!r}")
    return cleaned


def push_artifact(
    local_path: Path,
    path_in_repo: str,
    commit_message: str,
    repo_id: str | None = None,
    token: str | None = None,
) -> str:
    """Upload a local artifact to the private Team 29 HF Hub repo and return commit URL."""
    clean_repo_path = _validate_path_in_repo(path_in_repo)
    resolved_token = _resolve_token(token)
    if not local_path.is_file():
        raise FileNotFoundError(f"Artifact not found: {local_path}")

    from huggingface_hub import HfApi

    resolved_repo = (repo_id or os.getenv("HF_REPO_ID") or DEFAULT_HF_REPO_ID).strip()
    api = HfApi(token=resolved_token)
    info = api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=clean_repo_path,
        repo_id=resolved_repo,
        repo_type="model",
        commit_message=commit_message,
    )
    return str(info.commit_url)


def pull_artifact(
    path_in_repo: str,
    revision: str,
    local_dir: Path,
    repo_id: str | None = None,
    token: str | None = None,
    require_pinned: bool = True,
) -> Path:
    """Download a pinned artifact revision (commit SHA or tag) from private HF Hub."""
    clean_repo_path = _validate_path_in_repo(path_in_repo)
    resolved_token = _resolve_token(token)

    rev = revision.strip() if revision else ""
    if require_pinned:
        if not _COMMIT_SHA_RE.fullmatch(rev):
            raise ValueError(
                "pull_artifact requires a 40-char lowercase hex commit SHA when "
                f"require_pinned=True, got {revision!r}"
            )
    elif not rev:
        raise ValueError("revision must be non-empty.")
    elif rev.lower() == "main":
        logger.warning(
            "Pulling unpinned revision '%s'. Pin an exact commit SHA for reproducible evals.",
            revision,
        )

    from huggingface_hub import hf_hub_download

    resolved_repo = (repo_id or os.getenv("HF_REPO_ID") or DEFAULT_HF_REPO_ID).strip()
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=resolved_repo,
        filename=clean_repo_path,
        revision=rev,
        repo_type="model",
        local_dir=str(local_dir),
        token=resolved_token,
    )
    return Path(downloaded)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.hf_registry",
        description="Push/pull pinned binary artifacts to Team 29 private Hugging Face Hub.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_push = sub.add_parser("push", help="Upload a weight/FAISS artifact to private HF Hub.")
    p_push.add_argument("--local-path", type=Path, required=True)
    p_push.add_argument("--path-in-repo", type=str, required=True)
    p_push.add_argument("--message", type=str, required=True)
    p_push.add_argument("--repo-id", type=str, default=None)

    p_pull = sub.add_parser("pull", help="Download a commit-pinned artifact from private HF Hub.")
    p_pull.add_argument("--path-in-repo", type=str, required=True)
    p_pull.add_argument("--revision", type=str, required=True)
    p_pull.add_argument("--local-dir", type=Path, default=Path("checkpoints"))
    p_pull.add_argument("--repo-id", type=str, default=None)
    p_pull.add_argument("--allow-unpinned", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for HF Hub registry sync."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)
    if args.command == "push":
        url = push_artifact(
            local_path=args.local_path,
            path_in_repo=args.path_in_repo,
            commit_message=args.message,
            repo_id=args.repo_id,
        )
        logger.info("Uploaded artifact -> %s", url)
        return 0
    if args.command == "pull":
        out = pull_artifact(
            path_in_repo=args.path_in_repo,
            revision=args.revision,
            local_dir=args.local_dir,
            repo_id=args.repo_id,
            require_pinned=not args.allow_unpinned,
        )
        logger.info("Downloaded artifact -> %s", out)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
