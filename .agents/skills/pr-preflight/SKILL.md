---
name: pr-preflight
description: Pre-PR checklist for Team 29 branches covering uv lock hygiene, lint, mypy, pytest, secret scanning, and artifact tracking.
---
# PR Preflight Runbook

Before opening a Pull Request against `main`:
1. **Sync & Lock:** Run `uv sync --frozen --group dev`. If you modified `pyproject.toml`, run `uv lock` and commit `uv.lock`.
2. **Format & Lint:** Run `uv run ruff check .` and `uv run ruff format --check .`.
3. **Type Check:** Run `uv run mypy src`.
4. **Tests:** Run `uv run pytest` (never delete or relax existing test assertions).
5. **Secret & Binary Audit:** Confirm `git status` contains zero `.env` files, API tokens, raw images, `.pt`, `.onnx`, `.faiss`, or `.db` files.
6. **Artifact Reference:** If your PR introduces or relies on trained weights or a FAISS index, push the binary to the Team 29 private Hugging Face Hub repo and record the exact commit SHA in the PR description and `evals/manifests/<run_id>.json`.
