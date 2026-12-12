---
id: ADR-0004
title: Hybrid Kaggle-to-Python Architecture, Private HF Hub, and MLflow Tracking
visibility: public
audience: [dev, mentor, customer]
status: accepted
---

## Context

Heavy model training (`SKU-110K`, `RPC` backbones) runs on Kaggle GPUs, while codebase verification, schema contracts, and evaluation logic must stay reproducible, type-checked, and lightweight on GitHub. Storing `.pt`, `.onnx`, or `.faiss` binaries or multi-megabyte CSVs directly in Git bloats clones and violates repository hygiene.

## Decision

We separate typed core logic from thin execution launchers and remote artifact storage:

1. **Typed `src/` + YAML `configs/`:** All data audits, training pipelines, evaluation metrics (`src/evaluation/`), and plotting reside in modular, Ruff- and mypy-verified Python packages parameterized by `configs/*.yaml`.

2. **Thin Kaggle Launchers (`notebooks/kaggle/`):** Store only thin `.py` launcher scripts and `kernel-metadata.json` in `notebooks/kaggle/`, with zero saved notebook outputs committed to Git.

3. **Private HF Hub (`nous-engine/retail-cv-bi-artifacts`):** Checkpoints, ONNX models, FAISS indices, and bulky manifests (such as the `29 MB` `rpc_eval_manifest.csv`) are synced via `src/data/hf_registry.py` (`make hf-push` / `make hf-pull`) and pinned in `evals/manifests/*.json` and PRs by immutable 40-character commit SHA (`nous-engine/retail-cv-bi-artifacts@<40-char-sha>`).

4. **MLflow `3.17+` Experiment Tracking:** Runs log parameters, metrics, and evaluation tags to MLflow `3.17+` without external SaaS lock-in.

5. **Deterministic Reproducibility:** `uv.lock` freezes dependencies (`uv sync --frozen --group dev --extra hf`) across Kaggle and local workstations.

## Alternatives Rejected

- **DVC:** Adds remote lockfile complexity and extra CLI ceremony alongside `uv` and Hugging Face Hub.

- **Weights & Biases (W&B):** Free academic/team tiers introduce external cloud sync limits and account dependencies.

- **Self-hosted Langfuse v3:** Requires ClickHouse, Redis, PostgreSQL, and worker services that exceed our lean `$0` capstone operational footprint.

- **Notebook-first development (`.ipynb` with saved outputs):** Breaks diffs, bypasses `mypy`/`ruff`, and risks leaking local paths or outputs.

## Key Invariants

- Never commit `.pt`, `.pth`, `.onnx`, `.faiss`, or multi-MB CSV dumps to Git.
- Always pin Private HF Hub artifacts using immutable 40-character commit SHAs (`<path>@<40-char-sha>`).
- Keep `notebooks/kaggle/` launchers thin with zero committed outputs; keep all core training, eval, and plotting logic in `src/`.
