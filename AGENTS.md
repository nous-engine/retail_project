# AGENTS.md — Team 29 Retail CV & BI Capstone

Single source of truth for AI coding assistants (OpenCode, Cline, Claude Code) and Team 29 engineers.

## Environment & Exact Commands
- **Filesystem Rule (WSL2):** Always clone and run on Linux ext4 (`~/projects/retail_project`). **Never** store datasets, weights, `.venv`, or SQLite DBs on `/mnt/c`.
- **Install / Sync:** `uv sync --frozen --group dev` (use `uv add` to change deps and commit `uv.lock`).
- **Pre-PR Verification:** `uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest`
- **Parallel Branches:** Use `./scripts/setup-worktree.sh <branch-slug>` (reuses global `uv` cache and one shared `postgres:16-alpine` container).

## Non-Negotiable Architecture Invariants (v8 Proposal)
1. **Strict Taxonomy Boundary:** `SKU-110K` is a 1-class generic shelf detector (`product = 0`). `RPC` is a separate 200-category recognition catalog (`0..199`). **Never** merge them into 201 classes, and **never** index `val`/`test` evaluation images into any FAISS catalog.
2. **Stage 0 Edge Privacy (DPDP Rules 2025):** Raw shelf images/video frames must pass through in-RAM OpenCV YuNet face blurring and EXIF stripping (`src/data/privacy.py`) **before** any disk write or external API call.
3. **Immutable Observations vs. Ledger:** Camera observations are append-only (stamped with `model_release_version`, `catalog_version`, `idempotency_key`) and **never** overwrite `inventory_ledger`. Approved transfers execute as atomic paired backroom-debit + shelf-credit transactions.
4. **Unified Local LLM & 6 GB VRAM Discipline:** Local inference uses host Ollama `qwen3.5:4b` (`think=False`, `temperature=0`, GBNF JSON, explicit `null` allowed on unreadable crop attributes) via one `asyncio.Lock` GPU mutex. Cloud APIs (Gemini/Groq) are strictly restricted to synthetic data.
5. **Approval-Gated Actions & RBAC:** Workflow A is read-only (`bi_readonly`). Workflow B (`langgraph_agent`) enforces server-side manager auth and idempotency keys before any state-changing task.
6. **Dataset Hygiene:** Log invalid boxes to `data/reports/` **before** any clipping; enforce `<= 1 px` YOLO round-trip error; tune detection thresholds jointly on AP and count MAE (Goldman et al., 2019).

## Coding & Testing Rules
- **Read-Only `tests/` Policy:** Never weaken or delete existing assertions in `tests/` to make broken code pass. Add new regression tests for every bug fix or feature.
- **No Secrets or Heavy Binaries in Git:** Never commit `.env`, API keys, `.pt`/`.onnx`/`.faiss` binaries, or raw datasets. Push/pull weights and FAISS indices via the Team 29 private Hugging Face Hub repo pinned by commit SHA.
- **Scope Discipline:** Keep PRs focused on one workstream. Log experiment metrics to `evals/manifests/<run_id>.json` and local MLflow 3.17+.

## Modular Runbooks (Read On Demand)
- `.agents/skills/alembic-dual-dialect/SKILL.md` — SQLite WAL + PostgreSQL 16 migrations & `bi_readonly` tests.
- `.agents/skills/cv-eval-manifest/SKILL.md` — D1–R7/I1–I2 evaluation logging, Goldman AP+MAE rules & HF Hub pinning.
- `.agents/skills/langgraph-tool-safety/SKILL.md` — Read-only BI tools, approval gates, output sanitization & OWASP checks.
- `.agents/skills/pr-preflight/SKILL.md` — Branching, lint/type/test gates, Gitleaks & PR checklist.
