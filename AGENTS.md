# AGENTS.md — Team 29 Retail CV & BI Capstone (`nous-engine/retail_project`)

## Quick Verification Gate (Run Before Every PR)
- Format & lint: `make format`
- Full deterministic check: `make agent-verify` (`ruff`, `mypy src tools/project_kb`, `pytest -ra`, `gitleaks`)
- Local pre-PR AI review: run `/review` via `.opencode/commands/review.md` before marking PR ready (`review-ready` label)
- Private HF Hub sync (always pass `.env`): `make hf-push LOCAL=<file> REMOTE=<repo_path> MSG="<msg>"` / `make hf-pull REMOTE=<repo_path> REV=<sha>`

## Locked CP2+ Coding-Agent & Privacy Rules
- **Team Coding Stack ($0):** OpenCode v2 (`@opencode/cli`, governed by `opencode.json`) is the cross-platform team default; Cline (VS Code) and Antigravity CLI (`agy`) are supported alternatives. Context7 MCP is shared for live library docs.
- **Strict Public/Synthetic Boundary:** Free cloud coding endpoints (`agy`, OpenCode `-free`, AI Studio Free, OpenRouter `:free`) may ONLY read public code and synthetic test fixtures—never `.env`, raw private datasets, or Hyderabad Indian store `I2` media.
- **Strict VRAM Isolation:** Never route coding agents to local Ollama (`localhost:11434`). Native host Ollama (`qwen3.5:4b`) is strictly reserved for the app's Stage 3 VLM and Stage 5 BI GPU mutex on `>= 6 GB` retail edge hardware.
- **Git & Test Discipline:** Never commit binaries (`.pt`, `.onnx`, `.faiss`), secrets, or multi-MB CSV dumps. Do not weaken or delete existing `tests/` or committed `evals/manifests/*.json` without explicit human approval. Never rewrite pushed Git history.

## Core Architecture Invariants (Proposal v8)
1. **Stage 0 Privacy (DPDP Rules 2025):** Run OpenCV YuNet face blur + EXIF strip in RAM before saving shelf images/videos or making any external API call.
2. **Dataset Taxonomy Boundary:** `SKU-110K` = 1-class generic shelf detector (`product = 0`); `RPC` = separate 200-category catalog (`0..199`, train exemplars strictly isolated). Never merge label spaces.
3. **Detection Tuning:** Always evaluate dense shelf detectors with `max_det=1000` and jointly sweep thresholds on both AP and shelf-count MAE (Goldman et al. CVPR 2019).
4. **Inventory Integrity:** `observations` are append-only and NEVER directly mutate `inventory_ledger`. Transfers must execute as atomic paired backroom-debit + shelf-credit transactions (`SQLAlchemy 2.0`, SQLite WAL + PostgreSQL 16 `bi_readonly`).
5. **Ubuntu 24.04 `gh` CLI Note:** Always pass explicit PR numbers when using `--repo` (e.g., `gh pr checks <num> --repo nous-engine/retail_project`) and use `gh api` for branch updates/milestones. For labels (instead of `gh pr edit --add-label`), run `gh api repos/nous-engine/retail_project/issues/<num>/labels -f "labels[]=<label>"`.
