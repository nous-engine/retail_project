---
description: Read-only local AI pre-review of current branch changes against AGENTS.md and .coderabbit.yaml
agent: plan
---
Perform a strict, **read-only** senior code review of the current branch changes before PR submission (do NOT edit files and do NOT run shell commands).

First read `AGENTS.md` and `.coderabbit.yaml` to load Team 29 invariants. For untracked (`??`) files listed in `git status` below, read ONLY files in safe repo paths (`src/`, `tests/`, `configs/`, `.github/`, `.opencode/`, `docs/`, `*.md`, and `notebooks/kaggle/` `.py`/`.md` files only — never `.ipynb` outputs or secrets) — explicitly do NOT read arbitrary untracked `.json`, credential, `.env*`, or `data/` files. Then audit all changes across:
1. **Data & Taxonomy Integrity:** SKU-110K (`product=0`) vs. RPC (`0..199`, train-only catalog) separation, deterministic seeding, and Stage 0 YuNet privacy (real-world store media only; public SKU-110K/RPC exempt).
2. **Inventory & DB Integrity:** Append-only `observations` (never mutating `inventory_ledger`), atomic paired transfers, idempotency, and SQLite WAL / PostgreSQL 16 (`bi_readonly`) compatibility.
3. **Edge GPU & Inference Safety:** `>= 6 GB` VRAM discipline (`think=False`, `num_ctx=4096`, `100% GPU` residency, async safety).
4. **Security & Public-Repo Boundary:** No `.env*`, secrets, raw datasets, `data/indian_store/`, `data/hf_cache/`, or `.pt`/`.onnx`/`.faiss` binaries.
5. **Correctness & Tests:** Edge cases, missing unit tests, and typing (`mypy`).

Focus notes (optional): $ARGUMENTS

### Branch & Working Tree Status
- Branch: !`git branch --show-current`
- Status:
```
!`git status --short`
```
- Stat:
```
!`git diff --stat "$(git merge-base origin/main HEAD)"`
```

### Diff vs. `origin/main` merge-base (excluding lockfiles, large manifests, and env files)
```diff
!`git diff "$(git merge-base origin/main HEAD)" -- . ':!uv.lock' ':!data/manifests/**' ':!data/reports/**' ':!.env' ':!.env.*'`
```

Output a concise severity-grouped Markdown table (`Severity | File:Line | Finding | Fix`) for `Critical`, `Major`, and `Minor` items only, followed by a 1-line **Ready for `review-ready` label? (Yes / No)** verdict.
