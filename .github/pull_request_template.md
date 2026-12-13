## Linked Issue
Closes #

## What Changed
-

## Experiment Evidence *(required for `type:experiment` PRs; write `N/A` for code/infra-only PRs)*
- **Kaggle / MLflow Run:** `<link or local run_id>`
- **Private HF Hub Pinned SHA (`nous-engine/retail-cv-bi-artifacts`):** `<path@commit_sha>`
- **Eval Manifest & Headline Metric:** `evals/manifests/<run_id>.json` — `<e.g., mAP@50=..., count MAE=...>`

## Pre-Merge Checklist (Two-Step Review Flow)
- [ ] Opened WIP PR as **Draft** first (CodeRabbit stays silent on drafts and incremental pushes)
- [ ] Ran local pre-review (`opencode` -> `/review`, or ask `agy`/Cline for a read-only `git diff` review against `AGENTS.md`) and `make agent-verify` (`ruff`, `mypy src`, `pytest -ra`, `gitleaks`)
- [ ] Public-repo boundary respected (no `.env*`, secrets, `data/indian_store/**`, `data/hf_cache/**`, raw datasets, or `.pt`/`.onnx`/`.faiss` binaries)
- [ ] Marked PR ready and added the `review-ready` label to trigger **one** CodeRabbit OSS review
- [ ] Left `PROJECT_STATE.md` untouched (single-curated by Akshat; verified run IDs, SHAs, and metrics are reported above)
