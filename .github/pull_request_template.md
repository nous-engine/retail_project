## Linked Issue
Closes #

## What Changed
-

## Experiment Evidence *(required for `type:experiment` PRs; write `N/A` for code/infra-only PRs)*
- **Kaggle / MLflow Run:** `<link or local run_id>`
- **Private HF Hub Pinned SHA (`nous-engine/retail-cv-bi-artifacts`):** `<path@commit_sha>`
- **Eval Manifest & Headline Metric:** `evals/manifests/<run_id>.json` — `<e.g., mAP@50=..., count MAE=...>`

## Pre-Merge Checklist
- [ ] `make format && make check` passes locally (`ruff`, `mypy`, `pytest`)
- [ ] Public-repo boundary respected (no `.env`, secrets, raw datasets, `.pt`/`.onnx`/`.faiss` binaries, or real store photos)
- [ ] `PROJECT_STATE.md` updated (if a CP milestone item is now complete)
