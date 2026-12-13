---
name: cv-eval-manifest
description: Runbook for reproducible CV evaluation manifests, Goldman AP+MAE tuning, open-set calibration, and private HF Hub artifact pinning.
---
# CV Evaluation Manifest & Artifact Pinning Runbook

## Taxonomy & Split Hygiene
- `SKU-110K` = 1-class generic shelf detection (`product = 0`), preserving the official Goldman et al. CVPR 2019 store-isolated split assignments (paper counts `8,233 / 588 / 2,941`, `11,762` total) alongside Team 29's audited `data/manifests/splits.csv` mirror/annotation-coverage counts (`8,219 / 588 / 2,936`, `11,743` total; `0` corrupt images, box-level invalid-box quarantine only — see `ADR-0007`).
- `RPC` = 200-class recognition (`0..199`); index **train** exemplars only into FAISS — never `val` or `test`.
- Custom Indian Store `I2` = split strictly by **capture session** with two-reviewer annotation cross-check.

## Mandatory Metric Rules (v8 Proposal)
- **Detection (D2–D4):** Sweep confidence and overlap thresholds jointly on validation **AP and count MAE** (Goldman et al. CVPR 2019 showed Soft-IoU + standard NMS raised AP while worsening count MAE).
- **Recognition & Open-Set (R2–R6):** Report Top-1, Macro-F1, `OSCR`, `AUROC`, `AUPR`, `FPR@95%TPR`, `ECE` (15-bin), and `AURC`.
- **Integrated Counting (I1–I2):** Run `I1` on GT boxes first, then detector boxes to separate localization vs. recognition error. On `I2`, score across the **full expected shelf assortment** (including zero-stock SKUs), report `MAE`, `RMSE`, `Signed Count Bias`, `Exact-Count Rate`, and 95% CIs via **whole-session bootstrapping**.
- **Baseline-Retention Rule:** Only promote a heavier candidate model if it improves target shelf-count MAE within latency and false-accept tolerances; otherwise retain the simpler baseline and document transparently.

## Manifest Schema (`evals/manifests/<run_id>.json`)
Every committed evaluation manifest must record: `run_id`, `experiment_id` (`D1`–`G5`), `git_commit`, `dataset_split_sha256`, `hf_artifact_repo`, `hf_commit_sha`, `seed`, `config_hash`, `metrics`, and `hardware_profile`.
