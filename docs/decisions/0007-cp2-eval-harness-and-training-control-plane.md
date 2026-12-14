---
id: ADR-0007
title: CP2 Evaluation Harness, Immutable SKU-110K Splits, and Training Control Plane
visibility: public
audience: [dev, mentor, customer]
status: accepted
---

## Context

Moving from CP1 subset baselines to full CP2 `SKU-110K` detector training (`D2` `YOLO11s`, `D3` `YOLO26s`, `D4` `D-FINE-S`, and tiled runs) across free multi-cloud GPUs (`Kaggle`, `Google Colab`, `Lightning AI`) revealed three operational risks: (1) coupling COCO AP to operating-point `conf_threshold` filtering or `ultralytics==8.4.8` ignoring `nms=False` on `YOLO26` checkpoints corrupts dense-shelf metrics, (2) unverified dataset conversions risk silent label or split drift, and (3) multi-teammate training runs require race-free coordination without polluting Git or coupling to Store-Ops BI.

## Decision

We standardize CP2 training, evaluation, and multi-cloud coordination across three decoupled layers:

1. **PR `#23` (`CP2-1` Eval & Training Harness, `src/evaluation/detection_eval.py`, `src/training/train_detector.py`):**
   - Persist frozen `EvalManifest` records (`schema_version="2.0.0"`) capturing full-curve COCO AP (`AP@50`, `AP@50:95`) computed across all confidence levels decoupled from operating-point `conf_threshold` shelf-count predictions.
   - Hoist Goldman AP-vs-MAE sweeps over precomputed per-image predictions (`SweepResult`) so threshold sweeps execute deterministically without re-running model inference.
   - Enforce an `ultralytics>=8.4.225` dual-head version guard whenever `end2end_no_nms` is requested (since `8.4.8` ignores `nms=False` on `YOLO26`), comparing `nms_auto` (`max_det=1000`, `iou=0.90`) against `end2end_no_nms` (300-box cap with explicit truncation telemetry) and running bounded `stream=True` prediction chunking (`chunk_size <= 16`).

2. **Immutable Public `SKU-110K` Dataset & `splits.csv` Upgrade (`src/data/audit_sku110k.py`, `data/manifests/splits.csv`):**
   - Publish the **academic/research-only**, 1-class (`product=0`) YOLO-format derivative of **SKU-110K** (Goldman et al., CVPR 2019) built via `src/data/audit_sku110k.py` at `akshatsaha/sku110k-yolo-team29` (audited clean split image counts post-quarantine/audit recorded in `data/manifests/splits.csv`: `8,219` train / `588` val / `2,936` test images; zero private Indian store `I2` media).
   - Compute deterministic per-file `label_sha256` and split-level `split_sha256` digests in `data/manifests/splits.csv` via `src/data/audit_sku110k.py`; on `main`, `src/training/train_detector.py` resolves `split_manifest_sha256` by matching dataset image and box counts against `data/manifests/splits.csv` and `tools/training_ops/validator.py` verifies the manifest's recorded `split_manifest_sha256` against `configs/experiment_matrix.yaml`, while full mounted label content-hash verification (`--strict-splits`) is rolling out with CP2-2 (`#18`).

3. **PR `#27` Standalone MLOps Training Control Plane (`tools/training_ops/`):**
   - Deploy an independent Streamlit Community Cloud utility (`https://nous-engine-retail-ops.streamlit.app/`) coordinating multi-cloud free GPUs (`Kaggle`, `Google Colab`, `Lightning AI`) via per-run Private HF Hub state files (`ops/runs/<exp_id>.json`).
   - Prevent concurrent teammate overwrite races using HF Hub `parent_commit` optimistic locking (`ConcurrentUpdateError` on stale head SHAs), expose a public read-only Leaderboard alongside a `TEAM_PASSCODE` write gate for claiming/submitting runs, and keep `tools/training_ops/` strictly decoupled from Stage 0–5 Store-Ops BI (`src/bi/`) and `tools/project_kb/`.

## Alternatives Rejected

- **Computing COCO AP after operating-point `conf_threshold` filtering:** Under-reports recall on dense shelves and conflates detector ranking quality with count-threshold tuning.
- **Allowing `ultralytics==8.4.8` for `YOLO26` `end2end_no_nms`:** Silently runs NMS or ignores `nms=False`, invalidating dual-head ablations and hiding the 300-box truncation ceiling.
- **Shared mutable leaderboard JSON on GitHub or a paid database:** Creates Git merge conflicts, leaks write credentials, or violates Team 29's `$0` operational budget.

## Key Invariants

- Every CP2 detection evaluation emits a frozen `EvalManifest` (`schema_version="2.0.0"`) with full-curve COCO AP decoupled from operating-point `conf_threshold` counts and hoisted Goldman AP-vs-MAE sweeps.
- `YOLO26` `end2end_no_nms` requires `ultralytics>=8.4.225` and records explicit 300-box truncation telemetry alongside `nms_auto` (`max_det=1000`) runs using bounded `stream=True` chunking.
- `SKU-110K` runs use the academic/research-only **SKU-110K** (Goldman et al., CVPR 2019) derivative `akshatsaha/sku110k-yolo-team29` built via `src/data/audit_sku110k.py` (which computes deterministic `label_sha256` and `split_sha256` digests for the audited clean splits in `data/manifests/splits.csv`: `8,219` train / `588` val / `2,936` test, `product=0`, zero private Indian store `I2` media); on `main`, `src/training/train_detector.py` resolves `split_manifest_sha256` by matching image and box counts against `data/manifests/splits.csv` and `tools/training_ops/validator.py` verifies the recorded `split_manifest_sha256` against `configs/experiment_matrix.yaml`, while full mounted label content-hash verification (`--strict-splits`) is rolling out with CP2-2 (`#18`).
- `tools/training_ops/` persists per-run state in `ops/runs/<exp_id>.json` via Private HF Hub `parent_commit` optimistic locking, gates writes with `TEAM_PASSCODE`, and stays strictly decoupled from `src/bi/` and `tools/project_kb/`.
