# Kaggle GPU Execution Launchers (Hybrid Kaggle-to-Python Pattern)

Team 29 follows [ADR-0004](../../docs/decisions/0004-hybrid-kaggle-to-python-and-hf-hub.md) to keep training reproducible, type-checked, and Git-clean:

1. **All core logic lives in `src/` and `configs/`:** Dataset audits, training pipelines (`src/training/`), Goldman AP-vs-MAE evaluation (`src/evaluation/`), and plots reside in typed, Ruff/mypy-verified Python modules parameterized by `configs/*.yaml`.
2. **Thin `.py` script kernels in `notebooks/kaggle/`:** Each launcher clones `https://github.com/nous-engine/retail_project.git` at a pinned `GIT_REF` (prefer a 40-char commit SHA for reproducible runs), installs Kaggle GPU runtime deps, and invokes `python -m src.training.train_detector`.
3. **Zero `.ipynb` saved outputs in Git:** Never commit executed `.ipynb` files, inline cell images, `.pt`/`.onnx`/`.faiss` binaries, or raw datasets.
4. **Secrets via Kaggle User Secrets:** Read `HF_TOKEN` from `kaggle_secrets.UserSecretsClient()` (with `os.environ.get("HF_TOKEN")` fallback) and never print secret values.
5. **Private HF Hub Artifact Pinning:** Push trained weights and manifests to `nous-engine/retail-cv-bi-artifacts` via `src/data/hf_registry.py` and pin every result by its 40-char HF commit SHA.
6. **Quota & Account Hygiene:** Use 1 Kaggle account per teammate (`>= 30 hrs/week` P100/T4 quota per account) and record every completed run in the index below.

## Central Experiment Index

| Exp ID | Model | Config | Kaggle Viewer URL | Git SHA | HF Hub Weight SHA | Headline mAP@50 & Count MAE | Manifest |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `D1` / `CP1` | `YOLO11n` (subset) | `configs/detector.yaml` | [`team29-cp1-visual-demo`](https://www.kaggle.com/code/akshatsaha/team29-cp1-visual-demo) | `a537c27` | `nous-engine/retail-cv-bi-artifacts@1b1449d76141035377280448292818c0be15fc26` | `mAP@50 = 0.7317`, `MAE = 23.3` | [`evals/manifests/cp1_yolo11n_subset.json`](../../evals/manifests/cp1_yolo11n_subset.json) |
| `D2` | `YOLO11s` | [`configs/d2_yolo11s.yaml`](../../configs/d2_yolo11s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D3` | `YOLO26s` (`nms_auto` + `end2end_no_nms`) | [`configs/d3_yolo26s.yaml`](../../configs/d3_yolo26s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D4` | `D-FINE-S` | [`configs/d4_dfine_s.yaml`](../../configs/d4_dfine_s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `R2` | `ResNet-50` (RPC `0..199`) | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R3` | `CLIP ViT-B/32` | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R4` | `DINOv2` | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R5` | `SigLIP 2` | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R6` | Open-Set Calibration + `faiss-cpu` (`OSCR`/`ECE`/`AURC`) | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |

> **Note (`D3` dual-head accounting):** `D3 end2end_no_nms` (`max_det=300`) is a diagnostic ablation proving 300-box truncation on `>300` shelves, whereas `D3 nms_auto` (`max_det=1000`) is the primary comparable headline.
