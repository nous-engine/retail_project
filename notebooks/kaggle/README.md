# Kaggle GPU Execution Launchers (Hybrid Kaggle-to-Python Pattern)

Team 29 follows [ADR-0004](../../docs/decisions/0004-hybrid-kaggle-to-python-and-hf-hub.md) to keep training reproducible, type-checked, and Git-clean:

1. **All core logic lives in `src/` and `configs/`:** Dataset audits, training pipelines (`src/training/`), Goldman AP-vs-MAE evaluation (`src/evaluation/`), and plots reside in typed, Ruff/mypy-verified Python modules parameterized by `configs/*.yaml`.
2. **Thin `.py` script kernels in `notebooks/kaggle/`:** Each launcher clones `https://github.com/nous-engine/retail_project.git` at a pinned `GIT_REF` (prefer a 40-char commit SHA for reproducible runs), installs Kaggle GPU runtime deps, and invokes `python -m src.training.train_detector`.
3. **Zero `.ipynb` saved outputs in Git:** Never commit executed `.ipynb` files, inline cell images, `.pt`/`.onnx`/`.faiss` binaries, or raw datasets.
4. **Secrets via Kaggle User Secrets:** Read `HF_TOKEN` from `kaggle_secrets.UserSecretsClient()` (with `os.environ.get("HF_TOKEN")` fallback) and never print secret values.
5. **Private HF Hub Artifact Pinning:** Push trained weights and manifests to `nous-engine/retail-cv-bi-artifacts` via `src/data/hf_registry.py` and pin every result by its 40-char HF commit SHA.
6. **Quota & Account Hygiene:** Use 1 Kaggle account per teammate (`>= 30 hrs/week` P100/T4 quota per account) and record every completed run in the index below.

## Kaggle Dataset Mount Prerequisites

- **Prepare & attach public `SKU-110K` YOLO dataset:** Generate the 1-class (`product = 0`) YOLO directory layout (`images/{train,val}`, `labels/{train,val}`) using `src/data/audit_sku110k.py` (`make audit-sku110k`), upload it as a Kaggle dataset, and attach it to your notebook/script run.
- **Override `SKU110K_DIR` when mount paths differ:** Launchers default to `/kaggle/input/sku110k`. If Kaggle mounts your dataset under a custom slug (e.g. `/kaggle/input/my-sku110k-yolo`), set `SKU110K_DIR` in the kernel environment before launching.
- **Why `dataset_sources` is `[]` in `kernel-metadata.json`:** `notebooks/kaggle/d2_sku110k/kernel-metadata.json` ships with `"dataset_sources": []` until CP2-2 uploads and pins the processed shared `SKU-110K` Kaggle dataset slug.
- **Single-pass `iou=0.90` NMS sweep approximation:** `UltralyticsBackend` runs one prediction pass with `iou=0.90` and `predict_conf_floor=0.001` (`max_det=1000`), then evaluates stricter `(conf, iou)` operating points downstream in `src/evaluation/detection_eval.py`. Per-IoU backend re-inference is deferred to `#18`.

## Central Experiment Index

| Exp ID | Model | Config | Kaggle Viewer URL | Git SHA | HF Hub Weight SHA | Headline mAP@50 & Count MAE | Manifest |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `D1` / `CP1` | `YOLO11n` (subset) | `configs/detector.yaml` | [`team29-cp1-visual-demo`](https://www.kaggle.com/code/akshatsaha/team29-cp1-visual-demo) | `a537c27` | `nous-engine/retail-cv-bi-artifacts@1b1449d76141035377280448292818c0be15fc26` | `mAP@50 = 0.7317`, `MAE = 23.3` | [`evals/manifests/cp1_yolo11n_subset.json`](../../evals/manifests/cp1_yolo11n_subset.json) |
| `D2` (`640`) | `YOLO11s` (`imgsz=640`) | [`configs/d2_yolo11s.yaml`](../../configs/d2_yolo11s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D2` (`1280`) | `YOLO11s` (`imgsz=1280`) | [`configs/d2_yolo11s.yaml`](../../configs/d2_yolo11s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D2` (`tiled`) | `YOLO11s` (`640x640` static tiling) | [`configs/d2_yolo11s.yaml`](../../configs/d2_yolo11s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D3` (`smoke`) | `YOLO26s` dual-head smoke (`>300` GT val) | [`configs/d3_yolo26s.yaml`](../../configs/d3_yolo26s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D3` (`640`) | `YOLO26s` (`imgsz=640`, `nms_auto` + `end2end_no_nms`) | [`configs/d3_yolo26s.yaml`](../../configs/d3_yolo26s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D3` (`1280`) | `YOLO26s` (`imgsz=1280`, `nms_auto` + `end2end_no_nms`) | [`configs/d3_yolo26s.yaml`](../../configs/d3_yolo26s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D3` (`tiled`) | `YOLO26s` (`640x640` static tiling, `nms_auto` + `end2end_no_nms`) | [`configs/d3_yolo26s.yaml`](../../configs/d3_yolo26s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D4` (`640`) | `D-FINE-S` (`imgsz=640`) | [`configs/d4_dfine_s.yaml`](../../configs/d4_dfine_s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `R2` | `ResNet-50` (RPC `0..199`) | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R3` | `CLIP ViT-B/32` | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R4` | `DINOv2` | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R5` | `SigLIP 2` | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R6` | Open-Set Calibration + `faiss-cpu` (`OSCR`/`ECE`/`AURC`) | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |

> **Note (`D3` dual-head accounting):** `D3 end2end_no_nms` (`max_det=300`) is a diagnostic ablation proving 300-box truncation on `>300` shelves, whereas `D3 nms_auto` (`max_det=1000`) is the primary comparable headline.
