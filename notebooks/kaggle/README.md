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

### RPC recognition experiments (R2–R6)

In a Kaggle notebook, select a GPU accelerator (T4 or P100), enable internet
access for pretrained weights and attach the public RPC dataset as an input.
Clone the team repository at the commit containing these recognition modules.
Use the Kaggle working directory for generated crops, weights and reports.

```bash
cd /kaggle/working
git clone https://github.com/nous-engine/retail_project.git
cd retail_project
git checkout <recognition-commit-sha>
python -m pip install uv
uv sync --frozen --group dev --extra cv --extra hf
uv run --no-sync python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

In notebook cells, run shell blocks with `%%bash`. Keep the repository checkout
as the working directory for each block. The RPC input should contain
`annotations/instances_train2019.json`, `instances_val2019.json` and
`instances_test2019.json` (root-level annotation files also work), plus the
corresponding `images/train`, `images/val` and `images/test` directories or
their `*2019` equivalents. Set `RPC_DIR` to the attached dataset root.

Prepare R1 crops with original geometry so quality screening happens before square padding.

```bash
cd /kaggle/working/retail_project
RPC_DIR=/kaggle/input/<rpc-dataset-slug>/<rpc-root>
uv run --no-sync python -m src.data.audit_rpc --raw-dir "$RPC_DIR" --no-pad-crops
uv run --no-sync python -m src.training.train_recognizer \
  --crop-root data/processed/recognition \
  --eval-manifest data/manifests/rpc_eval_manifest.csv \
  --output-dir runs/recognition/r2_resnet50 --device cuda --batch-size 32
uv run --no-sync python -m src.training.benchmark_recognition \
  --crop-root data/processed/recognition \
  --eval-manifest data/manifests/rpc_eval_manifest.csv \
  --output-dir runs/recognition/r3_clip \
  --unknown-classes 6 16 25 35 47 61 77 90 101 114 127 137 146 157 168 183 196 \
  --device cuda --batch-size 32
```

The suggested unknown IDs above select one class from each RPC supercategory.
Freeze the chosen holdout categories before
running comparisons. Use the same predetermined unknown categories across comparisons. Vary `--top-m`,
`--exemplars-per-class` (0 means all), `--representation` and `--score-mode`
on validation. Use `--image-weight 0` for the R4 text-only comparison or a value
between 0 and 1 for late fusion. RPC's text metadata provides coarse product
categories rather than individual product names. For R5, select
`--backbone dinov2` or `--backbone siglip2` with the same validation settings.
Enable `--evaluate-test` only for the selected settings. The
runner writes an RPC-only FAISS index, aligned labels and a local report with
the validation rejection threshold and reliability diagram. Use a distinct
output directory for each run so earlier reports and model weights remain intact.
Upload the selected `best.pt`, `rpc.faiss`, `labels.npy` and `report.json` to
the private artifact registry using the existing `make hf-push` workflow with
the team HF token supplied through Kaggle User Secrets or an `.env` file.
Record the pinned HF commit SHAs and Kaggle URLs in the experiment evidence
before marking a run complete.

Example follow-up validation runs (run one at a time to manage GPU quotas).

```bash
cd /kaggle/working/retail_project
COMMON=(--crop-root data/processed/recognition
        --eval-manifest data/manifests/rpc_eval_manifest.csv
        --unknown-classes 6 16 25 35 47 61 77 90 101 114 127 137 146 157 168 183 196
        --device cuda --batch-size 32)

# R3 exemplar and prototype comparison
uv run --no-sync python -m src.training.benchmark_recognition "${COMMON[@]}" \
  --exemplars-per-class 5 --top-m 3 --output-dir runs/recognition/r3_five_exemplars
# R4 coarse text and image late fusion
uv run --no-sync python -m src.training.benchmark_recognition "${COMMON[@]}" \
  --image-weight 0.5 --output-dir runs/recognition/r4_fusion
# R5 DINOv2 and SigLIP 2
uv run --no-sync python -m src.training.benchmark_recognition "${COMMON[@]}" \
  --backbone dinov2 --output-dir runs/recognition/r5_dinov2
uv run --no-sync python -m src.training.benchmark_recognition "${COMMON[@]}" \
  --backbone siglip2 --output-dir runs/recognition/r5_siglip2
# R6 margin-based unknown rejection
uv run --no-sync python -m src.training.benchmark_recognition "${COMMON[@]}" \
  --score-mode margin --output-dir runs/recognition/r6_margin
```

These are validation examples. Use `--exemplars-per-class 1`, `5`, `10`,
or `0` (all), `--representation centroid`, and `--image-weight 0` for the
remaining ablations. Run the winning configuration with `--evaluate-test`
and a fresh output directory after the validation selection is frozen.
The GT-versus-predicted-crop I1 evaluation still needs integration with the
chosen CP2 detector checkpoint. Collecting the experimental evidence and
completing the remaining stress and shortlist ablations are tracked by #19.

| Exp ID | Model | Config | Kaggle Viewer URL | Git SHA | HF Hub Weight SHA | Headline mAP@50 & Count MAE | Manifest |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `D1` / `CP1` | `YOLO11n` (subset) | `configs/detector.yaml` | [`team29-cp1-visual-demo`](https://www.kaggle.com/code/akshatsaha/team29-cp1-visual-demo) | `a537c27` | `nous-engine/retail-cv-bi-artifacts@1b1449d76141035377280448292818c0be15fc26` | `mAP@50 = 0.7317`, `MAE = 23.3` | [`evals/manifests/cp1_yolo11n_subset.json`](../../evals/manifests/cp1_yolo11n_subset.json) |
| `D2` | `YOLO11s` | [`configs/d2_yolo11s.yaml`](../../configs/d2_yolo11s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D3` | `YOLO26s` (`nms_auto` + `end2end_no_nms`) | [`configs/d3_yolo26s.yaml`](../../configs/d3_yolo26s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `D4` | `D-FINE-S` | [`configs/d4_dfine_s.yaml`](../../configs/d4_dfine_s.yaml) | Pending | Pending | Pending | Pending | Pending |
| `R2` | `ResNet-50` (RPC `0..199`) | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R3` | `CLIP ViT-B/32` | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R4` | `CLIP` image/text fusion | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R5` | `DINOv2` and `SigLIP 2` | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |
| `R6` | Open-Set Calibration + `faiss-cpu` (`OSCR`/`ECE`/`AURC`) | `configs/recognizer.yaml` | Pending | Pending | Pending | Pending | Pending |

> **Note (`D3` dual-head accounting):** `D3 end2end_no_nms` (`max_det=300`) is a diagnostic ablation proving 300-box truncation on `>300` shelves, whereas `D3 nms_auto` (`max_det=1000`) is the primary comparable headline.
