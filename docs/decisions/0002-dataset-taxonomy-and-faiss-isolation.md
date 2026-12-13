---
id: ADR-0002
title: Dataset Taxonomy Isolation, Dual FAISS Indices, and AP-vs-MAE Tuning
visibility: public
audience: [dev, mentor, customer]
status: accepted
---

## Context

Retail shelf intelligence requires two distinct vision capabilities: detecting dense, tightly packed products (`SKU-110K`, with up to hundreds of items per shelf image) and recognizing fine-grained SKUs (`RPC` 200-category catalog plus custom Indian store `I2` SKUs). Merging label spaces or evaluating dense shelf detectors solely on bounding-box AP distorts real store inventory counts.

## Decision

We enforce strict dataset, index, and evaluation boundaries across `configs/detector.yaml` and `configs/recognizer.yaml`:

1. **Strict Dataset Taxonomy Boundary:** `SKU-110K` is trained and evaluated strictly as a 1-class generic shelf detector (`product = 0`, `num_classes: 1`). `RPC` is an isolated 200-category recognition catalog (`0..199` in `data/manifests/catalog.csv`). The two label spaces are never merged.

2. **Train-Only Exemplars (`RPC` FAISS):** The offline `RPC` FAISS index uses strictly `train` split exemplars (`catalog_split_only: train`), guaranteeing zero `val` or `test` leakage into the recognition gallery.

3. **Isolated Store FAISS Index:** Live Indian store runtime (`I2`) uses a separate, isolated Store FAISS index built from store SKUs so private store exemplars never mix with `RPC` academic benchmarks.

4. **Crop Quality & Open-Set Gate:** Recognition crops pass area (`min_box_area_px: 400`), blur (`min_laplacian_var: 25.0`), aspect ratio (`0.15`–`6.5`), and cosine similarity/margin thresholds (`0.65` / `0.08`) before matching.

5. **Goldman CVPR 2019 AP-vs-MAE Joint Sweep:** Dense shelf detectors are always evaluated with `max_det=1000` (`iou_threshold: 0.50`), jointly sweeping confidence thresholds on both `mAP@50` and shelf-count `MAE`. During CP1 on the `YOLO11n` subset, tuning `conf=0.25` achieved `mAP@50=0.7317` and `MAE=23.3` (a `61%` MAE reduction compared to `conf=0.15`).

## Alternatives Rejected

- **Single multi-class detector trained across `SKU-110K` + `RPC`:** Incompatible label semantics (generic `product` vs. 200 retail SKUs) degrade localization recall and block open-set SKU onboarding.

- **Unified FAISS index for `RPC` and Store `I2`:** Risks cross-contamination between academic benchmark evaluation and private retail store catalogs.

- **Default `max_det=300` and AP-only threshold selection:** Truncates crowded shelves and inflates over-counting (`MAE`) at low confidence thresholds.

## Key Invariants

- Never merge `SKU-110K` (`product=0`) and `RPC` (`0..199`) label spaces.
- Never index `RPC` `val` or `test` images into any FAISS gallery; keep the Store FAISS index strictly isolated from the offline `RPC` FAISS index.
- Always run dense detection evaluation with `max_det=1000` and jointly sweep thresholds on both AP and shelf-count `MAE`.
- Enforce the `max_roundtrip_error_px: 1.0` geometry gate during `SKU-110K` dataset audits (`src/data/audit_sku110k.py`).
