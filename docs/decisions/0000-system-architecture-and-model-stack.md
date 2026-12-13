---
id: ADR-0000
title: End-to-End System Architecture and Model Stack Overview
visibility: public
audience: [dev, mentor, customer]
status: accepted
---

## Context

Team 29's Intelligent Retail Product Detection, Open-Set Recognition, and Guardrailed Inventory BI system (`nous-engine/retail_project`) unifies edge computer vision, local VLM auto-labeling, double-entry inventory accounting, and dual-mode Business Intelligence agents on `>= 6 GB` VRAM edge hardware at `$0` recurring API cost. This ADR summarizes the complete end-to-end system design and model stack across all six pipeline stages.

## Decision

We organize the architecture into six decoupled stages with strict privacy, taxonomy, VRAM, and security boundaries:

1. **Stage 0 — Edge Privacy Gate (`src/data/privacy.py`):** OpenCV `YuNet` (`face_detection_yunet_2023mar.onnx`) performs face blurring plus EXIF metadata stripping in RAM before saving or transmitting live store and Hyderabad `I2` shelf media. Public academic datasets (`SKU-110K`, `RPC`) remain exempt to preserve product packaging artwork.

2. **Stage 1 — Dense Shelf Product Detection (`SKU-110K`):** Trains and evaluates 1-class generic shelf detection (`product = 0`) using `YOLO11n` / `YOLO11s` baselines, dual-head `YOLO26s` primary detector (`max_det=1000`, Goldman CVPR 2019 joint `AP` + `MAE` threshold tuning), Apache-2.0 `D-FINE-S` ablation, and static-photo tiling for crowded shelves.

3. **Stage 2 — Open-Set Recognition, Tracking & Drift (`RPC` + Store `faiss-cpu`):** Isolates the 200-category `RPC` (`train`-only exemplars) gallery from the live Store `faiss-cpu` index. Benchmarks `ResNet-50`, `CLIP ViT-B/32`, `DINOv2`, and bilingual `SigLIP 2` embeddings with multi-prototype FAISS matching, `OSCR`/`ECE`/`AURC` open-set calibration, `ByteTrack`/`BoT-SORT` pan-video tracking, and `Evidently` drift monitoring.

4. **Stage 3 — Unified Local VLM Auto-Labeling (`qwen3.5:4b`):** Unknown crops route to native host Ollama `qwen3.5:4b` (`think=False`, `num_ctx=4096`, GBNF + `Instructor` structured JSON, allowing `null` on unreadable fields) under the single-worker GPU mutex, followed by HITL approval into the isolated Store `faiss-cpu` index.

5. **Stage 4 — Inventory Accounting Ledger (`SQLAlchemy 2.0` + `Alembic`):** Dual-dialect `SQLite WAL` and `PostgreSQL 16` schema (13 tables) enforcing append-only `observations`, idempotent confirmed sales (`transactions` / `transaction_items`), and atomic paired backroom-debit + shelf-credit transfers.

6. **Stage 5 — Guardrailed Dual-Mode BI (`LangGraph` + `qwen3.5:4b`):** **Workflow A** provides read-only analytics via 5 tools, `sqlglot` `SELECT`-only AST validation, and the `bi_readonly` PostgreSQL role. **Workflow B** adds LangGraph replenishment orchestration across 7 tools gated by server-side manager JWT authentication, `expires_at` proposal TTLs, and OWASP Agentic (`ASI01`–`ASI10`) evaluations.

## Alternatives Rejected

- **Monolithic cloud VLM pipeline:** Violates `$0` on-premise edge cost and leaks private store imagery outside local DPDP 2025 boundaries.

- **Single merged `SKU-110K` + `RPC` detector:** Degrades dense shelf localization and blocks open-set onboarding of unseen store SKUs.

- **Direct camera or LLM writes to `inventory_ledger`:** Causes phantom stock corruption from temporary shelf occlusion or unverified agent actions.

## Key Invariants

- Apply Stage 0 `YuNet` face blur + EXIF strip strictly to live store and `I2` media; keep `SKU-110K` and `RPC` unblurred.

- Never merge `SKU-110K` (`product=0`) and `RPC` (`0..199`) taxonomies; always evaluate dense detection with `max_det=1000`.

- Keep the offline `RPC` (`train`-only) FAISS index strictly isolated from the live Store `faiss-cpu` index.

- Enforce the single-worker edge GPU mutex (`qwen3.5:4b`, `think=False`, `num_ctx=4096`, `null` on unreadable fields) and CPU-only FAISS.

- Keep `observations` append-only and execute transfers as atomic paired backroom-debit + shelf-credit transactions (`SQLAlchemy 2.0`).

- Enforce `sqlglot` AST validation + `bi_readonly` on Workflow A, and server-side manager JWT + `expires_at` TTL + OWASP `ASI01`–`ASI10` evals on Workflow B.

- Host binaries (`.pt`, `.onnx`, `.faiss`) on Private HF Hub (`nous-engine/retail-cv-bi-artifacts`) while keeping GitHub public-safe.
