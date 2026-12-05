# PROJECT_STATE.md — Team 29 Retail CV & BI Capstone (CP1 Complete — 5 Dec 2026)

* **Capstone:** IIIT-Hyderabad & TalentSprint AIML Batch 27 (PGCP) Capstone Project 3 — *Intelligent Retail Product Detection and Inventory Management System using Computer Vision and LLM-Based Business Intelligence*
* **Team:** Team 29 / Zoom Team 7 (`Akshat Saha`, `Jyotiman Lahkar`, `Meher Karthik Chaganti`, `Rajesh Battala` — modular workstreams/interface contracts; solo-first modular codebase in canonical `retail_project/` layout)
* **Governance:** Project Mentor: `Pratyusha Mitra` | Project Supervisor: `Prof. Anoop M Namboodiri`
* **Canonical Proposal:** `Team29_RetailCV_Capstone_Project_Proposal_v8.docx` (Submitted `29-Nov-2026`, Group-19 academic flow, header-only block diagrams, zero equations)
* **Canonical GitHub Repo:** `https://github.com/nous-engine/retail_project` (Public GitHub Organization repo — **code, configs, synthetic tests, manifests & ADRs ONLY**; raw datasets, weights, FAISS indices, and real Indian store photos stay on local Linux ext4 or Private HF Hub)
* **Private Artifact Registry:** `https://huggingface.co/nous-engine/retail-cv-bi-artifacts` (Private HF Hub model repo, verified 404 in incognito, commit-SHA-pinned via `uv run --env-file .env python -m src.data.hf_registry`)
* **Developer Workflow:** Pure GitHub Native (`CP1`–`CP4` Milestones + Labels + 2 lean YAML Issue Forms + PR 3-line Experiment Evidence block; Postgres-safe slug `i<issue#>-<topic>`; WhatsApp strictly for human nudges & 10-min evening IST check-ins; `PROJECT_STATE.md` single-curated by Akshat on checkpoint wraps)
* **Mentoring Spec & Core Paper:** `references/Retail_Automation_Detailed_Project.pdf` (`D1–D4`, `R1–R7`, `I1–I2`, `M1`, `B1`, `G1–G5`) + Goldman et al. (CVPR 2019), *Precise Detection in Densely Packed Scenes*
* **Current Phase:** **Check Point 1 Complete (`5 Dec 2026`, Due `Sun, 6 Dec 2026`)** → Entering **CP2 Full Training Sprint (`7 Dec – 2 Jan 2027`)**
* **Verified Hardware & Local Runtime:** NVIDIA RTX 1000 Ada (`6,141 MiB` VRAM, Driver 597.13 / CUDA 13.2 runtime), WSL2 Ubuntu 24.04 (`15 GiB` usable RAM + `4 GiB` swap, 8 vCPUs; Ubuntu `gh` CLI requires explicit PR numbers with `--repo`), Linux ext4 `/` (`~901 GB` free) & `/mnt/d` (`~949 GB` free); host Ollama hardened via systemd override (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`) running `qwen3.5:4b` at **100.0% GPU (`3.07 GB / 3.07 GB`)** and **51.1 tok/s** with GBNF constrained JSON.

## Exact 11-Week AIML Batch 27 Calendar (`29 Nov 2026` → `14 Feb 2027`)

| Milestone | Exact Date | Status | Key Gate / Deliverable |
| :--- | :--- | :--- | :--- |
| **Proposal Submission** | Sun, 29 Nov 2026 | Done | Unified Team 29 Proposal `v8` submitted & synced |
| **Check Point 1 (Subset Model)** | **Sun, 6 Dec 2026** | **Complete (5 Dec)** | Repo + green CI + Private HF Hub, Stage 0 `YuNet`, host Ollama `/health/gpu`, `M1` SQLite schema + replay tests, `D1`/`R1` audits, preliminary `YOLO11n` SKU-110K subset run |
| **Full Training Sprint** | 7 Dec – 25 Dec 2026 | Next | Full SKU-110K (`D2–D4`: YOLO11s, YOLO26s, D-FINE-S) & RPC (`R2–R6`: ResNet50, CLIP, DINOv2, SigLIP 2, OSCR) on Kaggle; Indian Store `I2` session dataset |
| **Year-End Break** | 26 – 27 Dec 2026 | Scheduled | AIML Batch 27 Break |
| **Check Point 2 (Complete Training)** | **Sat, 2 Jan 2027** | Planned | Full detection (AP + count MAE) & recognition/OSCR reports, pinned HF Hub weights/FAISS, `I1` decomposition, dual-dialect SQLite/Postgres CI |
| **Mid-Term Professor Review** | **Sun, 10 Jan 2027** | Planned | Integrated counting, atomic reconciliation & **Week 5–6 billing contract freeze**, Workflow A `B1` benchmark |
| **Check Point 3 (Deployment Subset)** | **Sun, 17 Jan 2027** | Planned | FastAPI (batched GPU mutex + manager JWT), 11-element Streamlit UI, `qwen3.5:4b` VLM + HITL FAISS, `postgres:16-alpine` Docker Compose |
| **Check Point 4 (Final Deployment)** | **Sat, 6 Feb 2027** | Planned | Workflow B LangGraph agent (`G1–G4`), OWASP red-teaming + `agentevals`, Indian shelf/video `I2` eval, optional synthetic HF Space preview |
| **Readiness & Final Report** | **Sat, 13 Feb 2027** | Planned | Workflow A vs. B (`G5`), Tier 1 Hyderabad TCO/ROI, Model Cards/Datasheets/ADRs (`0001–0008`), final report & 90s demo GIF |
| **Final Defense (Professors)** | **Sun, 14 Feb 2027** | Planned | Final Presentation & Live Workstation Demo |

## Check Point 1 Verified Evidence & Merged Commits

| CP1 Issue | PR & Merge SHA | Deliverable & Verified Results |
| :--- | :--- | :--- |
| Scaffold & Templates | `221d126`, PR `#1` (`3c20919`) | Canonical `retail_project/` layout, `AGENTS.md`, `uv.lock`, Ruff/mypy/pytest/OSS Gitleaks CI, branch protection, YAML issue/PR templates, CP1–CP4 Milestones. |
| `#7` Stage 0 + `/health/gpu` | PR `#8` (`45f3b58`) + CP1 Wrap | YuNet ONNX verified (`sha256=8f2383e4...`, EXIF stripped to `0` tags); host Ollama systemd VRAM override active; `qwen3.5:4b` **100.0% GPU (`3.07 GB`)**, **51.1 tok/s** GBNF JSON; `src/inference/gpu_health.py` + offline unit tests green. |
| `#6` M1 SQLite Schema | PR `#9` (`492148d`) | All 13 Proposal v8 SQLAlchemy 2.0 tables + dual-dialect `vw_sku_inventory_health` view (`src/inventory/{models,db,reconciliation}.py`); SQLite WAL/`foreign_keys=ON`; deterministic ledger fixture replay (`tests/test_inventory_m1.py`, 11/11 tests passing). |
| `#2` Private HF Hub | PR `#10` (`18990a2`) | Created private `nous-engine/retail-cv-bi-artifacts` (404 in incognito); verified SHA-pinned push/pull; aligned default `HF_REPO_ID` & strict `mypy` typing under `--extra hf`. |
| `#3` & `#4` D1 Audit + `YOLO11n` Subset | PR `#11` (`a537c27`) | Full 11,743-image SKU-110K audit (`8,219` train / `588` val / `2,936` test; `1,709,836` valid / `21,160` invalid boxes; `0` corrupt JPEGs; `13` duplicate pairs; max round-trip error **0.003936 px**; SHA-256 pinned in `data/manifests/splits.csv`). Preliminary `YOLO11n` subset (`500` train / `100` val, 15 epochs, `640px`, Kaggle T4) pushed to `nous-engine/retail-cv-bi-artifacts@1b1449d76141035377280448292818c0be15fc26:weights/detection/cp1_yolo11n_subset/best.pt`. |
| `#5` R1 RPC Audit | PR `#12` (`7d9fb31`) | Official COCO RPC audit (`team29-cp1-r1-rpc-audit`, Kaggle CPU): committed contiguous `0..199` `data/manifests/catalog.csv` with inverse-frequency / sqrt-inverse class weights, `data/manifests/rpc_eval_manifest.csv`, and `data/reports/rpc_invalid_boxes.csv`. |

### Key CP1 Empirical Finding — Goldman AP-vs-MAE Paradox (`evals/manifests/cp1_yolo11n_subset.json`)

| Operating Point (`iou=0.70`, `max_det=1000`) | `mAP@50` | `mAP@50:95` | Precision | Recall | Count `MAE` | Count `RMSE` | Signed Bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `conf=0.15` (Peak AP) | **0.7663** | **0.4386** | 0.8194 | 0.7316 | 60.20 | 77.005 | +58.06 (over-count) |
| **`conf=0.25` (Best Count MAE — Selected)** | **0.7317** | **0.4243** | **0.8194** | **0.7316** | **23.30** | **33.321** | **+10.96** |
| `conf=0.35` (High Precision) | 0.6842 | 0.4036 | 0.8342 | 0.7181 | 26.68 | 49.323 | -18.70 (under-count) |

*Raising `conf` from `0.15` to `0.25` lowered `mAP@50` slightly (`-0.0346`) while cutting shelf-count `MAE` by **61%** (`60.2 → 23.3`), validating our v8 protocol of jointly tuning thresholds on AP and counting error rather than AP alone.*

## Immediate CP2 Kickoff Queue (`Mon, 7 Dec 2026` → `Sat, 2 Jan 2027`)

* [ ] **Mon, 7 Dec (Tooling Upgrade):** Roll out `$0` multi-agent engineering setup (`agy` CLI in WSL2 + OpenCode overflow + `.agents/` subagents/hooks + Notebook raw-transcript pruning) keeping host Ollama strictly reserved for Stage 3/5 VRAM mutex.
* [ ] **Weeks 2–4 Kaggle Batch Training:** Launch full SKU-110K (`D2`–`D4`: `YOLO11s`, `YOLO26s`, `D-FINE-S`) and full RPC (`R2`–`R6`: `ResNet50` weighted sampling, `CLIP`, `DINOv2`, `SigLIP 2`, multi-prototype FAISS + `OSCR`/`ECE`/`AURC`) across teammates' Kaggle accounts.
* [ ] **Indian Store `I2` Data Collection:** Capture permissioned zero-shopper Indian shelf media (15–25 SKUs, 20–30 cluttered photos, 2–3 pan videos, 5–10 unknown brands) split by capture session with 2-reviewer CVAT QA.
* [ ] **CP2 Engineering & Repo Hygiene:** Add Alembic migrations + dual-dialect `SQLite`/`postgres:16-alpine` (`bi_readonly`) CI tests; optionally move large `rpc_eval_manifest.csv` (`29 MB`) to HF Hub if repo size grows.
