# PROJECT_STATE.md — Team 29 Retail CV & BI Capstone (v8 Baseline — AIML Batch 27)

* **Capstone:** IIIT-Hyderabad & TalentSprint AIML Batch 27 (PGCP) Capstone Project 3 — *Intelligent Retail Product Detection and Inventory Management System using Computer Vision and LLM-Based Business Intelligence*
* **Team:** Team 29 / Zoom Team 7 (`Akshat Saha`, `Jyotiman Lahkar`, `Meher Karthik Chaganti`, `Rajesh Battala` — modular workstreams/interface contracts; solo-first modular codebase in canonical `retail_project/` layout)
* **Governance:** Project Mentor: `Pratyusha Mitra` | Project Supervisor: `Prof. Anoop M Namboodiri`
* **Canonical Proposal:** `Team29_RetailCV_Capstone_Project_Proposal_v8.docx` (Submitted `29-Nov-2026`, Group-19 academic flow, header-only block diagrams, zero equations)
* **Mentoring Spec & Core Paper:** `Retail_Automation_Detailed_Project.pdf` (`D1–D4`, `R1–R7`, `I1–I2`, `M1`, `B1`, `G1–G5`) + Goldman et al. (CVPR 2019), *Precise Detection in Densely Packed Scenes*
* **Current Phase:** Proposal v8 Submitted (`29 Nov 2026`) → **Check Point 1 Execution (`Due Sun, 6 Dec 2026`)**
* **Verified Hardware & Registry Profile:** NVIDIA RTX 1000 Ada (`6,141 MiB` VRAM, Driver 597.13 / CUDA 13.2 runtime), WSL2 Ubuntu 24.04 (`15 GiB` usable RAM + `4 GiB` swap, 8 vCPUs), Linux ext4 `/` (`~901 GB` free) & `/mnt/d` (`~949 GB` free); Kaggle free GPUs (1 account/member, batch "Save & Run All") + Colab Free; **Private Hugging Face Hub** (shared Team 29 repo for weights/FAISS/thresholds) + local **MLflow 3.17+** + Git manifests.

## Exact 11-Week AIML Batch 27 Calendar (`29 Nov 2026` → `14 Feb 2027`)

| Milestone | Exact Date | Key Gate / Deliverable |
| :--- | :--- | :--- |
| **Proposal Submission** | Sun, 29 Nov 2026 | Unified Team 29 Proposal `v8` submitted & synced |
| **Check Point 1 (Subset Model)** | **Sun, 6 Dec 2026** | Repo + CI + HF Hub repo, Stage 0 `YuNet`, `D1`/`R1` audit, preliminary YOLO on SKU-110K subset, initial SQLite `M1`, host Ollama `/health/gpu` |
| **Full Training Sprint** | 7 Dec – 25 Dec 2026 | Full SKU-110K (`D2–D4`) & RPC (`R2–R6`) on Kaggle; collect & 2-reviewer QA Indian Store `I2` session dataset |
| **Year-End Break** | 26 – 27 Dec 2026 | Scheduled AIML Batch 27 Break |
| **Check Point 2 (Complete Training)** | **Sat, 2 Jan 2027** | Full detection (AP + count MAE) & recognition/OSCR reports, pinned HF Hub weights/FAISS, `I1` decomposition, dual-dialect CI green |
| **Mid-Term Professor Review** | **Sun, 10 Jan 2027** | Integrated counting, atomic reconciliation & **Week 5–6 billing contract freeze**, Workflow A `B1` benchmark, Professor review |
| **Check Point 3 (Deployment Subset)** | **Sun, 17 Jan 2027** | FastAPI (batched GPU mutex + manager JWT), 11-element Streamlit UI, `qwen3.5:4b` VLM + HITL FAISS, `postgres:16-alpine` Docker Compose |
| **Check Point 4 (Final Deployment)** | **Sat, 6 Feb 2027** | Workflow B LangGraph agent (`G1–G4`), OWASP red-teaming + `agentevals`, Indian shelf/video `I2` eval (zero-stock, bias, session bootstrap), optional synthetic HF Space preview |
| **Readiness & Final Report** | **Sat, 13 Feb 2027** | Workflow A vs. B (`G5`), Tier 1 Hyderabad TCO/ROI, Model Cards/Datasheets/ADRs (`0001–0008`), final report & 90s demo GIF |
| **Final Defense (Professors)** | **Sun, 14 Feb 2027** | Final Presentation & Live Workstation Demo |

## Locked Architectural & Evaluation Decisions (v8 Sync)

0. **Stage 0 Edge Privacy Gate (DPDP Rules 2025):** OpenCV `YuNet` (`face_detection_yunet_2023mar.onnx`, ~1.6 ms CPU) runs in RAM before disk writes or external egress: Gaussian face blur + EXIF strip; 7-day crop TTL; 1-year audit logs.
1. **Datasets, Audit & Strict Taxonomy Separation (`D1`, `R1`):** `SKU-110K` (official splits `8,233 / 588 / 2,941`; pin SHA-256 in `splits.csv`) = 1-class generic shelf detector (`product = 0`). `RPC` (200 categories, 53,739 train / 24,000 test; inverse-frequency weighted sampling for 3–5× class imbalance) = separate recognition catalog (train exemplars strictly only). Custom Indian Store `I2` split by capture session with 2-reviewer QA.
2. **Detection (`D2`–`D4`) & Goldman AP-vs-MAE Paradox:** Tune confidence/NMS jointly on AP and count MAE (Goldman et al. CVPR 2019). Train `YOLO11n`/`YOLO11s` + dual-head `YOLO26s` + Apache-2.0 `D-FINE-S` ablation.
3. **Recognition (`R2`–`R7`) & `I1`/`I2` Rigor:** Parallel `ResNet50` vs. `CLIP` vs. `DINOv2` + `SigLIP 2`, multi-prototype FAISS, `OSCR`/`ECE`/`AURC`, `I1` GT-vs-predicted crop decomposition, `I2` zero-stock expected-assortment scoring + signed bias + whole-session bootstrap CIs + explicit baseline-retention rule.
4. **Unified Local `qwen3.5:4b`, Batched GPU Mutex & Hybrid Hosting:** Host Ollama `qwen3.5:4b` (`think=False`, GBNF JSON, `Instructor` max-2 retries, explicit `null` allowed on unreadable crop attributes) via `uvicorn --workers 1` + `asyncio.Lock` batched GPU mutex + `/health/gpu`. Primary runtime = Local Docker Compose; optional post-CP3 showcase = HF Docker Space + managed PostgreSQL strictly on synthetic data.
5. **Ledger Integrity, Atomic Transfers & Billing Freeze (`M1`, `B1`, `G1`–`G5`):** Append-only observations (`model_release_version`, `catalog_version`) never mutate `inventory_ledger`. Approved transfers execute as atomic paired backroom-debit + shelf-credit transactions. Sales UI contract (`Seeded POS` vs. `Draft Checkout Bill UI`) frozen in Week 5–6 (`docs/decisions/week5_billing_contract_freeze.md`).

## Immediate Checkpoint 1 Action Queue (`30 Nov – 6 Dec 2026`)

* [x] Submitted unified `Team29_RetailCV_Capstone_Project_Proposal_v8.docx` and synced `Retail CV & BI` Gemini Notebook.
* [x] Scaffolded `retail_project/` with `uv`, `Ruff`, `mypy`, `pytest`, GitHub Actions CI, `AGENTS.md`, `CLAUDE.md`, 4 `.agents/skills/`, `scripts/setup-worktree.sh`, Stage 0 `YuNet` privacy filter, and `D1`/`R1` audit converters.
* [ ] Push repo to GitHub, enable `main` branch protection, and onboard Akshat, Jyotiman, and Rajesh.
* [ ] Create shared private Hugging Face Hub repo (`team29-iiith/retail-cv-bi-artifacts`) for pinned weights and FAISS indices.
* [ ] Run `D1` on full SKU-110K and `R1` on full RPC; commit `data/manifests/{splits,catalog}.csv` and `data/reports/`.
* [ ] Complete preliminary YOLO subset run on SKU-110K + initial SQLAlchemy `M1` SQLite schema + host Ollama `/health/gpu` verification by **Sun, 6 Dec 2026**.
