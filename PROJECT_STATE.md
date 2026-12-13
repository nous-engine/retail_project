# PROJECT_STATE.md — Team 29 Retail CV & BI Capstone (CP2 Kickoff — 12 Dec 2026)

* **Capstone:** IIIT-Hyderabad & TalentSprint AIML Batch 27 (PGCP) Capstone Project 3 — *Intelligent Retail Product Detection and Inventory Management System using Computer Vision and LLM-Based Business Intelligence*
* **Team:** Team 29 / Zoom Team 7 (`Akshat Saha`, `Jyotiman Lahkar`, `Meher Karthik Chaganti`, `Rajesh Battala` — modular workstreams/interface contracts; solo-first modular codebase in canonical `retail_project/` layout)
* **Governance:** Project Mentor: `Pratyusha Mitra` | Project Supervisor: `Prof. Anoop M Namboodiri`
* **Canonical Proposal:** `Team29_RetailCV_Capstone_Project_Proposal_v8.docx` (Submitted `29 Nov 2026`, tagged release `v0.1-proposal`)
* **Canonical GitHub Repo:** `https://github.com/nous-engine/retail_project` (Public — **code, configs, synthetic tests, manifests & ADRs ONLY**)
* **Live Project Knowledge Base:** [https://nous-engine-retail-kb.streamlit.app/](https://nous-engine-retail-kb.streamlit.app/) (Teammate / Mentor / Stakeholder PoV toggles, clickable GitHub citations, auto-sync from `main`)
* **Private Artifact Registry:** `https://huggingface.co/nous-engine/retail-cv-bi-artifacts` (Private HF Hub, 404 in incognito; `make hf-push` / `make hf-pull`)
* **Kaggle Visual Demo Notebook:** `https://www.kaggle.com/code/akshatsaha/team29-cp1-visual-demo`
* **Developer Workflow & Coding Stack:** Pure GitHub Native (`CP1`–`CP4` Milestones + Labels + YAML Issue/PR Forms; `PROJECT_STATE.md` single-curated by Akshat). Cross-platform `$0` stack: **OpenCode v2 (`@opencode/cli`)** open-source team default (`opencode.json`), **Cline** optional VS Code GUI path, **Antigravity CLI (`agy`)** + browser **Gemini 4 Neon** + OpenCode v2 backup, plus shared **Context7 MCP**, `make agent-verify`, and **CodeRabbit OSS Free** (`.coderabbit.yaml`, `profile: chill`).
* **Current Phase:** **Check Point 1 100% Complete (Submitted 6 Dec 2026)** → **CP2 Full Training Sprint Active (`7 Dec – 2 Jan 2027`)**
* **Retail Edge Deployment Baseline:** Engineered for an **entry-level retail edge GPU baseline (`>= 6 GB` VRAM)** for offline CV + VLM + BI at `$0` recurring API cost and full shopper privacy, scaling cleanly across higher-spec GPUs/OSes. Verified locally on RTX 1000 Ada (`6 GB` VRAM) with hardened Ollama flags running `qwen3.5:4b` at **100.0% GPU (`3.07 GB / 3.07 GB`)** and **51.1 tok/s** GBNF JSON.

## Check Point 1 Verified Evidence (`6/6` Issues Closed — `16/16` pytest Passing)

| CP1 Issue | PR & Merge SHA | Deliverable & Verified Results |
| :--- | :--- | :--- |
| Scaffold & Templates | `221d126`, PR `#1` (`3c20919`) | Canonical `retail_project/` layout, `AGENTS.md`, `uv.lock`, Ruff/mypy/pytest/OSS Gitleaks CI, branch protection, YAML templates, CP1–CP4 Milestones. |
| `#7` Stage 0 + `/health/gpu` + Wrap | PR `#8` (`45f3b58`), PR `#13` | YuNet ONNX verified (`sha256=8f2383e4...`, EXIF stripped to `0` tags); `qwen3.5:4b` **100.0% GPU (`3.07 GB`)**, **51.1 tok/s** GBNF JSON; `src/inference/gpu_health.py` + `16/16` pytest passing (`0.98s`), `0` mypy errors. |
| `#6` M1 SQLite Schema | PR `#9` (`492148d`) | 13 Proposal v8 SQLAlchemy 2.0 tables + `vw_sku_inventory_health` view; SQLite WAL/`foreign_keys=ON`; deterministic replay (`shelf=11, backroom=7`). |
| `#2` Private HF Hub | PR `#10` (`18990a2`) | Private `nous-engine/retail-cv-bi-artifacts` live; SHA-pinned push/pull verified; strict `mypy` typing under `--extra hf`. |
| `#3` & `#4` D1 Audit + `YOLO11n` Subset | PR `#11` (`a537c27`) | 11,743 SKU-110K images audited (`0` corrupt, `13` duplicates, `0.003936 px` round-trip error); `YOLO11n` subset (`conf=0.25`: `mAP@50=0.7317`, `MAE=23.3`, -61% vs. `conf=0.15`) pinned at `nous-engine/retail-cv-bi-artifacts@1b1449d76141035377280448292818c0be15fc26:weights/detection/cp1_yolo11n_subset/best.pt`. |
| `#5` R1 RPC Audit | PR `#12` (`7d9fb31`) | Official COCO RPC audit (`0..199` `data/manifests/catalog.csv` + imbalance weights); 29 MB `rpc_eval_manifest.csv` offloaded to `nous-engine/retail-cv-bi-artifacts@570c1032571ba434889297a1a0fb373d2691379b:manifests/rpc_eval_manifest.csv`. |
| Visual Demo & Async Mentor Submission | `6 Dec 2026` | Committed `team29-cp1-visual-demo` (`val_249.jpg`: 90 → 101 @ 0.25; `val_474.jpg`: 180 → 179, -1 error) + `Team29_CP1_Demo.pdf` emailed to Mentor Pratyusha Mitra. |

## Active CP2 Action Queue (`12 Dec 2026` → `Sat, 2 Jan 2027` — Seeded Issues `#17`–`#21`)

* [x] **CP2 Kickoff — Coding Harness & Repo Hygiene (PR `#15`, PR `#16`):** Cross-platform `opencode.json` + `.coderabbit.yaml` (`review-ready` gate) + `.opencode/commands/review.md` (`/review`) + Unicode-safe `git ls-files -z` boundary guard + `make agent-verify` + `make hf-push`/`hf-pull` + `39/39` pytest passing.
* [x] **Project Knowledge Base & ADRs (PR `#22`):** `tools/project_kb/` (`Streamlit` live at [https://nous-engine-retail-kb.streamlit.app/](https://nous-engine-retail-kb.streamlit.app/)) + 7 curated ADRs (`0000`–`0006`) + `mypy src tools/project_kb` (`0` errors) + `56/56` pytest passing.
* [ ] **`#17` (`CP2-1`) Kaggle-to-Python Eval Harness & Detection Pipeline (In Progress):** `src/evaluation/detection_eval.py`, `src/evaluation/plots.py`, `src/training/config.py`, `src/training/train_detector.py`, `configs/d2_yolo11s.yaml` / `d3_yolo26s.yaml` / `d4_dfine_s.yaml`, and thin Kaggle launchers (`notebooks/kaggle/`).
* [ ] **`#18`–`#21` Weeks 2–4 CP2 Deliverables:** Full 8.2K SKU-110K (`D2–D4`) & full RPC (`R2–R6`, `OSCR`/`ECE`/`AURC` + `I1` decomposition) training, Hyderabad Indian Store `I2` collection (session-split, 2-reviewer CVAT QA), and CP2 backend/DB hardening (`Alembic`, `Postgres 16` dual-dialect `bi_readonly` CI, async `/health/gpu`).
