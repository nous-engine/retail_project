# Team 29 — Intelligent Retail Product Detection & Inventory BI (`retail_project`)

**IIIT-Hyderabad & TalentSprint AIML Batch 27 (PGCP) — Capstone Project 3 (Team 29 / Zoom Team 7)**  
Members: Akshat Saha · Jyotiman Lahkar · Meher Karthik Chaganti · Rajesh Battala  
Mentor: Pratyusha Mitra · Supervisor: Prof. Anoop M Namboodiri

---

## 1. Non-Negotiable Setup Rules (Read Before Cloning)

1. **WSL2 / Linux ext4 Rule (CRITICAL):** Always clone this repository onto native Linux ext4 (e.g., `~/projects/retail_project`). **Never** clone, store datasets, create `.venv`, or run SQLite/Docker volumes under `/mnt/c/...` (WSL2 9P I/O stalls DataLoaders and corrupts SQLite WAL locks).
2. **Python 3.11+ & `uv`:** All teammates use `uv` against the single committed `uv.lock`. Do not install packages into global Python or commit `requirements.txt` forks.
3. **Zero Secrets & Zero Heavy Binaries in Git:** Never commit `.env`, API tokens, raw images, `.pt` weights, `.onnx` models, or `.faiss` indices. Model artifacts live in our private Hugging Face Hub repository pinned by commit SHA.
4. **Strict Dataset Boundaries:**
   - `SKU-110K` = 1-class generic shelf detection (`product = 0`), official `train`/`val`/`test` splits preserved.
   - `RPC` = 200-category product recognition (`0..199`), **train split only** indexed into FAISS catalogs.
   - Never merge SKU-110K and RPC into 201 classes.

---

## 2. 3-Minute Teammate Onboarding

```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone onto Linux ext4 (NEVER /mnt/c)
mkdir -p ~/projects && cd ~/projects
git clone git@github.com:<ORG_OR_OWNER>/retail_project.git
cd retail_project

# 3. Create isolated venv from locked dependencies
uv sync --frozen --group dev

# 4. Create your local .env (never committed)
cp .env.example .env

# 5. Verify lint, static typing, and unit tests pass green immediately
make check
# Equivalent to:
# uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest
```

### Installing Optional Stacks Only When Needed
Keep base CI and local dev fast by adding extras only on the machine that needs them:
```bash
uv sync --frozen --group dev --extra hf   # Private Hugging Face Hub push/pull
uv sync --frozen --group dev --extra db   # SQLAlchemy + Alembic + PostgreSQL (CP2+)
uv sync --frozen --group dev --extra cv   # Ultralytics YOLO + FAISS + OpenCLIP (GPU/Kaggle)
uv sync --frozen --group dev --extra app  # FastAPI + Streamlit + MLflow 3.17+ (CP3+)
```

---

## 3. Branching, Parallel Worktrees & PR Workflow

`main` is branch-protected and requires green GitHub Actions CI (`Lint, Typecheck & Unit Tests` + `Gitleaks Secret Scan`).

```bash
# Standard feature branch
git checkout main && git pull --ff-only
git checkout -b feat/cp1-sku110k-audit

# OR spin up an isolated parallel worktree (shares uv cache + single Postgres container)
./scripts/setup-worktree.sh cp1-rpc-audit
```

Before opening a Pull Request:
1. Run `make check` (`ruff`, `mypy src`, `pytest`).
2. Fill out the PR template checklist (`.github/pull_request_template.md`).
3. Request 1 teammate review; squash-merge once CI is green.

---

## 4. Private Hugging Face Hub Conventions (Shared Weights & FAISS Indices)

We use one shared private Hugging Face Hub repository (`team29-iiith/retail-cv-bi-artifacts`) so Kaggle/Colab training runs are reproducible across all 4 laptops without Google Drive links or Git bloat.

```bash
# Authenticate once (store token in .env as HF_TOKEN — never commit)
uv sync --frozen --extra hf
uv run huggingface-cli login

# Push a trained artifact (weights, FAISS index, or calibrated thresholds)
uv run python -m src.data.hf_registry push   --local-path checkpoints/yolo11n_sku110k_subset.pt   --path-in-repo detectors/yolo11n_subset/best.pt   --message "CP1: preliminary YOLO11n SKU-110K subset weights"

# Pull an artifact pinned to an exact commit SHA
uv run python -m src.data.hf_registry pull   --path-in-repo detectors/yolo11n_subset/best.pt   --revision <COMMIT_SHA>   --local-dir checkpoints/
```

**What goes where:**
- **Git (`retail_project`):** Code, `uv.lock`, YAML configs, `data/manifests/*.csv`, `data/reports/*.csv`, `evals/manifests/<run_id>.json`, docs/ADRs.
- **Private HF Hub:** `.pt` checkpoints, `.faiss` indices, calibrated threshold JSONs, small custom Indian shelf splits.
- **Local MLflow 3.17+ (`mlflow.db`):** Experiment metrics and LangGraph OpenTelemetry spans.

---

## 5. Running Check Point 1 Pipelines

### Stage 0 — Edge Privacy Filter (`OpenCV YuNet`)
```bash
# Download & verify face_detection_yunet_2023mar.onnx
make fetch-yunet

# Sanitize a single shelf image (in-RAM face blur + EXIF strip before disk write)
uv run python -m src.data.privacy sanitize-image   --input raw_shelf.jpg --output clean_shelf.jpg   --model checkpoints/face_detection_yunet_2023mar.onnx

# Sanitize an aisle pan video
uv run python -m src.data.privacy sanitize-video   --input raw_aisle.mp4 --output clean_aisle.mp4 --camera-id aisle_01   --model checkpoints/face_detection_yunet_2023mar.onnx
```

### Experiment D1 — SKU-110K Audit & 1-Class YOLO Conversion
Place raw SKU-110K under `data/raw/sku110k/{images,annotations}/` and run:
```bash
make audit-sku110k
```
Outputs:
- `data/processed/detector/{images,labels}/{train,val,test}/` (1-class `product = 0`, verified `<= 1 px` round-trip error)
- `data/reports/invalid_boxes.csv`, `data/reports/quarantined_images.csv`, `data/reports/duplicates.csv`
- `data/manifests/splits.csv` (SHA-256 split checksums)
- `results/qualitative/d1_qa/{train,val,test}/` (20+ visual QA overlays per split)

### Experiment R1 — RPC Audit & Train-Only Catalog Prep
Place raw RPC under `data/raw/rpc/{images,annotations}/` and run:
```bash
make audit-rpc
```
Outputs:
- `data/manifests/catalog.csv` (deterministic `0..199` mapping + inverse-frequency sampling weights)
- `data/reports/rpc_invalid_boxes.csv`
- `data/processed/recognition/catalog/` (strictly **train** crops only — never eval images)
- `data/processed/recognition/eval_crops/` + `data/manifests/rpc_eval_manifest.csv`
- `results/qualitative/r1_qa/` (class QA contact sheets)

---

## 6. Repository Map
```text
retail_project/
├── .agents/skills/          # Modular AI coding runbooks (4 skills)
├── .github/workflows/ci.yml # CP1 hard merge gates (+ CP2/CP4 plug-in stubs)
├── AGENTS.md / CLAUDE.md    # Lean AI outer-harness (<80 lines)
├── PROJECT_STATE.md         # Live Batch 27 milestone & decision tracker (v8)
├── configs/                 # Detector, recognizer, inventory & agent YAMLs
├── data/{raw,processed,manifests,reports}/
├── docs/{adr,decisions,model_cards,datasheets,economics}/
├── evals/{manifests,security}/
├── scripts/setup-worktree.sh
├── src/{data,models,training,inference,inventory,bi,agents,evaluation}/
└── tests/                   # Fast synthetic pytest suite (runs offline in CI)
```
