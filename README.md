# Intelligent Retail Product Detection & Inventory Management System (Team 29)

IIIT-Hyderabad & TalentSprint AIML Batch 27 (PGCP) Capstone Project 3 — dense retail shelf detection (`SKU-110K`), fine-grained & open-set product recognition (`RPC` + Indian store `I2`), DPDP-compliant Stage 0 edge privacy (`YuNet`), atomic SQLAlchemy inventory reconciliation, and guardrailed dual-mode LLM Business Intelligence (`qwen3.5:4b`).

> **Live Project Knowledge Base:** [https://nous-engine-retail-kb.streamlit.app/](https://nous-engine-retail-kb.streamlit.app/) — grounded Q&A across repo docs & ADRs with **Teammate / Mentor / Stakeholder** PoV toggles, clickable GitHub citations, and auto-sync from `main`.

## Team Quickstart (Windows, macOS & Linux)

**Prerequisites:** Git and [`uv`](https://docs.astral.sh/uv/getting-started/installation/). On **Windows**, run the commands below in **WSL2** or **Git Bash** (if using native **PowerShell** without `make`, substitute `Copy-Item .env.example .env` and run `uv run ruff check . ; uv run mypy src ; uv run pytest -ra`).

```bash
git clone https://github.com/nous-engine/retail_project.git
cd retail_project
uv sync --frozen --group dev --extra hf
cp .env.example .env   # Add your repo-scoped HF_TOKEN for nous-engine/retail-cv-bi-artifacts
make agent-verify      # Runs ruff, mypy src, pytest -ra, and gitleaks (if installed)
```

### Private Hugging Face Hub Artifacts (`nous-engine/retail-cv-bi-artifacts`)
Raw datasets, `.pt`/`.onnx`/`.faiss` binaries, private Hyderabad `I2` photos, and large manifests stay out of public Git. Pull or push SHA-pinned artifacts via:

```bash
# Pull an artifact pinned by commit SHA
make hf-pull REMOTE=manifests/rpc_eval_manifest.csv REV=<commit_sha> DEST=data/hf_cache

# Push a trained checkpoint or manifest
make hf-push LOCAL=/tmp/best.pt REMOTE=weights/detection/exp_d2/best.pt MSG="feat(d2): upload YOLO11s weights"
```

### Optional `$0` AI Coding Tools (All Guardrailed by `AGENTS.md` + CodeRabbit)
Every PR is automatically checked by GitHub Actions CI and **CodeRabbit OSS Free** (`.coderabbit.yaml`). If you use an AI coding assistant, pick whichever fits your OS:

* **Terminal Default (Open Source — Win / Mac / Linux):** **OpenCode v2** (`npm i -g @opencode/cli@latest`). Reads `AGENTS.md` and `opencode.json` automatically (including **Context7 MCP** live docs and built-in `-free` models via `/models`).
* **VS Code GUI (Open Source — Win / Mac / Linux):** **Cline** extension pointed at your own free Google AI Studio or OpenRouter `:free` BYOK key (optional Context7 MCP at `https://mcp.context7.com/mcp`).
* **Google Antigravity CLI (`agy`):** Native CLI reading `AGENTS.md` and `.agents/skills/`.

> **Strict Boundary:** Free hosted coding endpoints may only access public repo code and synthetic test fixtures—never `.env` tokens or private store `I2` media. Never route coding agents to local Ollama (`localhost:11434`).

#### Two-Step PR Review Flow (Save CodeRabbit Quota & Keep `PROJECT_STATE.md` Clean)
1. **Open WIP PRs as Draft** so GitHub Actions CI runs while CodeRabbit OSS stays paused.
2. **Run local review + verification:** Run `opencode` and invoke `/review` (or ask `agy`/Cline for a read-only `git diff` review against `AGENTS.md`), then run `make agent-verify`.
3. **Trigger one CodeRabbit review:** Mark the PR ready for review and add the `review-ready` label (configured in `.coderabbit.yaml`). Keep `PROJECT_STATE.md` single-curated by Akshat—report verified SHAs, run IDs, and metrics in the PR description instead.

<details>
<summary><strong>Entry-Level Retail Edge GPU (&gt;= 6 GB VRAM) &amp; WSL2 Notes</strong></summary>

This system targets an **entry-level `>= 6 GB` VRAM edge GPU baseline** so mid-sized Indian stores can run offline CV + VLM + BI at `$0` recurring API cost with full shopper privacy (scaling seamlessly to higher-spec GPUs).

* **Local Ollama Guardrails:** Configure `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`, `num_ctx=4096`, and `think=False` for `qwen3.5:4b`. Verify `100% GPU` residency with `uv run python -m src.inference.gpu_health --warm`.
* **WSL2 Storage Hygiene:** Keep repositories, datasets, weights, and databases on Linux ext4 (`~/`), never `/mnt/c`.
* **Windows NVIDIA Control Panel:** Set *CUDA - Sysmem Fallback Policy* to `Prefer No Sysmem Fallback` to prevent silent CPU spillover.

</details>
