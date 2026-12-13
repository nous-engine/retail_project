---
id: ADR-0003
title: Edge VRAM Mutex, Unified VLM, and CPU Vector Search
visibility: public
audience: [dev, mentor, customer]
status: accepted
---

## Context

Mid-sized Indian retail stores require on-premise CV, VLM reasoning, and Business Intelligence at `$0` recurring cloud API cost and full shopper privacy. Targeting an entry-level `>= 6 GB` VRAM retail edge GPU baseline leaves zero headroom for simultaneous multi-model GPU residency, GPU-resident FAISS indices, or verbose reasoning chains.

## Decision

We standardize edge inference on a single-worker GPU mutex and a unified `qwen3.5:4b` Ollama runtime (`configs/agents.yaml`, verified on RTX 1000 Ada `6 GB` VRAM at `100.0%` GPU `3.07 GB / 3.07 GB` and `51.1 tok/s` GBNF JSON):

1. **Unified `qwen3.5:4b` with Hardened Ollama Flags:** Run `qwen3.5:4b` with `think=False`, `temperature=0.0`, `num_ctx=4096`, `keep_alive="60s"`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_MAX_LOADED_MODELS=1`, and `OLLAMA_NUM_PARALLEL=1`.

2. **GBNF / Instructor Structured Outputs:** Enforce strict JSON schema outputs (`max_instructor_retries=2`), while explicitly allowing `null` on unreadable fields (`allow_null_unreadable_fields: true`) so low-contrast or occluded packaging never triggers hallucinated prices or expiry dates.

3. **Batched CV-to-Ollama GPU Mutex:** Stage 1–2 CV batches complete before acquiring the Stage 3 VLM or Stage 5 BI Ollama lock, verified via `src/inference/gpu_health.py` (`/health/gpu` and `/api/ps`).

4. **CPU Vector Search (`faiss-cpu`):** All FAISS similarity search runs strictly on CPU (`faiss-cpu>=1.9.0`), preserving `100%` of edge GPU VRAM for the active vision batch or `qwen3.5:4b`.

5. **Windows/WSL2 Memory Discipline:** Recommend `Prefer No Sysmem Fallback` in Windows NVIDIA Control Panel to prevent silent CPU spillover.

## Alternatives Rejected

- **Separate VLMs for Stage 3 shelf OCR and Stage 5 BI:** Exceeds `6 GB` VRAM when co-resident and causes thrashing model reloads.

- **Unconstrained text generation or `think=True`:** Breaks `num_ctx=4096` latency budgets and invites schema parsing failures.

- **`faiss-gpu`:** Consumes scarce VRAM and introduces CUDA wheel fragility across Windows WSL2 and Linux edge hosts.

## Key Invariants

- Never load multiple LLMs concurrently (`OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`).
- Always enforce `think=False`, `num_ctx=4096`, GBNF/Instructor schemas, and explicit `null` allowance for unreadable fields.
- Verify `100%` GPU residency via `src/inference/gpu_health.py` (`uv run python -m src.inference.gpu_health --warm`) with no silent sysmem fallback.
- Run FAISS similarity search exclusively on CPU (`faiss-cpu`) so vector indices never compete for GPU VRAM.
