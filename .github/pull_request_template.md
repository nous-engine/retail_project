## Summary
<!-- Briefly describe what this PR implements or fixes and which workstream/experiment (e.g., CP1 / D1 / R1 / M1) it targets. -->

- **Milestone / Experiment ID:** `CP1` / `D1` / `R1` / `...`
- **Workstream:** `Data & Privacy` | `Detection` | `Recognition` | `Inventory & API` | `BI & Agents` | `Infra`

## Architecture & Safety Checklist (v8 Invariants)
- [ ] **Taxonomy Boundary:** `SKU-110K` (`product=0`) and `RPC` (`0..199`) remain strictly separated; no `val`/`test` images indexed into any catalog.
- [ ] **Edge Privacy (DPDP):** Any media ingestion path blurs faces and strips EXIF in RAM prior to disk write or external calls.
- [ ] **Ledger Integrity:** Camera observations do not mutate `inventory_ledger`; any transfer logic is atomic and tested.
- [ ] **No Secrets / Heavy Binaries:** Confirmed no `.env`, API keys, raw datasets, `.pt`, `.onnx`, or `.faiss` files are committed.
- [ ] **Read-Only `tests/` Policy:** No existing test assertions were weakened or removed.

## Verification Run Locally
- [ ] `uv run ruff check . && uv run ruff format --check .`
- [ ] `uv run mypy src`
- [ ] `uv run pytest`

## Pinned Artifacts (If Applicable)
- **Private HF Hub Repo & Commit SHA:** `team29-iiith/retail-cv-bi-artifacts@<sha>` (or `N/A`)
- **Eval Manifest Path:** `evals/manifests/<run_id>.json` (or `N/A`)
