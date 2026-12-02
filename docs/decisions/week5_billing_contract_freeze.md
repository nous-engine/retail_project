# Design Decision Stub — Week 5–6 Billing & Checkout Contract Freeze

- **Status:** Deferred to Week 5–6 Integration Freeze (Target Sign-Off: **Sun, 10 Jan 2027**, aligned with Mid-Term Professor Review)
- **Owners:** Team 29 (Akshat Saha, Jyotiman Lahkar, Meher Karthik Chaganti, Rajesh Battala)
- **Related Milestone:** Check Point 2 → Mid-Term Professor Review (`M1` Inventory Reconciliation)

## Context
During Team 29 proposal alignment (`v8`), we locked all non-negotiable inventory accounting invariants:
1. **Immutable Camera Observations:** Shelf scans write append-only rows to `observations` (with `model_release_version`, `catalog_version`, and `idempotency_key`) and **never** directly mutate `inventory_ledger`.
2. **Atomic Paired Transfers:** Approved backroom-to-shelf replenishments re-check unreserved backroom stock inside a DB transaction and execute as paired backroom-debit + shelf-credit entries.
3. **Confirmed Sales Only:** Store sales reduce ledger balances exclusively via confirmed records in `transactions` and `transaction_items` (never inferred blindly from camera count drops).

What remains intentionally open until Week 5–6 is how sales events enter the demo UI.

## Options Under Evaluation
| Option | UX & Engineering Scope | Pros | Risks / Trade-offs |
| :--- | :--- | :--- | :--- |
| **Option A — Seeded POS Transactions + API Endpoint** | Pre-seeded realistic POS sales fixtures plus `POST /api/v1/transactions/confirm` for deterministic `M1`/`B1`/`G5` testing. | Zero UI clutter; fastest path to deterministic ledger replay and `B1` SQL benchmarks. | Less interactive if a reviewer asks to simulate a live checkout sale in Streamlit. |
| **Option B — Staff-Confirmed Draft Checkout Bill Tab** | Adds a lightweight Streamlit tab where staff review a draft basket and click **Confirm Sale** (calling the exact same `POST /api/v1/transactions/confirm` endpoint). | Demonstrates end-to-end checkout-to-ledger reconciliation interactively during defense. | Slight extra UI & test surface area before CP3. |

## Shared Contract (Locked Today — Independent of Option A vs. B)
- Both options target the **exact same** SQLAlchemy tables (`transactions`, `transaction_items`, `inventory_ledger`) and idempotent backend endpoint (`POST /api/v1/transactions/confirm` with `Idempotency-Key`).
- Duplicate bill replays must be safely rejected/deduplicated without double-decrementing stock.
- `tests/test_ledger_replay.py` (CP2) must assert exact closing balances across fresh scans, stale scans, confirmed bills, duplicate bills, concurrent retries, approved transfers, and missing backroom stock.

## Decision Log (To Be Completed by 10 Jan 2027)
- **Chosen Option:** _TBD_
- **Signed Off By:** _TBD_
- **Date:** _TBD_
