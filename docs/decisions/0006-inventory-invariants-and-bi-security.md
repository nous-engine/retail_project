---
id: ADR-0006
title: Inventory Ledger Invariants and Three-Layer BI Agent Security
visibility: public
audience: [dev, mentor, customer]
status: accepted
---

## Context

Automated shelf cameras suffer temporary occlusion and stale frames, while natural-language LLM assistants introduce SQL injection, unauthorized mutation, and OWASP Agentic risks (`ASI01`–`ASI10`). Allowing CV detections or LLM tool calls to directly overwrite stock balances would corrupt retail accounting.

## Decision

We separate observational telemetry from accounting truth (`src/inventory/`, `configs/inventory.yaml`) and enforce three defensive layers for BI and agentic workflows (`configs/agents.yaml`):

1. **Append-Only Observations & Atomic Reconciliation:** Camera scans append immutable rows to `observations` and **never** directly mutate `inventory_ledger`. Backroom-to-shelf replenishments run as atomic paired transactions (re-checking unreserved backroom stock, then writing backroom-debit + shelf-credit entries), while sales decrement stock solely via idempotent confirmed `transactions` and `transaction_items` (`docs/decisions/week5_billing_contract_freeze.md`). Dual-dialect `SQLAlchemy 2.0` supports SQLite WAL (`foreign_keys=ON`) and PostgreSQL 16.

2. **Layer 1 — Deterministic SQL AST Validation:** Workflow A read-only BI parses generated SQL with `sqlglot` to enforce a strict `SELECT`-only AST, blocking DDL, DML, and multi-statement queries.

3. **Layer 2 — Least-Privilege Database Role:** PostgreSQL 16 BI connections execute under the `bi_readonly` `SELECT`-only role with `readonly_statement_timeout_ms: 5000`.

4. **Layer 3 — Manager JWT Auth, TTL & OWASP Evals:** Workflow B replenishment proposals (`propose_replenishment`, `request_approval`) expire via `expires_at` (`proposal_ttl_minutes: 30`) and require server-side manager JWT authentication (`require_server_side_manager_auth: true`) before execution, tested against OWASP `ASI01`–`ASI10` using Promptfoo, `garak`, and `agentevals`.

## Alternatives Rejected

- **Direct camera overwrites of `inventory_ledger`:** Causes phantom stock drops during temporary shopper occlusion or lighting glare.

- **Prompt-only SQL safety without `sqlglot` or `bi_readonly`:** Fails under adversarial prompt injection or model hallucination.

- **Client-trusted approval flags without server-side JWT or TTL:** Allows replay of stale or forged replenishment approvals.

## Key Invariants

- `observations` are append-only and never directly mutate `inventory_ledger`; transfers must execute as atomic paired debits and credits (`SQLAlchemy 2.0`, SQLite WAL + PostgreSQL 16).
- Sales reduce stock exclusively via confirmed `transactions` and `transaction_items` with idempotency keys (`POST /api/v1/transactions/confirm`).
- Stale observations (`stale_observation_minutes: 60`) trigger freshness guards rather than silent ledger adjustments.
- Workflow A stays strictly read-only (`sqlglot` AST + `bi_readonly` with `readonly_statement_timeout_ms: 5000`); Workflow B mutations require unexpired `expires_at` proposals and server-side manager JWT verification.
- Security regressions across OWASP `ASI01`–`ASI10` are gated by Promptfoo, `garak`, and `agentevals`.

