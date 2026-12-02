---
name: alembic-dual-dialect
description: Runbook for SQLAlchemy 2.0 + Alembic migrations and dual-dialect SQLite WAL / PostgreSQL 16 testing.
---
# Alembic & Dual-Dialect DB Runbook

## Core Invariants
1. **Single Schema, Two Dialects:** All models in `src/inventory/` must migrate cleanly on both `sqlite+pysqlite` (CP1–CP2 dev) and `postgresql+psycopg` (`postgres:16-alpine` CP2–CP4 Docker & optional Supabase synthetic preview). Never use `supabase-py` REST clients.
2. **SQLite Pragmas:** Enable `PRAGMA journal_mode=WAL;`, `PRAGMA busy_timeout=5000;`, and `PRAGMA foreign_keys=ON;` on every SQLite connection.
3. **Batch Migrations:** Always use `render_as_batch=True` in Alembic `env.py` when running against SQLite so `ALTER TABLE` operations stay portable.
4. **Immutable Observations:** `observations` rows are append-only, include `UNIQUE idempotency_key`, `model_release_version`, and `catalog_version`, and must never directly mutate `inventory_ledger`.
5. **Atomic Paired Transfers:** Approved stock transfers must re-check unreserved backroom quantity inside a transaction and commit paired backroom-debit + shelf-credit entries atomically.

## Required Verification (CP2+)
- `uv run alembic upgrade head` on clean SQLite and `postgres:16-alpine`.
- Dual-dialect `pytest` covering:
  - `bi_readonly` role write-denial (`INSERT`/`UPDATE`/`DELETE` must fail with `InsufficientPrivilege`).
  - Deterministic ledger fixture replay asserting exact hand-calculated closing balances across fresh scans, stale scans, confirmed bills, duplicate bills, concurrent retries, transfers, and missing backroom stock.
