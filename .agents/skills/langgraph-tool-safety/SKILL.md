---
name: langgraph-tool-safety
description: Runbook for Workflow A read-only BI, Workflow B approval-gated LangGraph tools, GBNF structured outputs, and OWASP Agentic Top 10 guardrails.
---
# LangGraph Tool Safety & 3-Layer Guardrails Runbook

## 3-Layer Security Boundary
1. **Layer 1 — Input & Prompt Hardening:** Screen user questions and untrusted OCR strings from shelf crops for prompt-injection patterns before entering LLM prompts.
2. **Layer 2 — Read-Only Data Access:** Workflow A uses 5 primary parameterized read-only tools (`get_low_stock`, `get_shelf_history`, `get_product`, `get_sales_summary`, `get_observation_quality`). Any fallback SQL must pass `sqlglot` AST validation (`SELECT`/`WITH` only + mandatory `LIMIT`) and execute under PostgreSQL role `bi_readonly` with `statement_timeout`.
3. **Layer 3 — Server-Side Auth & Output Sanitization:** Workflow B (`get_inventory`, `get_recent_observations`, `check_backroom`, `propose_replenishment`, `request_approval`, `create_task`, `get_task_status`) must verify authenticated manager JWT, proposal `expires_at` TTL, and idempotency key server-side before executing any write. Sanitize all user-facing outputs to prevent leaking internal DB table/column names or raw IDs.

## Local `qwen3.5:4b` Structured Output Rules
- Always pass `think=False`, `temperature=0`, and native Ollama GBNF `format=Schema.model_json_schema()` with `additionalProperties: false`.
- Allow explicit `null` for unreadable crop attributes; score fabricated values as hard errors; escalate after max 2 `Instructor` retries to HITL review.
