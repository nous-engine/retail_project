---
id: ADR-0001
title: Developer Workflow, Local Review, and PR Gates
visibility: public
audience: [dev, mentor, customer]
status: accepted
---

## Context

Team 29 operates a four-member, solo-first modular repository (`nous-engine/retail_project`) across Windows (WSL2 / PowerShell), macOS, and Linux under a strict `$0` tooling budget. Uncontrolled incremental PR reviews quickly exhaust CodeRabbit OSS Free quotas, while concurrent edits to `PROJECT_STATE.md` cause merge conflicts and drift from verified experiment evidence.

## Decision

We adopt a pure GitHub Native workflow (`CP1`–`CP4` milestones, labels, and YAML issue/PR forms) paired with a disciplined two-step PR review flow:

1. **Draft-First PRs:** Open work-in-progress PRs as **Draft** so GitHub Actions CI (`make agent-verify`: `ruff`, `mypy src`, `pytest -ra`, `gitleaks`) runs while CodeRabbit OSS remains paused.

2. **Local Pre-Review & Verification:** Run a local pre-review via OpenCode v2.5.1 (`/review` — note that `--pure` does not exist in OpenCode) or a read-only `git diff` review in Cline or Antigravity CLI (`agy`), then pass `make agent-verify`.

3. **Single CodeRabbit Trigger:** Mark the PR ready and add the `review-ready` label (configured in `.coderabbit.yaml` with `profile: chill`) to trigger exactly one CodeRabbit OSS review.

4. **Ubuntu 24.04 `gh` CLI Workaround:** Because `gh pr edit --add-label` can fail on Ubuntu 24.04, always pass explicit PR numbers with `--repo` (`gh pr checks <num> --repo nous-engine/retail_project`) and use `gh api` REST endpoints for labels, branch updates, and milestones.

5. **Single-Curator `PROJECT_STATE.md`:** Only Akshat updates `PROJECT_STATE.md`; contributors record verified SHAs, Kaggle/MLflow run IDs, and metrics in `.github/pull_request_template.md`.

6. **$0 Cloud/IDE Coding Stack:** Coding assistants (`opencode.json` `-free` models, Cline BYOK free keys, `agy`, Context7 MCP) never route to local Ollama (`localhost:11434`).

## Alternatives Rejected

- **External project boards (Jira/Linear):** Added administrative overhead outside GitHub Native milestones and YAML issue/PR templates.

- **Auto-review on every commit in CodeRabbit:** Burns free-tier review quotas on WIP pushes and creates noisy stale comments.

- **Routing coding agents to local Ollama (`localhost:11434`):** Contends for the `6 GB` retail edge GPU reserved for Stage 3/5 runtime verification and yields weaker diff reviews.

## Key Invariants

- Never edit `PROJECT_STATE.md` in feature PRs; report verified SHAs, run IDs, and metrics in the PR description.
- Never route coding agents to `localhost:11434`; native host Ollama is exclusively reserved for Stage 3 VLM and Stage 5 BI.
- Every PR must pass `make agent-verify` (`ruff`, `mypy src`, `pytest -ra`, `gitleaks`) and receive `review-ready` before merge.
