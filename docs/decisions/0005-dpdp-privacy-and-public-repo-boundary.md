---
id: ADR-0005
title: DPDP Rules 2025 Stage 0 Privacy and Public Repository Boundary
visibility: public
audience: [dev, mentor, customer]
status: accepted
---

## Context

Live Indian retail shelf capture (Hyderabad store `I2` and live edge camera ingestion) can inadvertently record shopper or staff faces and device EXIF metadata, triggering obligations under India's Digital Personal Data Protection (DPDP) Rules 2025. Simultaneously, the GitHub repository is public and accessed by `$0` cloud coding assistants.

## Decision

We enforce a strict Stage 0 privacy gate in `src/data/privacy.py` and a four-tier artifact boundary:

1. **In-RAM Stage 0 Sanitization:** OpenCV `YuNet` (`face_detection_yunet_2023mar.onnx`, `sha256=8f2383e4...`) blurs detected faces while EXIF metadata is stripped (`0` tags remaining) strictly in RAM before saving live store images/videos to disk or making any external API call.

2. **Strict Privacy Scope:** Stage 0 `YuNet` privacy applies strictly to live store media and Hyderabad `I2` captures. Public academic benchmarks (`SKU-110K`, `RPC`) are explicitly exempt so product packaging artwork and printed portraits are never blurred.

3. **Public GitHub (`nous-engine/retail_project`):** Hosts source code, YAML configs, synthetic test fixtures, lightweight manifests, and public-safe ADRs only.

4. **Private HF Hub (`nous-engine/retail-cv-bi-artifacts`):** Hosts `.pt`/`.onnx`/`.faiss` binaries and large evaluation manifests (404 in incognito).

5. **GitHub Release (`v0.1-proposal`) & Gitignored `/docs/local/`:** Frozen proposal deliverables live on Release `v0.1-proposal`, while private notes (`/docs/local/`), `data/indian_store/`, and `.env*` stay strictly local and gitignored.

## Alternatives Rejected

- **Post-hoc blurring after saving raw frames to disk:** Leaves unredacted PII on local storage even briefly, violating DPDP privacy-by-design.

- **Applying `YuNet` to `SKU-110K` and `RPC`:** Degrades brand packaging artwork and printed faces on cereal boxes, cosmetics, and beverage cans.

- **Hosting private datasets in a single private monorepo:** Prevents clean open-source showcase, blocks free OSS CI/CodeRabbit tiers, and weakens access isolation.

## Key Invariants

- Live store and `I2` media must pass `YuNet` face blur + EXIF strip in RAM before disk persistence or external egress.
- Public academic benchmarks (`SKU-110K`, `RPC`) remain exempt from `YuNet` blurring to preserve packaging artwork fidelity.
- Never commit `.env*`, raw `I2` media, or model binaries to public GitHub; never expose private media or `.env` to free cloud coding endpoints.
- Keep `opencode.json` read-denies aligned with `.gitignore` for `.env*`, `data/indian_store/**`, and `*.db`/`*.sqlite*`.
