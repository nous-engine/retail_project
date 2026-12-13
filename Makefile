.PHONY: lock sync lint format typecheck test check fetch-yunet audit-sku110k audit-rpc clean agent-verify hf-push hf-pull

UV ?= uv

lock:
	$(UV) lock

sync:
	$(UV) sync --frozen --group dev --extra hf

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

typecheck:
	$(UV) run mypy src tools/project_kb tools/training_ops

test:
	$(UV) run pytest

check: lint typecheck test

fetch-yunet:
	$(UV) run python -m src.data.privacy fetch-model --dest checkpoints/face_detection_yunet_2023mar.onnx

audit-sku110k:
	$(UV) run python -m src.data.audit_sku110k \
		--raw-dir data/raw/sku110k \
		--processed-dir data/processed/detector \
		--manifests-dir data/manifests \
		--reports-dir data/reports \
		--qa-dir results/qualitative/d1_qa \
		--qa-samples 20

audit-rpc:
	$(UV) run python -m src.data.audit_rpc \
		--raw-dir data/raw/rpc \
		--processed-dir data/processed/recognition \
		--manifests-dir data/manifests \
		--reports-dir data/reports \
		--qa-dir results/qualitative/r1_qa

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage

agent-verify: lint typecheck
	$(UV) run pytest -ra
	@if command -v gitleaks >/dev/null 2>&1; then gitleaks detect --source . --no-banner; else echo "gitleaks not installed locally (enforced in GitHub CI)"; fi

hf-push:
	@test -n "$(LOCAL)" && test -n "$(REMOTE)" || (echo "Usage: make hf-push LOCAL=path/file REMOTE=hf/path MSG='commit msg'" && exit 1)
	$(UV) run --env-file .env python -m src.data.hf_registry push --local-path "$(LOCAL)" --path-in-repo "$(REMOTE)" --message "$(or $(MSG),chore: upload artifact)"

hf-pull:
	@test -n "$(REMOTE)" && test -n "$(REV)" || (echo "Usage: make hf-pull REMOTE=hf/path REV=<commit_sha> [DEST=data/hf_cache]" && exit 1)
	$(UV) run --env-file .env python -m src.data.hf_registry pull --path-in-repo "$(REMOTE)" --revision "$(REV)" --local-dir "$(or $(DEST),data/hf_cache)"
