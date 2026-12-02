.PHONY: lock sync lint format typecheck test check fetch-yunet audit-sku110k audit-rpc clean

UV ?= uv

lock:
	$(UV) lock

sync:
	$(UV) sync --frozen --group dev

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

typecheck:
	$(UV) run mypy src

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
