.PHONY: fmt fmt-check lint mypy typecheck test test-e2e quality ci

PY_TARGETS = tests splat_studio tools/export_desktop_onnx.py

fmt:
	uv run ruff format $(PY_TARGETS)

fmt-check:
	uv run ruff format --check $(PY_TARGETS)

lint:
	uv run ruff check $(PY_TARGETS)

mypy:
	uv run mypy $(PY_TARGETS)

typecheck: mypy

test:
	uv run pytest -v

test-e2e:
	SPLAT_RUN_E2E=1 uv run --no-sync pytest tests/test_layered_e2e.py -v -s

quality: fmt-check lint mypy test

ci: quality
