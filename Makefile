.PHONY: fmt fmt-check lint mypy typecheck test test-e2e quality ci setup

PY_TARGETS = tests splat_studio

setup:
	uv sync --extra cu128
	uv run --no-sync python -c "import pathlib, urllib.request; p = pathlib.Path('models/big-lama.pt'); t = pathlib.Path('models/big-lama.pt.part'); p.parent.mkdir(parents=True, exist_ok=True); (not p.is_file() or p.stat().st_size == 0) and (urllib.request.urlretrieve('https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt', t), t.replace(p))"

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
