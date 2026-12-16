.PHONY: fmt fmt-check lint mypy typecheck test quality ci

PY_TARGETS = tests sharp_studio/layered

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

quality: fmt-check lint mypy test

ci: quality
