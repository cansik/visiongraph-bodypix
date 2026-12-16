.PHONY: sync fmt fmt-check lint test benchmark export build

default: build

sync:
	uv sync --locked

fmt:
	uv run --locked ruff format .

fmt-check:
	uv run --locked ruff format --check .

lint:
	uv run --locked ruff check .

test:
	uv run --locked python -m pytest

export:
	uv run --locked --group export python convert.py

benchmark:
	uv run --locked --group benchmark python -m benchmark.compare

build:
	uv build --clear
