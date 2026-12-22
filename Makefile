.PHONY: test lint baselines

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

# Rebuilds results/baselines.csv and the README figures
baselines:
	uv run python -m robust_mm.experiments.baselines
