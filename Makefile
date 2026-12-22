.PHONY: test lint baselines ppo signal

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

# Rebuilds results/baselines.csv and the README figures
baselines:
	uv run python -m robust_mm.experiments.baselines

# Trains five agents (about five minutes on four cores) and rebuilds results/ppo.csv
ppo:
	uv run python -m robust_mm.experiments.ppo

# Trains forty agents (about thirty minutes on four cores) and rebuilds results/signal.csv
signal:
	uv run python -m robust_mm.experiments.signal
