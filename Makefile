.PHONY: test lint baselines ppo signal memory robust opponents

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

# Trains thirty agents (about an hour on four cores) and rebuilds results/memory.csv
memory:
	uv run python -m robust_mm.experiments.memory

# Trains fifty agents (about fifty minutes on four cores) and rebuilds results/robust.csv
robust:
	uv run python -m robust_mm.experiments.robust

# Trains fifty agents and an opponent for each (about eighty minutes on four cores) and rebuilds
# results/opponents.csv
opponents:
	uv run python -m robust_mm.experiments.opponents
