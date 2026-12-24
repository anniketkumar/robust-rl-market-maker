.PHONY: test lint baselines ppo signal memory robust opponents data forecast replay penalty \
	demo note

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

# Downloads 56 days of two markets (about 18 GB) and keeps one row per second (about 200 MB)
data:
	uv run python -m robust_mm.experiments.download

# Trains and scores the forecasts (about six minutes on four cores). Run `make data` first
forecast:
	uv run python -m robust_mm.experiments.forecast

# Fits the simulator to real data, trains thirty agents and replays them on real days (about
# thirty minutes on four cores). Run `make data` first
replay:
	uv run python -m robust_mm.experiments.replay

# Compares an opponent with a larger inventory penalty (about twenty minutes on four cores). Run
# `make opponents` and `make data` first
penalty:
	uv run python -m robust_mm.experiments.penalty

# Trains two agents and animates them under attack (about four minutes)
demo:
	uv run python -m robust_mm.experiments.demo

# Needs a LaTeX installation with latexmk
note:
	cd note && latexmk -pdf -interaction=nonstopmode research-note.tex && latexmk -c
