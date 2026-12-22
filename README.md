# Robust RL Market Maker

A reinforcement learning agent that quotes buy and sell prices, measured against the exact best
possible policy, then trained to survive an opponent that wants it to lose money.

**Research question:** when does adversarial training make a market-making agent more robust than
domain randomisation, and what does it cost in normal conditions?

**So far:** a PPO agent that starts from nothing and learns to score within 0.3% of the best possible
policy, across five random seeds. The robustness experiments come next.

## The market

A market maker always offers to buy slightly below the mid-price and to sell slightly above it. It
earns the gap when both sides trade, and loses when the price moves against the inventory it holds.

![One simulated episode](docs/figures/episode.png)

*One episode of the optimal policy. When inventory drifts away from zero, both quotes shift to
bring it back.*

The price is a random walk, and a quote placed further from the mid-price fills less often. Each
strategy is scored on its mean profit minus a penalty for holding inventory.

## Baseline results

20,000 episodes, with the same random numbers for every strategy. The best possible score, computed
exactly, is **59.11**.

| Strategy | Score | Mean profit | Std of profit | Mean of worst 5% | Average inventory size |
|---|---|---|---|---|---|
| Symmetric | 54.51 ± 0.20 | 60.82 | 12.70 | 32.90 | 4.20 |
| Avellaneda–Stoikov | 56.81 ± 0.09 | 57.25 | 6.36 | 44.35 | 1.07 |
| GLFT | 58.54 ± 0.10 | 59.60 | 7.15 | 44.96 | 1.79 |
| Optimal | 59.18 ± 0.10 | 60.24 | 7.58 | 44.69 | 1.79 |

The ± is a 95% confidence interval. Every column is in
[results/baselines.csv](results/baselines.csv).

**The famous formula is not the target.** Avellaneda–Stoikov shifts its quotes about seven times too
far for each unit it holds, so a well-trained agent should not look like it. The later GLFT formula
is close to optimal.

![How far each strategy shifts its quotes](docs/figures/skew.png)

*Shift at the start of an episode. The Avellaneda–Stoikov line bends because quotes are not allowed
to cross the mid-price.*

## The agent finds the optimum

PPO sees only its inventory and the time left. It is never shown the formulas or the optimal quotes.
Each trained agent is scored exactly, without simulation noise.

| | Exact score | Gap to optimal |
|---|---|---|
| Avellaneda–Stoikov | 56.76 | 2.35 |
| GLFT | 58.47 | 0.64 |
| **PPO, mean of 5 seeds** | **58.99** | **0.12 ± 0.04** |
| Optimal | 59.11 | 0 |

The ± is a 95% confidence interval across seeds. The worst seed has a gap of 0.17, so every seed beats
both formulas. Settings were chosen on a separate seed that is not in the table. Every seed is in
[results/ppo.csv](results/ppo.csv).

![Quotes learned by each agent](docs/figures/ppo_quotes.png)

*How far below the mid-price each strategy bids at the start of an episode. All five agents land close
to the optimal line, not the Avellaneda–Stoikov one.*

This is the check that the learning code works, and the later experiments depend on it.

## How the optimum is found

In this market only the inventory and the time left matter, so the best quotes can be found by
working backwards from the last step ([solver/optimal.py](src/robust_mm/solver/optimal.py)). That
gives an exact yardstick for a learned agent. The tests check it against a search over every pair of
quotes, and against both simulators.

## Run it

```
uv sync
uv run pytest
make baselines    # rebuilds the baseline table and its two figures
make ppo          # trains five agents, about five minutes on four cores
```

## References

- Avellaneda and Stoikov (2008), *High-frequency trading in a limit order book*
- Guéant, Lehalle and Fernandez-Tapia (2013), *Dealing with the inventory risk*
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*
