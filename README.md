# Robust RL Market Maker

A market maker offers to buy slightly below the current price and to sell slightly above it, all day long. This
project trains one with reinforcement learning, then trains an opponent whose only goal is to make it lose
money, and finally replays it on real crypto markets.

**Research question:** does training against an opponent make a market-making agent tougher than training on
random conditions, and what does it cost when nobody attacks?

![Two agents under attack](docs/figures/demo.gif)

*The same random market, and each agent faces the worst possible attack on itself. The agent on the left was
trained in normal conditions, and the one on the right against an opponent. This is a typical episode: the gap
between the two is the median of 2,001.*

**[Read the research note](note/research-note.pdf)** (PDF) or **[see every result](docs/results.md)**.

## What I found

**1. An opponent makes the agent tough. Random conditions mostly do not.** Every agent faces 13 opponents that it
never trained against. The best possible score can be computed exactly, so it is clear how much room is left.

| Trained on | Calm markets | Most harmful opponent |
|---|---|---|
| Normal conditions | 59.0 | 10.2 |
| Random conditions, new every 20 steps | 59.0 | 15.2 |
| Random conditions, one per episode | 58.6 | 27.8 |
| **An opponent** | 54.6 | **39.8** |
| *Best possible* | 59.1 | 40.8 |

**2. A larger inventory penalty does the same job.** Agents trained in normal conditions, but with a penalty 20 to 40
times larger, are as tough and give up as much. What the opponent adds is a way to choose the amount of
caution.

![Calm score against score under attack](docs/figures/tradeoff.png)

*Each dot is one agent. The line is the exact best policy for each size of the penalty.*

**3. On real days everything loses money, and the simulator is why.** Fitted to real Solana data, the standard
simulator promises about 160 bp for each 200 seconds. The real market takes about 40. The simulator assumes that
a fill says nothing about where the price goes next, while real orders fill *because* the price is moving.

| Trained in | Simulator | Real, Dec 2023 | Real, Mar 2024 |
|---|---|---|---|
| Standard simulator | 159 | -40.0 | -57.0 |
| Standard simulator, against an opponent | 119 | -32.2 | -50.5 |
| **Simulator corrected for this effect** | 71 | **-6.7** | **-6.8** |
| Real days | 62 | -6.3 | -5.9 |

*Profit in bp (0.01%), before fees, on days that no agent has seen.* Training against an opponent helped on all 21
days, but correcting the simulator helped far more. Those agents learn to hardly trade.

Along the way, the agent also [learns to score within 0.4% of the optimum](docs/results.md#the-agent-finds-the-optimum),
[trades on a price signal](docs/results.md#trading-on-a-signal), [works out a hidden one from the
past](docs/results.md#working-out-a-hidden-signal), and there is a [forecast of real price
moves](docs/results.md#forecasting-a-real-market) that holds up on unseen days.

Scores are the mean of 5 seeds. Confidence intervals are in the detailed results.

## How it is checked

- **Against exact answers.** In the simple market, dynamic programming gives the best policy, the worst attack on any
  policy without memory, and the best possible defence. No learned agent beats these limits.
- **On what it has never seen.** Test opponents are new, and real test days come after the training days. One week is
  three months later.
- **With the settings chosen elsewhere.** They come from a separate seed or a separate week.
- **With tests.** They check the simulators against each other, and the solvers against brute force and simulation.

## Limits

- The opponent sees the agent's inventory, which a real one would not. That makes it a worst case.
- On real days the agent changes its quotes only once a second, which is slow for a real market maker.
- The replay ignores the queue of waiting orders and any effect of the agent on the market.
- The real data covers two coins on one exchange, over 56 days.

## Find your way around

| Folder | What is in it |
|---|---|
| [`envs`](src/robust_mm/envs) | The market simulator, in NumPy to read and in JAX to train fast |
| [`baselines`](src/robust_mm/baselines) | The formulas of Avellaneda–Stoikov and Guéant–Lehalle–Fernandez-Tapia |
| [`solver`](src/robust_mm/solver) | Exact best policies, worst attacks and best defences |
| [`agents`](src/robust_mm/agents) | PPO written from scratch, with memory, opponents and random conditions |
| [`data`](src/robust_mm/data), [`models`](src/robust_mm/models) | Real quotes and trades, and forecasts of the next price move |
| [`replay`](src/robust_mm/replay) | Fitting the simulator to real data, and replaying real days |
| [`experiments`](src/robust_mm/experiments) | One file for each result. Every table is saved in [`results`](results) |

## Run it

```
uv sync
uv run pytest
```

Each command rebuilds one set of results. Times are for four cores.

| Command | What it does | Time |
|---|---|---|
| `make baselines` | Formulas and the exact optimum | seconds |
| `make ppo` | PPO against the optimum | 5 minutes |
| `make signal` | Trading on a visible signal | 30 minutes |
| `make memory` | Working out a hidden signal (after `signal`) | 1 hour |
| `make robust` | Price attacks | 50 minutes |
| `make opponents` | Opponents never met in training | 80 minutes |
| `make data` | Downloads about 18 GB and keeps 200 MB | 30 minutes or more |
| `make forecast` | Forecasts of real price moves (after `data`) | 6 minutes |
| `make replay` | Agents on real days (after `data`) | 30 minutes |
| `make penalty` | The inventory penalty (after `opponents` and `data`) | 20 minutes |
| `make demo` | The animation above | 4 minutes |
| `make note` | The PDF, which needs LaTeX | seconds |

## References

- Avellaneda and Stoikov (2008), *High-frequency trading in a limit order book*
- Guéant, Lehalle and Fernandez-Tapia (2013), *Dealing with the inventory risk*
- Cont, Kukanov and Stoikov (2014), *The price impact of order book events*
- Cho et al. (2014), *Learning Phrase Representations using RNN Encoder-Decoder*, for the GRU
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*
- Pinto et al. (2017), *Robust Adversarial Reinforcement Learning*
- Spooner and Savani (2020), *Robust Market Making via Adversarial Reinforcement Learning*
- DeLise (2024), *The Negative Drift of a Limit Order Fill*
- Albers et al. (2025), *The Market Maker's Dilemma*
