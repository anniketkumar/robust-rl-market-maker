# Robust RL Market Maker

A reinforcement learning agent that quotes buy and sell prices, measured against the exact best
possible policy, then trained to survive an opponent that wants it to lose money.

**Research question:** when does adversarial training make a market-making agent more robust than
domain randomisation, and what does it cost in normal conditions?

**So far:** a PPO agent that starts from nothing and learns to score within 0.4% of the best possible
policy, learns to trade on a price signal when there is one, and partly works out a hidden signal from past
prices and trades. When something pushes the price against it, training against an opponent brings it close
to the best possible defence, while training on random conditions does not help.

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
| **PPO, mean of 5 seeds** | **58.96** | **0.15 ± 0.06** |
| Optimal | 59.11 | 0 |

The ± is a 95% confidence interval across seeds. The worst seed has a gap of 0.22, so every seed beats
both formulas. Settings were chosen on a separate seed that is not in the table. Every seed is in
[results/ppo.csv](results/ppo.csv).

![Quotes learned by each agent](docs/figures/ppo_quotes.png)

*How far below the mid-price each strategy bids at the start of an episode. All five agents land close
to the optimal line, not the Avellaneda–Stoikov one.*

This is the check that the learning code works, and the later experiments depend on it.

## Trading on a signal

Real markets contain traders who know more than you do. Here a signal hints at the next price moves,
and informed traders act on it: they buy from you just before the price rises. That is adverse
selection. Each column is a signal strength: how fast the price drifts for each unit of the signal.

| Score | 0 | 5 | 10 | 20 |
|---|---|---|---|---|
| GLFT | 52.8 | 41.4 | 29.9 | 7.0 |
| Avellaneda–Stoikov | 52.4 | 45.8 | 39.1 | 25.9 |
| PPO without the signal | 54.0 ± 0.1 | 46.5 ± 0.1 | 41.8 ± 0.2 | 35.3 ± 0.2 |
| **PPO with the signal** | **54.7 ± 0.1** | **52.8 ± 0.2** | **57.9 ± 0.3** | **79.1 ± 1.2** |
| Near-optimal with the signal | 55.1 | 53.3 | 58.9 | 83.6 |

PPO rows are the mean of 5 seeds with a 95% confidence interval. The settings are the ones chosen for
the simple market. Informed traders are present in every column, including the first, so scores there
are lower than in the tables above. Every run is in [results/signal.csv](results/signal.csv).

![Score as the signal gets stronger](docs/figures/signal_value.png)

- **Reading the signal is worth a lot.** At strength 10 it adds 16 points over the same agent without it.
- **The agent defends itself even when it cannot see the signal.** It learns to hold less inventory, and
  still beats both formulas when the signal moves the price.
- **There is room to improve.** At strength 20 the agent is about 4.5 points short of near-optimal.

A markout is how far the price moves in your favour after a trade. The formulas trade just before the
price moves against them. The agent that sees the signal trades just before it moves its way.

![Price move after each trade](docs/figures/markouts.png)

*Markouts at strength 10. The spread earned on each trade is left out.*

## Working out a hidden signal

In practice nobody hands you the signal. Here every agent is blind to it, but some can use the past.
Rising prices, and customers who keep buying, both hint that it is high.

| Score | 5 | 10 | 20 |
|---|---|---|---|
| PPO without memory | 46.5 ± 0.1 | 41.8 ± 0.2 | 35.3 ± 0.2 |
| PPO with averages | 46.9 ± 0.2 | **45.3 ± 0.2** | 52.3 ± 0.5 |
| PPO with a GRU | 46.9 ± 0.1 | 44.8 ± 0.2 | **54.1 ± 0.7** |
| Filter and solver | 47.6 | 46.4 | 60.6 |
| PPO that sees the signal | 52.8 ± 0.2 | 57.9 ± 0.3 | 79.1 ± 1.2 |

The columns are the signal strengths from the section above. PPO rows are the mean of 5 seeds with a
95% confidence interval, and every run is in [results/memory.csv](results/memory.csv).

- **Averages** gives the agent a running average of recent price moves and trades, a feature chosen by
  hand. **GRU** is a recurrent network that learns for itself what to remember.
- **Filter and solver** is the classical answer: estimate the signal with a filter, then solve for the
  best quotes. It is told the exact settings of the market, which the agents have to discover.

![Score gained by using the past](docs/figures/memory.png)

- **Memory helps, and more so when the signal is strong.** It recovers about three quarters of what the
  classical benchmark gains at strengths 10 and 20.
- **A recurrent network is not always better than a simple feature.** The averages win at strength 10,
  and the GRU wins at strength 20.
- **Trades are clues too.** A filter that used prices alone, and ignored what its own trades revealed,
  scored below the agent with no memory at strength 5.

## Training against an opponent

Now something else moves the price. At every step an extra drift is added, up to a fixed limit, and the
agent is not told. The question is who should choose that drift during training:

- **Random per episode:** one random drift for the whole episode. This is the usual domain randomisation.
- **Random persistent:** a new random drift every 20 steps.
- **Opponent:** a second network, trained at the same time, that sees the agent's inventory and earns
  whatever the agent loses.

Every agent is then scored against the worst possible attack, which can be worked out exactly: always
push against the inventory. The agents below trained with a limit of 10.

| | No attack | Attack of 5 | 10 | 20 | Worst 5% at 10 |
|---|---|---|---|---|---|
| Avellaneda–Stoikov | 56.8 | 52.0 | 47.1 | 37.5 | 33.6 |
| GLFT | 58.5 | 49.8 | 41.2 | 23.9 | 22.2 |
| PPO, normal training | 59.0 ± 0.1 | 50.9 ± 0.1 | 42.9 ± 0.3 | 26.9 ± 0.6 | 23.6 ± 0.8 |
| PPO, random per episode | 58.9 ± 0.1 | 50.8 ± 0.4 | 42.7 ± 0.8 | 26.4 ± 1.6 | 22.7 ± 1.6 |
| PPO, random persistent | 58.9 ± 0.1 | 50.9 ± 0.7 | 42.9 ± 1.4 | 26.8 ± 2.8 | 23.3 ± 2.9 |
| **PPO, trained against an opponent** | 56.5 ± 0.2 | 52.8 ± 0.1 | 49.0 ± 0.1 | 41.6 ± 0.2 | 36.4 ± 0.2 |
| Best defence against 10 | 56.1 | 52.7 | 49.2 | 42.4 | 36.8 |

PPO rows are the mean of 5 seeds with a 95% confidence interval. The last column is the mean profit in
the worst 5% of episodes under an attack of 10. The hidden price signal is switched off here.

![Worst-case score as attacks get stronger](docs/figures/worst_case.png)

*The lines for normal, per-episode and persistent training lie on top of each other. Bands run from the
worst seed to the best.*

- **Training against an opponent works.** Under an attack of 10 it adds about 6 points over normal
  training, and lands within 0.3 of the best possible defence.
- **Random conditions did not help.** These agents score the same as with normal training, at every limit
  tried. A random drift is as likely to help as to hurt, so on average it gives an agent without memory
  almost no reason to hold less inventory.
- **Safety has a price.** The opponent-trained agent gives up about 2.5 points when nobody attacks. It is
  the better choice only if attacks stronger than about 3 are expected.

A stronger opponent in training buys more protection and costs more in calm markets:

| Opponent's limit in training | No attack | Attack of 5 | 10 | 20 | Worst 5% at 10 |
|---|---|---|---|---|---|
| 5 | 57.9 ± 0.1 | 53.0 ± 0.0 | 48.0 ± 0.2 | 38.2 ± 0.4 | 34.3 ± 0.3 |
| 10 | 56.5 ± 0.2 | 52.8 ± 0.1 | 49.0 ± 0.1 | 41.6 ± 0.2 | 36.4 ± 0.2 |
| 20 | 54.2 ± 0.3 | 51.5 ± 0.2 | 48.7 ± 0.1 | 43.3 ± 0.1 | 36.7 ± 0.1 |

**What this does not show.** The attack only moves the price, and the opponent sees the inventory, which a
real one would not. The agents have no memory, so they cannot notice a lasting drift and react to it.
Random conditions may do better for agents that can. Every run is in
[results/robust.csv](results/robust.csv).

## How the optimum is found

In this market only the inventory and the time left matter, so the best quotes can be found by
working backwards from the last step ([solver/optimal.py](src/robust_mm/solver/optimal.py)). That
gives an exact yardstick for a learned agent. The tests check it against a search over every pair of
quotes, and against simulation. With a signal the same method runs on a grid of signal values
([solver/signal.py](src/robust_mm/solver/signal.py)), so that reference is very close to the best but not
exact. The best defence against an attack comes from the same method, with the worst drift taken off at
every step ([solver/worst_case.py](src/robust_mm/solver/worst_case.py)).

## Run it

```
uv sync
uv run pytest
make baselines    # rebuilds the baseline table and its two figures
make ppo          # trains five agents, about five minutes on four cores
make signal       # trains forty agents, about thirty minutes on four cores
make memory       # trains thirty agents, about an hour on four cores (run make signal first)
make robust       # trains fifty agents, about fifty minutes on four cores
```

## References

- Avellaneda and Stoikov (2008), *High-frequency trading in a limit order book*
- Guéant, Lehalle and Fernandez-Tapia (2013), *Dealing with the inventory risk*
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*
- Cho et al. (2014), *Learning Phrase Representations using RNN Encoder-Decoder*, for the GRU
- Pinto et al. (2017), *Robust Adversarial Reinforcement Learning*
- Spooner and Savani (2020), *Robust Market Making via Adversarial Reinforcement Learning*
