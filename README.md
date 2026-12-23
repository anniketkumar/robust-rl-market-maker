# Robust RL Market Maker

A reinforcement learning agent that quotes buy and sell prices, measured against the exact best
possible policy, then trained to survive an opponent that wants it to lose money.

**Research question:** when does adversarial training make a market-making agent more robust than
domain randomisation, and what does it cost in normal conditions?

**So far:** a PPO agent that starts from nothing and learns to score within 0.4% of the best possible
policy, learns to trade on a price signal when there is one, and partly works out a hidden signal from past
prices and trades. Trained against an opponent, it stays within about 2 points of the best possible score
even against opponents it has never met. Training on random conditions leaves it 12 points or more behind that.
In real crypto prices there is a small signal of the same kind, and it can be forecast on unseen days.

**On real days** every strategy loses money, even before fees. Training against an opponent still loses less than
normal training on all 21 unseen days, but correcting the simulator's biggest mistake helps far more.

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
- **Random conditions did not help here.** These agents score the same as with normal training, at every limit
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

Every run is in [results/robust.csv](results/robust.csv). In this test the attack only moves the price, and
the agents cannot remember the past. The next test changes both.

## Opponents the agent has never met

This opponent is smarter, and it has to choose its moments:

- It can also **tilt the orders**, so that customers sell to the agent just before the price falls. That is
  what informed traders do.
- It has a **budget**: enough to push the price at full strength for half of the episode. That is as much
  as the random conditions use on average.
- It remembers recent price moves and trades. Half of the agents do too, through the running averages from
  the section above.

Each finished agent then faces 13 opponents it did not train with: a new one trained from scratch against
it, nine trained against the other agents, and three attacks planned by dynamic programming. The table
shows its score against the most harmful of them.

| Trained on | Memory | No attack | Random conditions | Most harmful opponent |
|---|---|---|---|---|
| Normal conditions | no | 59.0 ± 0.1 | 57.7 ± 0.1 | 10.2 ± 6.9 |
| Normal conditions | yes | 58.9 ± 0.1 | 57.6 ± 0.2 | 11.0 ± 5.2 |
| Random per episode | no | 58.6 ± 0.1 | 57.4 ± 0.1 | 27.8 ± 1.4 |
| Random per episode | yes | 58.0 ± 0.2 | 57.6 ± 0.2 | 13.3 ± 9.3 |
| Random persistent | no | 59.0 ± 0.1 | 57.7 ± 0.1 | 15.2 ± 2.1 |
| Random persistent | yes | 58.7 ± 0.2 | 57.9 ± 0.1 | 17.6 ± 7.5 |
| **An opponent** | no | 54.6 ± 0.4 | 53.3 ± 0.5 | **39.8 ± 0.4** |
| **An opponent** | yes | 54.8 ± 0.5 | 53.7 ± 0.5 | **39.5 ± 0.3** |
| An opponent and its past versions | no | 55.5 ± 0.4 | 54.2 ± 0.5 | 39.2 ± 0.8 |
| An opponent and its past versions | yes | 55.7 ± 0.3 | 54.7 ± 0.3 | 38.8 ± 0.4 |
| *Avellaneda–Stoikov* | no | 56.8 | 55.4 | 33.5 |
| *GLFT* | no | 58.5 | 57.1 | 12.7 |
| *Best possible against the opponent* | | | | 40.8 |

PPO rows are the mean of 5 seeds with a 95% confidence interval. The last row is an upper limit for any
market maker, found by trying every pair of quotes against every attack.

![Score against the most harmful opponent](docs/figures/toughness.png)

*Small dots are single seeds.*

- **The toughness carries over.** Agents trained against one opponent stay within about 2 points of the
  best possible score against opponents they never met.
- **Random conditions help in one case.** Holding one random push for a whole episode raises the worst score
  from 10 to 28 for agents without memory. That is still 12 points behind training against an opponent.
- **Memory did not make agents tougher.** With random pushes for a whole episode it wiped out most of the
  gain, from 28 to 13. A likely reason is that these agents rely on the recent past to spot danger, and hold
  more inventory when it looks quiet. This was not tested directly.
- **Safety costs more here.** The opponent-trained agents give up about 4.5 points in calm markets. Adding
  past versions of the opponent lowers that to about 3.5, for slightly less protection.
- **Learned opponents alone would hide the problem.** Against a new learned opponent, normal agents without
  memory score 17. The planned attack brings them to 10. Fragile agents look safer than they are if the
  test opponent is weak.

**What this does not show.** The opponent sees the inventory, which a real one would not, so this is a
worst case. For agents with memory the most harmful attack cannot be worked out exactly, so their true
worst score may be lower than the table says. Memory here means running averages. A recurrent network was
not tested in this experiment. Every run, with the score against each opponent, is in
[results/opponents.csv](results/opponents.csv).

## Forecasting a real market

Everything above happens in a simulator, where the price signal is invented. This section looks for a real
one. The data is every quote and trade of Solana and Bitcoin futures on Binance: 56 days, reduced to one
row per second. Each model learns from four weeks in November 2023, and never sees the days it is scored on.

The table shows how much of the price moves over the next second each forecast explains (R², in %).

| | Solana, Dec 2023 | Solana, Mar 2024 | Bitcoin, Dec 2023 | Bitcoin, Mar 2024 |
|---|---|---|---|---|
| Imbalance only | 1.16 ± 0.21 | 1.89 ± 0.64 | 4.81 ± 1.16 | 5.75 ± 1.40 |
| Linear, one market | 1.26 ± 0.24 | 2.04 ± 0.70 | 5.24 ± 1.35 | 5.85 ± 1.51 |
| Linear, both markets | 1.34 ± 0.22 | **2.36 ± 0.76** | 5.57 ± 1.36 | 6.04 ± 1.54 |
| Neural network | **1.40 ± 0.23** | 1.59 ± 0.64 | **6.44 ± 1.14** | **6.06 ± 1.39** |

The ± is a 95% confidence interval across days: 14 in December and 7 in March. The neural network is the
mean of 5 seeds. Forecasts for 5 and 10 seconds are weaker, and are in
[results/forecast.csv](results/forecast.csv) with every single day.

![Forecasts against what happened](docs/figures/forecast.png)

*Left: each dot is a twentieth of the December seconds, sorted by forecast. Right: every unseen day. A bp is
0.01% of the price.*

- **There is a real signal, and it is small.** Most of it comes from one number, the imbalance: whether more
  is waiting to be bought or sold at the best prices.
- **The other market helps a little.** Solana is easier to forecast when Bitcoin is watched too.
- **The neural network wins on Bitcoin, but it ages.** In December it beat the linear model on all 14 Bitcoin
  days, and on Solana it was barely ahead. Three months later its Bitcoin lead was gone, and on Solana it
  lost to the linear model on all 7 days.
- **The signal is no money machine.** A typical one-second Solana forecast is 0.2 bp. An example maker fee for
  an ordinary Binance user is 2 bp, ten times as much.

The models see only the best bid and ask, not the orders behind them. The network's settings were chosen on
a separate week between the training and test days.

## Replaying real days

The last test is the hardest: do results from the simulator survive in a real market?

The simulator is fitted to four weeks of Solana futures in the usual way, by measuring how much the price
moves, how often a quote fills at each distance, and what the forecast is worth. Agents train in it, and are
then replayed second by second on days that nothing has seen. A quote fills only when a real trade goes
through its price.

Profit is in bp for each 200 seconds, before fees, trading one unit at a time.

| | Simulator | Real, Dec 2023 | Real, Mar 2024 | Worst 5%, Dec | Fills, Dec |
|---|---|---|---|---|---|
| Avellaneda–Stoikov | 132 | -33.5 ± 8.2 | -54.2 ± 34.1 | -167 | 35 |
| GLFT | 159 | -48.6 ± 12.2 | -71.9 ± 39.7 | -293 | 49 |
| Near-optimal with signal | 161 | -41.6 ± 11.2 | -62.7 ± 36.6 | -267 | 43 |
| PPO, standard simulator | 159 | -40.0 ± 12.5 | -57.0 ± 33.9 | -294 | 40 |
| PPO, random per episode | 156 | -39.1 ± 11.3 | -55.7 ± 34.0 | -260 | 39 |
| PPO, random persistent | 158 | -38.9 ± 11.7 | -55.6 ± 33.7 | -275 | 39 |
| PPO, against an opponent | 119 | -32.2 ± 8.3 | -50.5 ± 33.3 | **-172** | 32 |
| **PPO, corrected simulator** | 71 | **-6.7 ± 7.6** | **-6.8 ± 8.6** | -221 | 6 |
| **PPO, trained on real days** | 62 | **-6.3 ± 9.2** | **-5.9 ± 8.7** | -247 | 5 |

The ± is a 95% confidence interval across days: 14 in December and 7 in March. PPO rows are the mean of 5
seeds.

![Simulator against reality](docs/figures/reality.png)

- **Nothing makes money, even before fees.** The simulator promises about 160 bp, and the real market takes
  about 40. The best agents are the ones that learned to hardly trade.
- **The reason is adverse selection.** The standard simulator assumes that a fill says nothing about where the
  price goes in that same second. In reality a sell order fills *because* the price is rising. Within a second
  each fill close to the mid-price has lost about 0.9 bp.
- **Training against an opponent helps on real days too.** It loses less than normal training on all 21
  unseen days, by 7.8 ± 4.6 bp in December and 6.6 ± 3.5 bp in March, and its worst episodes are about 40%
  less bad. Random conditions helped by only about 1 bp.
- **The simulator's ranking does not hold.** Among the agents trained in the standard simulator,
  the one with the lowest simulated profit does best in reality.
- **Fixing the simulator matters more than any training method.** The corrected version has one extra
  setting, measured from the same data: orders go with the price move of the same second. An agent trained
  there loses about as little as one trained on real days.

The correction is rough. As the left figure shows, one number cannot fit every distance: it is too harsh close
to the mid-price and too kind far away.

An example maker fee of 2 bp for each fill would add about 80 bp to the loss of the standard agent, and about
12 bp to that of the corrected one.

**What this does not show.** Quotes change once a second and arrive a tenth of a second late, which is slow for
a real market maker, and a faster one should lose less to moving prices. The replay ignores the queue of other
orders and any effect the agent would have on the market. It covers one market in one period. Results for
every day, and for a kinder fill rule, are in [results/replay.csv](results/replay.csv), and the fitted settings
are in [results/calibration.csv](results/calibration.csv).

## How the optimum is found

In this market only the inventory and the time left matter, so the best quotes can be found by
working backwards from the last step ([solver/optimal.py](src/robust_mm/solver/optimal.py)). That
gives an exact yardstick for a learned agent. The tests check it against a search over every pair of
quotes, and against simulation. With a signal the same method runs on a grid of signal values
([solver/signal.py](src/robust_mm/solver/signal.py)), so that reference is very close to the best but not
exact. The best defence against an attack comes from the same method, with the worst drift taken off at
every step ([solver/worst_case.py](src/robust_mm/solver/worst_case.py)). For the opponent with a budget, the
budget that is left becomes one more thing to keep track of
([solver/attack.py](src/robust_mm/solver/attack.py)).

## Run it

```
uv sync
uv run pytest
make baselines    # rebuilds the baseline table and its two figures
make ppo          # trains five agents, about five minutes on four cores
make signal       # trains forty agents, about thirty minutes on four cores
make memory       # trains thirty agents, about an hour on four cores (run make signal first)
make robust       # trains fifty agents, about fifty minutes on four cores
make opponents    # trains fifty agents and an opponent for each, about eighty minutes on four cores
make data         # downloads about 18 GB of market data and keeps 200 MB
make forecast     # trains and scores the forecasts, about six minutes (run make data first)
make replay       # trains thirty agents and replays them on real days, about thirty minutes (run make data first)
```

## References

- Avellaneda and Stoikov (2008), *High-frequency trading in a limit order book*
- Guéant, Lehalle and Fernandez-Tapia (2013), *Dealing with the inventory risk*
- Cont, Kukanov and Stoikov (2014), *The price impact of order book events*
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*
- Cho et al. (2014), *Learning Phrase Representations using RNN Encoder-Decoder*, for the GRU
- Pinto et al. (2017), *Robust Adversarial Reinforcement Learning*
- Spooner and Savani (2020), *Robust Market Making via Adversarial Reinforcement Learning*
