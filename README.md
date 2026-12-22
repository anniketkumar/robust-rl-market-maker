# Robust RL Market Maker

A reinforcement learning agent that quotes buy and sell prices, measured against the exact best
possible policy, then trained to survive an opponent that wants it to lose money.

**Research question:** when does adversarial training make a market-making agent more robust than
domain randomisation, and what does it cost in normal conditions?

## Setup

```
uv sync
uv run pytest
```
