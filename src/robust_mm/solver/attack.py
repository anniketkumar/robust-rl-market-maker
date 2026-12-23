"""Attacks that push the price and tilt the orders, with a limited budget.

Pushing the price all day is not realistic, so the opponent may only push at full strength for
part of the episode and has to choose its moments. It can also tilt the orders, so that customers
sell to the market maker just before the price falls. That is what informed traders do.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from robust_mm.envs import jax_env
from robust_mm.envs.numpy_env import Push, Pusher, View, fill_probability
from robust_mm.params import MarketParams


class Attack(NamedTuple):
    """What an opponent is allowed to do."""

    drift: float  # strongest price drift, in either direction
    tilt: float = 0.0  # strongest tilt of the orders
    budget: float = 1.0  # share of the steps it can push the price at full strength
    sees_past: bool = False  # whether a learned opponent also sees recent moves and trades

    def pushes(self, p: MarketParams) -> int:
        """How many steps at full strength the budget pays for."""
        return round(self.budget * p.n_steps)


class Plan(NamedTuple):
    """The most harmful attack on one policy. Tables are (step, pushes left, inventory)."""

    score: float  # what the market maker still earns
    drift: np.ndarray
    tilt: np.ndarray


def worst_attack(
    bid_distance: np.ndarray, ask_distance: np.ndarray, p: MarketParams, attack: Attack
) -> Plan:
    """Find the most harmful attack on a policy that only sees inventory and time.

    In each step the opponent pushes the price at full strength or not at all, and tilts the
    orders fully or not at all.
    """
    q, n = np.arange(-p.q_max, p.q_max + 1), attack.pushes(p)
    value = np.zeros((n + 1, len(q)))
    drift = np.zeros((p.n_steps, n + 1, len(q)))
    tilt = np.zeros_like(drift)
    choices = [(d, t) for t in (0.0, -attack.tilt, attack.tilt) for d in (0, -1, 1)]
    for i in reversed(range(p.n_steps)):
        after = value - p.phi * q**2 * p.dt
        outcomes = []
        for d, t in choices:
            p_bid = fill_probability(bid_distance[i], p, tilt=-t) * (q < p.q_max)
            p_ask = fill_probability(ask_distance[i], p, tilt=t) * (q > -p.q_max)
            then = np.vstack([after[:1], after[:-1]]) if d else after  # a push costs one unit
            up = np.hstack([then[:, 1:], then[:, -1:]])
            down = np.hstack([then[:, :1], then[:, :-1]])
            only_bid, only_ask = p_bid * (1 - p_ask), p_ask * (1 - p_bid)
            total = (
                p_bid * bid_distance[i]
                + p_ask * ask_distance[i]
                + only_bid * up
                + only_ask * down
                + (1 - only_bid - only_ask) * then
                + d * attack.drift * p.dt * (q + p_bid - p_ask)
            )
            if d:
                total[0] = np.inf  # nothing left to push with
            outcomes.append(total)
        best = np.argmin(outcomes, axis=0)
        value = np.min(outcomes, axis=0)
        drift[i] = np.array([d * attack.drift for d, _ in choices])[best]
        tilt[i] = np.array([t for _, t in choices])[best]
    return Plan(float(value[n, p.q_max]), drift, tilt)


def follow(plan: Plan, p: MarketParams) -> Pusher:
    """Carry out a planned attack in the simulator."""
    left = np.array(0)

    def push(view: View) -> Push:
        nonlocal left
        if view.step == 0:
            left = np.full(len(view.inventory), plan.drift.shape[1] - 1)
        cell = view.step, left, view.inventory + p.q_max
        drift = plan.drift[cell]
        left = left - (drift != 0)
        return Push(drift, plan.tilt[cell])

    return push


def best_possible_score(p: MarketParams, attack: Attack, grid: np.ndarray | None = None) -> float:
    """The most any market maker can be sure of earning, whatever the opponent does.

    This one is told how much budget the opponent has left, which no agent is, so it is an upper
    limit for all of them. Every pair of quotes on the grid is tried against every attack.
    Buying and selling are mirror images, so only inventories of zero or more are searched.
    """
    grid = jnp.asarray(np.linspace(0, 3, 61) if grid is None else grid)
    q, n = jnp.arange(p.q_max + 1), attack.pushes(p)

    def cell(after, later, spent, q):
        """Best worst case for one inventory and one amount of budget left."""
        can_buy = q < p.q_max
        worst = jnp.inf
        for t in (0.0, -attack.tilt, attack.tilt):
            p_bid = (jax_env.fill_probability(grid, p, 0.0, -t) * can_buy)[:, None]
            p_ask = jax_env.fill_probability(grid, p, 0.0, t)[None, :]
            earned = p_bid * grid[:, None] + p_ask * grid
            only_bid, only_ask = p_bid * (1 - p_ask), p_ask * (1 - p_bid)
            for then, strength in ((after, 0.0), (later, attack.drift)):
                up, here, down = then[jnp.minimum(q + 1, p.q_max)], then[q], then[jnp.abs(q - 1)]
                total = earned + only_bid * up + only_ask * down
                total += (1 - only_bid - only_ask) * here
                total -= strength * p.dt * jnp.abs(q + p_bid - p_ask)
                allowed = (strength == 0.0) | ~spent
                worst = jnp.minimum(worst, jnp.where(allowed, total, jnp.inf))
        return worst.max()

    def back(value, _):
        after = value - p.phi * q**2 * p.dt
        later = jnp.vstack([after[:1], after[:-1]])
        rows = jax.vmap(cell, (None, None, None, 0))
        spent = jnp.arange(n + 1) == 0
        return jax.lax.map(lambda x: rows(*x, q), (after, later, spent)), None

    value, _ = jax.jit(lambda v: jax.lax.scan(back, v, None, p.n_steps))(jnp.zeros((n + 1, len(q))))
    return float(value[n, 0])
