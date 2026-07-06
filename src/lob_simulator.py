"""
A stylized limit order book simulator following the market microstructure
model of Avellaneda & Stoikov (2008, "High-frequency trading in a limit
order book")

Model
-----
Mid-price: an arithmetic Brownian motion,
    dS_t = sigma * dW_t
(no drift -- the market maker should not be betting on price direction;
that's a separate execution/alpha problem, not market making).

Order flow: market orders arrive as a Poisson process whose intensity
decays exponentially in the distance `delta` of the market maker's quote
from the mid-price:
    lambda(delta) = A * exp(-k * delta)
i.e. a market maker quoting very close to the mid gets hit often (high
fill probability, low edge per fill); quoting far from the mid gets hit
rarely (low fill probability, high edge per fill when it does). 
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MarketConfig:
    mid_price_0: float = 100.0
    sigma: float = 2.0          # mid-price volatility (annualized-equivalent, scaled per simulator dt)
    A: float = 140.0            # base order arrival intensity
    k: float = 1.5              # order flow decay rate with quote distance
    dt: float = 0.005           # simulation time step (as a fraction of the trading horizon)
    horizon: float = 1.0        # total trading horizon (e.g. one trading day, in normalized units)
    seed: int | None = None


class MarketSimulator:
    """
    Simulates one episode (one full trading horizon) of mid-price evolution
    and market-order-driven fills against a market maker's quoted bid/ask
    distances from the mid.

    Usage:
        sim = MarketSimulator(MarketConfig())
        sim.reset()
        while not sim.done:
            fill_bid, fill_ask, mid = sim.step(delta_bid, delta_ask)
    """

    def __init__(self, cfg: MarketConfig = MarketConfig()):
        self.cfg = cfg
        self.n_steps = int(round(cfg.horizon / cfg.dt))
        self.rng = np.random.default_rng(cfg.seed)
        self.reset()

    def reset(self, seed: int | None = None) -> float:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t_idx = 0
        self.mid = self.cfg.mid_price_0
        self.mid_history = [self.mid]
        self.done = False
        return self.mid

    @property
    def time_remaining(self) -> float:
        """Fraction of the horizon remaining, in [0, 1]."""
        return max(0.0, self.cfg.horizon - self.t_idx * self.cfg.dt)

    def fill_probability(self, delta: float) -> float:
        """P(a market order arrives and hits a quote at distance `delta`
        from the mid within this timestep) = 1 - exp(-lambda(delta)*dt),
        using the exact Poisson no-arrival probability rather than the
        small-dt linear approximation lambda*dt (safer when dt*lambda
        isn't small, e.g. delta close to 0)."""
        delta = max(delta, 0.0)
        intensity = self.cfg.A * np.exp(-self.cfg.k * delta)
        return 1.0 - np.exp(-intensity * self.cfg.dt)

    def step(self, delta_bid: float, delta_ask: float) -> tuple[bool, bool, float]:
        """
        Advance the simulation by one dt given the market maker's quoted
        distances from mid (delta_bid, delta_ask >= 0). Returns
        (filled_bid, filled_ask, new_mid_price).

        filled_bid=True means the market maker's bid was hit (a sell
        market order arrived) -> market maker BUYS one unit at
        (mid - delta_bid).
        filled_ask=True means the market maker's ask was lifted (a buy
        market order arrived) -> market maker SELLS one unit at
        (mid + delta_ask).
        Both can occur in the same step (independent Poisson processes).
        """
        if self.done:
            raise RuntimeError("Episode finished; call reset().")

        p_bid = self.fill_probability(delta_bid)
        p_ask = self.fill_probability(delta_ask)
        filled_bid = self.rng.random() < p_bid
        filled_ask = self.rng.random() < p_ask

        # advance mid-price (arithmetic Brownian motion)
        dW = self.rng.normal(0, np.sqrt(self.cfg.dt))
        self.mid += self.cfg.sigma * dW
        self.mid_history.append(self.mid)

        self.t_idx += 1
        if self.t_idx >= self.n_steps:
            self.done = True

        return filled_bid, filled_ask, self.mid
