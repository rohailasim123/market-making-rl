"""
Closed-form optimal market-making quotes from Avellaneda & Stoikov (2008).
This is the benchmark the RL agent must beat -- not a naive fixed-spread
strategy -- which is the correct bar for evaluating whether the RL agent
has actually learned something, rather than just beating a strawman.

Derivation summary:
Given inventory q, time remaining (T - t), volatility sigma, a risk-aversion
parameter gamma, and order-flow parameters (A, k), the optimal quotes are

  reservation price:  r(s, t) = s - q * gamma * sigma^2 * (T - t)
  optimal spread:      delta_total = gamma * sigma^2 * (T - t)
                                     + (2 / gamma) * ln(1 + gamma / k)
  bid:                  r - delta_total / 2
  ask:                  r + delta_total / 2

Intuition: the reservation price is the mid-price adjusted for inventory
risk. If the market maker is long inventory (q > 0), it skews its
reservation price *down*, making its bid relatively less attractive and
its ask relatively more attractive, biasing execution toward selling down
the inventory (and vice versa for short inventory). The spread widens
as time-to-horizon and volatility increase (more uncertainty to be
compensated for) and narrows as risk aversion gamma decreases.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AvellanedaStoikovParams:
    gamma: float = 0.1     # risk aversion
    sigma: float = 2.0     # must match the simulator's mid-price volatility
    k: float = 1.5         # must match the simulator's order-flow decay parameter
    A: float = 140.0       # base arrival intensity


class AvellanedaStoikovMaker:
    """Stateless quote generator implementing the closed-form A-S solution."""

    def __init__(self, params: AvellanedaStoikovParams = AvellanedaStoikovParams()):
        self.p = params

    def quote(self, mid: float, inventory: float, time_remaining: float) -> tuple[float, float]:
        """
        Returns (delta_bid, delta_ask): the *distances from mid* at which
        to place the bid and ask (both >= 0 for a sane quote), matching
        the interface expected by MarketSimulator.step().
        """
        g, sig, k = self.p.gamma, self.p.sigma, self.p.k
        t_rem = max(time_remaining, 1e-6)  # avoid singularity exactly at horizon

        reservation = mid - inventory * g * sig ** 2 * t_rem
        total_spread = g * sig ** 2 * t_rem + (2.0 / g) * np.log(1 + g / k)

        bid_price = reservation - total_spread / 2
        ask_price = reservation + total_spread / 2

        delta_bid = max(mid - bid_price, 0.0)
        delta_ask = max(ask_price - mid, 0.0)
        return delta_bid, delta_ask
