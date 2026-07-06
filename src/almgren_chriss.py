"""
Closed-form optimal execution trajectory (Almgren & Chriss, 2001,
"Optimal execution of portfolio transactions"), included as a bonus
extension showing the adjacent "optimal execution" problem: given a fixed
number of shares to liquidate over a horizon, minimizing a combination of
expected market impact cost and price-risk variance.

Model: liquidate X0 shares over N steps of length tau = T/N. Temporary
impact eta (cost per unit rate of trading) and permanent impact gamma_perm
(price impact that persists) combine with volatility sigma and risk
aversion lambda_risk to give the closed-form trajectory (using the
"kappa" formulation from the paper):

    kappa_tilde^2 = lambda_risk * sigma^2 / eta_tilde
    x_j = X0 * sinh(kappa*(T - t_j)) / sinh(kappa*T)

where x_j is the number of shares *remaining* to be sold at time t_j
(so the trade trajectory is the negative first difference of x_j).
lambda_risk -> 0 recovers the risk-neutral, cost-minimizing solution
(a slower, cost-optimal linear-ish trajectory called the "VWAP-like"
schedule in the risk-neutral limit); larger lambda_risk front-loads
selling to reduce price-risk exposure, at the cost of more market impact.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AlmgrenChrissParams:
    total_shares: float = 10_000.0
    horizon: float = 1.0        # trading horizon (normalized units, matches lob_simulator)
    n_steps: int = 20
    sigma: float = 2.0          # price volatility, same units as lob_simulator
    eta: float = 0.05           # temporary impact coefficient
    gamma_perm: float = 0.01    # permanent impact coefficient (informational, not needed for the trajectory itself)
    risk_aversion: float = 1e-6  # lambda; ~0 = cost-minimizing, larger = more risk-averse (front-loaded)


def optimal_trajectory(p: AlmgrenChrissParams) -> dict:
    """
    Returns dict with:
      times           : array of length n_steps+1, trade times [0, T]
      shares_remaining: x_j, shares remaining to sell at each time (n_steps+1,)
      trade_sizes     : shares sold in interval j (n_steps,) = x_{j-1} - x_j
      expected_cost   : expected total execution cost (impact) under the trajectory
      cost_variance   : variance of execution cost due to price risk
    """
    tau = p.horizon / p.n_steps
    kappa_tilde_sq = p.risk_aversion * p.sigma ** 2 / max(p.eta, 1e-12)
    kappa_tilde = np.sqrt(max(kappa_tilde_sq, 0.0))
    # discrete-time kappa (Almgren-Chriss eq. 10-ish); for small risk_aversion
    # this reduces smoothly to a near-linear (TWAP-like) schedule
    if kappa_tilde > 1e-8:
        kappa = np.arccosh(1 + (kappa_tilde ** 2 * tau ** 2) / 2) / tau
    else:
        kappa = 1e-8

    times = np.linspace(0, p.horizon, p.n_steps + 1)
    if kappa * p.horizon > 1e-6:
        shares_remaining = p.total_shares * np.sinh(kappa * (p.horizon - times)) / np.sinh(kappa * p.horizon)
    else:
        # risk-neutral limit: linear (TWAP) schedule
        shares_remaining = p.total_shares * (1 - times / p.horizon)

    trade_sizes = -np.diff(shares_remaining)  # positive = shares sold in that interval

    # expected cost (temporary impact only, standard AC formula):
    # E[cost] ~= eta/tau * sum(trade_sizes^2)  (temporary impact cost)
    expected_cost = (p.eta / tau) * np.sum(trade_sizes ** 2)
    # cost variance from price risk over the remaining-shares path:
    cost_variance = (p.sigma ** 2) * tau * np.sum(shares_remaining[:-1] ** 2)

    return {
        "times": times,
        "shares_remaining": shares_remaining,
        "trade_sizes": trade_sizes,
        "expected_cost": float(expected_cost),
        "cost_variance": float(cost_variance),
        "kappa": float(kappa),
    }
