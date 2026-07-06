"""
Standardized evaluation harness: runs any quoting policy (RL agent, A-S
baseline, naive fixed-spread) over many episodes of the same market
simulator and reports the metrics that actually matter for judging a
market maker, not just terminal PnL:

  - mean / std of terminal PnL, and Sharpe-like PnL-to-risk ratio
  - inventory path variance (risk taken on to earn the PnL)
  - maximum absolute inventory reached (tail risk / limit-breach proxy)
  - fill rate (how often quotes actually got hit -- a too-wide quoting
    policy can show great "PnL per fill" but never trades)
  - realized spread captured per fill (edge per trade)
  - adverse selection proxy: average mid-price move in the 5 steps after
    a fill, signed against the position taken (a naive market maker keeps
    getting picked off right before adverse price moves; a good one
    doesn't show a strong pattern here)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.lob_simulator import MarketSimulator, MarketConfig


PolicyFn = Callable[[float, float, float], tuple[float, float]]
# signature: policy(mid, inventory, time_remaining) -> (delta_bid, delta_ask)


@dataclass
class EpisodeResult:
    terminal_pnl: float
    inventory_path: list
    n_fills: int
    realized_spread_sum: float
    adverse_selection_scores: list


def run_episode(policy: PolicyFn, market_cfg: MarketConfig, seed: int,
                 inventory_penalty: float = 0.0) -> EpisodeResult:
    sim = MarketSimulator(market_cfg)
    sim.reset(seed=seed)

    inventory = 0.0
    cash = 0.0
    inventory_path = [0.0]
    n_fills = 0
    realized_spread_sum = 0.0
    fill_events = []  # (step_idx, mid_at_fill, side) for adverse-selection scoring
    mid_history = [sim.mid]

    step_idx = 0
    while not sim.done:
        mid = sim.mid
        t_rem = sim.time_remaining
        delta_bid, delta_ask = policy(mid, inventory, t_rem)
        delta_bid, delta_ask = max(delta_bid, 0.0), max(delta_ask, 0.0)

        filled_bid, filled_ask, new_mid = sim.step(delta_bid, delta_ask)
        mid_history.append(new_mid)

        if filled_bid:
            inventory += 1
            cash -= (mid - delta_bid)
            realized_spread_sum += delta_bid
            n_fills += 1
            fill_events.append((step_idx, mid, "buy"))
        if filled_ask:
            inventory -= 1
            cash += (mid + delta_ask)
            realized_spread_sum += delta_ask
            n_fills += 1
            fill_events.append((step_idx, mid, "sell"))

        inventory_path.append(inventory)
        step_idx += 1

    final_mid = sim.mid
    terminal_pnl = cash + inventory * final_mid

    # adverse selection: for a "buy" fill, adverse selection means the
    # price kept falling afterward (we bought right before a drop); for a
    # "sell" fill, adverse selection means the price kept rising after
    # (we sold right before a rally). Score = -(sign) * (mid[t+5]-mid[t]),
    # positive score = adverse selection present.
    adverse_scores = []
    horizon_k = 5
    for (t_idx, mid_at_fill, side) in fill_events:
        future_idx = min(t_idx + horizon_k, len(mid_history) - 1)
        move = mid_history[future_idx] - mid_at_fill
        sign = 1 if side == "buy" else -1
        adverse_scores.append(-sign * move)

    return EpisodeResult(
        terminal_pnl=terminal_pnl,
        inventory_path=inventory_path,
        n_fills=n_fills,
        realized_spread_sum=realized_spread_sum,
        adverse_selection_scores=adverse_scores,
    )


def evaluate_policy(policy: PolicyFn, market_cfg: MarketConfig,
                     n_episodes: int = 500, seed0: int = 1000) -> dict:
    results = [run_episode(policy, market_cfg, seed=seed0 + i) for i in range(n_episodes)]

    pnls = np.array([r.terminal_pnl for r in results])
    max_abs_inv = np.array([np.max(np.abs(r.inventory_path)) for r in results])
    inv_var = np.array([np.var(r.inventory_path) for r in results])
    n_fills = np.array([r.n_fills for r in results])
    realized_spread = np.array([r.realized_spread_sum for r in results])
    all_adverse = np.concatenate([r.adverse_selection_scores for r in results if r.adverse_selection_scores]) \
        if any(r.adverse_selection_scores for r in results) else np.array([0.0])

    return {
        "mean_pnl": float(pnls.mean()),
        "std_pnl": float(pnls.std()),
        "pnl_sharpe_like": float(pnls.mean() / (pnls.std() + 1e-8)),
        "mean_max_abs_inventory": float(max_abs_inv.mean()),
        "mean_inventory_variance": float(inv_var.mean()),
        "mean_n_fills": float(n_fills.mean()),
        "mean_realized_spread_per_fill": float((realized_spread / np.maximum(n_fills, 1)).mean()),
        "mean_adverse_selection": float(all_adverse.mean()),
        "pnl_5th_pctile": float(np.percentile(pnls, 5)),
        "pnl_95th_pctile": float(np.percentile(pnls, 95)),
        "raw_pnls": pnls,
    }
