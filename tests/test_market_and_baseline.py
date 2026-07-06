"""
Correctness tests for the market microstructure simulator and the
closed-form Avellaneda-Stoikov baseline, checked against known analytical
properties (fill-rate monotonicity, inventory-skew direction, spread
scaling with volatility/risk-aversion) rather than just "the code runs."
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lob_simulator import MarketSimulator, MarketConfig
from src.avellaneda_stoikov import AvellanedaStoikovMaker, AvellanedaStoikovParams
from src.almgren_chriss import AlmgrenChrissParams, optimal_trajectory


def test_fill_probability_decreases_with_distance():
    sim = MarketSimulator(MarketConfig(seed=0))
    p_close = sim.fill_probability(0.1)
    p_far = sim.fill_probability(3.0)
    assert p_close > p_far


def test_fill_probability_bounds():
    sim = MarketSimulator(MarketConfig(seed=0))
    assert 0.0 <= sim.fill_probability(0.0) <= 1.0
    assert 0.0 <= sim.fill_probability(100.0) <= 1.0
    assert sim.fill_probability(100.0) < 0.01  # essentially never filled far from mid


def test_simulator_reproducible_with_seed():
    cfg = MarketConfig(seed=None)
    sim1 = MarketSimulator(cfg)
    sim1.reset(seed=42)
    path1 = []
    while not sim1.done:
        _, _, mid = sim1.step(1.0, 1.0)
        path1.append(mid)

    sim2 = MarketSimulator(cfg)
    sim2.reset(seed=42)
    path2 = []
    while not sim2.done:
        _, _, mid = sim2.step(1.0, 1.0)
        path2.append(mid)

    assert np.allclose(path1, path2)


def test_simulator_episode_length_matches_config():
    cfg = MarketConfig(horizon=1.0, dt=0.01, seed=1)
    sim = MarketSimulator(cfg)
    sim.reset(seed=1)
    n = 0
    while not sim.done:
        sim.step(1.0, 1.0)
        n += 1
    assert n == int(round(cfg.horizon / cfg.dt))


def test_as_quotes_skew_with_inventory():
    """A market maker long inventory should quote a LOWER reservation
    price (skewing to encourage selling) than one with zero inventory;
    a market maker short inventory should skew higher (encourage buying)."""
    maker = AvellanedaStoikovMaker(AvellanedaStoikovParams(gamma=0.1, sigma=2.0, k=1.5))
    mid = 100.0
    t_rem = 0.5

    d_bid_long, d_ask_long = maker.quote(mid, inventory=10, time_remaining=t_rem)
    d_bid_flat, d_ask_flat = maker.quote(mid, inventory=0, time_remaining=t_rem)
    d_bid_short, d_ask_short = maker.quote(mid, inventory=-10, time_remaining=t_rem)

    # long inventory -> reservation price below mid -> ask distance should
    # SHRINK (more eager to sell) relative to flat, bid distance should GROW
    assert d_ask_long < d_ask_flat < d_ask_short
    assert d_bid_long > d_bid_flat > d_bid_short


def test_as_spread_widens_with_volatility():
    mid, inv, t_rem = 100.0, 0.0, 0.5
    maker_low_vol = AvellanedaStoikovMaker(AvellanedaStoikovParams(gamma=0.1, sigma=1.0, k=1.5))
    maker_high_vol = AvellanedaStoikovMaker(AvellanedaStoikovParams(gamma=0.1, sigma=4.0, k=1.5))

    b_lo, a_lo = maker_low_vol.quote(mid, inv, t_rem)
    b_hi, a_hi = maker_high_vol.quote(mid, inv, t_rem)

    assert (b_hi + a_hi) > (b_lo + a_lo)


def test_as_spread_shrinks_near_horizon_end():
    """As time_remaining -> 0, the inventory-risk component of the spread
    should shrink toward the pure order-flow term (2/gamma)*ln(1+gamma/k),
    since there's no more time for adverse inventory moves to hurt."""
    maker = AvellanedaStoikovMaker(AvellanedaStoikovParams(gamma=0.1, sigma=2.0, k=1.5))
    mid, inv = 100.0, 0.0

    b_far, a_far = maker.quote(mid, inv, time_remaining=1.0)
    b_near, a_near = maker.quote(mid, inv, time_remaining=0.01)

    assert (b_near + a_near) < (b_far + a_far)


def test_almgren_chriss_trajectory_sums_to_total_shares():
    p = AlmgrenChrissParams(total_shares=10_000, n_steps=20)
    result = optimal_trajectory(p)
    assert np.isclose(result["shares_remaining"][0], p.total_shares)
    assert np.isclose(result["shares_remaining"][-1], 0.0, atol=1e-6)
    assert np.isclose(result["trade_sizes"].sum(), p.total_shares, rtol=1e-6)


def test_almgren_chriss_more_risk_averse_front_loads_selling():
    """Higher risk aversion should sell a larger fraction of shares in the
    first half of the horizon (front-loading to reduce price-risk exposure)."""
    p_low_risk = AlmgrenChrissParams(risk_aversion=1e-8, n_steps=20)
    p_high_risk = AlmgrenChrissParams(risk_aversion=5.0, n_steps=20)

    traj_low = optimal_trajectory(p_low_risk)
    traj_high = optimal_trajectory(p_high_risk)

    half = len(traj_low["trade_sizes"]) // 2
    frac_sold_first_half_low = traj_low["trade_sizes"][:half].sum() / p_low_risk.total_shares
    frac_sold_first_half_high = traj_high["trade_sizes"][:half].sum() / p_high_risk.total_shares

    assert frac_sold_first_half_high > frac_sold_first_half_low
