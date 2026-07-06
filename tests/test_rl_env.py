"""
Tests for the Gymnasium environment and evaluation harness.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lob_simulator import MarketConfig
from src.rl_env import MarketMakingEnv, EnvConfig
from src.evaluation import run_episode, evaluate_policy


def test_env_reset_returns_valid_obs():
    env = MarketMakingEnv(EnvConfig(market_cfg=MarketConfig(seed=None)))
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_env_step_returns_valid_transition():
    env = MarketMakingEnv(EnvConfig(market_cfg=MarketConfig(seed=None)))
    obs, _ = env.reset(seed=0)
    action = np.array([0.5, 0.5], dtype=np.float32)
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert env.observation_space.contains(next_obs)
    assert isinstance(reward, (float, np.floating))
    assert isinstance(terminated, bool)


def test_env_episode_terminates():
    env = MarketMakingEnv(EnvConfig(market_cfg=MarketConfig(seed=None, horizon=1.0, dt=0.01)))
    env.reset(seed=1)
    steps = 0
    done = False
    while not done and steps < 1000:
        _, _, terminated, truncated, _ = env.step(np.array([0.5, 0.5], dtype=np.float32))
        done = terminated or truncated
        steps += 1
    assert done
    assert steps == 100  # horizon/dt


def test_wide_quotes_reduce_inventory_variance_vs_tight_quotes():
    """Sanity check on the evaluation harness itself: a policy that always
    quotes very wide should accumulate much less inventory (and thus much
    lower inventory variance) than one that always quotes very tight."""
    market_cfg = MarketConfig(seed=None)
    tight_policy = lambda mid, inv, t_rem: (0.05, 0.05)
    wide_policy = lambda mid, inv, t_rem: (5.0, 5.0)

    tight_results = evaluate_policy(tight_policy, market_cfg, n_episodes=50, seed0=1)
    wide_results = evaluate_policy(wide_policy, market_cfg, n_episodes=50, seed0=1)

    assert wide_results["mean_inventory_variance"] < tight_results["mean_inventory_variance"]
    assert wide_results["mean_n_fills"] < tight_results["mean_n_fills"]


def test_symmetric_flat_quotes_have_near_zero_expected_pnl_direction():
    """A symmetric, non-inventory-aware fixed-spread policy has no
    directional bias, so mean PnL across many episodes should be centered
    near the spread-capture value, not systematically negative from a
    pricing-direction bug (regression guard: catches sign errors in
    cash/inventory accounting in evaluation.run_episode)."""
    market_cfg = MarketConfig(seed=None)
    naive_policy = lambda mid, inv, t_rem: (0.7, 0.7)
    results = evaluate_policy(naive_policy, market_cfg, n_episodes=300, seed0=5)
    # with a positive spread quoted symmetrically, expected PnL should be
    # positive (market maker captures the spread on average)
    assert results["mean_pnl"] > 0
