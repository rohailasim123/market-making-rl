"""
rl_env.py
==========
Gymnasium environment for training an RL market-making agent against the
Avellaneda-Stoikov microstructure simulator (lob_simulator.py).

Action space: the agent chooses (delta_bid, delta_ask) -- the distances
from the mid-price at which to quote -- as a continuous 2-vector, scaled
into a sane economic range. This is a strict generalization of the A-S
baseline's action space (A-S always outputs a symmetric-ish pair via its
formula; the RL agent can choose asymmetric quotes for any reason it
finds useful, e.g. more aggressive inventory skewing).

Observation space: [normalized_inventory, time_remaining_frac,
mid_price_return_ewma, realized_vol_estimate]. Deliberately does NOT give
the agent the true simulator volatility/intensity parameters directly
(only estimates computed from observed price history), since a real
market maker doesn't know the market's true generative parameters either
-- this keeps the comparison against the A-S closed-form (which DOES get
the true parameters) fair to the RL agent's disadvantage, i.e. if the RL
agent still competes well despite less information, that's a stronger result.

Reward: mark-to-market PnL change minus an explicit inventory risk penalty
(running inventory variance cost), following the standard "risk-adjusted
PnL" reward shaping used in market-making RL literature (e.g. Spooner et
al. 2018, "Market Making via Reinforcement Learning"). Using raw PnL alone
as the reward tends to produce agents that take on unbounded inventory
risk chasing spread capture; the penalty term is what makes the agent
learn genuine risk management rather than just "quote as tight as
possible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.lob_simulator import MarketSimulator, MarketConfig


@dataclass
class EnvConfig:
    market_cfg: MarketConfig = None
    max_delta: float = 5.0            # max quotable distance from mid (action scaling)
    inventory_penalty: float = 0.01   # lambda in reward = d_pnl - inventory_penalty * inventory^2 * dt
    max_inventory: float = 20.0       # soft cap used for observation normalization
    terminal_liquidation_penalty: float = 0.5  # extra per-unit cost for inventory held at horizon end
    vol_ewma_alpha: float = 0.1

    def __post_init__(self):
        if self.market_cfg is None:
            self.market_cfg = MarketConfig()


class MarketMakingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig = EnvConfig()):
        super().__init__()
        self.cfg = cfg
        self.sim = MarketSimulator(cfg.market_cfg)

        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([-1.0, 0.0, -5.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 5.0, 10.0], dtype=np.float32),
        )

        self.inventory = 0.0
        self.cash = 0.0
        self._ret_ewma_mean = 0.0
        self._ret_ewma_var = 1e-4

    def _get_obs(self) -> np.ndarray:
        inv_norm = np.clip(self.inventory / self.cfg.max_inventory, -1, 1)
        t_norm = self.sim.time_remaining / self.sim.cfg.horizon
        last_ret = 0.0
        if len(self.sim.mid_history) >= 2:
            last_ret = self.sim.mid_history[-1] - self.sim.mid_history[-2]
        vol_est = np.sqrt(max(self._ret_ewma_var, 1e-8))
        return np.array([inv_norm, t_norm, last_ret, vol_est], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(seed=seed)
        self.inventory = 0.0
        self.cash = 0.0
        self._ret_ewma_mean = 0.0
        self._ret_ewma_var = 1e-4
        self._prev_mtm = 0.0
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        a = np.clip(action, 0.0, 1.0)
        delta_bid = float(a[0]) * self.cfg.max_delta
        delta_ask = float(a[1]) * self.cfg.max_delta

        mid_before = self.sim.mid
        filled_bid, filled_ask, mid_after = self.sim.step(delta_bid, delta_ask)

        if filled_bid:
            self.inventory += 1
            self.cash -= (mid_before - delta_bid)
        if filled_ask:
            self.inventory -= 1
            self.cash += (mid_before + delta_ask)

        # update return volatility estimate (EWMA), used only as an
        # observation feature, not fed into the reward
        ret = mid_after - mid_before
        self._ret_ewma_mean = (1 - self.cfg.vol_ewma_alpha) * self._ret_ewma_mean + self.cfg.vol_ewma_alpha * ret
        self._ret_ewma_var = (1 - self.cfg.vol_ewma_alpha) * self._ret_ewma_var + self.cfg.vol_ewma_alpha * (ret - self._ret_ewma_mean) ** 2

        mtm = self.cash + self.inventory * mid_after
        d_pnl = mtm - self._prev_mtm
        self._prev_mtm = mtm

        inventory_cost = self.cfg.inventory_penalty * (self.inventory ** 2) * self.sim.cfg.dt
        reward = d_pnl - inventory_cost

        terminated = self.sim.done
        truncated = False
        info = {"filled_bid": filled_bid, "filled_ask": filled_ask, "mtm": mtm,
                 "inventory": self.inventory}

        if terminated:
            # liquidate remaining inventory at the final mid, with an
            # extra penalty per unit (models market impact / urgency cost
            # of unwinding a position at the very end of the horizon)
            liquidation_value = self.inventory * mid_after
            liquidation_cost = self.cfg.terminal_liquidation_penalty * abs(self.inventory)
            final_mtm = self.cash + liquidation_value - liquidation_cost
            reward += (final_mtm - mtm)
            info["final_mtm"] = final_mtm
            info["inventory_at_horizon"] = self.inventory

        return self._get_obs(), reward, terminated, truncated, info
