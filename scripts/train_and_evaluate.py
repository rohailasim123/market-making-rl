#!/usr/bin/env python3
"""
train_and_evaluate.py
=======================
End-to-end pipeline:
  1. Train a PPO agent on the market-making environment.
  2. Evaluate the trained RL agent, the Avellaneda-Stoikov closed-form
     baseline, and a naive fixed-spread baseline on identical,
     held-out simulator seeds.
  3. Report risk-adjusted comparison metrics and save plots.

Usage:
    python scripts/train_and_evaluate.py --episodes 3000
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lob_simulator import MarketConfig
from src.rl_env import MarketMakingEnv, EnvConfig
from src.rl_agent import PPOAgent, PPOConfig, RolloutBuffer
from src.avellaneda_stoikov import AvellanedaStoikovMaker, AvellanedaStoikovParams
from src.evaluation import evaluate_policy

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def train_ppo(n_episodes: int, market_cfg: MarketConfig, seed: int = 0,
              log_every: int = 100) -> PPOAgent:
    env_cfg = EnvConfig(market_cfg=market_cfg)
    env = MarketMakingEnv(env_cfg)
    ppo_cfg = PPOConfig(obs_dim=env.observation_space.shape[0], act_dim=env.action_space.shape[0])
    agent = PPOAgent(ppo_cfg, seed=seed)

    episode_rewards = []
    buffer = RolloutBuffer()
    steps_since_update = 0
    update_every_steps = 2048

    obs, _ = env.reset(seed=seed)
    ep_reward = 0.0
    ep_count = 0

    while ep_count < n_episodes:
        action, logprob, value = agent.select_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        buffer.add(obs, action, logprob, reward, value, float(done))
        ep_reward += reward
        steps_since_update += 1
        obs = next_obs

        if done:
            episode_rewards.append(ep_reward)
            ep_reward = 0.0
            ep_count += 1
            obs, _ = env.reset(seed=seed + ep_count)
            if ep_count % log_every == 0:
                recent = np.mean(episode_rewards[-log_every:])
                print(f"  episode {ep_count}/{n_episodes}  avg_reward(last {log_every})={recent:.3f}")

        if steps_since_update >= update_every_steps and done:
            with __import__("torch").no_grad():
                last_value = 0.0  # episode ended -> bootstrap value is 0
            agent.update(buffer, last_value)
            buffer = RolloutBuffer()
            steps_since_update = 0

    # final partial update if any data left
    if len(buffer.rewards) > 0:
        agent.update(buffer, last_value=0.0)

    return agent, episode_rewards


def make_rl_policy(agent: PPOAgent, env_cfg: EnvConfig, market_cfg: MarketConfig):
    """Wraps the trained agent into the PolicyFn signature expected by
    evaluation.py: policy(mid, inventory, time_remaining) -> (delta_bid, delta_ask).
    Reconstructs the observation the agent was trained on (note: without
    live access to the running vol EWMA during standalone evaluation, we
    approximate the vol feature with the simulator's true sigma -- a mild
    simplification flagged here rather than silently baked in)."""
    import torch

    def policy(mid, inventory, time_remaining):
        inv_norm = np.clip(inventory / env_cfg.max_inventory, -1, 1)
        t_norm = time_remaining / market_cfg.horizon
        last_ret = 0.0
        vol_est = market_cfg.sigma * np.sqrt(market_cfg.dt)
        obs = np.array([inv_norm, t_norm, last_ret, vol_est], dtype=np.float32)
        with torch.no_grad():
            obs_t = torch.as_tensor(obs).unsqueeze(0)
            alpha, beta, _ = agent.net.forward(obs_t)
            action = (alpha / (alpha + beta)).squeeze(0).numpy()  # use Beta mean at eval time (deterministic policy)
        delta_bid = float(action[0]) * env_cfg.max_delta
        delta_ask = float(action[1]) * env_cfg.max_delta
        return delta_bid, delta_ask
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--eval-episodes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    market_cfg = MarketConfig(seed=None)  # seeded per-episode at eval/train time instead
    env_cfg = EnvConfig(market_cfg=market_cfg)

    print(f"Training PPO agent for {args.episodes} episodes...")
    agent, ep_rewards = train_ppo(args.episodes, market_cfg, seed=args.seed)

    print("\nEvaluating policies on held-out seeds (disjoint from training)...")
    rl_policy = make_rl_policy(agent, env_cfg, market_cfg)

    as_params = AvellanedaStoikovParams(gamma=0.1, sigma=market_cfg.sigma, k=market_cfg.k, A=market_cfg.A)
    as_maker = AvellanedaStoikovMaker(as_params)
    as_policy = lambda mid, inv, t_rem: as_maker.quote(mid, inv, t_rem)

    naive_delta = 1.0 / market_cfg.k  # a reasonable fixed-spread benchmark, same order of magnitude as A-S
    naive_policy = lambda mid, inv, t_rem: (naive_delta, naive_delta)

    eval_seed0 = 10_000_000  # far from training seeds, guarantees held-out episodes
    rl_results = evaluate_policy(rl_policy, market_cfg, n_episodes=args.eval_episodes, seed0=eval_seed0)
    as_results = evaluate_policy(as_policy, market_cfg, n_episodes=args.eval_episodes, seed0=eval_seed0)
    naive_results = evaluate_policy(naive_policy, market_cfg, n_episodes=args.eval_episodes, seed0=eval_seed0)

    print("\n{:<28}{:>12}{:>12}{:>12}".format("Metric", "RL Agent", "A-S", "Naive"))
    metrics_to_show = ["mean_pnl", "std_pnl", "pnl_sharpe_like", "mean_max_abs_inventory",
                        "mean_inventory_variance", "mean_n_fills",
                        "mean_realized_spread_per_fill", "mean_adverse_selection"]
    for m in metrics_to_show:
        print("{:<28}{:>12.4f}{:>12.4f}{:>12.4f}".format(m, rl_results[m], as_results[m], naive_results[m]))

    # ---- plots ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].plot(np.convolve(ep_rewards, np.ones(50) / 50, mode="valid"))
    axes[0, 0].set_title("PPO training curve (50-episode moving avg reward)")
    axes[0, 0].set_xlabel("Episode")

    for label, res in [("RL Agent", rl_results), ("Avellaneda-Stoikov", as_results), ("Naive fixed-spread", naive_results)]:
        axes[0, 1].hist(res["raw_pnls"], bins=40, alpha=0.5, label=label)
    axes[0, 1].set_title("Terminal PnL distribution (held-out episodes)")
    axes[0, 1].legend()

    labels = ["RL Agent", "A-S", "Naive"]
    means = [rl_results["mean_pnl"], as_results["mean_pnl"], naive_results["mean_pnl"]]
    stds = [rl_results["std_pnl"], as_results["std_pnl"], naive_results["std_pnl"]]
    axes[1, 0].bar(labels, means, yerr=stds, capsize=5, color=["steelblue", "darkorange", "gray"])
    axes[1, 0].set_title("Mean terminal PnL +/- 1 std (risk shown explicitly)")

    inv_vars = [rl_results["mean_inventory_variance"], as_results["mean_inventory_variance"], naive_results["mean_inventory_variance"]]
    axes[1, 1].bar(labels, inv_vars, color=["steelblue", "darkorange", "gray"])
    axes[1, 1].set_title("Mean inventory variance (risk taken on)")

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "comparison_summary.png", dpi=130)
    print(f"\nSaved plots to {RESULTS_DIR / 'comparison_summary.png'}")

    agent.save(str(RESULTS_DIR / "ppo_agent.pt"))

    import pandas as pd
    comparison_df = pd.DataFrame({
        "RL Agent": {k: v for k, v in rl_results.items() if k != "raw_pnls"},
        "Avellaneda-Stoikov": {k: v for k, v in as_results.items() if k != "raw_pnls"},
        "Naive Fixed-Spread": {k: v for k, v in naive_results.items() if k != "raw_pnls"},
    })
    comparison_df.to_csv(RESULTS_DIR / "comparison_table.csv")
    print(f"Saved comparison table to {RESULTS_DIR / 'comparison_table.csv'}")


if __name__ == "__main__":
    main()
