"""
Implementation of Proximal Policy Optimization (Schulman et
al., 2017) for the market-making environment, using a Beta-distribution
policy head (Chou, Maturana & Scherer, 2017) rather than the more common
squashed-Gaussian, since our action space is naturally bounded to [0, 1]
(quote distance as a fraction of max_delta) and the Beta distribution
avoids both the boundary-density issues of a truncated Gaussian and the
log-density correction terms required by tanh/sigmoid squashing.

Reference: Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov,
O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta


@dataclass
class PPOConfig:
    obs_dim: int = 4
    act_dim: int = 2
    hidden_dim: int = 64
    lr: float = 3e-4
    gamma: float = 0.999          # per-step discount (episodes are ~200 steps)
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    train_iters: int = 10          # epochs of SGD per rollout batch
    minibatch_size: int = 256
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5


class ActorCritic(nn.Module):
    def __init__(self, cfg: PPOConfig):
        super().__init__()
        self.cfg = cfg
        self.shared = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_dim), nn.Tanh(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.Tanh(),
        )
        # Beta distribution parameters must be > 1 to be unimodal;
        # softplus + 1 keeps alpha, beta in (1, inf) which avoids the
        # U-shaped / boundary-spiking densities that occur for alpha or
        # beta < 1 (undesirable for a smoothly-improving policy early in
        # training).
        self.alpha_head = nn.Linear(cfg.hidden_dim, cfg.act_dim)
        self.beta_head = nn.Linear(cfg.hidden_dim, cfg.act_dim)
        self.value_head = nn.Linear(cfg.hidden_dim, 1)

    def forward(self, obs: torch.Tensor):
        h = self.shared(obs)
        alpha = F.softplus(self.alpha_head(h)) + 1.0
        beta = F.softplus(self.beta_head(h)) + 1.0
        value = self.value_head(h).squeeze(-1)
        return alpha, beta, value

    def act(self, obs: torch.Tensor):
        alpha, beta, value = self.forward(obs)
        dist = Beta(alpha, beta)
        action = dist.sample()
        logprob = dist.log_prob(action).sum(-1)
        return action, logprob, value

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        alpha, beta, value = self.forward(obs)
        dist = Beta(alpha, beta)
        # clamp for numerical stability: Beta log_prob is -inf exactly at 0/1
        actions_c = actions.clamp(1e-4, 1 - 1e-4)
        logprob = dist.log_prob(actions_c).sum(-1)
        entropy = dist.entropy().sum(-1)
        return logprob, entropy, value


class RolloutBuffer:
    """Stores one batch of trajectories and computes GAE advantages."""

    def __init__(self):
        self.obs, self.actions, self.logprobs = [], [], []
        self.rewards, self.values, self.dones = [], [], []

    def add(self, obs, action, logprob, reward, value, done):
        self.obs.append(obs)
        self.actions.append(action)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_gae(self, last_value: float, gamma: float, lam: float):
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values + [last_value], dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)

        n = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            mask = 1.0 - dones[t]
            delta = rewards[t] + gamma * values[t + 1] * mask - values[t]
            gae = delta + gamma * lam * mask * gae
            advantages[t] = gae
        returns = advantages + values[:-1]
        return advantages, returns

    def as_arrays(self):
        return (np.array(self.obs, dtype=np.float32),
                np.array(self.actions, dtype=np.float32),
                np.array(self.logprobs, dtype=np.float32))


class PPOAgent:
    def __init__(self, cfg: PPOConfig = PPOConfig(), device: str = "cpu", seed: int = 0):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.device = device
        self.net = ActorCritic(cfg).to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def select_action(self, obs: np.ndarray):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, logprob, value = self.net.act(obs_t)
        return (action.squeeze(0).cpu().numpy(),
                logprob.item(),
                value.item())

    def update(self, buffer: RolloutBuffer, last_value: float) -> dict:
        advantages, returns = buffer.compute_gae(last_value, self.cfg.gamma, self.cfg.gae_lambda)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_arr, act_arr, logprob_arr = buffer.as_arrays()
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_arr, dtype=torch.float32, device=self.device)
        old_logprob_t = torch.as_tensor(logprob_arr, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        n = len(obs_arr)
        idx = np.arange(n)
        policy_losses, value_losses, entropies = [], [], []

        for _ in range(self.cfg.train_iters):
            np.random.shuffle(idx)
            for start in range(0, n, self.cfg.minibatch_size):
                mb_idx = idx[start:start + self.cfg.minibatch_size]
                mb_idx_t = torch.as_tensor(mb_idx, dtype=torch.long, device=self.device)

                logprob, entropy, value = self.net.evaluate_actions(obs_t[mb_idx_t], act_t[mb_idx_t])
                ratio = torch.exp(logprob - old_logprob_t[mb_idx_t])

                surr1 = ratio * adv_t[mb_idx_t]
                surr2 = torch.clamp(ratio, 1 - self.cfg.clip_ratio, 1 + self.cfg.clip_ratio) * adv_t[mb_idx_t]
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = F.mse_loss(value, ret_t[mb_idx_t])
                entropy_bonus = entropy.mean()

                loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy_bonus

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy_bonus.item())

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
        }

    def save(self, path: str):
        torch.save(self.net.state_dict(), path)

    def load(self, path: str):
        self.net.load_state_dict(torch.load(path, map_location=self.device))
