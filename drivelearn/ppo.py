"""Proximal Policy Optimization, written from scratch in PyTorch.

Includes the pieces that make PPO work in practice: generalised advantage
estimation, the clipped surrogate objective, value clipping, observation
normalisation, advantage normalisation, gradient clipping and learning-rate
annealing. Truncated episodes are bootstrapped from the value of the last
observation instead of being treated as crashes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class RunningNorm:
    """Running mean and variance (parallel Welford update)."""

    def __init__(self, dim: int, clip: float = 5.0):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4
        self.clip = clip

    def update(self, x: np.ndarray):
        b_mean, b_var, b_n = x.mean(0), x.var(0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean = self.mean + delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / tot
        self.var = m2 / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip)


def _layer(i, o, std=np.sqrt(2)):
    layer = nn.Linear(i, o)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64):
        super().__init__()
        self.actor = nn.Sequential(
            _layer(obs_dim, hidden), nn.Tanh(),
            _layer(hidden, hidden), nn.Tanh(),
            _layer(hidden, act_dim, std=0.01),
        )
        self.critic = nn.Sequential(
            _layer(obs_dim, hidden), nn.Tanh(),
            _layer(hidden, hidden), nn.Tanh(),
            _layer(hidden, 1, std=1.0),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def compute_gae(rewards, values, next_values, terminated, done, gamma, lam):
    """Generalised advantage estimation over a (T, N) rollout.

    next_values[t] is V(s_{t+1}); for steps that ended an episode it is the
    value of that episode's final observation. terminated stops bootstrapping
    (a crash or a finish); done (terminated or truncated) stops the GAE trace
    from leaking into the next episode.
    """
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1])
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
        last = delta + gamma * lam * (1.0 - done[t]) * last
        adv[t] = last
    return adv, adv + values


@dataclass
class PPOConfig:
    n_steps: int = 256
    epochs: int = 10
    minibatch: int = 512
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    hidden: int = 64


class PPO:
    def __init__(self, obs_dim: int, act_dim: int, cfg: PPOConfig, seed: int = 0):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.net = ActorCritic(obs_dim, act_dim, cfg.hidden)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        self.norm = RunningNorm(obs_dim)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False):
        o = torch.as_tensor(self.norm(obs), dtype=torch.float32)
        d = self.net.dist(o)
        a = d.mean if deterministic else d.sample()
        return a.numpy(), d.log_prob(a).sum(-1).numpy(), self.net.value(o).numpy()

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> np.ndarray:
        return self.net.value(torch.as_tensor(self.norm(obs), dtype=torch.float32)).numpy()

    def collect(self, env, obs):
        c = self.cfg
        T, N = c.n_steps, env.n
        buf = {k: [] for k in ("obs", "act", "logp", "val", "rew", "term", "done", "next_val")}
        stats = {"returns": [], "laps": [], "crashed": [], "finished": []}
        ep_ret = getattr(self, "_ep_ret", np.zeros(N))
        for _ in range(T):
            self.norm.update(obs)
            a, logp, v = self.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            done = term | trunc
            next_v = self.value(nobs)
            if done.any():  # bootstrap from the episode's own last observation
                next_v[done] = self.value(info["final_obs"][done])
            for k, val in zip(buf, (self.norm(obs), a, logp, v, r, term, done, next_v)):
                buf[k].append(val)
            ep_ret += r
            for i in np.flatnonzero(done):
                stats["returns"].append(ep_ret[i])
                stats["laps"].append(info["laps"][i])
                stats["crashed"].append(info["crashed"][i])
                stats["finished"].append(info["finished"][i])
                ep_ret[i] = 0.0
            obs = nobs
        self._ep_ret = ep_ret
        arr = {k: np.asarray(v, dtype=np.float64) for k, v in buf.items()}
        adv, ret = compute_gae(arr["rew"], arr["val"], arr["next_val"],
                               arr["term"], arr["done"], c.gamma, c.lam)
        batch = {
            "obs": arr["obs"].reshape(T * N, -1),
            "act": arr["act"].reshape(T * N, -1),
            "logp": arr["logp"].reshape(-1),
            "val": arr["val"].reshape(-1),
            "adv": adv.reshape(-1),
            "ret": ret.reshape(-1),
        }
        return obs, batch, stats

    def update(self, batch, lr: float):
        c = self.cfg
        for g in self.opt.param_groups:
            g["lr"] = lr
        t = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in batch.items()}
        n = t["obs"].shape[0]
        clip_fracs, approx_kls = [], []
        for _ in range(c.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, c.minibatch):
                mb = perm[start:start + c.minibatch]
                adv = t["adv"][mb]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                d = self.net.dist(t["obs"][mb])
                logp = d.log_prob(t["act"][mb]).sum(-1)
                ratio = (logp - t["logp"][mb]).exp()
                pg = -torch.min(ratio * adv, ratio.clamp(1 - c.clip, 1 + c.clip) * adv).mean()
                v = self.net.value(t["obs"][mb])
                v_clip = t["val"][mb] + (v - t["val"][mb]).clamp(-c.clip, c.clip)
                vf = 0.5 * torch.max((v - t["ret"][mb]) ** 2, (v_clip - t["ret"][mb]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + c.vf_coef * vf - c.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    clip_fracs.append(((ratio - 1).abs() > c.clip).float().mean().item())
                    approx_kls.append(((ratio - 1) - (logp - t["logp"][mb])).mean().item())
        return {"clip_frac": float(np.mean(clip_fracs)), "approx_kl": float(np.mean(approx_kls))}

    # ------------------------------------------------------------- saving
    def state(self) -> dict:
        return {"net": self.net.state_dict(), "norm_mean": self.norm.mean,
                "norm_var": self.norm.var, "norm_count": self.norm.count}

    def load(self, state: dict):
        self.net.load_state_dict(state["net"])
        self.norm.mean, self.norm.var = state["norm_mean"], state["norm_var"]
        self.norm.count = state["norm_count"]
