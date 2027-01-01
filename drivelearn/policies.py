"""Driving policies: the hand-written baseline, the trained network, and
helpers to evaluate them and export the network for the browser."""
from __future__ import annotations

import json

import numpy as np

from .env import N_RAYS, VecCarEnv

EVAL_SEEDS = list(range(1_000_000, 1_000_100))  # never used in training


class WallFollower:
    """A hand-tuned reactive controller: steer towards open space, brake
    when the road ahead closes in. It is the baseline the agent must beat."""

    def __init__(self, gain: float = 2.0, fast: float = 0.6, slow: float = 0.35,
                 coast: float = 0.2, brake: float = -0.6):
        self.gain, self.fast, self.slow = gain, fast, slow
        self.coast, self.brake = coast, brake

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        rays = obs[:, :N_RAYS]
        right = rays[:, : N_RAYS // 2].mean(1)
        left = rays[:, N_RAYS // 2 + 1:].mean(1)
        front = rays[:, N_RAYS // 2]
        steer = np.clip(self.gain * (left - right), -1, 1)
        throttle = np.where(front > self.fast, 1.0,
                            np.where(front > self.slow, self.coast, self.brake))
        return np.stack([steer, throttle], axis=1)

    def params(self) -> dict:
        return {"gain": self.gain, "fast": self.fast, "slow": self.slow,
                "coast": self.coast, "brake": self.brake}


class NumpyPolicy:
    """The trained actor network as plain NumPy: exactly what the browser runs."""

    def __init__(self, data: dict):
        self.mean = np.asarray(data["obs_mean"])
        self.std = np.asarray(data["obs_std"])
        self.clip = data["obs_clip"]
        self.layers = [(np.asarray(l["W"]), np.asarray(l["b"])) for l in data["layers"]]

    @classmethod
    def from_json(cls, path) -> "NumpyPolicy":
        with open(path) as f:
            return cls(json.load(f))

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        h = np.clip((obs - self.mean) / self.std, -self.clip, self.clip)
        for k, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if k < len(self.layers) - 1:
                h = np.tanh(h)
        return h


def export_policy(agent, path, meta: dict | None = None):
    """Write the actor and observation normaliser to JSON for docs/sim.js."""
    linears = [m for m in agent.net.actor if hasattr(m, "weight")]
    data = {
        "obs_mean": agent.norm.mean.tolist(),
        "obs_std": np.sqrt(agent.norm.var + 1e-8).tolist(),
        "obs_clip": agent.norm.clip,
        "layers": [{"W": np.round(l.weight.detach().numpy().astype(float), 6).tolist(),
                    "b": np.round(l.bias.detach().numpy().astype(float), 6).tolist()}
                   for l in linears],
        "meta": meta or {},
    }
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    return data


def evaluate(policy, seeds=EVAL_SEEDS, n_envs: int = 20) -> dict:
    """Drive each track once from the start line. Returns per-track results."""
    results = []
    for chunk in range(0, len(seeds), n_envs):
        batch = seeds[chunk:chunk + n_envs]
        env = VecCarEnv(len(batch), track_seeds=batch, random_start=False)
        obs = env.reset()
        active = np.ones(len(batch), dtype=bool)
        out = [None] * len(batch)
        while active.any():
            obs, _, term, trunc, info = env.step(policy(obs))
            for i in np.flatnonzero((term | trunc) & active):
                out[i] = {"seed": batch[i], "laps": float(info["laps"][i]),
                          "crashed": bool(info["crashed"][i]),
                          "finished": bool(info["finished"][i]),
                          "steps": int(info["steps"][i])}
                active[i] = False
        results.extend(out)
    return summarise(results)


def summarise(results: list[dict]) -> dict:
    laps = np.array([r["laps"] for r in results])
    return {
        "tracks": len(results),
        "finish_rate": float(np.mean([r["finished"] for r in results])),
        "crash_rate": float(np.mean([r["crashed"] for r in results])),
        "one_lap_rate": float(np.mean(laps >= 1.0)),
        "mean_laps": float(laps.mean()),
        "mean_steps_finished": float(np.mean([r["steps"] for r in results if r["finished"]]))
        if any(r["finished"] for r in results) else None,
        "results": results,
    }
