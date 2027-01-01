import numpy as np
import pytest
import torch

from drivelearn.env import OBS_DIM, VecCarEnv
from drivelearn.policies import NumpyPolicy, WallFollower, evaluate, export_policy
from drivelearn.ppo import PPO, PPOConfig, RunningNorm, compute_gae


def test_gae_matches_hand_calculation():
    r = np.array([[1.0], [1.0], [1.0]])
    v = np.array([[0.5], [0.5], [0.5]])
    nv = np.array([[0.5], [0.5], [9.0]])       # 9.0 must be ignored: last step terminates
    term = np.array([[0.0], [0.0], [1.0]])
    g, lam = 0.9, 0.8
    adv, ret = compute_gae(r, v, nv, term, term, g, lam)
    d2 = 1.0 - 0.5
    d1 = 1.0 + g * 0.5 - 0.5
    d0 = 1.0 + g * 0.5 - 0.5
    a2 = d2
    a1 = d1 + g * lam * a2
    a0 = d0 + g * lam * a1
    np.testing.assert_allclose(adv[:, 0], [a0, a1, a2])
    np.testing.assert_allclose(ret, adv + v)


def test_gae_truncation_bootstraps_but_does_not_leak():
    r = np.array([[0.0], [0.0]])
    v = np.array([[0.0], [0.0]])
    nv = np.array([[2.0], [0.0]])
    term = np.array([[0.0], [0.0]])
    done = np.array([[1.0], [0.0]])             # step 0 was a time-limit cut
    adv, _ = compute_gae(r, v, nv, term, done, 0.5, 1.0)
    assert adv[0, 0] == pytest.approx(0.5 * 2.0)  # bootstrapped from its own final value
    assert adv[1, 0] == pytest.approx(0.0)


def test_running_norm_matches_numpy():
    rng = np.random.default_rng(0)
    data = rng.normal(3.0, 2.0, (1000, 4))
    n = RunningNorm(4)
    for chunk in np.array_split(data, 7):
        n.update(chunk)
    np.testing.assert_allclose(n.mean, data.mean(0), atol=1e-6)
    np.testing.assert_allclose(n.var, data.var(0), rtol=1e-4)


def test_exported_policy_matches_torch(tmp_path):
    agent = PPO(OBS_DIM, 2, PPOConfig(), seed=3)
    agent.norm.update(np.random.default_rng(1).normal(size=(500, OBS_DIM)))
    export_policy(agent, tmp_path / "p.json")
    pol = NumpyPolicy.from_json(tmp_path / "p.json")
    obs = np.random.default_rng(2).uniform(0, 1, (20, OBS_DIM))
    torch_mean, _, _ = agent.act(obs, deterministic=True)
    np.testing.assert_allclose(pol(obs), torch_mean, atol=1e-4)


def test_ppo_improves_quickly():
    """A few PPO iterations must already beat a random driver."""
    torch.manual_seed(0)
    cfg = PPOConfig(n_steps=128)
    env = VecCarEnv(16, seed=0)
    agent = PPO(OBS_DIM, 2, cfg, seed=0)
    obs = env.reset()
    first = None
    for it in range(12):
        obs, batch, stats = agent.collect(env, obs)
        agent.update(batch, cfg.lr)
        if stats["returns"] and first is None:
            first = np.mean(stats["returns"])
    _, _, stats = agent.collect(env, obs)
    assert np.mean(stats["returns"]) > first + 20


def test_baseline_evaluates():
    s = evaluate(WallFollower(), seeds=list(range(1_000_000, 1_000_010)), n_envs=10)
    assert s["tracks"] == 10
    assert 0.0 <= s["finish_rate"] <= 1.0
    assert s["finish_rate"] + s["crash_rate"] <= 1.0 + 1e-9
