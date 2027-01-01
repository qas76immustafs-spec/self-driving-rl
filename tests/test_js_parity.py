"""The browser demo must behave exactly like the Python it was trained in.

These tests run docs/sim.js under Node and compare it with drivelearn/.
They are skipped if Node is not installed.
"""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from drivelearn.env import OBS_DIM, VecCarEnv
from drivelearn.policies import NumpyPolicy, export_policy
from drivelearn.ppo import PPO, PPOConfig
from drivelearn.track import make_track

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "docs" / "sim.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run_node(script: str):
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.parametrize("seed", [0, 7, 42, 31337, 1_000_050])
def test_same_track_in_js(seed):
    js = run_node(f"""
        const S = require({json.dumps(str(SIM))});
        const t = S.makeTrack({seed});
        console.log(JSON.stringify({{center: t.center, left: t.left, length: t.length}}));
    """)
    tr = make_track(seed)
    np.testing.assert_allclose(np.array(js["center"]), tr.center, atol=1e-9)
    np.testing.assert_allclose(np.array(js["left"]), tr.left, atol=1e-9)
    assert js["length"] == pytest.approx(tr.length, abs=1e-9)


def test_same_rollout_in_js(tmp_path):
    agent = PPO(OBS_DIM, 2, PPOConfig(), seed=5)
    agent.norm.update(np.random.default_rng(0).uniform(0, 1, (256, OBS_DIM)))
    pol_path = tmp_path / "policy.json"
    export_policy(agent, pol_path)
    pol = NumpyPolicy.from_json(pol_path)

    seed, steps = 11, 150
    env = VecCarEnv(1, track_seeds=[seed], random_start=False)
    obs = env.reset()
    py_traj = []
    for _ in range(steps):
        obs, _, term, trunc, _ = env.step(pol(obs))
        if term[0] or trunc[0]:
            break
        py_traj.append([env.x[0], env.y[0], env.speed[0]])

    js = run_node(f"""
        const S = require({json.dumps(str(SIM))});
        const P = new S.Policy(require({json.dumps(str(pol_path))}));
        const car = new S.Car(S.makeTrack({seed}), 0);
        const traj = [];
        for (let i = 0; i < {steps}; i++) {{
            const r = car.step(P.act(car.obs()));
            if (r.done) break;
            traj.push([car.x, car.y, car.speed]);
        }}
        console.log(JSON.stringify(traj));
    """)
    assert len(js) == len(py_traj)
    np.testing.assert_allclose(np.array(js), np.array(py_traj), atol=1e-6)


BEST = ROOT / "docs" / "policies" / "best.json"


@pytest.mark.skipif(not BEST.exists(), reason="no trained policy yet")
@pytest.mark.parametrize("seed", [1_000_000, 1_000_055, 1_000_063])
def test_trained_agent_finishes_identically_in_js(seed):
    js = run_node(f"""
        const S = require({json.dumps(str(SIM))});
        const P = new S.Policy(require({json.dumps(str(BEST))}));
        const car = new S.Car(S.makeTrack({seed}), 0);
        let r;
        do {{ r = car.step(P.act(car.obs())); }} while (!r.done);
        console.log(JSON.stringify({{steps: car.steps, finished: car.finished}}));
    """)
    env = VecCarEnv(1, track_seeds=[seed], random_start=False)
    obs = env.reset()
    pol = NumpyPolicy.from_json(BEST)
    while True:
        obs, _, term, trunc, info = env.step(pol(obs))
        if term[0] or trunc[0]:
            break
    assert js == {"steps": int(info["steps"][0]), "finished": bool(info["finished"][0])}
