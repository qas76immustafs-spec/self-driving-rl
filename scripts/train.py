"""Train the driving agent with PPO.

    python scripts/train.py --steps 3000000

Writes training logs to results/, the best checkpoint to checkpoints/, and
policy snapshots for the browser demo to docs/policies/.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drivelearn.env import OBS_DIM, VecCarEnv  # noqa: E402
from drivelearn.policies import NumpyPolicy, evaluate, export_policy  # noqa: E402
from drivelearn.ppo import PPO, PPOConfig  # noqa: E402

VAL_SEEDS = list(range(900_000, 900_030))  # model selection only
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--snapshots", type=str, default="0,2,8,25,60,150,-1",
                    help="iterations to export for the demo's 'brain stages' (-1 = best)")
    args = ap.parse_args()

    torch.set_num_threads(1)
    cfg = PPOConfig()
    env = VecCarEnv(args.envs, seed=args.seed)
    agent = PPO(OBS_DIM, 2, cfg, seed=args.seed)
    iters = args.steps // (cfg.n_steps * args.envs)
    snapshots = {int(s) for s in args.snapshots.split(",")}

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    log_f = open(ROOT / "results" / "train_log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["iter", "env_steps", "ep_return", "ep_laps", "crash_rate", "finish_rate",
                  "val_finish", "val_laps", "val_steps_finished", "approx_kl", "clip_frac", "secs"])

    obs = env.reset()
    best = (-1.0, -np.inf)
    t0 = time.time()
    snap_meta = []
    for it in range(iters + 1):
        if it in snapshots:
            export_policy(agent, ROOT / "docs" / "policies" / f"iter_{it:04d}.json",
                          {"iter": it, "env_steps": it * cfg.n_steps * args.envs})
            snap_meta.append({"iter": it, "env_steps": it * cfg.n_steps * args.envs,
                              "file": f"policies/iter_{it:04d}.json"})
        if it == iters:
            break
        lr = cfg.lr * (1.0 - it / iters)
        obs, batch, stats = agent.collect(env, obs)
        upd = agent.update(batch, lr)

        val = {"finish_rate": np.nan, "mean_laps": np.nan, "mean_steps_finished": np.nan}
        if it % args.eval_every == 0 or it == iters - 1:
            tmp = ROOT / "checkpoints" / "_tmp.json"
            export_policy(agent, tmp)
            val = evaluate(NumpyPolicy.from_json(tmp), VAL_SEEDS, n_envs=30)
            # better = more finishes, then fewer steps for two laps
            score = (val["finish_rate"], -(val["mean_steps_finished"] or 1e9))
            if score > best:
                best = score
                torch.save(agent.state(), ROOT / "checkpoints" / "best.pt")
                export_policy(agent, ROOT / "docs" / "policies" / "best.json",
                              {"iter": it, "env_steps": (it + 1) * cfg.n_steps * args.envs})
        n_ep = max(len(stats["returns"]), 1)
        row = [it, (it + 1) * cfg.n_steps * args.envs,
               np.mean(stats["returns"]) if stats["returns"] else np.nan,
               np.mean(stats["laps"]) if stats["laps"] else np.nan,
               sum(stats["crashed"]) / n_ep, sum(stats["finished"]) / n_ep,
               val["finish_rate"], val["mean_laps"], val["mean_steps_finished"],
               upd["approx_kl"], upd["clip_frac"], round(time.time() - t0, 1)]
        log.writerow(row)
        log_f.flush()
        if it % args.eval_every == 0:
            print(f"it {it:4d}/{iters} steps {row[1]:>8,d} ret {row[2]:7.2f} laps {row[3]:.2f} "
                  f"crash {row[4]:.2f} | val finish {val['finish_rate']:.2f} "
                  f"steps {val['mean_steps_finished']} | {row[-1]:.0f}s", flush=True)

    snap_meta.append({"iter": "best", "file": "policies/best.json"})
    (ROOT / "docs" / "policies" / "index.json").write_text(json.dumps(snap_meta, indent=1))
    print("best val:", best)


if __name__ == "__main__":
    main()
