"""Render the README images/GIF and a square demo video.

    python scripts/make_media.py [--video out.mp4]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drivelearn import render as R  # noqa: E402
from drivelearn.env import DT, VecCarEnv, cast_rays  # noqa: E402
from drivelearn.policies import NumpyPolicy, WallFollower  # noqa: E402
from drivelearn.track import make_track  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
POL = ROOT / "docs" / "policies"


class Exploring:
    """A policy plus the Gaussian exploration noise PPO samples while training
    (log std starts at -0.5). Used to show how the agent behaves at the very
    start of training."""

    def __init__(self, policy, log_std=-0.5, seed=0):
        self.policy, self.std = policy, np.exp(log_std)
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        mean = self.policy(obs)
        return mean + self.std * self.rng.standard_normal(mean.shape)


def load_stage(path):
    if str(path).endswith("@explore"):
        return Exploring(NumpyPolicy.from_json(str(path)[:-len("@explore")]), seed=3)
    return NumpyPolicy.from_json(path)


def rollout(policy, seed, max_steps=1500):
    env = VecCarEnv(1, track_seeds=[seed], random_start=False)
    obs = env.reset()
    tr = env.tracks[0]
    frames = []
    outcome = "timeout"
    for _ in range(max_steps):
        rays = cast_rays(env.x, env.y, env.heading, env.segs)[0]
        frames.append({"x": env.x[0], "y": env.y[0], "h": env.heading[0], "v": env.speed[0],
                       "rays": rays, "laps": env.progress[0] / tr.length})
        obs, _, term, trunc, info = env.step(policy(obs))
        if term[0] or trunc[0]:
            outcome = "crash" if info["crashed"][0] else ("finish" if info["finished"][0] else "timeout")
            x, y, h, v = info["final_state"][0]
            frames.append({"x": x, "y": y, "h": h, "v": v, "rays": rays, "laps": info["laps"][0]})
            break
    return tr, frames, outcome


def training_curve():
    rows = list(csv.DictReader(open(ROOT / "results" / "train_log.csv")))
    steps = np.array([float(r["env_steps"]) for r in rows]) / 1e6
    ret = np.array([float(r["ep_return"]) if r["ep_return"] != "nan" else np.nan for r in rows])
    val = [(float(r["env_steps"]) / 1e6, float(r["val_steps_finished"]) * DT)
           for r in rows if r["val_steps_finished"] not in ("nan", "")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), dpi=130)
    k = 5
    smooth = np.convolve(np.nan_to_num(ret), np.ones(k) / k, mode="valid")
    ax[0].plot(steps, ret, color="#ffb81c", alpha=0.25)
    ax[0].plot(steps[k - 1:], smooth, color="#ffb81c", lw=2)
    ax[0].set(title="Episode reward while training", xlabel="environment steps (millions)", ylabel="reward")
    vs, vt = zip(*val)
    ax[1].plot(vs, vt, color="#569cff", lw=2, marker="o", ms=3)
    ax[1].set(title="Time for 2 laps on validation tracks", xlabel="environment steps (millions)",
              ylabel="seconds (lower is better)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / "training_curve.png")
    plt.close(fig)


def stages_image(seed, stages):
    img, d = R.new_canvas(1600, 470)
    w = 1600 // len(stages)
    for k, (label, path) in enumerate(stages):
        tr, frames, outcome = rollout(load_stage(path), seed)
        view = R.View(tr, (k * w, 60, (k + 1) * w, 470))
        R.draw_track(d, tr, view)
        trail = [(f["x"], f["y"], f["v"]) for f in frames]
        last = frames[-1]
        R.draw_car(d, view, last["x"], last["y"], last["h"], R.AGENT, trail=trail, size=1.6)
        R.text(d, (k * w + w // 2, 14), label, 24, True, anchor="ma")
        res = {"crash": f"crashed after {frames[-1]['laps']:.2f} laps",
               "finish": f"2 laps in {(len(frames) - 1) * DT:.1f} s",
               "timeout": "ran out of time"}[outcome]
        R.text(d, (k * w + w // 2, 44), res, 18, fill=R.MUTED, anchor="ma")
    img.save(ASSETS / "learning_stages.png")


def readme_gif(seed, policy):
    tr, frames, _ = rollout(policy, seed)
    out = []
    trail = []
    for i, f in enumerate(frames):
        trail.append((f["x"], f["y"], f["v"]))
        if i % 2:
            continue
        img, d = R.new_canvas(640, 420)
        view = R.View(tr, (0, 40, 640, 420))
        R.draw_track(d, tr, view)
        R.draw_car(d, view, f["x"], f["y"], f["h"], R.AGENT, trail=trail[-60:], rays=f["rays"], size=1.3)
        R.text(d, (16, 10), "PPO agent on a track it has never seen", 20, True)
        R.text(d, (624, 12), f"lap {min(int(f['laps']) + 1, 2)}/2   {i * DT:4.1f} s", 18,
               fill=R.MUTED, anchor="ra")
        out.append(np.asarray(img))
    imageio.mimsave(ASSETS / "demo.gif", out, duration=0.05, loop=0)


# ---------------------------------------------------------------- video
def title_frames(lines, secs, size=1080, fps=30, sub=None):
    img, d = R.new_canvas(size, size)
    y = size // 2 - 40 * len(lines)
    for ln in lines:
        R.text(d, (size // 2, y), ln, 54, True, anchor="mm")
        y += 80
    if sub:
        R.text(d, (size // 2, y + 30), sub, 32, fill=R.AGENT, anchor="mm")
    return [np.asarray(img)] * int(secs * fps)


def drive_frames(seed, cars, header, size=1080, hold=1.0, fps=30, max_secs=None):
    """cars: list of (label, colour, tr/frames/outcome) driven together."""
    tr = cars[0][2][0]
    view = R.View(tr, (40, 190, size - 40, size - 40))
    n = max(len(c[2][1]) for c in cars)
    if max_secs:
        n = min(n, int(max_secs / DT) + 1)
    out = []
    for i in range(n + int(hold * fps)):
        img, d = R.new_canvas(size, size)
        R.text(d, (size // 2, 60), header, 50, True, anchor="mm")
        R.draw_track(d, tr, view)
        for k, (label, colour, (_, frames, outcome)) in enumerate(cars):
            j = min(i, len(frames) - 1)
            f = frames[j]
            trail = [(g["x"], g["y"], g["v"]) for g in frames[max(0, j - 80):j + 1]]
            R.draw_car(d, view, f["x"], f["y"], f["h"], colour, trail=trail,
                       rays=f["rays"] if len(cars) == 1 else None, size=1.6)
            ended = j == len(frames) - 1
            status = ""
            if ended:
                status = {"crash": "CRASHED", "finish": f"FINISHED  {j * DT:.1f} s",
                          "timeout": "OUT OF TIME"}[outcome]
            else:
                status = f"lap {min(int(f['laps']) + 1, 2)}/2   {j * DT:.1f} s"
            y = 120 + k * 44
            R.text(d, (60, y), label, 32, True, fill=colour)
            R.text(d, (size - 60, y), status, 32, True,
                   fill=(255, 90, 90) if status == "CRASHED" else R.TEXT, anchor="ra")
        out.append(np.asarray(img))
    return out


def video(path, seed_stages, seed_race, stages, baseline):
    fps = 30
    frames = []
    frames += title_frames(["I gave a car 9 distance sensors", "and zero driving rules."], 2.6,
                           sub="Then it learned to drive by trial and error.")
    for label, p in stages:
        run = rollout(load_stage(p), seed_stages)
        frames += drive_frames(seed_stages, [("Agent", R.AGENT, run)], label, hold=0.8, max_secs=9)
    frames += title_frames(["Race on a track", "it has never seen"], 1.6,
                           sub="learned agent vs hand-tuned controller")
    agent = rollout(NumpyPolicy.from_json(POL / "best.json"), seed_race)
    base = rollout(baseline, seed_race)
    frames += drive_frames(seed_race, [("RL agent", R.AGENT, agent),
                                       ("Hand-tuned rules", R.BASELINE, base)],
                           "2 laps, same track", hold=1.6)
    ev = json.loads((ROOT / "results" / "eval.json").read_text())
    a, b = ev["agent"], ev["baseline"]
    frames += title_frames([
        "On 100 unseen tracks:",
        f"RL agent finished {a['finish_rate']:.0%}",
        f"Hand-tuned rules finished {b['finish_rate']:.0%}",
    ], 3.2, sub=f"and the agent was {ev['time_saved_on_common_tracks']:.0%} faster")
    frames += title_frames(["Drive it yourself in your browser"], 2.6,
                           sub="qas76immustafs-spec.github.io/self-driving-rl")
    imageio.mimsave(path, frames, fps=fps, codec="libx264", quality=8, macro_block_size=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--seed", type=int, default=1_000_007)
    ap.add_argument("--race-seed", type=int, default=1_000_031)
    args = ap.parse_args()
    ASSETS.mkdir(exist_ok=True)
    ev = json.loads((ROOT / "results" / "eval.json").read_text())
    baseline = WallFollower(**ev["baseline_params"])
    stages = [("Start of training", f"{POL / 'iter_0000.json'}@explore"),
              ("After 16k steps", POL / "iter_0002.json"),
              ("After 65k steps", POL / "iter_0008.json"),
              ("After 204k steps", POL / "iter_0025.json"),
              ("Fully trained", POL / "best.json")]
    training_curve()
    stages_image(args.seed, stages)
    readme_gif(args.seed, NumpyPolicy.from_json(POL / "best.json"))
    if args.video:
        video(args.video, args.seed, args.race_seed, stages, baseline)


if __name__ == "__main__":
    main()
