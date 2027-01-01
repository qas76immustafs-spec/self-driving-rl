<h1 align="center">🏎️ Self-Driving RL</h1>

<p align="center">
  <b>A car that taught itself to drive.</b> A PPO agent, written from scratch, learns to race on
  procedurally generated tracks using only nine distance sensors, then drives live in your browser.
</p>

<p align="center">
  <a href="https://qas76immustafs-spec.github.io/self-driving-rl/"><img src="https://img.shields.io/badge/▶%20Live%20demo-drive%20it%20in%20your%20browser-ffb81c?style=for-the-badge" alt="Live demo"/></a>
</p>

<p align="center">
  <img src="https://github.com/qas76immustafs-spec/self-driving-rl/actions/workflows/tests.yml/badge.svg" alt="tests"/>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black" alt="JavaScript"/>
  <img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT"/>
</p>

<p align="center"><img src="assets/demo.gif" width="640" alt="The trained agent driving a track it has never seen, with its nine sensor rays"/></p>

---

## What it does

The car knows nothing about driving. Every step it gets nine distance readings (like a cheap
lidar) and its own speed, and it chooses how much to steer and how hard to accelerate or
brake. It is rewarded for moving forward along the track and penalised for touching a wall.
Every episode uses a **brand-new random track**, so it cannot memorise a course. It has to
learn to drive in general.

The physics includes a **tyre-grip limit**: the faster the car goes, the wider it turns. To be
quick it has to learn braking points and a racing line, not just "go fast and steer".

<p align="center"><img src="assets/learning_stages.png" alt="The same unseen track driven by the agent at five points during training"/></p>

## Results

I compared the agent with a hand-written controller that steers towards open space and brakes when
the road ahead closes in. To keep the comparison fair, the controller's five settings were
**grid-searched over 432 combinations** on separate validation tracks. Both drivers were then
scored on **100 test tracks that neither had ever seen** (two laps each, starting from rest).

| Driver | Finished 2 laps | Crashed | Avg time for 2 laps |
|---|---|---|---|
| Hand-tuned controller (best of 432 settings) | 100% | 0% | 23.7 s |
| **PPO agent (this repo)** | **100%** | **0%** | **21.3 s** |

On the same 100 tracks the learned agent is **10.1% faster** while staying just as reliable.
Training took **3 million steps, about 6 minutes on a laptop CPU** (2 cores, no GPU).

<p align="center"><img src="assets/training_curve.png" alt="Training reward and validation lap time"/></p>

Full numbers: [`results/eval.json`](results/eval.json) · training log: [`results/train_log.csv`](results/train_log.csv)

## How it works

**Tracks** (`drivelearn/track.py`). 10 to 14 random control points around a circle are smoothed
with a periodic cubic B-spline and resampled into 256 evenly spaced points. Any track with a
corner tighter than 1.6× the road's half-width is rejected, so walls can never fold over.

**Environment** (`drivelearn/env.py`). A vectorised kinematic car model with a grip limit
(`turn rate ≤ grip / speed`). The nine sensor rays are intersected with all 512 wall segments at
once in NumPy, so 32 cars step together in about a millisecond.

**PPO from scratch** (`drivelearn/ppo.py`). Actor-critic MLPs (2×64, tanh), generalised advantage
estimation, the clipped surrogate objective, value clipping, running observation normalisation,
advantage normalisation, gradient clipping and learning-rate annealing. Episodes cut off by the
time limit are bootstrapped from their own final state instead of being treated as crashes.

**Browser demo** (`docs/`). The track generator, physics, sensors and trained network are ported
to plain JavaScript (`docs/sim.js`, no libraries). Node-based tests check that the same seed
gives the same track in both languages, and that the trained agent finishes each test track in
**exactly the same number of steps** in the browser as in Python.

## Try it

**In your browser:** [qas76immustafs-spec.github.io/self-driving-rl](https://qas76immustafs-spec.github.io/self-driving-rl/).
Generate new tracks, switch between training stages, race the agent against the hand-tuned
controller, or race it yourself with the arrow keys.

**Locally:**

```bash
git clone https://github.com/qas76immustafs-spec/self-driving-rl
cd self-driving-rl
pip install -r requirements.txt

python scripts/train.py --steps 3000000   # about 6 minutes on CPU
python scripts/evaluate.py                # tunes the baseline, then scores both on 100 unseen tracks
python scripts/make_media.py              # charts, learning-stages image and GIF
pytest -q                                 # 96 tests, including the JavaScript parity checks (needs Node)
```

## Project structure

```
drivelearn/
  rng.py        seedable Mulberry32 generator, identical in Python and JavaScript
  track.py      procedural track generation
  env.py        vectorised car environment: physics, sensors, reward
  ppo.py        PPO and GAE from scratch
  policies.py   hand-tuned baseline, NumPy policy, evaluation, export
  render.py     frame rendering for the GIF and video
scripts/        train.py · evaluate.py · make_media.py
docs/           the live demo (index.html, app.js, sim.js, trained policies)
tests/          tracks, physics and sensors, PPO maths, Python-vs-JavaScript parity
```

## Limitations and next steps

- The car model is kinematic with a simple grip limit. There are no tyre slip angles, weight
  transfer or other cars.
- The sensors are noise-free. Adding sensor noise and delay would be the next test of robustness.
- The baseline is a strong reactive controller, but not an optimal racing-line planner. A
  trajectory optimiser would be a tougher benchmark.

---

<p align="center">Built by <a href="https://github.com/qas76immustafs-spec">Qasim Mustafa</a> · BS Artificial Intelligence, Bahria University Islamabad</p>
