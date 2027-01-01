"""A vectorised self-driving environment.

The car only sees what a real car with range sensors would: nine distance
rays fanned across the front of the car, plus its own speed. It never sees
the map. It is rewarded for progress along the track and punished for
hitting a wall, and every episode it gets a brand-new track, so the only
way to score well is to learn to drive in general.

The physics, sensors and reward are mirrored in docs/sim.js for the
browser demo.
"""
from __future__ import annotations

import math

import numpy as np

from .track import Track, make_track

DT = 0.1                 # seconds per step
ACCEL = 25.0             # throttle acceleration
DRAG = 0.3               # speed-proportional drag
V_MAX = 50.0             # top speed
TURN_RATE = 2.5          # rad/s at full steering, at low speed
GRIP = 40.0              # max sideways acceleration: turn rate <= GRIP / speed
CAR_RADIUS = 1.5
N_RAYS = 9
RAY_LEN = 60.0
RAY_ANGLES = np.linspace(-math.pi / 2, math.pi / 2, N_RAYS)
CRASH_PENALTY = 5.0
LAPS_TO_FINISH = 2
MAX_STEPS = 1500
SEARCH_WINDOW = 8        # centre-line points searched either side each step
OBS_DIM = N_RAYS + 1


def cast_rays(x, y, heading, segs):
    """Distances from (x, y) to the nearest wall along each sensor ray.

    x, y, heading: (N,) arrays. segs: (N, S, 4) wall segments per env.
    Returns an (N, N_RAYS) array, capped at RAY_LEN.
    """
    ang = heading[:, None] + RAY_ANGLES[None, :]                   # (N, R)
    dx, dy = np.cos(ang), np.sin(ang)                              # (N, R)
    qx = segs[:, None, :, 0] - x[:, None, None]                    # (N, 1, S)
    qy = segs[:, None, :, 1] - y[:, None, None]
    ex = (segs[:, :, 2] - segs[:, :, 0])[:, None, :]
    ey = (segs[:, :, 3] - segs[:, :, 1])[:, None, :]
    dxe, dye = dx[:, :, None], dy[:, :, None]                      # (N, R, 1)
    denom = dxe * ey - dye * ex                                    # (N, R, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qx * ey - qy * ex) / denom
        u = (qx * dye - qy * dxe) / denom
    hit = (np.abs(denom) > 1e-12) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
    t = np.where(hit, t, RAY_LEN)
    return np.minimum(t.min(axis=2), RAY_LEN)


def track_position(track: Track, x: float, y: float, idx: int):
    """Nearest centre-line index (searched near idx), arc length, lateral offset."""
    n = len(track.center)
    cand = (idx + np.arange(-SEARCH_WINDOW, SEARCH_WINDOW + 1)) % n
    d2 = (track.center[cand, 0] - x) ** 2 + (track.center[cand, 1] - y) ** 2
    i = int(cand[int(np.argmin(d2))])
    rx, ry = x - track.center[i, 0], y - track.center[i, 1]
    tx, ty = track.tangent[i]
    s = track.cum_len[i] + (rx * tx + ry * ty)
    lateral = tx * ry - ty * rx
    return i, s, lateral


class VecCarEnv:
    """N independent cars, each on its own track, stepped together."""

    def __init__(self, n_envs: int = 16, seed: int = 0,
                 track_seeds: list[int] | None = None, random_start: bool = True):
        self.n = n_envs
        self.rng = np.random.default_rng(seed)
        self.track_seeds = track_seeds  # fixed seeds (for evaluation)
        self.random_start = random_start
        self._next_fixed = 0
        self.tracks: list[Track | None] = [None] * n_envs
        self.segs = np.zeros((n_envs, 2 * 256, 4))
        self.x = np.zeros(n_envs)
        self.y = np.zeros(n_envs)
        self.heading = np.zeros(n_envs)
        self.speed = np.zeros(n_envs)
        self.idx = np.zeros(n_envs, dtype=int)
        self.s = np.zeros(n_envs)
        self.progress = np.zeros(n_envs)
        self.steps = np.zeros(n_envs, dtype=int)

    # ----------------------------------------------------------------- reset
    def _pick_seed(self) -> int:
        if self.track_seeds is not None:
            seed = self.track_seeds[self._next_fixed % len(self.track_seeds)]
            self._next_fixed += 1
            return seed
        return int(self.rng.integers(0, 50_000))  # training tracks

    def _reset_one(self, i: int):
        tr = make_track(self._pick_seed())
        self.tracks[i] = tr
        self.segs[i] = tr.wall_segments()
        start = int(self.rng.integers(0, len(tr.center))) if self.random_start else 0
        self.x[i], self.y[i] = tr.center[start]
        self.heading[i] = math.atan2(tr.tangent[start, 1], tr.tangent[start, 0])
        self.speed[i] = 0.0
        self.idx[i] = start
        self.s[i] = tr.cum_len[start]
        self.progress[i] = 0.0
        self.steps[i] = 0

    def reset(self) -> np.ndarray:
        for i in range(self.n):
            self._reset_one(i)
        return self._obs()

    def _obs(self) -> np.ndarray:
        rays = cast_rays(self.x, self.y, self.heading, self.segs) / RAY_LEN
        return np.concatenate([rays, (self.speed / V_MAX)[:, None]], axis=1)

    # ------------------------------------------------------------------ step
    def step(self, actions: np.ndarray):
        a = np.clip(np.asarray(actions, dtype=float), -1.0, 1.0)
        steer, throttle = a[:, 0], a[:, 1]
        self.speed = np.clip(self.speed + (throttle * ACCEL - DRAG * self.speed) * DT,
                             0.0, V_MAX)
        # tyres can only provide so much sideways grip, so the faster the
        # car goes the wider it turns: corners have to be braked for
        max_turn = np.minimum(TURN_RATE, GRIP / np.maximum(self.speed, 1e-6))
        self.heading = self.heading + steer * max_turn * DT
        self.x = self.x + self.speed * np.cos(self.heading) * DT
        self.y = self.y + self.speed * np.sin(self.heading) * DT
        self.steps += 1

        reward = np.zeros(self.n)
        terminated = np.zeros(self.n, dtype=bool)
        truncated = np.zeros(self.n, dtype=bool)
        crashed = np.zeros(self.n, dtype=bool)
        finished = np.zeros(self.n, dtype=bool)
        for i in range(self.n):
            tr = self.tracks[i]
            j, s, lateral = track_position(tr, self.x[i], self.y[i], self.idx[i])
            ds = s - self.s[i]
            if ds < -tr.length / 2:
                ds += tr.length
            elif ds > tr.length / 2:
                ds -= tr.length
            self.idx[i], self.s[i] = j, s
            self.progress[i] += ds
            reward[i] = ds / (V_MAX * DT)
            if abs(lateral) > tr.half_width - CAR_RADIUS:
                reward[i] -= CRASH_PENALTY
                terminated[i] = crashed[i] = True
            elif self.progress[i] >= LAPS_TO_FINISH * tr.length:
                terminated[i] = finished[i] = True
            elif self.steps[i] >= MAX_STEPS:
                truncated[i] = True

        done = terminated | truncated
        info = {
            "crashed": crashed,
            "finished": finished,
            "laps": np.array([self.progress[i] / self.tracks[i].length for i in range(self.n)]),
            "steps": self.steps.copy(),
        }
        final_obs = self._obs()
        info["final_obs"] = final_obs.copy()
        # where each car ended up, before finished cars are reset
        info["final_state"] = np.stack([self.x, self.y, self.heading, self.speed], axis=1)
        for i in np.flatnonzero(done):
            self._reset_one(i)
        obs = self._obs() if done.any() else final_obs
        return obs, reward, terminated, truncated, info
