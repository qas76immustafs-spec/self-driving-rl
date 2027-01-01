"""Procedural race-track generation.

A track is a closed loop: random control points placed around a circle,
smoothed with a periodic cubic B-spline, then resampled to points that
are evenly spaced along its length. Walls are the centre line shifted left
and right by half the track width.

Every step here is mirrored line-for-line in docs/sim.js, so a seed gives
the same track in Python and in the browser.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .rng import Mulberry32

N_POINTS = 256          # resampled centre-line points
RADIUS = 100.0          # rough size of a track
HALF_WIDTH = 8.0         # half the road width
SAMPLES_PER_SPAN = 16   # spline samples between two control points
MIN_TURN_RADIUS = 1.6 * HALF_WIDTH  # tighter than this and a wall folds over


@dataclass
class Track:
    seed: int
    center: np.ndarray      # (N, 2) evenly spaced centre-line points
    left: np.ndarray        # (N, 2) left wall
    right: np.ndarray       # (N, 2) right wall
    tangent: np.ndarray     # (N, 2) unit direction of travel
    cum_len: np.ndarray     # (N+1,) arc length at each point, last = full lap
    half_width: float = HALF_WIDTH

    @property
    def length(self) -> float:
        return float(self.cum_len[-1])

    def wall_segments(self) -> np.ndarray:
        """All wall segments as an (S, 4) array of x1, y1, x2, y2."""
        segs = []
        for wall in (self.left, self.right):
            nxt = np.roll(wall, -1, axis=0)
            segs.append(np.concatenate([wall, nxt], axis=1))
        return np.concatenate(segs, axis=0)


def _bspline(p0, p1, p2, p3, t):
    """Uniform cubic B-spline segment: smooth (C2) everywhere, so no kinks."""
    u = 1.0 - t
    t2, t3 = t * t, t * t * t
    return (u * u * u * p0
            + (3.0 * t3 - 6.0 * t2 + 4.0) * p1
            + (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * p2
            + t3 * p3) / 6.0


def _control_points(rng: Mulberry32) -> list[tuple[float, float]]:
    k = 10 + int(rng.random() * 5)  # 10..14 control points
    step = 2.0 * math.pi / k
    pts = []
    for i in range(k):
        ang = i * step + rng.uniform(-0.3, 0.3) * step
        rad = RADIUS * rng.uniform(0.55, 1.0)
        pts.append((rad * math.cos(ang), rad * math.sin(ang)))
    return pts


def _spline(ctrl: list[tuple[float, float]]) -> np.ndarray:
    k = len(ctrl)
    out = []
    for i in range(k):
        p0 = np.array(ctrl[(i - 1) % k])
        p1 = np.array(ctrl[i])
        p2 = np.array(ctrl[(i + 1) % k])
        p3 = np.array(ctrl[(i + 2) % k])
        for j in range(SAMPLES_PER_SPAN):
            out.append(_bspline(p0, p1, p2, p3, j / SAMPLES_PER_SPAN))
    return np.array(out)


def _resample(poly: np.ndarray, n: int) -> np.ndarray:
    """Resample a closed polyline to n points evenly spaced by arc length."""
    closed = np.vstack([poly, poly[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    out = np.empty((n, 2))
    j = 0
    for i in range(n):
        target = total * i / n
        while cum[j + 1] < target:
            j += 1
        f = (target - cum[j]) / seg[j]
        out[i] = closed[j] + f * (closed[j + 1] - closed[j])
    return out


def _min_turn_radius(pts: np.ndarray) -> float:
    """Smallest circumradius of any three consecutive points."""
    a = np.roll(pts, 1, axis=0)
    b = pts
    c = np.roll(pts, -1, axis=0)
    ab = np.hypot(*(b - a).T)
    bc = np.hypot(*(c - b).T)
    ca = np.hypot(*(a - c).T)
    cross = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                   - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    with np.errstate(divide="ignore"):
        r = np.where(cross > 1e-12, ab * bc * ca / (2.0 * cross), np.inf)
    return float(r.min())


def make_track(seed: int, max_tries: int = 100) -> Track:
    rng = Mulberry32(seed)
    for _ in range(max_tries):
        center = _resample(_spline(_control_points(rng)), N_POINTS)
        if _min_turn_radius(center) >= MIN_TURN_RADIUS:
            break
    else:  # pragma: no cover - never seen in practice
        raise RuntimeError(f"could not build a valid track for seed {seed}")

    tangent = np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0)
    tangent /= np.hypot(*tangent.T)[:, None]
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    seg = np.hypot(*(np.roll(center, -1, axis=0) - center).T)
    cum_len = np.concatenate([[0.0], np.cumsum(seg)])
    return Track(
        seed=seed,
        center=center,
        left=center + HALF_WIDTH * normal,
        right=center - HALF_WIDTH * normal,
        tangent=tangent,
        cum_len=cum_len,
    )
