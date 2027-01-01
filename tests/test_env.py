import math

import numpy as np
import pytest

from drivelearn import env as E
from drivelearn.env import RAY_LEN, VecCarEnv, cast_rays, track_position
from drivelearn.track import make_track


def _box_segments():
    """A 100 x 100 box centred on the origin, as (1, 4, 4) segments."""
    c = [(-50, -50), (50, -50), (50, 50), (-50, 50)]
    segs = [(*c[i], *c[(i + 1) % 4]) for i in range(4)]
    return np.array([segs], dtype=float)


def test_rays_hit_box_walls_at_known_distances():
    segs = _box_segments()
    # car at (10, 0) facing +x: rays at -90, 0, +90 degrees
    d = cast_rays(np.array([10.0]), np.array([0.0]), np.array([0.0]), segs)[0]
    centre = E.N_RAYS // 2
    assert d[centre] == pytest.approx(40.0)          # straight ahead to x = 50
    assert d[0] == pytest.approx(50.0)               # right (-90°) to y = -50
    assert d[-1] == pytest.approx(50.0)              # left (+90°) to y = +50


def test_rays_capped_at_max_range():
    segs = np.array([[(1000.0, -1.0, 1000.0, 1.0)]])
    d = cast_rays(np.array([0.0]), np.array([0.0]), np.array([0.0]), segs)
    assert np.all(d == RAY_LEN)


def test_diagonal_ray():
    segs = _box_segments()
    d = cast_rays(np.array([0.0]), np.array([0.0]), np.array([math.pi / 4]), segs)[0]
    # the ray at -45° relative to a 45° heading points along +x
    i = int(np.argmin(np.abs(E.RAY_ANGLES + math.pi / 4)))
    assert d[i] == pytest.approx(50.0)


def test_track_position_on_centre_line():
    tr = make_track(5)
    for i in (0, 10, 100, 255):
        j, s, lat = track_position(tr, *tr.center[i], i)
        assert j == i
        assert s == pytest.approx(tr.cum_len[i])
        assert lat == pytest.approx(0.0, abs=1e-9)


def test_track_position_lateral_sign():
    tr = make_track(5)
    j, _, lat = track_position(tr, *(0.7 * tr.left[40] + 0.3 * tr.center[40]), 40)
    assert lat > 0          # left of the centre line is positive
    j, _, lat = track_position(tr, *(0.7 * tr.right[40] + 0.3 * tr.center[40]), 40)
    assert lat < 0


def test_reset_places_car_on_track_at_rest():
    env = VecCarEnv(4, seed=1)
    obs = env.reset()
    assert obs.shape == (4, E.OBS_DIM)
    assert np.all(env.speed == 0)
    assert np.all(obs[:, :E.N_RAYS] > 0) and np.all(obs[:, :E.N_RAYS] <= 1)


def test_same_seed_is_deterministic():
    a, b = VecCarEnv(3, seed=9), VecCarEnv(3, seed=9)
    oa, ob = a.reset(), b.reset()
    acts = np.random.default_rng(0).uniform(-1, 1, (50, 3, 2))
    for act in acts:
        ra, rb = a.step(act), b.step(act)
        np.testing.assert_array_equal(ra[0], rb[0])
        np.testing.assert_array_equal(ra[1], rb[1])


def test_driving_forward_is_rewarded():
    env = VecCarEnv(1, track_seeds=[3], random_start=False)
    env.reset()
    total = 0.0
    for _ in range(5):
        _, r, term, _, _ = env.step(np.array([[0.0, 1.0]]))
        total += r[0]
        assert not term[0]
    assert total > 0


def test_steering_into_wall_crashes_with_penalty():
    env = VecCarEnv(1, track_seeds=[3], random_start=False)
    env.reset()
    for _ in range(200):
        _, r, term, _, info = env.step(np.array([[1.0, 1.0]]))  # full left, full gas
        if term[0]:
            assert info["crashed"][0]
            assert r[0] < -E.CRASH_PENALTY + 1.0
            return
    pytest.fail("car never crashed")


def test_grip_limits_turning_at_speed():
    env = VecCarEnv(1, track_seeds=[3], random_start=False)
    env.reset()
    env.speed[:] = E.V_MAX
    h0 = env.heading.copy()
    env.step(np.array([[1.0, 1.0]]))
    turned = env.heading[0] - h0[0]
    assert turned == pytest.approx(E.GRIP / E.V_MAX * E.DT)
    assert turned < E.TURN_RATE * E.DT


def test_speed_clamped():
    env = VecCarEnv(1, track_seeds=[3], random_start=False)
    env.reset()
    env.step(np.array([[0.0, -1.0]]))
    assert env.speed[0] == 0.0
    env.speed[:] = E.V_MAX
    env.step(np.array([[0.0, 1.0]]))
    assert env.speed[0] == E.V_MAX


def test_auto_reset_returns_final_obs():
    env = VecCarEnv(1, track_seeds=[3, 4], random_start=False)
    env.reset()
    for _ in range(300):
        obs, _, term, trunc, info = env.step(np.array([[1.0, 1.0]]))
        if term[0] or trunc[0]:
            assert env.tracks[0].seed == 4          # moved on to the next track
            assert env.steps[0] == 0
            assert not np.array_equal(obs, info["final_obs"])
            fx, fy = info["final_state"][0, :2]
            assert (fx, fy) != (env.x[0], env.y[0])      # pre-reset position kept
            return
    pytest.fail("episode never ended")
