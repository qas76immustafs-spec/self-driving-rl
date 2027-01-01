import numpy as np
import pytest

from drivelearn.rng import Mulberry32
from drivelearn.track import HALF_WIDTH, MIN_TURN_RADIUS, N_POINTS, _min_turn_radius, make_track


def test_rng_known_values():
    # reference values from the canonical JavaScript mulberry32(42)
    r = Mulberry32(42)
    assert [r.next_u32() for _ in range(3)] == [2581720956, 1925393290, 3661312704]


def test_rng_range_and_determinism():
    a, b = Mulberry32(7), Mulberry32(7)
    xs = [a.random() for _ in range(1000)]
    assert xs == [b.random() for _ in range(1000)]
    assert min(xs) >= 0.0 and max(xs) < 1.0


def test_same_seed_same_track():
    t1, t2 = make_track(123), make_track(123)
    np.testing.assert_array_equal(t1.center, t2.center)
    assert not np.allclose(make_track(124).center, t1.center)


@pytest.mark.parametrize("seed", list(range(0, 400, 7)))
def test_track_geometry(seed):
    tr = make_track(seed)
    assert tr.center.shape == (N_POINTS, 2)
    # evenly spaced points
    seg = np.hypot(*(np.roll(tr.center, -1, axis=0) - tr.center).T)
    assert seg.max() / seg.min() < 1.05
    # no corner so tight that a wall folds back on itself
    assert _min_turn_radius(tr.center) >= MIN_TURN_RADIUS
    # walls sit exactly half a road-width from the centre line
    np.testing.assert_allclose(np.hypot(*(tr.left - tr.center).T), HALF_WIDTH)
    np.testing.assert_allclose(np.hypot(*(tr.right - tr.center).T), HALF_WIDTH)
    # unit tangents, and the loop length adds up
    np.testing.assert_allclose(np.hypot(*tr.tangent.T), 1.0)
    assert tr.length == pytest.approx(seg.sum())


def _segments_intersect(p1, p2, q1, q2):
    def orient(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return (orient(p1, p2, q1) != orient(p1, p2, q2)) and (orient(q1, q2, p1) != orient(q1, q2, p2))


@pytest.mark.parametrize("seed", [0, 1, 2, 17, 99, 1234, 900_000, 1_000_000])
def test_walls_do_not_cross(seed):
    tr = make_track(seed)
    for wall in (tr.left, tr.right):
        n = len(wall)
        for i in range(0, n, 3):           # sample segments to keep the test fast
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue               # neighbours across the seam
                assert not _segments_intersect(wall[i], wall[(i + 1) % n],
                                               wall[j], wall[(j + 1) % n])
