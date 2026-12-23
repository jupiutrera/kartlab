"""Parallel stretches are not crossings, and a near-parallel one never raises."""

import math
import random
from dataclasses import replace

import numpy as np
import pytest

from kartlab.sim.levels import BridgeSpec, deck_half_length, tunnel_half_length
from kartlab.sim.track import find_crossings
from kartlab.sim.trackedit import centerline, declare_crossing
from kartlab.sim.trackfile import (
    TrackFileError,
    build_track,
    load_spec,
    validate_spec,
)
from kartlab.sim.trackissues import analyze

EIGHT = load_spec("tracks/ocho.json")


def straight_sided_loop() -> np.ndarray:
    """A slightly skewed rectangle sampled every metre, with decimals, then rotated. The samples
    of one side are collinear up to rounding, so two non-adjacent segments of that side have a
    cross product of ~1e-14 instead of 0 (this one gave 'crossings' of angle 0 before)."""
    rot, ox, oy = 0.0417, 1.7, -0.9
    c, s = math.cos(rot), math.sin(rot)
    corners = [(0.37 + ox, 0.11 + oy), (400.31 + ox, 0.13 + oy)]
    corners += [(400.31 + ox, 200.17 + oy), (0.37 + ox, 200.17 + oy)]
    points = []
    for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1], strict=True):
        length = math.hypot(x1 - x0, y1 - y0)
        for k in range(int(length)):
            f = k / length
            points.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f))
    return np.array(points) @ np.array([[c, s], [-s, c]])


def test_collinear_stretches_of_one_side_are_not_crossings():
    assert find_crossings(straight_sided_loop()) == []


def test_a_real_crossing_is_still_found_at_any_angle_above_noise():
    s = 0.01 + np.linspace(0, 2 * np.pi, 600, endpoint=False)
    eight = np.stack([120 * np.sin(s), 60 * np.sin(2 * s)], 1)
    (c,) = find_crossings(eight)
    assert 0.05 < c.angle <= math.pi / 2


@pytest.mark.parametrize("angle", [0.0, 1e-12, 1e-6])
def test_a_crossing_almost_parallel_does_not_divide_by_zero(angle):
    assert math.isfinite(deck_half_length(12.0, angle))
    assert math.isfinite(tunnel_half_length(12.0, angle))


def shifted_eight(seed: int):
    rng = random.Random(seed)
    jitter = rng.choice([1, 2, 5, 10])
    corners = tuple(
        (
            round(x + rng.uniform(-jitter, jitter), 1),
            round(y + rng.uniform(-jitter, jitter), 1),
            round(r + rng.uniform(-5, 5), 1),
        )
        for x, y, r in EIGHT.corners
    )
    return replace(EIGHT, corners=corners, crossings=(), start=None)


def test_segments_that_cross_at_a_rounding_error_are_parallel(monkeypatch):
    """Two stretches of the same straight, tilted 1e-13 m from each other. The points are
    written by hand: which tracks give such a pair by themselves depends on the platform."""
    from kartlab.sim import track

    points = [(0, 0), (1, 0), (2, -2), (0, -2), (0.25, -1e-13), (0.75, 1e-13), (0.5, 2)]
    points = np.array(points, dtype=float)
    assert find_crossings(points) == []
    monkeypatch.setattr(track, "PARALLEL_EPS", 0.0)
    (false_crossing,) = find_crossings(points)
    assert false_crossing.angle < 1e-6


def test_the_designs_that_used_to_crash_the_editor_are_judged_not_raised():
    """Eights with displaced corners (44 of 400 gave a crossing of angle 0): declare the cut
    twice and make it a bridge, as the editor's C, C, B did."""
    bridges = 0
    for seed in range(30):
        design = shifted_eight(seed)
        points = centerline(design)
        if points is None:
            continue
        for c in find_crossings(points):
            assert c.angle > 1e-3, (seed, c)
        first = declare_crossing(design)
        if first is None:
            continue
        again = declare_crossing(first)
        assert again is None or len(again.crossings) == 2  # a second cut, never a duplicate
        if again is not None:
            assert (
                math.hypot(
                    again.crossings[0][0] - again.crossings[1][0],
                    again.crossings[0][1] - again.crossings[1][1],
                )
                > 12.0
            )
        for spec in (first, replace(first, bridge=BridgeSpec(0))):
            report = validate_spec(spec)
            assert report.ok == analyze(spec).ok
            try:
                build_track(spec)
            except TrackFileError:
                assert not report.ok
            bridges += bool(spec.bridge and report.ok)
    assert bridges >= 1
