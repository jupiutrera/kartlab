"""``find_crossings`` and ``edge_covered`` only look at nearby samples; their output must be
exactly that of comparing every sample with every other one (kept here as the reference)."""

import math
import random
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from kartlab.sim.track import PARALLEL_EPS, Crossing, Track, close_pairs, find_crossings
from kartlab.sim.trackedit import centerline
from kartlab.sim.trackfile import load_spec, load_track_file

EIGHT = load_spec("tracks/ocho.json")


def brute_crossings(points):
    n = len(points)
    d = np.roll(points, -1, axis=0) - points
    seg_len = np.hypot(d[:, 0], d[:, 1])
    arc = np.concatenate([[0.0], np.cumsum(seg_len)[:-1]])
    idx = np.arange(n)
    denom = d[:, 0, None] * d[None, :, 1] - d[:, 1, None] * d[None, :, 0]
    px = points[None, :, 0] - points[:, 0, None]
    py = points[None, :, 1] - points[:, 1, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (px * d[None, :, 1] - py * d[None, :, 0]) / denom
        u = (px * d[:, 1, None] - py * d[:, 0, None]) / denom
    sep = np.abs(idx[:, None] - idx[None, :])
    hit = (t >= 0.0) & (t < 1.0) & (u >= 0.0) & (u < 1.0) & (np.minimum(sep, n - sep) > 1)
    hit &= np.abs(denom) > PARALLEL_EPS * seg_len[:, None] * seg_len[None, :]
    found = []
    for i, j in np.argwhere(np.triu(hit)).tolist():
        ti, uj = float(t[i, j]), float(u[i, j])
        cos = abs(float(d[i] @ d[j])) / float(seg_len[i] * seg_len[j])
        x, y = points[i] + ti * d[i]
        s_a, s_b = arc[i] + ti * seg_len[i], arc[j] + uj * seg_len[j]
        angle = math.acos(min(cos, 1.0))
        found.append(Crossing(float(x), float(y), i, j, float(s_a), float(s_b), angle))
    merged = []
    for c in sorted(found, key=lambda c: (c.s_a, c.s_b)):
        if not any(math.hypot(c.x - m.x, c.y - m.y) < 3.0 for m in merged):
            merged.append(c)
    return merged


def brute_edges(track: Track):
    idx = np.arange(len(track))
    gap = np.abs(idx[:, None] - idx[None, :])
    far = np.minimum(gap, len(track) - gap) > track._branch_guard()
    covered = []
    for edge in (track.left_edge, track.right_edge):
        d2 = ((edge[:, None, :] - track.points[None, :, :]) ** 2).sum(axis=2)
        covered.append(np.where(far, d2, np.inf).min(axis=1) < (track.half_width + 0.1) ** 2)
    return covered


def jittered(seed):
    rng = random.Random(seed)
    corners = tuple(
        (x + rng.uniform(-25, 25), y + rng.uniform(-25, 25), r) for x, y, r in EIGHT.corners
    )
    return centerline(replace(EIGHT, corners=corners, crossings=(), start=None))


def polylines():
    rng = np.random.default_rng(3)
    yield rng.uniform(-50, 50, (120, 2))  # a tangle: uneven segments, many crossings
    yield rng.integers(-6, 6, (90, 2)).astype(float)  # ties, repeated and collinear points
    for seed in range(12):
        points = jittered(seed)
        if points is not None:
            yield points


def test_find_crossings_is_the_all_pairs_result():
    total = 0
    for points in polylines():
        found = find_crossings(points)
        assert found == brute_crossings(points)
        total += len(found)
    assert total > 100


@pytest.mark.parametrize("name", ["ocho", "ocho_puente"])
def test_edge_covered_is_the_all_pairs_result(name):
    track = load_track_file(f"tracks/{name}.json")
    track.levels = None  # with a bridge nothing is covered
    covered = track.edge_covered()
    for got, want in zip(covered, brute_edges(track), strict=True):
        assert got.any()
        assert np.array_equal(got, want)


def test_close_pairs_is_every_pair_within_reach():
    rng = np.random.default_rng(7)
    a, b = rng.uniform(0, 30, (80, 2)), rng.integers(0, 30, (60, 2)).astype(float)
    near = (np.abs(a[:, None, :] - b[None, :, :]) <= 4.0).all(axis=2)
    i, j = close_pairs(a, b, 4.0)
    assert np.array_equal(np.stack([i, j], 1), np.argwhere(near))


def peak_bytes(call):
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_the_cost_does_not_grow_with_the_square_of_the_length():
    """The editor calls ``find_crossings`` on every mouse move: all pairs of 1300 samples are
    1.7 million numbers per array (tens of MB), the nearby ones a few thousand."""
    track = load_track_file("tracks/ocho.json")
    assert peak_bytes(lambda: find_crossings(track.points)) < 6_000_000
    assert peak_bytes(track.edge_covered) < 3_000_000
