"""Editing the crossings of a design: declare one, keep it where the road crosses, make it a
bridge, remove it. Pure functions on ``TrackSpec``; the editor calls them and never decides
what a crossing is by itself, so what it writes is always what ``trackfile`` validates.

A crossing is declared as an approximate point. The validator matches it to the real crossing
of the centerline within ``CROSSING_MATCH`` metres, so a design is only valid while each
declared point is near a real one. ``declare_crossing`` writes the exact point of a real cut,
and ``follow_crossings`` moves the declared points (and the start line) along when an edit
moves the road, so dragging a corner does not break a crossing. A crossing whose cut has gone
is not removed: it stays and the validator reports it.

Nothing here knows about pygame or the editor.
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from kartlab.sim.levels import OVER_CHOICES, BridgeSpec
from kartlab.sim.track import Crossing, find_crossings
from kartlab.sim.trackfile import (
    MAX_COORDINATE,
    MAX_CORNERS,
    MAX_CROSSINGS,
    MIN_CORNERS,
    Point,
    TrackSpec,
    _build_points,
    _check_polygon,
    match_declared,
)

COORD_DECIMALS = 1  # declared points are kept to 0.1 m, so the JSON stays readable
FOLLOW_TOLERANCE = 0.5  # a declared point this close to its real crossing is left alone (m)
CUT_MOVED = 0.01  # a real cut that moved less than this has not moved (m)
START_FOLLOW = 20.0  # a start line moves with the road if the road passed within this (m)

__all__ = [
    "centerline",
    "declare_crossing",
    "flip_over",
    "follow_crossings",
    "free_crossings",
    "remove_crossing",
    "toggle_bridge",
]


def _round(x: float, y: float) -> Point:
    return round(x, COORD_DECIMALS), round(y, COORD_DECIMALS)


def centerline(spec: TrackSpec) -> np.ndarray | None:
    """See ``_centerline``; remembered for the last few designs, because a drag asks about
    the design before and after each step (only corners and width matter)."""
    return _centerline(spec.corners, spec.width)


@lru_cache(maxsize=8)
def _centerline(corners: tuple, width: float) -> np.ndarray | None:
    spec = TrackSpec("", width, corners)
    return _build_centerline(spec)


def _build_centerline(spec: TrackSpec) -> np.ndarray | None:
    """The centerline of a design as the loader would build it, for finding where it crosses
    itself. It works for any design whose corners fit, crossing declared or not and whatever
    its ``start`` (the start line is placed automatically): None if it cannot be built."""
    corners = np.array(spec.corners, dtype=np.float64)
    if (
        not MIN_CORNERS <= len(corners) <= MAX_CORNERS
        or np.abs(corners[:, :2]).max() > MAX_COORDINATE
    ):
        return None
    if _check_polygon(corners[:, :2], allow_crossings=True):  # corners too close: no road
        return None
    probe = replace(spec, crossings=spec.crossings or ((0.0, 0.0),), start=None, bridge=None)
    try:
        points, problems = _build_points(probe)
    except (ValueError, FloatingPointError, ZeroDivisionError):  # a degenerate design
        return None
    return None if problems else points


def free_crossings(spec: TrackSpec) -> list[Crossing]:
    """The real crossings of the design that no declared crossing names yet."""
    points = centerline(spec)
    if points is None:
        return []
    found = find_crossings(points)
    taken = set(match_declared(found, spec.crossings))
    return [c for k, c in enumerate(found) if k not in taken]


def declare_crossing(spec: TrackSpec, near: Point | None = None) -> TrackSpec | None:
    """Declare a crossing where the road really crosses itself: the free crossing nearest to
    ``near`` (the first one if None), at its exact point. The design becomes a format 2 one
    (it has crossings) and, if it has no ``start``, gets one on the straight stretch the
    loader would pick, written down so it no longer depends on the platform.

    None if there is nothing to declare (the road does not cross itself, or all the crossings
    are declared) or there is no room for another."""
    if len(spec.crossings) >= MAX_CROSSINGS:
        return None
    points = centerline(spec)
    if points is None:
        return None
    found = find_crossings(points)
    taken = set(match_declared(found, spec.crossings))
    free = [c for k, c in enumerate(found) if k not in taken]
    if not free:
        return None
    if near is not None:
        free.sort(key=lambda c: math.hypot(c.x - near[0], c.y - near[1]))
    chosen = free[0]
    start = spec.start
    if start is None:  # sample 0 of the probe is the loader's own choice: the straightest stretch
        start = _round(float(points[0, 0]), float(points[0, 1]))
    return replace(spec, crossings=(*spec.crossings, _round(chosen.x, chosen.y)), start=start)


def remove_crossing(spec: TrackSpec, index: int) -> TrackSpec:
    """Remove declared crossing ``index``. The bridge goes with it if it was the bridge and
    follows its crossing's new index otherwise; with no crossing left the design is format 1
    again (no ``start``, no ``bridge``)."""
    crossings = spec.crossings[:index] + spec.crossings[index + 1 :]
    bridge = spec.bridge
    if bridge is not None:
        if bridge.crossing == index:
            bridge = None
        elif bridge.crossing > index:
            bridge = replace(bridge, crossing=bridge.crossing - 1)
    if not crossings:
        return replace(spec, crossings=(), start=None, bridge=None)
    return replace(spec, crossings=crossings, bridge=bridge)


def toggle_bridge(spec: TrackSpec, index: int) -> TrackSpec | None:
    """Level crossing <-> bridge for crossing ``index``. A file holds at most one bridge: None
    if another crossing already is the bridge."""
    if spec.bridge is None:
        return replace(spec, bridge=BridgeSpec(index))
    if spec.bridge.crossing == index:
        return replace(spec, bridge=None)
    return None


def flip_over(spec: TrackSpec, index: int) -> TrackSpec | None:
    """Swap which branch of the bridge at ``index`` goes over (the first or the second one,
    from the start line). None if that crossing is not the bridge."""
    if spec.bridge is None or spec.bridge.crossing != index:
        return None
    other = OVER_CHOICES[1 - OVER_CHOICES.index(spec.bridge.over)]
    return replace(spec, bridge=replace(spec.bridge, over=other))


def follow_crossings(spec: TrackSpec, before: TrackSpec | None = None) -> TrackSpec:
    """After an edit moved the road: move each declared crossing to the real crossing it names
    (the nearest within ``CROSSING_MATCH``) and the start line to where the road passes now.

    ``before`` is the design the edit started from. A crossing whose real cut did not move
    is left exactly as it was, so an edit far from a crossing never
    nudges it. While the road keeps the same number of cuts, a crossing follows its own one
    however far it went (a fast drag moves it more than ``CROSSING_MATCH`` in one step). A
    crossing whose cut has gone, or whose road cannot be built, stays where it is and the
    validator reports it."""
    if not spec.crossings:
        return spec
    points = centerline(spec)
    if points is None:
        return spec
    found = find_crossings(points)
    old: list[Point | None] = [None] * len(spec.crossings)
    same_count = False
    if before is not None and before.crossings == spec.crossings:
        old, cuts = _real_cuts(before)
        same_count = cuts == len(found)
    moved = list(spec.crossings)
    used: set[int] = set()
    for i, (dx, dy) in enumerate(spec.crossings):
        was = old[i]
        if was is not None and same_count:
            near = min(range(len(found)), key=lambda k: math.dist(was, (found[k].x, found[k].y)))
        else:
            near = match_declared(found, [(dx, dy)])[0]
        if near < 0 or near in used:
            continue
        used.add(near)
        c = found[near]
        if was is not None:
            if math.hypot(c.x - was[0], c.y - was[1]) <= CUT_MOVED:
                continue  # the cut did not move: the declared point stays
        elif math.hypot(c.x - dx, c.y - dy) <= FOLLOW_TOLERANCE:
            continue
        moved[i] = _round(c.x, c.y)
    start = spec.start
    if start is not None:
        start = _follow_start(points, start)
    if tuple(moved) == spec.crossings and start == spec.start:
        return spec
    return replace(spec, crossings=tuple(moved), start=start)


def _real_cuts(spec: TrackSpec) -> tuple[list[Point | None], int]:
    """For each declared crossing of ``spec``, where the road really crosses there (or None),
    and how many times the road crosses itself."""
    points = centerline(spec)
    if points is None:
        return [None] * len(spec.crossings), 0
    found = find_crossings(points)
    cuts = [
        (found[k].x, found[k].y) if k >= 0 else None for k in match_declared(found, spec.crossings)
    ]
    return cuts, len(found)


def _follow_start(points: np.ndarray, start: Point) -> Point:
    """The start line on the road again: the nearest point of the centerline, if the road
    passed within ``START_FOLLOW`` of it and it is off the road now."""
    a, b = points, np.roll(points, -1, axis=0)
    d = b - a
    length2 = np.maximum(np.sum(d * d, axis=1), 1e-12)
    t = np.clip(((start[0] - a[:, 0]) * d[:, 0] + (start[1] - a[:, 1]) * d[:, 1]) / length2, 0, 1)
    foot = a + d * t[:, None]
    dist = np.hypot(foot[:, 0] - start[0], foot[:, 1] - start[1])
    k = int(np.argmin(dist))
    if dist[k] <= FOLLOW_TOLERANCE or dist[k] > START_FOLLOW:
        return start
    return _round(float(foot[k, 0]), float(foot[k, 1]))
