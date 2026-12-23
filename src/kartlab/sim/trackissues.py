"""Where a track design fails: the validator's problems with locations, for the editor.

``validate_spec`` says *what* is wrong; the editor also needs to know *where* (which
corners, which point of the track) to highlight it. The validator's functions return
structured problems (``trackfile.Problem``: a code, the corners, sides and points it refers
to, the figures behind the message), so nothing here reads the text. ``analyze`` runs the
very same checks as ``validate_spec`` (it calls the same functions, so the messages are
identical) and completes each problem's corners from its points. It does not change the
validator: ``trackfile.py`` stays the single source of truth for what is valid.

Two levels, because the full validation costs ~100-250 ms (it compares every part of the
track with every other):

- ``analyze(spec, full=False)``, the *quick* level, runs everything that is cheap (the
  parameters, the corner polygon, the rounding, the length and the tightest curve) and
  builds the centerline: ~2-15 ms. Everything it reports is also reported by the full
  level, but a design with no quick problems may still fail the full level.
- ``analyze(spec)`` is the complete validation, with the same verdict as ``validate_spec``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from kartlab.sim.track import closed_length
from kartlab.sim.trackfile import (
    MAX_COORDINATE,
    MAX_CORNERS,
    MAX_LENGTH,
    MIN_CORNERS,
    MIN_LENGTH,
    Point,
    Problem,
    TrackReport,
    TrackSpec,
    _build_points,
    _check_parameters,
    _check_polygon,
    _length_problem,
    check_centerline,
    check_curve,
)

# Problems that offer "make it a crossing": the design cuts itself and nothing declares it.
CUT_CODES = frozenset({"polygon_cross", "self_crossing", "crossing_undeclared"})


@dataclass(frozen=True)
class Issue:
    """One validator problem and where it is: ``corners`` are 0-based indices into
    ``TrackSpec.corners``, ``points`` are world positions (m) and ``edges`` are pairs of
    corner indices. Any may be empty (a bad width or length has no place). ``code`` says
    what is wrong, ``crossing`` is the 0-based index of the declared crossing it is about,
    ``data`` the figures behind the message."""

    message: str
    corners: tuple[int, ...] = ()
    points: tuple[Point, ...] = ()
    edges: tuple[tuple[int, int], ...] = ()  # polygon edges (corner to corner) at fault
    code: str = ""
    crossing: int | None = None
    data: Mapping[str, float] = field(default_factory=dict)

    @property
    def is_cut(self) -> bool:
        """The design cuts itself and no crossing is declared there (``C`` makes one)."""
        return self.code in CUT_CODES


@dataclass(frozen=True)
class Analysis:
    """A design analysed: the verdict, the located problems and the centerline.

    ``points`` is the centerline whenever it could be built, valid or not (the editor
    draws it either way); it is the same array ``build_track`` would use when valid.
    ``complete`` is False for a quick analysis, whose verdict is only partial."""

    report: TrackReport
    issues: tuple[Issue, ...]
    points: np.ndarray | None
    complete: bool

    @property
    def ok(self) -> bool:
        """No problem found (and, if ``complete``, the track is valid)."""
        return not self.issues


def analyze(spec: TrackSpec, full: bool = True) -> Analysis:
    """Analyse a design; never raises for a bad one. See the module docstring."""
    problems = _check_parameters(spec)
    if not MIN_CORNERS <= len(spec.corners) <= MAX_CORNERS or any(
        abs(v) > MAX_COORDINATE for c in spec.corners for v in c[:2]
    ):
        return _result(spec, problems, None, TrackReport(tuple(problems)), full)
    problems += _check_polygon(
        np.array(spec.corners, dtype=np.float64)[:, :2], allow_crossings=bool(spec.crossings)
    )
    if problems:
        return _result(spec, problems, None, TrackReport(tuple(problems)), full)
    points, rounding = _build_points(spec)
    if points is None:
        return _result(spec, rounding, None, TrackReport(tuple(rounding)), full)
    report = (
        check_centerline(points, spec.width, spec.crossings, spec.bridge)
        if full
        else _quick_report(points)
    )
    return _result(spec, list(report.issues), points, report, full)


def _quick_report(points: np.ndarray) -> TrackReport:
    """The cheap part of ``check_centerline``: length and tightest curve."""
    length = closed_length(points)
    min_radius, tight = check_curve(points)
    problems = []
    if not MIN_LENGTH <= length <= MAX_LENGTH:
        problems.append(_length_problem(length))
    if tight is not None:
        problems.append(tight)
    return TrackReport(tuple(problems), length, min_radius)


# -- locations ---------------------------------------------------------------------------


def _result(
    spec: TrackSpec,
    problems: Sequence[Problem],
    points: np.ndarray | None,
    report: TrackReport,
    full: bool,
) -> Analysis:
    issues = tuple(_locate(spec, problem) for problem in problems)
    # A design that fails before its centerline exists gets the same verdict at either level.
    return Analysis(report, issues, points, full or points is None)


def nearest_corners(spec: TrackSpec, *where: Point) -> tuple[int, ...]:
    """The corner nearest to each point (each corner once), in order."""
    corners = np.array(spec.corners, dtype=np.float64)[:, :2]
    found: list[int] = []
    for x, y in where:
        index = int(np.argmin(np.hypot(corners[:, 0] - x, corners[:, 1] - y)))
        if index not in found:
            found.append(index)
    return tuple(found)


def _locate(spec: TrackSpec, problem: Problem) -> Issue:
    """The problem with its corners: the ones it names, or else those nearest its points
    (not for a crossing or a bridge: the X is where it is, no corner is to blame)."""
    corners = problem.corners
    about_crossing = problem.code.startswith(("crossing_", "bridge_"))
    if not corners and problem.points and spec.corners and not about_crossing:
        corners = nearest_corners(spec, *problem.points)
    return Issue(
        problem.message,
        corners,
        problem.points,
        problem.edges,
        problem.code,
        problem.crossing,
        problem.data,
    )
