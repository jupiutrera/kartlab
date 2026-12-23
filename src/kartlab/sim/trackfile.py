"""Hand-made tracks as JSON files: format, validator and loader.

A file describes a closed polygon of corners with a turning radius at each one, like
the showcase designs. The track is built through exactly the same path as the generator
(``filleted_polygon`` then ``finish_centerline``), so a valid file gives the same kind of
centerline the AI was trained on. Nothing reaches the environment without passing
``validate_spec``: ``load_track_file`` always validates.

Format (version 1)::

    {
      "format": 1,
      "name": "Mi circuito",
      "width": 12.0,
      "decoration_seed": 0,
      "corners": [[x, y, radius], ...]
    }

``corners`` are in metres, in driving order (the direction follows from the polygon:
counterclockwise or clockwise are both fine). The start line is placed automatically on
the straightest stretch, as the generator does. ``decoration_seed`` only affects the
scenery of the pseudo-3D view.

Format 2 is a version 1 file plus ``"crossings": [[x, y], ...]``: the approximate points
(metres) where the centerline crosses itself on one level, like a figure eight with a
level crossing (no bridge or tunnel). Format 2 is *for* tracks with crossings, so it
requires a non-empty list; a track without crossings stays a format 1 file, and every
format 1 file keeps loading and behaving exactly as before. The validator accepts a
self-intersection only where one is declared (within ``CROSSING_MATCH`` metres), and only
if it is a clean X: the branches meet at 60 degrees or more, both stay straight inside
the crossing zone, the zone is clear of the start line, and no other parts of the track
touch (``has_clearance_with_crossings``).

A format 2 file may also say where the start line goes: ``"start": [x, y]``, a point within
3 m of the centerline on a straight stretch. Sample 0 is then the centerline sample nearest
to it. Without ``start`` the line goes on the straightest stretch away from the crossing,
but near-ties between equally straight stretches can resolve differently on another
platform, so a file that is meant to be shared should declare it. ``start`` is only
valid in format 2.

A format 2 file may also turn one of its crossings into a bridge over a tunnel::

    "bridge": {"crossing": 0, "over": "second", "deck_height": 3.5, "ramp": 25.0}

``crossing`` (required) is the index into ``crossings``; ``over`` says which branch, in the
order they are driven from the start line, goes over (``"first"`` or ``"second"``, the
default: first the tunnel, then the bridge); ``deck_height`` (2 to 6 m) and ``ramp`` (15 to
50 m, the length of each ramp) are optional. The simulation stays two dimensional, but each
branch keeps its own surface and the stretch has walls (see ``sim/levels.py``). A file
without ``bridge`` loads exactly as before.

Extending the format: every file declares ``format``. Unknown fields are an error, so a
file written for a newer version is never silently loaded half-understood. Format 1
rejects ``crossings`` with its own message.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from kartlab.common.io import write_text_atomic
from kartlab.sim.kart import KartParams
from kartlab.sim.levels import (
    DECK_HEIGHT_RANGE,
    DEFAULT_DECK_HEIGHT,
    DEFAULT_OVER,
    DEFAULT_RAMP,
    MIN_LENGTH_RATIO,
    OVER_CHOICES,
    RAMP_RANGE,
    START_CLEARANCE,
    BridgeSpec,
    Levels,
    bridge_reach,
    deck_half_length,
    tunnel_half_length,
)
from kartlab.sim.showcase import SHOWCASE
from kartlab.sim.track import (
    CROSSING_MAX_CURVATURE,
    CROSSING_MIN_ANGLE,
    CROSSING_START_MARGIN,
    MAX_ATTEMPTS,
    Crossing,
    Track,
    TrackParams,
    closed_length,
    crossing_zone,
    curvature,
    filleted_polygon,
    find_crossings,
    finish_centerline,
    finish_crossing_centerline,
    has_clearance,
    has_clearance_with_crossings,
    random_layout,
)

FORMAT_VERSION = 1  # tracks without crossings are written in this format
CROSSINGS_FORMAT_VERSION = 2  # tracks with level crossings
KNOWN_FIELDS = frozenset(
    {"format", "name", "width", "decoration_seed", "corners", "crossings", "start", "bridge"}
)
BRIDGE_FIELDS = frozenset({"crossing", "over", "deck_height", "ramp"})
START_SNAP = 3.0  # a declared start must be this close to the centerline (m)
START_HALF_WINDOW = 30.0  # the start line sits on a straight stretch this long around it (m)
START_MAX_CURVATURE = 1 / 100  # (1/m)
CROSSING_MATCH = 12.0  # a declared crossing must be this close to a real one (m)
MAX_CROSSINGS = 4

_GENERATOR = TrackParams()
# The tightest path curvature the generator allows, never above what the kart can steer.
MIN_RADIUS = max(_GENERATOR.min_radius, 1.0 / KartParams().max_curvature)  # centerline (m)
CLEARANCE = _GENERATOR.clearance  # grass gap between non-adjacent sections (m)
MIN_WIDTH = 8.0  # asphalt (m); the generator's training range starts at 10
MAX_WIDTH = 20.0
MIN_LENGTH = 400.0  # centerline (m); generated tracks are 700-1200
MAX_LENGTH = 2500.0
MIN_CORNERS = 3
MAX_CORNERS = 40
MAX_COORDINATE = 3000.0  # m
MAX_RADIUS = 500.0  # m
MIN_EDGE = 5.0  # shortest straight edge of the polygon, before filleting (m)
MAX_NAME = 40
MAX_FILE_BYTES = 1_000_000
MAX_DECORATION_SEED = 2**31 - 1

_EPS = 1e-9


class TrackFileError(ValueError):
    """A track file that cannot be read or fails validation; ``problems`` lists why."""

    def __init__(self, problems: list[str] | str) -> None:
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("\n".join(self.problems))


@dataclass(frozen=True)
class TrackSpec:
    """The contents of a track file: what the author draws."""

    name: str
    width: float
    corners: tuple[tuple[float, float, float], ...]  # (x, y, radius) in metres
    decoration_seed: int = 0
    crossings: tuple[tuple[float, float], ...] = ()  # approximate (x, y) of level crossings
    start: tuple[float, float] | None = None  # (x, y) of the start line (format 2 only)
    bridge: BridgeSpec | None = None  # one crossing as a bridge over a tunnel (format 2 only)


Point = tuple[float, float]


@dataclass(frozen=True)
class Problem:
    """One thing wrong with a design: which (``code``), where and the numbers behind it.

    The editor reads ``code`` and the places, never the text. ``message`` is the Spanish
    sentence the console and ``TrackFileError`` show. Places are what the validator knows
    for free: ``corners`` are 0-based indices into ``TrackSpec.corners``, ``edges`` pairs of
    corner indices (polygon sides), ``points`` world positions (m) and ``crossing`` the
    0-based index of the declared crossing the problem is about. Any may be empty (a bad
    width has no place). ``data`` holds the figures of the message (limits, measures).
    """

    code: str
    message: str
    corners: tuple[int, ...] = ()
    edges: tuple[tuple[int, int], ...] = ()
    points: tuple[Point, ...] = ()
    crossing: int | None = None
    data: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TrackReport:
    """Result of validating a spec: ``issues`` is empty when the track is valid."""

    issues: tuple[Problem, ...]
    length: float | None = None  # centerline length (m)
    min_radius: float | None = None  # tightest radius of the centerline (m)
    gap: float | None = None  # narrowest grass gap between non-adjacent sections (m)
    crossings: int = 0  # level crossings found on the centerline

    @property
    def problems(self) -> tuple[str, ...]:
        """The messages, one per problem."""
        return tuple(issue.message for issue in self.issues)

    @property
    def ok(self) -> bool:
        return not self.issues


# -- reading and writing ---------------------------------------------------------------


def _number(value: Any) -> bool:
    """A real JSON number that fits a float (a 400-digit integer does not)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def spec_from_dict(data: Any) -> TrackSpec:
    """Parse the JSON object of a file. Raises ``TrackFileError`` on any structural problem
    (this checks types and fields only; ``validate_spec`` checks the geometry)."""
    if not isinstance(data, dict):
        raise TrackFileError("el fichero debe contener un objeto JSON { ... }")
    problems: list[str] = []
    unknown = sorted(data.keys() - KNOWN_FIELDS)
    if unknown:
        problems.append(f"campos desconocidos: {', '.join(map(repr, unknown))}")

    version = data.get("format")
    if "format" not in data:
        problems.append("falta el campo 'format'")
    elif not isinstance(version, int) or isinstance(version, bool):
        problems.append("'format' debe ser un número entero")
    elif version not in (FORMAT_VERSION, CROSSINGS_FORMAT_VERSION):
        problems.append(
            f"formato {version} no soportado (esta versión lee el {FORMAT_VERSION} y "
            f"el {CROSSINGS_FORMAT_VERSION})"
        )
    elif version == FORMAT_VERSION and "crossings" in data:
        problems.append(
            f"El formato {FORMAT_VERSION} no admite 'crossings' (usa 'format': "
            f"{CROSSINGS_FORMAT_VERSION})"
        )
    elif version == CROSSINGS_FORMAT_VERSION and not data.get("crossings"):
        problems.append(
            f"formato {CROSSINGS_FORMAT_VERSION} no soportado sin 'crossings': es el formato "
            f"de los circuitos con cruces a nivel; si no tiene cruces usa 'format': "
            f"{FORMAT_VERSION}"
        )

    if data.get("format") == FORMAT_VERSION and "start" in data:
        problems.append(
            f"el campo 'start' solo existe en el formato {CROSSINGS_FORMAT_VERSION}, el de los "
            "circuitos con cruces"
        )

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        problems.append("'name' debe ser un texto no vacío")
    elif len(name) > MAX_NAME or not name.isprintable():
        problems.append(f"'name' debe tener como máximo {MAX_NAME} caracteres imprimibles")

    width = data.get("width")
    if not _number(width):
        problems.append("'width' debe ser un número (metros)")

    seed = data.get("decoration_seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= MAX_DECORATION_SEED:
        problems.append(f"'decoration_seed' debe ser un entero entre 0 y {MAX_DECORATION_SEED}")

    corners = data.get("corners")
    parsed: list[tuple[float, float, float]] = []
    if not isinstance(corners, list):
        problems.append("'corners' debe ser una lista de esquinas [x, y, radio]")
    else:
        for i, corner in enumerate(corners, start=1):
            if not (isinstance(corner, list) and len(corner) == 3 and all(map(_number, corner))):
                problems.append(f"esquina {i}: debe ser [x, y, radio] con tres números")
            else:
                parsed.append((float(corner[0]), float(corner[1]), float(corner[2])))
    crossings = _parse_crossings(data.get("crossings", []), problems)
    start = None
    if "start" in data:
        raw = data["start"]
        if isinstance(raw, list) and len(raw) == 2 and all(map(_number, raw)):
            start = (float(raw[0]), float(raw[1]))
        else:
            problems.append("'start' debe ser [x, y] con dos números (metros)")
    bridge = None
    if "bridge" in data:
        if version == FORMAT_VERSION:
            problems.append(
                f"el campo 'bridge' solo existe en el formato {CROSSINGS_FORMAT_VERSION}, el de "
                "los circuitos con cruces"
            )
        else:
            bridge = _parse_bridge(data["bridge"], len(crossings), problems)
    if problems:
        raise TrackFileError([_capital(problem) for problem in problems])
    return TrackSpec(
        str(name).strip(), float(width), tuple(parsed), int(seed), crossings, start, bridge
    )


def _parse_bridge(raw: Any, crossings: int, problems: list[str]) -> BridgeSpec | None:
    """The ``bridge`` object: structure, types, ranges and the crossing it refers to."""
    if not isinstance(raw, dict):
        problems.append("'bridge' debe ser un objeto { \"crossing\": N, ... }")
        return None
    unknown = sorted(raw.keys() - BRIDGE_FIELDS)
    if unknown:
        problems.append(f"'bridge': campos desconocidos: {', '.join(map(repr, unknown))}")
    before = len(problems)
    index = raw.get("crossing")
    if "crossing" not in raw:
        problems.append("'bridge' necesita 'crossing': el índice del cruce que es un puente")
    elif not isinstance(index, int) or isinstance(index, bool) or index < 0:
        problems.append("'bridge.crossing' debe ser un entero desde 0 (índice en 'crossings')")
    elif not crossings:
        problems.append("'bridge' necesita 'crossings': no hay ningún cruce que sea un puente")
    elif index >= crossings:
        problems.append(
            f"'bridge.crossing' es {index} pero 'crossings' solo declara {crossings} cruce(s) "
            f"(índices de 0 a {crossings - 1})"
        )
    over = raw.get("over", DEFAULT_OVER)
    if over not in OVER_CHOICES:
        problems.append('\'bridge.over\' debe ser "first" o "second" (la rama que va por encima)')
    values: dict[str, float] = {}
    for key, default, (low, high), what in (
        ("deck_height", DEFAULT_DECK_HEIGHT, DECK_HEIGHT_RANGE, "la altura del tablero"),
        ("ramp", DEFAULT_RAMP, RAMP_RANGE, "la longitud de cada rampa"),
    ):
        value = raw.get(key, default)
        if not _number(value):
            problems.append(f"'bridge.{key}' debe ser un número (metros)")
        elif not low <= value <= high:
            problems.append(
                f"'bridge.{key}' = {value:g} fuera de rango: {what} va de {low:g} a {high:g} m"
            )
        else:
            values[key] = float(value)
    if len(problems) > before:
        return None
    return BridgeSpec(index, over, values["deck_height"], values["ramp"])


def _parse_crossings(raw: Any, problems: list[str]) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw, list):
        problems.append("'crossings' debe ser una lista de puntos [x, y]")
        return ()
    if len(raw) > MAX_CROSSINGS:
        problems.append(f"'crossings' admite como máximo {MAX_CROSSINGS} cruces")
    parsed = []
    for i, point in enumerate(raw[:MAX_CROSSINGS], start=1):
        if not (isinstance(point, list) and len(point) == 2 and all(map(_number, point))):
            problems.append(f"cruce {i}: debe ser [x, y] con dos números")
        else:
            parsed.append((float(point[0]), float(point[1])))
    return tuple(parsed)


def spec_to_dict(spec: TrackSpec) -> dict[str, Any]:
    data: dict[str, Any] = {
        "format": CROSSINGS_FORMAT_VERSION if spec.crossings else FORMAT_VERSION,
        "name": spec.name,
        "width": spec.width,
        "decoration_seed": spec.decoration_seed,
        "corners": [list(c) for c in spec.corners],
    }
    if spec.crossings:
        data["crossings"] = [list(c) for c in spec.crossings]
    if spec.start is not None:
        data["start"] = list(spec.start)
    if spec.bridge is not None and spec.crossings:
        data["bridge"] = {
            "crossing": spec.bridge.crossing,
            "over": spec.bridge.over,
            "deck_height": spec.bridge.deck_height,
            "ramp": spec.bridge.ramp,
        }
    return data


def _plain(value: float) -> float | int:
    return int(value) if float(value).is_integer() and abs(value) < 1e15 else float(value)


def spec_to_json(spec: TrackSpec) -> str:
    """Readable JSON text: one corner per line, ending in a newline."""
    corners = ",\n".join(
        "    [" + ", ".join(json.dumps(_plain(v)) for v in corner) + "]" for corner in spec.corners
    )
    crossings = ""
    if spec.crossings:
        lines = ",\n".join(
            "    [" + ", ".join(json.dumps(_plain(v)) for v in point) + "]"
            for point in spec.crossings
        )
        crossings = f',\n  "crossings": [\n{lines}\n  ]'
        if spec.start is not None:
            start = ", ".join(json.dumps(_plain(v)) for v in spec.start)
            crossings += f',\n  "start": [{start}]'
        if spec.bridge is not None:
            b = spec.bridge
            crossings += (
                f',\n  "bridge": {{"crossing": {b.crossing}, "over": {json.dumps(b.over)}, '
                f'"deck_height": {json.dumps(_plain(b.deck_height))}, '
                f'"ramp": {json.dumps(_plain(b.ramp))}}}'
            )
    version = CROSSINGS_FORMAT_VERSION if spec.crossings else FORMAT_VERSION
    return (
        "{\n"
        f'  "format": {version},\n'
        f'  "name": {json.dumps(spec.name, ensure_ascii=False)},\n'
        f'  "width": {json.dumps(_plain(spec.width))},\n'
        f'  "decoration_seed": {spec.decoration_seed},\n'
        '  "corners": [\n'
        f"{corners}\n"
        f"  ]{crossings}\n"
        "}\n"
    )


def save_spec(path: Path | str, spec: TrackSpec) -> None:
    """Atomically write a spec as UTF-8 with LF line endings. Does not validate."""
    write_text_atomic(Path(path), spec_to_json(spec))


def _reject_constant(name: str) -> Any:
    raise ValueError(f"valor no válido {name}")


def load_spec(path: Path | str) -> TrackSpec:
    """Read a track file. Raises ``TrackFileError`` with a clear message if it is missing,
    too large, not UTF-8, not JSON (corrupt or truncated) or structurally wrong."""
    path = Path(path)
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise TrackFileError(f"{path}: el fichero es demasiado grande")
        # utf-8-sig: PowerShell 5.1 writes a BOM; files are always written without one
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise TrackFileError(f"{path}: no existe el fichero") from None
    except UnicodeDecodeError:
        raise TrackFileError(f"{path}: no está en UTF-8") from None
    except OSError as error:
        raise TrackFileError(f"{path}: no se puede leer ({error.strerror or error})") from None
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except RecursionError:
        raise TrackFileError(f"{path}: JSON demasiado anidado") from None
    except ValueError as error:
        raise TrackFileError(f"{path}: JSON no válido o incompleto ({error})") from None
    try:
        return spec_from_dict(data)
    except TrackFileError as error:
        raise TrackFileError([f"{path}: {p}" for p in error.problems]) from None


# -- export ----------------------------------------------------------------------------


def spec_from_seed(seed: int, params: TrackParams | None = None) -> TrackSpec:
    """The corner design behind ``generate_track(seed, params)``, as an editable spec.

    It replays the generator's random draws up to the accepted attempt and applies the
    same scaling, rotation and driving direction to the corners. Rebuilding the spec
    gives a centerline that follows the generated one (corners are rounded to 1 mm and
    the start line may sit elsewhere), but it is not bit-identical: the reserved tracks
    themselves never go through this path.
    """
    if seed < 0:
        raise ValueError("la semilla no puede ser negativa")
    params = params or TrackParams()
    rng = np.random.default_rng(seed)
    for _ in range(MAX_ATTEMPTS):
        verts, radii = random_layout(rng, params)
        rotation = rng.uniform(0.0, 2 * np.pi)
        clockwise = bool(rng.integers(2))
        path, used = filleted_polygon(verts, radii)
        if np.min(used) < params.min_radius:
            continue
        if (
            finish_centerline(
                path, params.width, params.min_radius, params.clearance, params.length
            )
            is None
        ):
            continue
        scale = params.length / closed_length(path)
        c, s = math.cos(rotation), math.sin(rotation)
        corners = np.column_stack([verts * scale @ np.array([[c, s], [-s, c]]), radii * scale])
        if clockwise:
            corners = corners[::-1]
        rounded = tuple((float(x), float(y), float(r)) for x, y, r in np.round(corners, 3))
        return TrackSpec(f"Semilla {seed}", params.width, rounded, seed % (MAX_DECORATION_SEED + 1))
    raise RuntimeError(f"could not generate a valid track for seed {seed}")


def spec_from_showcase(key: str) -> TrackSpec:
    """The hand-made showcase design ``key`` (``harbor``, ``canyon``, ``plateau``)."""
    design = SHOWCASE[key]
    return TrackSpec(design.name, design.width, design.corners)


# -- validation ------------------------------------------------------------------------


def _crossing(points: np.ndarray, stride: int = 1) -> tuple[int, int] | None:
    """First pair of non-adjacent segments of a closed polyline that properly cross."""
    pts = points[::stride]
    a, b = pts, np.roll(pts, -1, axis=0)

    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )

    a0, a1 = a[:, None, :], b[:, None, :]
    b0, b1 = a[None, :, :], b[None, :, :]
    cross = (orient(a0, a1, b0) * orient(a0, a1, b1) < -_EPS) & (
        orient(b0, b1, a0) * orient(b0, b1, a1) < -_EPS
    )
    n = len(pts)
    idx = np.arange(n)
    sep = np.abs(idx[:, None] - idx[None, :])
    cross &= np.minimum(sep, n - sep) > 1
    found = np.argwhere(np.triu(cross))
    return (int(found[0, 0]), int(found[0, 1])) if len(found) else None


def _capital(text: str) -> str:
    """A message starts with a capital letter (one that starts with a quoted field name stays)."""
    return text[:1].upper() + text[1:] if text[:1].isalpha() else text


def _xy(x: float, y: float) -> str:
    """A point in a message: whole metres and no negative zero, ``(95, -70)``."""
    return f"({round(x):d}, {round(y):d})"


def _num(value: float, digits: int | None = None) -> str:
    """A figure of a message with the Spanish decimal comma: ``12.5`` -> ``12,5``."""
    shown = f"{value:g}" if digits is None else f"{value:.{digits}f}"
    return shown.replace(".", ",")


def _closest_parts(
    points: np.ndarray, width: float, crossings: Sequence[Crossing] = ()
) -> tuple[float, Point, Point] | None:
    """The two samples of non-adjacent sections that come closest to each other, with the
    grass gap between the roads (m): the pairs ``has_clearance`` compares (or, with
    ``crossings``, ``has_clearance_with_crossings``). None if no pair is compared."""
    sub = points[::2]
    spacing = closed_length(points) / len(sub)
    idx = np.arange(len(sub))
    sep = np.abs(idx[:, None] - idx[None, :])
    arc = np.minimum(sep, len(sub) - sep) * spacing
    required = width + CLEARANCE
    far = arc > (math.pi / 2) * required
    for c in crossings:
        inside = np.hypot(sub[:, 0] - c.x, sub[:, 1] - c.y) <= crossing_zone(width, CLEARANCE)
        far &= ~(inside[:, None] & inside[None, :])
    if not far.any():
        return None
    d2 = np.sum(sub**2, axis=1)[:, None] + np.sum(sub**2, axis=1)[None, :] - 2.0 * sub @ sub.T
    d2 = np.where(far, d2, np.inf)
    i, j = np.unravel_index(int(np.argmin(d2)), d2.shape)
    gap = float(math.sqrt(max(float(d2[i, j]), 0.0)) - width)
    return gap, (float(sub[i, 0]), float(sub[i, 1])), (float(sub[j, 0]), float(sub[j, 1]))


def narrowest_gap(points: np.ndarray, width: float, crossings: Sequence[Crossing] = ()) -> float:
    """Smallest grass gap (m) between parts of the track that ``has_clearance`` compares
    (or, with ``crossings``, ``has_clearance_with_crossings``).

    Informative only: whether a track is valid is decided by the clearance check itself.
    """
    closest = _closest_parts(points, width, crossings)
    return math.inf if closest is None else closest[0]


def _check_parameters(spec: TrackSpec) -> list[Problem]:
    problems = []
    if not MIN_WIDTH <= spec.width <= MAX_WIDTH:
        problems.append(
            Problem(
                "width_range",
                f"Anchura {_num(spec.width)} m: entre {_num(MIN_WIDTH)} y {_num(MAX_WIDTH)} m",
                data={"width": spec.width, "min": MIN_WIDTH, "max": MAX_WIDTH},
            )
        )
    count = len(spec.corners)
    if not MIN_CORNERS <= count <= MAX_CORNERS:
        problems.append(
            Problem(
                "corner_count",
                f"Esquinas: entre {MIN_CORNERS} y {MAX_CORNERS}",
                data={"count": count, "min": MIN_CORNERS, "max": MAX_CORNERS},
            )
        )
    for i, (x, y, radius) in enumerate(spec.corners):
        here = {"corners": (i,), "points": ((x, y),)}
        if abs(x) > MAX_COORDINATE or abs(y) > MAX_COORDINATE:
            problems.append(
                Problem(
                    "corner_position",
                    f"Esquina {i + 1}: fuera del límite de ±{_num(MAX_COORDINATE)} m",
                    data={"limit": MAX_COORDINATE},
                    **here,
                )
            )
        if radius < MIN_RADIUS:
            problems.append(
                Problem(
                    "corner_radius_min",
                    f"Esquina {i + 1}: radio {_num(radius)} m, mínimo {_num(MIN_RADIUS)} m",
                    data={"radius": radius, "min": MIN_RADIUS},
                    **here,
                )
            )
        elif radius > MAX_RADIUS:
            problems.append(
                Problem(
                    "corner_radius_max",
                    f"Esquina {i + 1}: radio {_num(radius)} m, máximo {_num(MAX_RADIUS)} m",
                    data={"radius": radius, "max": MAX_RADIUS},
                    **here,
                )
            )
    return problems


def _segment_intersection(a: Point, b: Point, c: Point, d: Point) -> Point:
    """Where segment ab meets cd (the mean of the four ends if they are parallel)."""
    r = (b[0] - a[0], b[1] - a[1])
    s = (d[0] - c[0], d[1] - c[1])
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) > 1e-12:
        t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / denom
        return a[0] + t * r[0], a[1] + t * r[1]
    return (a[0] + b[0] + c[0] + d[0]) / 4, (a[1] + b[1] + c[1] + d[1]) / 4


def _check_polygon(corners: np.ndarray, allow_crossings: bool = False) -> list[Problem]:
    """Edge lengths and crossings of the corner polygon, before any rounding.

    With ``allow_crossings`` (a format 2 file) the polygon may cross itself: whether each
    crossing is declared and clean is decided later, on the finished centerline."""
    problems = []
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    n = len(corners)
    for i in np.flatnonzero(lengths < MIN_EDGE).tolist():
        j = (i + 1) % n
        problems.append(
            Problem(
                "edge_short",
                f"Esquinas {i + 1} y {j + 1} a {_num(float(lengths[i]), 1)} m: "
                f"mínimo {_num(MIN_EDGE)} m",
                corners=(i, j),
                edges=((i, j),),
                points=tuple((float(corners[k, 0]), float(corners[k, 1])) for k in (i, j)),
                data={"distance": float(lengths[i]), "min": MIN_EDGE},
            )
        )
    if problems or allow_crossings:
        return problems
    pair = _crossing(corners)
    if pair is not None:
        a, c = pair
        b, d = (a + 1) % n, (c + 1) % n
        where = _segment_intersection(*(tuple(map(float, corners[k])) for k in (a, b, c, d)))
        problems.append(
            Problem(
                "polygon_cross",
                f"El tramo {a + 1}-{b + 1} corta el tramo {c + 1}-{d + 1}",
                corners=(a, b, c, d),
                edges=((a, b), (c, d)),
                points=(where,),
            )
        )
    return problems


def _build_points(spec: TrackSpec) -> tuple[np.ndarray | None, list[Problem]]:
    """Centerline of a spec through the generator's own functions, plus the problems found
    while rounding the corners.

    The final curvature and clearance checks are left out here (``finish_centerline`` is
    called with neutral limits) so each can be reported on its own afterwards. A spec with
    crossings goes through ``finish_crossing_centerline`` instead, which keeps the start
    line away from them.
    """
    corners = np.array(spec.corners, dtype=np.float64)
    path, used = filleted_polygon(corners[:, :2], corners[:, 2])
    # As in the generator, a radius is an upper bound: when the neighbouring arcs would
    # use more than 90 % of an edge it shrinks, and only a result below the minimum
    # radius is rejected.
    problems = []
    for i, (want, got) in enumerate(zip(corners[:, 2], used, strict=True)):
        if got < MIN_RADIUS - 1e-6:
            problems.append(
                Problem(
                    "corner_radius_fit",
                    f"Esquina {i + 1}: el radio {_num(float(want))} m no cabe, "
                    f"queda en {_num(float(got), 1)} m",
                    corners=(i,),
                    points=((float(corners[i, 0]), float(corners[i, 1])),),
                    data={"radius": float(want), "fits": float(got), "min": MIN_RADIUS},
                )
            )
    if problems:
        return None, problems
    # finish_centerline keeps the length of the path, so a wrong length is known here;
    # the checks that follow cost O(samples^2) and must never see an enormous track.
    length = closed_length(path)
    if not MIN_LENGTH <= length <= MAX_LENGTH:
        return None, [_length_problem(length)]
    if spec.crossings:
        points = finish_crossing_centerline(path, spec.width, CLEARANCE, start=spec.start)
        if spec.start is not None:
            problems = _check_start(points, spec.start)
            if problems:
                return None, problems
        return points, []
    return finish_centerline(path, spec.width, 0.0, -spec.width), []


def _check_start(points: np.ndarray, start: tuple[float, float]) -> list[Problem]:
    """A declared start must be on the centerline, on a straight stretch (sample 0 is it)."""
    offset = math.hypot(points[0, 0] - start[0], points[0, 1] - start[1])
    if offset > START_SNAP:
        away = f"{_num(offset, 1)} m" if offset < 10_000 else "más de 10000 m"
        return [
            Problem(
                "start_off_track",
                f"La salida está a {away} del circuito (máximo {_num(START_SNAP)} m)",
                points=(start,),
                data={"distance": offset, "max": START_SNAP},
            )
        ]
    reach = round(START_HALF_WINDOW * len(points) / closed_length(points))
    window = np.arange(-reach, reach + 1) % len(points)
    if float(np.max(np.abs(curvature(points))[window])) > START_MAX_CURVATURE:
        return [
            Problem(
                "start_in_curve",
                f"La salida está en una curva: hacen falta {_num(2 * START_HALF_WINDOW)} m rectos",
                points=(start,),
                data={"straight": 2 * START_HALF_WINDOW},
            )
        ]
    return []


def _length_problem(length: float) -> Problem:
    return Problem(
        "length_range",
        f"Longitud {_num(length, 0)} m: entre {_num(MIN_LENGTH)} y {_num(MAX_LENGTH)} m",
        data={"length": length, "min": MIN_LENGTH, "max": MAX_LENGTH},
    )


def _check_crossings(
    points: np.ndarray, width: float, declared: Sequence[tuple[float, float]]
) -> tuple[list[Problem], list[Crossing]]:
    """The centerline may cross itself only where declared, and only as a clean X."""
    found = find_crossings(points)
    problems = []
    zone = crossing_zone(width, CLEARANCE)
    claimed: dict[int, int] = {}
    for k, (dx, dy) in enumerate(declared, start=1):
        dist = [math.hypot(c.x - dx, c.y - dy) for c in found]
        best = int(np.argmin(dist)) if dist else -1
        if best < 0 or dist[best] > CROSSING_MATCH:
            problems.append(
                Problem(
                    "crossing_missing",
                    f"El cruce {k} no existe: no hay corte a {_num(CROSSING_MATCH)} m de "
                    f"{_xy(dx, dy)}",
                    points=((dx, dy),),
                    crossing=k - 1,
                    data={"match": CROSSING_MATCH},
                )
            )
        elif best in claimed:
            problems.append(
                Problem(
                    "crossing_duplicate",
                    f"Los cruces {claimed[best]} y {k} son el mismo",
                    points=((dx, dy),),
                    crossing=k - 1,
                )
            )
        else:
            claimed[best] = k
    bend = np.abs(curvature(points))
    for n, c in enumerate(found):
        where = _xy(c.x, c.y)
        here = {"points": ((c.x, c.y),), "crossing": claimed[n] - 1 if n in claimed else None}
        if n not in claimed:
            problems.append(
                Problem("crossing_undeclared", f"Cruce en {where} sin declarar", **here)
            )
            continue
        if c.angle < CROSSING_MIN_ANGLE:
            problems.append(
                Problem(
                    "crossing_oblique",
                    f"Cruce en {where} muy oblicuo: {_num(math.degrees(c.angle), 0)}°, "
                    f"mínimo {_num(math.degrees(CROSSING_MIN_ANGLE), 0)}°",
                    data={
                        "angle": math.degrees(c.angle),
                        "min": math.degrees(CROSSING_MIN_ANGLE),
                    },
                    **here,
                )
            )
        near = np.hypot(points[:, 0] - c.x, points[:, 1] - c.y) <= zone
        if float(np.max(bend[near])) > CROSSING_MAX_CURVATURE:
            problems.append(
                Problem(
                    "crossing_curve",
                    f"Cruce en {where} muy cerca de una curva: hacen falta {_num(zone)} m rectos",
                    data={"straight": zone},
                    **here,
                )
            )
        if math.hypot(c.x - points[0, 0], c.y - points[0, 1]) < zone + CROSSING_START_MARGIN:
            problems.append(
                Problem("crossing_start", f"Cruce en {where} muy cerca de la meta", **here)
            )
    return problems, found


def match_declared(found: Sequence[Crossing], declared: Sequence[tuple[float, float]]) -> list[int]:
    """For each declared crossing, the index in ``found`` of the real crossing it names
    (the nearest one within ``CROSSING_MATCH`` metres), or -1 if there is none."""
    matches = []
    for dx, dy in declared:
        dist = [math.hypot(c.x - dx, c.y - dy) for c in found]
        best = int(np.argmin(dist)) if dist else -1
        matches.append(best if best >= 0 and dist[best] <= CROSSING_MATCH else -1)
    return matches


def _check_bridge(
    points: np.ndarray,
    width: float,
    found: Sequence[Crossing],
    declared: Sequence[tuple[float, float]],
    bridge: BridgeSpec,
) -> list[Problem]:
    """The bridge must fit: its crossing exists, the ramp stays clear of the start line, the
    deck is straight, the track is long enough and nothing else touches the ramps."""
    if not 0 <= bridge.crossing < len(declared):
        return [
            Problem(
                "bridge_crossing",
                f"El puente usa el cruce {bridge.crossing + 1}, que no existe",
                data={"crossing": bridge.crossing, "crossings": len(declared)},
            )
        ]
    k = match_declared(found, declared)[bridge.crossing]
    if k < 0:
        return []  # the declared crossing does not exist: already reported
    crossing = found[k]
    where = _xy(crossing.x, crossing.y)
    here = {"points": ((crossing.x, crossing.y),), "crossing": bridge.crossing}
    seg = np.roll(points, -1, axis=0) - points
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    length = float(seg_len.sum())
    arc = np.concatenate([[0.0], np.cumsum(seg_len)[:-1]])
    s_over = crossing.s_a if bridge.over == "first" else crossing.s_b
    s_under = crossing.s_b if bridge.over == "first" else crossing.s_a

    def wrap(value):
        return (value + length / 2) % length - length / 2

    problems = []
    reach = bridge_reach(width, crossing.angle, bridge)
    deck_half = deck_half_length(width, crossing.angle)
    if abs(float(wrap(0.0 - s_over))) <= reach + START_CLEARANCE:
        problems.append(
            Problem(
                "bridge_ramp_start",
                f"La rampa del puente en {where} llega a la meta: hacen falta "
                f"{_num(reach + START_CLEARANCE, 0)} m libres desde el cruce",
                data={"clear": reach + START_CLEARANCE},
                **here,
            )
        )
    deck = np.abs(wrap(arc - s_over)) <= deck_half
    if float(np.max(np.abs(curvature(points))[deck])) > CROSSING_MAX_CURVATURE:
        problems.append(
            Problem(
                "bridge_deck_bend",
                f"El tablero del puente en {where} no es recto: hacen falta "
                f"{_num(2 * deck_half, 0)} m rectos",
                data={"straight": 2 * deck_half},
                **here,
            )
        )
    if length < MIN_LENGTH_RATIO * 2.0 * reach:
        problems.append(
            Problem(
                "bridge_too_short",
                f"El puente en {where} mide {_num(2 * reach, 0)} m con las rampas: el circuito "
                f"({_num(length, 0)} m) debe ser al menos {_num(MIN_LENGTH_RATIO)} veces más largo",
                data={"bridge": 2 * reach, "length": length, "ratio": MIN_LENGTH_RATIO},
                **here,
            )
        )
    if abs(float(wrap(s_over - s_under))) <= 2.0 * (reach + width):
        problems.append(
            Problem(
                "bridge_branches_close",
                f"Las dos ramas del puente en {where} están muy juntas",
                **here,
            )
        )
    # No other part of the road may run through the ground under the ramps.
    tunnel = tunnel_half_length(width, crossing.angle) + 2.0
    others = (np.abs(wrap(arc - s_over)) > reach + width) & (np.abs(wrap(arc - s_under)) > tunnel)
    ramp = points[np.abs(wrap(arc - s_over)) <= reach]
    if others.any() and len(ramp):
        d2 = ((points[others, None, :] - ramp[None, :, :]) ** 2).sum(axis=2).min(axis=1)
        if float(d2.min()) < (width / 2 + 1.0 + 1.0) ** 2:
            problems.append(
                Problem(
                    "bridge_ramp_blocked",
                    f"Otra parte del circuito pasa por la rampa del puente en {where}",
                    **here,
                )
            )
    return problems


def check_curve(points: np.ndarray) -> tuple[float, Problem | None]:
    """The tightest radius of a centerline (m) and the problem if it is below the minimum
    (placed at the tightest point). The cheap part of ``check_centerline``."""
    bend = np.abs(curvature(points))
    kappa = float(np.max(bend))
    min_radius = 1.0 / kappa if kappa > 0 else math.inf
    if kappa * MIN_RADIUS <= 1.0:
        return min_radius, None
    i = int(np.argmax(bend))
    return min_radius, Problem(
        "tight_curve",
        f"Curva muy cerrada: radio {_num(min_radius, 1)} m, mínimo {_num(MIN_RADIUS)} m",
        points=((float(points[i, 0]), float(points[i, 1])),),
        data={"radius": min_radius, "min": MIN_RADIUS},
    )


def check_centerline(
    points: np.ndarray,
    width: float,
    declared: Sequence[tuple[float, float]] = (),
    bridge: BridgeSpec | None = None,
) -> TrackReport:
    """The checks on a finished centerline: length, tightest curve, self-crossing and
    clearance between non-adjacent sections. The same limits as the generator's, so it
    also accepts every generated and showcase track.

    With ``declared`` crossings (a format 2 file) the centerline may cross itself exactly
    there, see ``_check_crossings``; without them any self-crossing is an error. A
    ``bridge`` adds the checks of ``_check_bridge``."""
    problems: list[Problem] = []
    length = closed_length(points)
    min_radius, tight = check_curve(points)
    if not MIN_LENGTH <= length <= MAX_LENGTH:
        problems.append(_length_problem(length))
    if tight is not None:
        problems.append(tight)
    if not MIN_LENGTH <= length <= MAX_LENGTH:
        # The O(samples^2) checks below are skipped: the track may be enormous.
        return TrackReport(tuple(problems), length, min_radius)
    gap = None
    found: list[Crossing] = []
    if declared:
        crossing_problems, found = _check_crossings(points, width, declared)
        problems += crossing_problems
        closest = _closest_parts(points, width, found)
        gap = math.inf if closest is None else closest[0]
        if not has_clearance_with_crossings(points, width, CLEARANCE, found):
            where = closest[1:] if closest is not None else ()
            problems.append(
                Problem(
                    "clearance_crossings",
                    f"Dos tramos muy cerca fuera de los cruces: {_num(gap, 1)} m de hierba, "
                    f"mínimo {_num(CLEARANCE)} m",
                    points=where,
                    data={"gap": gap, "min": CLEARANCE},
                )
            )
        if bridge is not None:
            problems += _check_bridge(points, width, found, declared, bridge)
    elif (pair := _crossing(points, stride=2)) is not None:
        pts = points[::2]
        n = len(pts)
        a, b = pair
        where = _segment_intersection(
            *(tuple(map(float, pts[k % n])) for k in (a, a + 1, b, b + 1))
        )
        problems.append(
            Problem("self_crossing", "El circuito se cruza consigo mismo", points=(where,))
        )
    else:
        closest = _closest_parts(points, width)
        gap = math.inf if closest is None else closest[0]
        if not has_clearance(points, width, CLEARANCE):
            where = closest[1:] if closest is not None else ()
            problems.append(
                Problem(
                    "clearance",
                    f"Dos tramos muy cerca: {_num(gap, 1)} m de hierba, mínimo {_num(CLEARANCE)} m",
                    points=where,
                    data={"gap": gap, "min": CLEARANCE},
                )
            )
    return TrackReport(tuple(problems), length, min_radius, gap, len(found))


def _analyze(spec: TrackSpec) -> tuple[TrackReport, np.ndarray | None]:
    problems = _check_parameters(spec)
    if not MIN_CORNERS <= len(spec.corners) <= MAX_CORNERS or any(
        abs(v) > MAX_COORDINATE for c in spec.corners for v in c[:2]
    ):
        return TrackReport(tuple(problems)), None  # nothing sensible to draw
    problems += _check_polygon(
        np.array(spec.corners, dtype=np.float64)[:, :2], allow_crossings=bool(spec.crossings)
    )
    if problems:
        return TrackReport(tuple(problems)), None  # the track is not built from a bad design
    points, rounding = _build_points(spec)
    if points is None:
        return TrackReport(tuple(rounding)), None
    report = check_centerline(points, spec.width, spec.crossings, spec.bridge)
    return report, points if report.ok else None


def validate_spec(spec: TrackSpec) -> TrackReport:
    """Check a spec against everything the generator guarantees. Never raises for a bad
    design: the reasons come back in ``TrackReport.problems`` (Spanish, one per line)."""
    return _analyze(spec)[0]


def build_track(spec: TrackSpec) -> Track:
    """Validate ``spec`` and build its ``Track``. Raises ``TrackFileError`` if it is invalid."""
    report, points = _analyze(spec)
    if points is None:
        raise TrackFileError(list(report.problems))
    crossings = find_crossings(points) if spec.crossings else []
    track = Track(
        points,
        spec.width,
        name=spec.name,
        clearance=CLEARANCE,
        decoration_seed=spec.decoration_seed,
        crossings=crossings,
    )
    if spec.bridge is not None:
        which = match_declared(crossings, spec.crossings)[spec.bridge.crossing]
        track.levels = Levels(track, spec.bridge, crossings[which])
    return track


def load_track_file(path: Path | str) -> Track:
    """Read, validate and build a track file. The single entry point for loading custom
    tracks (evaluation, training configs, manual driving and the viewers).

    Raises ``TrackFileError`` (a ``ValueError``) with a readable message otherwise.
    """
    spec = load_spec(path)
    try:
        return build_track(spec)
    except TrackFileError as error:
        raise TrackFileError([f"{path}: {p}" for p in error.problems]) from None
