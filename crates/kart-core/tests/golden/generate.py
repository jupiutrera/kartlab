"""Reference data for the Rust core: what the Python simulation does, to the last digit.

``parity.rs`` and ``parity_files.rs`` replay every case and compare. Run it again only if the
Python simulation changes on purpose:
``uv run python crates/kart-core/tests/golden/generate.py [part ...]``.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

import kartlab.sim.track as track_module
from kartlab.env.kart_env import KartEnv
from kartlab.sim import trackedit
from kartlab.sim.autopilot import Autopilot
from kartlab.sim.contact import Body, PairState, resolve
from kartlab.sim.drift import DriftState
from kartlab.sim.kart import KartParams, KartState, step_kart
from kartlab.sim.race import Racer
from kartlab.sim.showcase import SHOWCASE, showcase_track
from kartlab.sim.track import Track, TrackParams, generate_track
from kartlab.sim.trackfile import (
    TrackFileError,
    build_track,
    load_spec,
    load_track_file,
    spec_from_dict,
    spec_from_seed,
    spec_to_dict,
    spec_to_json,
)
from kartlab.sim.trackissues import analyze
from kartlab.sim.tracksets import EVAL_SEEDS, eval_track

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
TRACKS = ROOT / "tracks"


def kart_row(kart: KartState) -> list[float]:
    return [kart.x, kart.y, kart.heading, kart.vx, kart.vy, kart.steer]


def controls(rng: np.random.Generator, steps: int) -> list[tuple[float, float]]:
    """Commands held for a while, some of them beyond the limits, with releases in between."""
    out: list[tuple[float, float]] = []
    while len(out) < steps:
        steer = float(rng.uniform(-1.3, 1.3)) if rng.random() < 0.7 else 0.0
        throttle = float(rng.choice([1.0, 1.0, 1.0, 0.4, 0.0, -0.5, -1.0, 1.4]))
        out += [(steer, throttle)] * int(rng.integers(5, 60))
    return out[:steps]


def kart_cases() -> list[dict]:
    cases = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        kart = KartState(float(rng.uniform(-50, 50)), float(rng.uniform(-50, 50)), 3.0, 4.0, -2.0)
        drift = DriftState() if seed >= 3 else None
        case = {"start": kart_row(kart), "drift": drift is not None, "steps": [], "rows": []}
        for k, (steer, throttle) in enumerate(controls(rng, 900)):
            grass = seed % 3 != 0 and (k // 150) % 3 == 2
            hold = drift is not None and (k // 70) % 2 == 1
            if drift is not None:
                drift.hold = hold
            step_kart(kart, steer, throttle, grass, KartParams(), drift=drift)
            case["steps"].append([steer, throttle, int(grass), int(hold)])
            if k % 15 == 14:
                extra = [drift.time, drift.push_left, drift.push_id] if drift else [0.0, 0.0, 0]
                case["rows"].append(kart_row(kart) + extra)
        cases.append(case)
    return cases


def track_cases() -> list[dict]:
    """Every 40th sample: the Rust track must have the same samples, whatever its first one."""

    def case(track: Track, **key) -> dict:
        return {
            **key,
            "count": len(track),
            "length": track.length,
            "points": track.points[::40].tolist(),
        }

    cases = [case(showcase_track(key), showcase=key) for key in SHOWCASE]
    cases += [case(eval_track(i), eval=i) for i in range(len(EVAL_SEEDS))]
    for seed in range(12):
        params = TrackParams(length=600.0 + 60 * seed, width=10.0 + seed / 3, curviness=seed / 11)
        track = generate_track(seed, params)
        knobs = [params.length, params.width, params.curviness]
        cases.append(case(track, seed=seed, params=knobs))
    return cases


def full_track(track: Track) -> dict:
    """A track as this platform builds it, first sample included."""
    data = {
        "points": track.points.tolist(),
        "width": track.width,
        "clearance": track.clearance,
        "crossings": [
            [c.x, c.y, c.index_a, c.index_b, c.s_a, c.s_b, c.angle] for c in track.crossings
        ],
        "bridge": None,
    }
    if track.levels is not None:
        b = track.levels.bridge
        data["bridge"] = [b.crossing, b.over, b.deck_height, b.ramp]
    return data


def drive_case(track: Track, seed: int, steps: int, wild_every: float) -> dict:
    """The autopilot with bursts of random steering, so it also leaves the road and hits walls."""
    rng = np.random.default_rng(seed)
    racer, pilot = Racer(track), Autopilot(track)
    racer.reset(float(rng.uniform(0, track.length)), 1.0, 0.1, 6.0)
    start = [*kart_row(racer.kart), racer.position.s]
    commands, rows = [], []
    burst = 0
    for k in range(steps):
        steer, throttle = pilot.act(racer)
        if burst == 0 and rng.random() < 1 / wild_every:
            burst, wild = int(rng.integers(20, 70)), float(rng.uniform(-1, 1))
        if burst:
            burst -= 1
            steer = wild
        steer, throttle = round(steer, 5), round(throttle, 5)  # shorter files
        delta = racer.step(steer, throttle)
        commands.append([steer, throttle])
        if k % 20 == 19 or k == steps - 1:
            p = racer.position
            rows.append(
                kart_row(racer.kart)
                + [p.index, p.s, p.lateral, delta, racer.progress.distance, racer.laps]
                + [int(racer.on_grass), racer.level_z, int(racer.wall_hit)]
            )
    return {
        "track": full_track(track),
        "plan": pilot.plan[::25],
        "start": start,
        "commands": commands,
        "rows": rows,
        "lap_times": racer.lap_times,
    }


def env_case(track: Track, seed: int, steps: int, noise: float, **config) -> dict:
    env = KartEnv(**config)
    rng = np.random.default_rng(seed + 100)
    observations = [env.reset(seed=seed, options={"track": track})[0].tolist()]
    pilot = Autopilot(track)
    actions, results = [], []
    for _ in range(steps):
        steer, throttle = pilot.act(env.racer)
        off = rng.normal(0.0, noise, 2)
        action = np.array([steer + off[0], throttle + off[1]], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append(action.tolist())
        results.append([reward, int(terminated), int(truncated), info["laps"], info["progress"]])
        if terminated or truncated:
            obs, _ = env.reset(options={"track": track})
        observations.append(obs.tolist())
    return {
        "track": full_track(track),
        "seed": seed,
        "config": config,
        "actions": actions,
        "results": results,
        "observations": observations,
    }


def contact_cases() -> list[dict]:
    rng = np.random.default_rng(5)
    cases = []
    for _ in range(300):
        human, ai = (
            KartState(*rng.uniform(-1.2, 1.2, 2), rng.uniform(-3, 3), *rng.uniform(-12, 12, 2))
            for _ in range(2)
        )
        state = PairState(used=float(rng.uniform(0, 1.4)), quiet=float(rng.uniform(0, 0.6)))
        before = [state.used, state.quiet]
        levels = [0.0, float(rng.choice([0.0, 0.0, 0.0, 3.5]))]
        found = resolve(Body(human, levels[0]), Body(ai, levels[1]), state, 10.0)
        cases.append(
            {
                "human": kart_row(human),
                "ai": kart_row(ai),
                "state": before,
                "levels": levels,
                "after": [state.used, state.quiet],
                "contact": None
                if found is None
                else [
                    *found.push_human,
                    *found.push_ai,
                    *found.dv_human,
                    *found.dv_ai,
                    found.depth,
                ],
            }
        )
    return cases


def finite(value: float | None) -> float | None:
    return value if value is not None and np.isfinite(value) else None


def tied_straightest_index(kappa: np.ndarray, spacing: float) -> int:
    """The start line rule of the Rust version.

    Many stretches of a long straight are equally straight, and in Python rounding noise picks
    one. The Rust version takes the middle of the longest run of ties. With the same rule here,
    both versions can be compared sample by sample.
    """
    n = len(kappa)
    window = max(1, round(track_module.START_STRAIGHT / spacing))
    bend = np.abs(kappa)
    sums = np.array([bend[(np.arange(window) + i - window // 2) % n].sum() for i in range(n)])
    tied = sums <= sums.min() + 1e-6
    if tied.all():
        return 0
    origin = int(np.argmin(tied))
    best = best_len = run = 0
    for k in range(1, n + 1):
        run = run + 1 if tied[(origin + k) % n] else 0
        if run > best_len:
            best_len, best = run, (origin + k - (run - 1) // 2) % n
    return best


def crossed_designs(rng: np.random.Generator, tries: int, wanted: int) -> list[dict]:
    """Random designs that cut themselves, kept while they show a problem not seen enough."""
    seen: dict[str, int] = {}
    kept = []
    for _ in range(tries):
        n = int(rng.integers(4, 8))
        corners = rng.uniform(-260, 260, (n, 2)).round(1)
        cuts = []
        for i in range(n):
            for j in range(i + 2, min(n, i + n - 1)):
                a, b, c, d = (corners[k % n] for k in (i, i + 1, j, j + 1))
                r, s = b - a, d - c
                denom = r[0] * s[1] - r[1] * s[0]
                t = ((c - a)[0] * s[1] - (c - a)[1] * s[0]) / denom
                u = ((c - a)[0] * r[1] - (c - a)[1] * r[0]) / denom
                if 0 < t < 1 and 0 < u < 1:
                    cuts.append((a + t * r).round(1).tolist())
        if len(cuts) > 3:
            continue
        data = {
            "format": 2 if cuts else 1,
            "name": "Al azar",
            "width": float(rng.choice([8, 10, 12, 14])),
            "corners": [[*c, float(rng.choice([15, 25, 40, 60]))] for c in corners.tolist()],
        }
        if cuts:
            data["crossings"] = cuts
            data["bridge"] = {
                "crossing": int(rng.integers(len(cuts))),
                "over": str(rng.choice(["first", "second"])),
                "ramp": float(rng.choice([15, 25, 50])),
            }
            if rng.random() < 0.5:  # a start on the middle of a side
                k = int(rng.integers(n))
                middle = corners[k] + rng.uniform(0.3, 0.7) * (corners[(k + 1) % n] - corners[k])
                data["start"] = middle.round(1).tolist()
        codes = {issue.code for issue in analyze(spec_from_dict(data)).issues} or {"valid"}
        if any(seen.get(code, 0) < wanted for code in codes):
            kept.append(data)
            for code in codes:
                seen[code] = seen.get(code, 0) + 1
    return kept


def design_cases() -> list[dict]:
    """Designs, good and broken in every way: the verdict, the messages and the places."""
    rng = np.random.default_rng(21)
    base = {
        name: spec_to_dict(load_spec(TRACKS / f"{name}.json"))
        for name in ("ejemplo", "ocho", "ocho_puente")
    }
    designs = list(base.values())
    designs += [spec_to_dict(spec_from_seed(seed)) for seed in range(8)]
    for data in base.values():
        for size in (1.0, 4.0, 15.0, 40.0, 90.0):  # corners dragged around
            for _ in range(8):
                corners = np.array(data["corners"], dtype=float)
                which = rng.integers(len(corners), size=2)
                corners[which, :2] += rng.normal(0.0, size, (2, 2))
                designs.append({**data, "corners": np.round(corners, 1).tolist()})
        for width in (7.5, 8, 14, 16.25, 20, 21):
            designs.append({**data, "width": width})
        for scale in (0.3, 0.6, 2.5, 6.0, 40.0):
            corners = [[x * scale, y * scale, min(r * scale, 480)] for x, y, r in data["corners"]]
            designs.append({**data, "corners": corners})
        first, *rest = data["corners"]
        designs.append({**data, "corners": [[*first[:2], 9.5], *rest]})
        designs.append({**data, "corners": [[*first[:2], 501], *rest]})
        designs.append({**data, "corners": [first, [first[0] + 1.25, first[1], 20], *rest]})
        designs.append({**data, "corners": [first, rest[0]]})
        designs.append({**data, "corners": list(reversed(data["corners"]))})
        if "crossings" in data:
            x, y = data["crossings"][0]
            designs.append({**data, "crossings": [[x + 11.0, y]]})
            designs.append({**data, "crossings": [[x + 13.0, y - 0.4]]})
            designs.append({**data, "crossings": [[x, y], [x + 1, y]]})
            for start in ([0, 0], [x, y], [x + 60, y + 60], [1e6, 0]):
                designs.append({**data, "start": start})
            for bridge in (
                {"crossing": 0, "over": "first"},
                {"crossing": 0, "ramp": 50, "deck_height": 6},
                {"crossing": 0, "ramp": 15, "deck_height": 2.0},
            ):
                designs.append({**data, "bridge": bridge})
    plain = base["ejemplo"]
    for x, y in ((160, 235), (150, 200), (120, 150), (60, 100)):  # sections too close, cuts
        first, *rest = plain["corners"]
        designs.append({**plain, "corners": [[x, y, first[2]], *rest]})
    designs += crossed_designs(rng, 1500, 4)
    cases = []
    for data in designs:
        spec = spec_from_dict(data)
        found = analyze(spec)
        quick = analyze(spec, full=False)
        report = found.report
        case = {
            "json": spec_to_json(spec),
            "issues": [
                [i.code, i.message, i.corners, i.edges, i.points, i.crossing] for i in found.issues
            ],
            "quick": [issue.message for issue in quick.issues],
            "figures": [finite(v) for v in (report.length, report.min_radius, report.gap)],
            "crossings": report.crossings,
        }
        if found.ok:
            track = build_track(spec)
            case["count"] = len(track)
            case["points"] = track.points[::60].tolist()
            case["levels"] = None if track.levels is None else track.levels.height[::20].tolist()
        cases.append(case)
    valid = sum("count" in case for case in cases)
    codes = sorted({issue[0] for case in cases for issue in case["issues"]})
    print(f"designs: {len(cases)}, {valid} valid; problems seen: {', '.join(codes)}")
    return cases


def edit_cases() -> list[list]:
    """Crossing edits: the operation, its design, its argument and the resulting design."""
    rng = np.random.default_rng(5)
    specs = [load_spec(TRACKS / f"{name}.json") for name in ("ejemplo", "ocho", "ocho_puente")]
    specs += [spec_from_dict(data) for data in crossed_designs(rng, 250, 3)]
    cases = []

    def record(name: str, spec, argument, result):
        after = None if result is None else spec_to_json(result)
        cases.append([name, spec_to_json(spec), argument, after])
        return result

    for spec in specs:
        bare = replace(spec, crossings=(), start=None, bridge=None)
        record("declare", bare, None, trackedit.declare_crossing(bare))
        near = rng.uniform(-200, 200, 2).round(1).tolist()
        declared = record("declare", bare, near, trackedit.declare_crossing(bare, tuple(near)))
        for one in (spec, declared):
            if one is None or not one.crossings:
                continue
            record("declare", one, None, trackedit.declare_crossing(one))
            for k in range(len(one.crossings)):
                record("remove", one, k, trackedit.remove_crossing(one, k))
                record("toggle", one, k, trackedit.toggle_bridge(one, k))
                record("flip", one, k, trackedit.flip_over(one, k))
            for size in (0.05, 3.0, 30.0):  # a corner is dragged
                corners = [list(corner) for corner in one.corners]
                k = int(rng.integers(len(corners)))
                for axis in (0, 1):
                    corners[k][axis] = round(corners[k][axis] + float(rng.normal(0, size)), 2)
                moved = replace(one, corners=tuple(tuple(corner) for corner in corners))
                record("follow", moved, None, trackedit.follow_crossings(moved))
                record("follow", moved, spec_to_json(one), trackedit.follow_crossings(moved, one))
    changed = sum(case[3] is not None and case[3] != case[1] for case in cases)
    print(f"edits: {len(cases)}, {changed} change the design")
    return cases


def text_cases() -> list[list]:
    """Files with structural errors: the text and the messages."""
    good = spec_to_dict(load_spec(TRACKS / "ocho_puente.json"))
    plain = spec_to_dict(load_spec(TRACKS / "ejemplo.json"))
    broken = [5, [], {}, plain, good]
    broken += [{**plain, key: value} for key, value in (
        ("format", 3), ("format", 1.0), ("format", "1"), ("format", True), ("format", 2),
        ("name", ""), ("name", "  "), ("name", 7), ("name", "x" * 41), ("name", "a\nb"),
        ("name", "  Ñandú  "), ("width", "12"), ("width", None), ("width", True),
        ("decoration_seed", -1), ("decoration_seed", 1.5), ("decoration_seed", 2**31),
        ("decoration_seed", 2**31 - 1), ("corners", "nope"), ("corners", [[0, 0]]),
        ("corners", [[0, 0, "r"], [1, 2, 3], None]), ("crossings", [[1, 2]]), ("start", [1, 2]),
        ("bridge", {"crossing": 0}), ("zeta", 1),
    )]  # fmt: skip
    broken.append({**plain, "beta": 1, "alfa": 2, "width": "a"})
    broken += [{**good, key: value} for key, value in (
        ("format", 1), ("crossings", []), ("crossings", 4), ("crossings", [[1]]),
        ("crossings", [[0, 0]] * 5), ("crossings", [[1, "a"], [2, 3]]), ("start", 3),
        ("start", [1, 2, 3]), ("bridge", 1), ("bridge", {}), ("bridge", {"crossing": -1}),
        ("bridge", {"crossing": 1}), ("bridge", {"crossing": True}), ("bridge", {"crossing": 0.0}),
        ("bridge", {"crossing": 0, "over": "third"}), ("bridge", {"crossing": 0, "ramp": "x"}),
        ("bridge", {"crossing": 0, "ramp": 12.5, "deck_height": 7}),
        ("bridge", {"crossing": 0, "color": 1, "ramp": 51}),
    )]  # fmt: skip
    broken += [{k: v for k, v in good.items() if k != key} for key in good]
    cases = []
    for data in broken:
        try:
            problems = None
            spec_from_dict(data)
        except TrackFileError as error:
            problems = error.problems
        cases.append([json.dumps(data), problems])
    return cases


def write(name: str, data) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    text = json.dumps(data, separators=(",", ":"), default=float)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"{path.name}: {len(text) / 1024:.0f} KiB")


def drive_cases() -> list[dict]:
    harbor = showcase_track("harbor")
    flat = load_track_file(TRACKS / "ocho.json")
    bridge = load_track_file(TRACKS / "ocho_puente.json")
    drives = [
        (harbor, 1, 5000, 170),
        (eval_track(4), 2, 5000, 170),
        (flat, 3, 6000, 600),
        (flat, 4, 4000, 120),
        (bridge, 5, 6000, 400),
        (bridge, 6, 6000, 60),
        (bridge, 7, 6000, 60),
        (bridge, 8, 6000, 90),
    ]
    return [drive_case(*case) for case in drives]


def env_cases() -> list[dict]:
    return [
        env_case(showcase_track("harbor"), 11, 800, 0.2),  # a whole lap
        env_case(eval_track(7), 12, 500, 0.35, max_seconds=20.0),  # cut by the time limit
        env_case(eval_track(9), 14, 400, 3.0),  # off the track again and again
        env_case(eval_track(1), 15, 400, 1.0, stuck_progress=60.0),  # not fast enough
        env_case(
            eval_track(2), 13, 1000, 0.2, ray_count=7, ray_range=40.0, extra_observations=False,
            terminate_off_track=False, max_laps=1, action_repeat=3,
        ),
    ]  # fmt: skip


PARTS = {
    "kart": kart_cases,
    "tracks": track_cases,
    "contact": contact_cases,
    "drive": drive_cases,
    "env": env_cases,
    "designs": design_cases,
    "edits": edit_cases,
    "texts": text_cases,
}


def main() -> None:
    for name in sys.argv[1:] or PARTS:
        if name in ("designs", "edits"):
            rule = mock.patch.object(track_module, "_straightest_index", tied_straightest_index)
            with rule:
                write(name, PARTS[name]())
        else:
            write(name, PARTS[name]())


if __name__ == "__main__":
    main()
