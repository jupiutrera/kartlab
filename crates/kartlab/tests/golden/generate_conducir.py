# ruff: noqa: E402, E501, I001
"""Record what the Python driving and live screens show, for ``tests/conducir.rs``.

    uv run python crates/kartlab/tests/golden/generate_conducir.py [part ...]

Every picture is the 320x180 canvas of one frame, chosen away from the middle of a straight: a
kart exactly ahead of the camera lands on a pixel edge, where rounding noise picks the side. The clock is frozen to the frame number, as
in the Rust tests, where frame ``k`` happens ``(k - 1) / 60`` seconds after the view opened.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).parents[4]
sys.path.insert(0, str(REPO / "src"))

import kartlab.sim.track as track_module

python_line = track_module._straightest_index

# By path: the simulation has a ``generate`` module too. It starts the tracks where Rust does.
spec = importlib.util.spec_from_file_location(
    "render_golden", REPO / "crates" / "kart-render" / "tests" / "golden" / "generate.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

import pygame

from kartlab.render.view import GameView
from kartlab.sim.autopilot import Autopilot
from kartlab.sim.race import Racer
from kartlab.sim.showcase import showcase_track
from kartlab.sim.timetrial import RecordStore, TimeTrial, record_filename
from kartlab.sim.trackfile import load_track_file

HERE = Path(__file__).parent
CLOCK = [0.0]
DT = 1 / 60


class FrozenClock:
    def tick(self, *_):
        return 1000 * DT

    def get_fps(self):
        return 0.0


pygame.time.Clock = FrozenClock
GameView.now = lambda self: CLOCK[0]

from kartlab.show import drive, live

frozen_time = SimpleNamespace(perf_counter=lambda: CLOCK[0])
drive.time = frozen_time
live.time = frozen_time


def save(name: str, canvas: pygame.Surface) -> None:
    pygame.image.save(canvas, str(HERE / f"{name}.png"))


def play(app, frames: int) -> None:
    for frame in range(frames):
        CLOCK[0] = frame * DT
        app.run(max_frames=1)


def canvas_of(app) -> pygame.Surface:
    return app.game.world.world if app.view_mode == "3d" else app.canvas


# -- driving -----------------------------------------------------------------------------------


def record_lap(folder: Path, track, throttle_share: float) -> None:
    """A record of one lap of the autopilot, slowed down, saved as if driven by hand."""
    racer, pilot = Racer(track), Autopilot(track)
    trial = TimeTrial(track, RecordStore(folder))
    trial.begin(racer, manual=True)
    for _ in range(20_000):
        steer, throttle = pilot.act(racer)
        racer.step(steer, min(throttle, throttle_share))
        if trial.update(racer, manual=True) is not None:
            return
    raise RuntimeError("no lap")


def drive_shot(name, frames, records, keys=(), track=None, autopilot=True, **options):
    CLOCK[0] = 0.0
    app = drive.DriveApp(
        track or showcase_track("harbor"),
        scale=1,
        autopilot=autopilot,
        realtime=False,
        records_dir=records,
        **options,
    )
    for key in keys:
        app.handle_key(key)
    play(app, frames)
    save(name, canvas_of(app))
    return app


def driving() -> None:
    with tempfile.TemporaryDirectory() as folder:
        empty = Path(folder) / "empty"
        records = Path(folder) / "records"
        harbor = showcase_track("harbor")
        record_lap(records, harbor, 0.55)
        name = record_filename(harbor)
        (HERE / "conducir_record.json").write_bytes((records / name).read_bytes())
        drive_shot("drive_free", 200, empty)
        drive_shot("drive_above", 500, empty, view="topdown")
        drive_shot("drive_help", 100, empty, keys=(pygame.K_h, pygame.K_g))
        drive_shot("drive_above_help", 100, empty, keys=(pygame.K_h, pygame.K_c), view="topdown")
        drive_shot("drive_countdown", 100, records, time_trial=True)
        drive_shot("drive_ghost", 600, records, time_trial=True)
        drive_shot("drive_above_ghost", 600, records, time_trial=True, view="topdown")

        # The frame a while after the three laps, with the results table up.
        app = drive_shot("drive_results", 1, records, time_trial=True, view="topdown")
        frames = 1
        while not (app.session.finished and app.session.results_age() > 1.0):
            play_from(app, frames)
            frames += 1
        save("drive_results", app.canvas)
        (HERE / "conducir.json").write_text(
            json.dumps({"results_frames": frames}) + "\n", encoding="utf-8", newline="\n"
        )
        drive_shot("drive_results_3d", frames, empty, time_trial=True)

        bridge = load_track_file(REPO / "tracks" / "ocho_puente.json")
        # Under way: the smoke of the start (random) is gone, and the camera no longer looks
        # exactly along the deck, where rounding noise picks the far side.
        over = (bridge.levels.s_over, 1.5)
        drive_shot("drive_bridge", 200, empty, track=bridge, start=over)


def play_from(app, frame: int) -> None:
    CLOCK[0] = frame * DT
    app.run(max_frames=1)


def the_python_record() -> None:
    """A record saved with the line where the Python version puts it on harbor."""
    patched = track_module._straightest_index
    track_module._straightest_index = python_line
    if hasattr(showcase_track, "cache_clear"):
        showcase_track.cache_clear()
    with tempfile.TemporaryDirectory() as folder:
        track = showcase_track("harbor")
        record_lap(Path(folder), track, 0.55)
        data = (Path(folder) / record_filename(track)).read_bytes()
        (HERE / "conducir_record_python.json").write_bytes(data)
        print("record file:", record_filename(track))
    track_module._straightest_index = patched


# -- live --------------------------------------------------------------------------------------

# Steps of each version and the bias of its throttle: the newer, the faster.
VERSIONS = {30_000: 0.8, 100_000: 1.2, 300_000: 1.7, 1_000_000: 2.5}
CONFIG = "name: prueba\ntotal_steps: 1000000\nenv:\n  track: harbor\n"
METRICS = (
    "steps,time_s,steps_per_s,reward_mean\n"
    "0,0.0,0.0,-2.0\n100000,1.5,66000.0,40.5\n300000,44.5,68000.4,90.0\n"
    "1000000,75.2,70123.6,160.25\n"
)


def make_run(folder: Path, versions=VERSIONS) -> Path:
    run = folder / "2026-11-04_2159_prueba"
    (run / "checkpoints").mkdir(parents=True)
    (run / "config.yaml").write_text(CONFIG, encoding="utf-8", newline="\n")
    (run / "metrics.csv").write_text(METRICS, encoding="utf-8", newline="\n")
    policy = json.loads((HERE / "policy.json").read_text(encoding="utf-8"))
    for steps, bias in versions.items():
        policy["steps"] = steps
        policy["actor"][0]["biases"][1] = bias
        (run / "checkpoints" / f"model_{steps:09d}.json").write_text(
            json.dumps(policy), encoding="utf-8"
        )
    if versions:
        latest = {
            "steps": max(versions),
            "model": f"model_{max(versions):09d}.json",
            "time_s": 75.2,
        }
        (run / "checkpoints" / "latest.json").write_text(json.dumps(latest), encoding="utf-8")
    return run


def live_shot(name, run: Path, frames: int, **options):
    from kartlab.train.run import RunPaths

    CLOCK[0] = 0.0
    app = live.LiveApp(RunPaths(run), scale=1, realtime=False, **options)
    app.preload_ghosts()
    app.loader.poll_once()
    play(app, frames)
    # Without any version the 3D view paints the screen's own canvas.
    save(name, canvas_of(app) if app.current else app.canvas)


def watching() -> None:
    with tempfile.TemporaryDirectory() as folder:
        run = make_run(Path(folder))
        live_shot("live_3d", run, 400)
        live_shot("live_3d_brain", run, 420, brain=True, rays=True)
        live_shot("live_above", run, 400, view="topdown")
        live_shot("live_above_brain", run, 100, view="topdown", brain=True)
        waiting = make_run(Path(folder) / "new", {})
        live_shot("live_waiting", waiting, 3)


PARTS = {"drive": driving, "record": the_python_record, "live": watching}

if __name__ == "__main__":
    pygame.init()
    for part in sys.argv[1:] or PARTS:
        PARTS[part]()
        print(part, "done")
