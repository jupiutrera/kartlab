# ruff: noqa: E402, I001
"""Record what the Python version does in the game logic, for the Rust tests to compare with.

Run from the root of the repository:

    uv run python crates/kartlab/tests/golden/generate_logica.py

Tracks start where the Rust version starts them (see ``tied_straightest_index`` in the
generator of ``kart-core``). The policy is a tiny hand-made one, written here too.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

HERE = Path(__file__).parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "crates" / "kart-core" / "tests" / "golden"))

import generate as core_golden

import kartlab.sim.track as track_module

track_module._straightest_index = core_golden.tied_straightest_index

from kartlab.env.kart_env import EnvConfig
from kartlab.show.drivers import PolicyDriver, Version, format_steps
from kartlab.show.humanrace import Entrant, classify, result_lines
from kartlab.show.settings import Settings
from kartlab.show.trialrace import TrialSession
from kartlab.sim.autopilot import Autopilot
from kartlab.sim.race import Racer
from kartlab.sim.showcase import showcase_track
from kartlab.sim.timetrial import RecordStore, TimeTrial, record_filename
from kartlab.sim.track import Track
from kartlab.train.policyfile import load_policy


def write_json(name: str, data) -> None:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (HERE / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def policy() -> None:
    """Linear networks that keep the kart on the road: steer by the difference between the
    left and right rays and by the heading, hold a moderate speed."""
    actor = [[0.0] * 18 for _ in range(2)]
    for ray in range(5):
        actor[0][ray] = -0.5  # rays on the right
        actor[0][10 - ray] = 0.5
    actor[0][12] = -1.0  # sine of the heading error
    actor[1][11] = -4.0  # forward speed
    critic = [[0.0] * 18]
    critic[0][5], critic[0][11] = 2.0, 1.0
    write_json(
        "policy",
        {
            "format": 1,
            "steps": 12345,
            "log_std": [-0.5, -0.5],
            "actor": [{"weights": actor, "biases": [0.0, 2.5]}],
            "critic": [{"weights": critic, "biases": [-0.25]}],
            "reward_scale": {"mean": 0.0, "var": 6.25, "count": 100.0},
        },
    )


def drive(steps: int, cap: float | None, in_place: bool, slot: tuple[float, float] | None):
    loaded = load_policy(HERE / "policy.json")
    version = Version(loaded.steps, loaded.predict, loaded.value, True)
    driver = PolicyDriver(version, showcase_track("harbor"), EnvConfig(), (0, 0, 0))
    driver.set_tracking(True)
    driver.speed_cap = cap
    driver.restart_in_place = in_place
    if slot:
        driver.place(*slot)
    samples, events = [], []
    for step in range(steps):
        if step == 900:  # thrown across the track, facing the wrong way
            x, y, h = driver.racer.track.pose_at(driver.racer.position.s, 12.0)
            driver.racer.displace(x - driver.racer.kart.x, y - driver.racer.kart.y)
            driver.racer.kart.heading = h + 2.5
        event = driver.step()
        if event:
            events.append([step, event])
        if step % 60 == 59:
            kart = driver.racer.kart
            samples.append(
                [
                    kart.x,
                    kart.y,
                    kart.heading,
                    *driver.action,
                    driver.throttle,
                    driver.race_distance,
                    driver.values[-1],
                ]  # fmt: skip
            )
    return {
        "samples": samples,
        "events": events,
        "lap_times": driver.racer.lap_times,
        "restarts": driver.restarts,
        "trail": list(driver.trail),
        "values": len(driver.values),
    }


def time_trial() -> None:
    track = showcase_track("harbor")
    with tempfile.TemporaryDirectory() as folder:
        store = RecordStore(folder)
        trial = TimeTrial(track, store)
        racer = Racer(track)
        pilot = Autopilot(track)
        trial.begin(racer)
        out = {"file": record_filename(track), "laps": [], "gaps": []}
        for throttle in (0.8, 1.0):
            step = 0
            while True:
                steer, pedal = pilot.act(racer)
                racer.step(steer, pedal * throttle)
                event = trial.update(racer)
                step += 1
                if event:
                    break
                if step % 120 == 0 and trial.record is not None:
                    out["gaps"].append([trial.delta, trial.raw_delta])
            out["laps"].append([event.lap_time, event.record, event.previous])
            text = store.path_for(track).read_text(encoding="utf-8")
            name = f"record_{len(out['laps'])}.json"
            (HERE / name).write_text(text, encoding="utf-8", newline="\n")
        out["ghost"] = [[t, trial.ghost_pose(t)] for t in (0.0, 0.01, 7.3, 20.0, 41.999, 999.0)]
    write_json("trial", out)


def names() -> None:
    """File names of records for track names with accents and signs."""
    base = showcase_track("canyon")
    cases = ["Cañón del Águila", "ÑANDÚ  2½ (veloz)!", "İstanbul", "Łódź straße", "¿?", "x" * 60]
    cases.append("Circuito de la señora Ñoña y el pingüino çedilla n.º 3ª")
    write_json(
        "names",
        [[n, record_filename(Track(base.points, base.width, n, clearance=8.0))] for n in cases],
    )


def rules() -> None:
    entrants = [Entrant(n, k, k == 0, 1000.0, 2) for k, n in enumerate(["Tú", "IA 1", "IA 2"])]
    updates = [[500.0, 990.0, 1001.0], [1100.0, 2003.0, 1500.0], [1900.0, 2100.0, 2001.5]]
    for t, row in zip((40.0, 81.25, 95.5), updates, strict=True):
        for entrant, distance in zip(entrants, row, strict=True):
            entrant.update(distance, t)
    session = TrialSession()
    for lap, record in ((62.5, False), (59.875, True), (60.0, False)):
        session.on_lap(lap, record, True)
    write_json(
        "rules",
        {
            "order": [entrants.index(e) for e in classify(entrants)],
            "results": result_lines(entrants),
            "session": session.result_lines(59.875),
            "steps": [[s, format_steps(s)] for s in (0, 512, 1000, 20_500, 1_250_000, 3_000_000)],
            "settings": Settings(scale=3, light="night", kart_ramp=5).to_json(),
            "default_settings": Settings().to_json(),
        },
    )


if __name__ == "__main__":
    policy()
    write_json(
        "drive",
        {
            "free": drive(5400, None, False, None),
            "raced": drive(5400, 14.0, True, (-11.0, 2.4)),
        },
    )
    time_trial()
    names()
    rules()
