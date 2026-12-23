# ruff: noqa: E402, E501, I001
"""Record what the Python menu paints, for ``tests/menu.rs`` to compare with.

    uv run python crates/kartlab/tests/golden/generate_menu.py

``menu.json`` holds the scenarios: the files of a folder to make and the steps to take in it
(keys, mouse, frames and ``snap``). Both versions follow them, over the plain backdrop. Each
scenario has a strip ``menu_<name>.png`` with one 320x180 frame per ``snap``.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import time
from pathlib import Path

# By path: the simulation has a ``generate`` module too. It sets the path and where tracks start.
spec = importlib.util.spec_from_file_location(
    "render_golden", Path(__file__).parents[3] / "kart-render" / "tests" / "golden" / "generate.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

import numpy as np
import pygame

from kartlab.render import pixelui as ui
from kartlab.show import training_job
from kartlab.show.hub import KartLabApp
from kartlab.sim.kart import DT
from kartlab.train.run import RunPaths

HERE = Path(__file__).parent
base.HERE = HERE


def estimate_minutes(total_steps: int) -> int:
    return max(1, -(-total_steps // (70_000 * 60)))


def estimate_text(total_steps: int) -> str:
    seconds = total_steps / 70_000
    if seconds < 10:
        return "unos segundos"
    if seconds < 60:
        return "menos de un minuto"
    return f"unos {estimate_minutes(total_steps)} min"


# The Rust trainer is faster, and says so.
training_job.estimate_minutes = estimate_minutes
training_job.estimate_text = estimate_text

# -- the folders ---------------------------------------------------------------------------------

EXAMPLE = (base.REPO / "tracks" / "ejemplo.json").read_text(encoding="utf-8")
TRACKS = {
    "tracks/ejemplo.json": EXAMPLE,
    "tracks/mal.json": '{"format": 1, "name": "x", "width": 12}',
}
AI = "runs/2026-01-01_0000_ai"
RUN = {
    f"{AI}/config.yaml": "name: ai\n",
    f"{AI}/checkpoints/model_000000000000.json": "",
    f"{AI}/checkpoints/model_000000000000.zip": "",
}
LIVE = "runs/2026-11-04_2222_demo-live"
# A training at work: fresh figures and no summary.
LIVE_RUN = {
    f"{LIVE}/config.yaml": "name: demo-live\n",
    f"{LIVE}/metrics.csv": "steps,reward_mean\n120000,4\n",
}
CONFIGS = {
    "configs/demo-live.yaml": "# Demo en directo\nname: demo-live\ntotal_steps: 400000\n",
    "configs/fixed-track.yaml": "# Un circuito fijo con un comentario demasiado largo para que quepa entero en la fila\nname: fixed-track\ntotal_steps: 200000000\n",
    **{f"configs/x{i}.yaml": f"name: x{i}\ntotal_steps: {i * 3000000}\n" for i in range(1, 6)},
}
LOG = [
    f"Run: {LIVE}",
    "Entrenando demo-live",
    "pasos 100000, recompensa 3,9",
    "guardado runs/x/checkpoints/model.json",
    "pasos 120000, recompensa 4,0, con una línea tan larga que no cabe en el panel",
]
JOB_STATUS = "Entrenando previo, 120k de 400k, 3:12"
JOB = {
    "logs/train-previo.log": "".join(f"{line}\n" for line in LOG),
    "logs/current-training.json": (
        '{"format": 2, "pid": 1, "started_at": NOW-192000, "name": "previo", "total_steps": 400000,'
        ' "config": "ROOT/configs/demo-live.yaml", "log": "ROOT/logs/train-previo.log",'
        ' "stop": "ROOT/logs/train-previo.stop", "runs_dir": "ROOT/runs",'
        f' "run": "ROOT/{LIVE}"}}'
    ),
}


class Job:
    """What the menu asks of the training an earlier session launched."""

    running, stopping = True, False

    def __init__(self, root: Path) -> None:
        self.root = root

    def status_line(self) -> str:
        return JOB_STATUS

    def update(self) -> None:
        pass

    def log_tail(self, lines: int) -> list[str]:
        return LOG[-lines:]

    def run_paths(self) -> RunPaths:
        return RunPaths(self.root / LIVE)


# -- the steps -----------------------------------------------------------------------------------

SNAP = ["snap"]


def frames(n: int) -> list:
    return ["frames", n]


def keys(*names: str) -> list:
    return [["key", name] for name in names]


KEYS = {
    "up": pygame.K_UP,
    "down": pygame.K_DOWN,
    "left": pygame.K_LEFT,
    "right": pygame.K_RIGHT,
    "enter": pygame.K_RETURN,
    "escape": pygame.K_ESCAPE,
    "home": pygame.K_HOME,
    "end": pygame.K_END,
    "pageup": pygame.K_PAGEUP,
    "r": pygame.K_r,
    "v": pygame.K_v,
    "p": pygame.K_p,
}

# Canvas pixels of rows of the main list: left column, then right one.
EDITOR, OPTIONS = [241, 74], [241, 89]


def scenarios() -> list[dict]:
    main = [
        frames(6),
        SNAP,
        frames(18),
        SNAP,
        frames(40),
        SNAP,
        *keys("up"),
        frames(1),
        SNAP,
        *keys("enter"),
        frames(1),
        SNAP,
        *keys("enter"),
        ["wheel", -1],
        ["wheel", -1],
        frames(1),
        SNAP,
        *keys("end"),
        frames(1),
        SNAP,
        ["move", *EDITOR],
        frames(1),
        SNAP,
        *keys("home", "escape"),
        frames(1),
        SNAP,
        frames(130),
        SNAP,
    ]
    with_run = [frames(60), SNAP, ["move", *OPTIONS], frames(1), SNAP]
    live = [frames(60), SNAP, *keys("down", "enter"), frames(40), SNAP]
    options = [
        frames(5),
        ["click", *OPTIONS],
        frames(5),
        SNAP,
        frames(30),
        SNAP,
        *keys("right"),
        frames(1),
        SNAP,
        *keys("down", "down", "right", "down", "right", "down", "right"),
        frames(1),
        SNAP,
        *keys("down", "down", "down", "right", "down", "left"),
        frames(1),
        SNAP,
        *keys("escape"),
        frames(8),
        SNAP,
    ]
    kart = [
        frames(5),
        *keys("down", "enter"),
        frames(5),
        SNAP,
        frames(60),
        SNAP,
        *keys("right", "right", "right"),
        frames(37),
        SNAP,
        ["click", 215, 140],
        frames(23),
        SNAP,
        ["wheel", -1],
        frames(41),
        SNAP,
        ["click", 80, 78],
        frames(29),
        SNAP,
        *keys("left", "left", "left"),
        frames(31),
        SNAP,
    ]
    track = [
        frames(5),
        *keys("down", "enter", "enter"),
        frames(5),
        SNAP,
        frames(40),
        SNAP,
        *keys("right", "right", "right"),
        frames(1),
        SNAP,
        *keys("right"),
        frames(1),
        SNAP,
        *keys("right"),
        frames(1),
        SNAP,
        *keys("r"),
        frames(1),
        SNAP,
        *keys("right"),
        frames(1),
        SNAP,
        *keys("pageup", "pageup"),
        frames(1),
        SNAP,
        *keys("up", "left"),
        frames(1),
        SNAP,
        *keys("down"),
        frames(1),
        SNAP,
    ]
    editor = [
        frames(5),
        ["click", *EDITOR],
        frames(40),
        SNAP,
        *keys("right", "right"),
        frames(1),
        SNAP,
    ]
    race = [
        frames(5),
        *keys("enter", "enter", "enter"),
        frames(40),
        SNAP,
        *keys("up"),
        frames(1),
        SNAP,
        *keys("left", "up", "right", "up", "right", "up", "right"),
        frames(1),
        SNAP,
    ]
    loading = [
        frames(5),
        *keys("down", "enter", "enter"),
        frames(30),
        *keys("enter"),
        frames(1),
        SNAP,
    ]
    train_empty = [
        frames(5),
        *keys("down", "down", "down", "down", "down", "down"),
        frames(1),
        SNAP,
        *keys("enter"),
        frames(40),
        SNAP,
        *keys("v"),
        frames(1),
        SNAP,
        *keys("enter", "p"),
        frames(1),
        SNAP,
    ]
    open_train = [
        frames(5),
        *keys("home", "down", "down", "down", "down", "down", "down"),
        *keys("enter"),
    ]
    train = [
        *open_train,
        frames(5),
        SNAP,
        frames(40),
        SNAP,
        *keys("down"),
        frames(1),
        SNAP,
        *keys("enter"),
        frames(1),
        SNAP,
        *keys("escape"),
        *keys("down", "down", "down", "down", "down"),
        frames(1),
        SNAP,
        ["move", 195, 154],
        frames(1),
        SNAP,
        ["move", 60, 154],
        frames(1),
        SNAP,
    ]
    job = [
        *open_train,
        frames(40),
        SNAP,
        ["move", 60, 154],
        frames(1),
        SNAP,
        *keys("escape"),
        frames(40),
        SNAP,
        *keys("end", "enter"),
        frames(1),
        SNAP,
        *keys("right"),
        frames(1),
        SNAP,
        *keys("escape"),
        ["quit"],
        frames(1),
        SNAP,
    ]
    every = [
        ("main", {}, main),
        ("run", RUN, with_run),
        ("live", LIVE_RUN, live),
        ("options", RUN, options),
        ("kart", {}, kart),
        ("track", {}, track),
        ("editor", {}, editor),
        ("race", RUN, race),
        ("loading", {}, loading),
        ("train_empty", {}, train_empty),
        ("train", CONFIGS, train),
        ("job", {**CONFIGS, **RUN, **LIVE_RUN, **JOB}, job),
    ]
    return [
        {"name": name, "files": {**TRACKS, **files}, "steps": steps} for name, files, steps in every
    ]


# -- following them ------------------------------------------------------------------------------


def make(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        text = text.replace("ROOT", root.as_posix()).replace(
            "NOW-192000", str(int(time.time() * 1000) - 192_000)
        )
        path.write_text(text, encoding="utf-8", newline="\n")


def post(app: KartLabApp, kind: int, **fields) -> None:
    app.handle_event(pygame.event.Event(kind, **fields))


def follow(scenario: dict) -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        make(root, scenario["files"])
        (root / "configs").mkdir(exist_ok=True)
        app = KartLabApp(
            scale=1,
            realtime=False,
            background=False,
            settings_path=root / "settings.json",
            root=root,
            runs_dir=root / "runs",
            logs_dir=root / "no-logs",
            tracks_dir=root / "tracks",
            configs_dir=root / "configs",
            opener=lambda path: None,
        )
        app.sprites.BUDGET_MS = 1e9
        # The random circuits of the Rust menu come from the same generator, seeded with 0.
        app.catalog.rng = np.random.default_rng(0)
        app.catalog.random_seed = app.catalog.new_seed()
        if "logs/current-training.json" in scenario["files"]:
            app.job = Job(root)
        pictures = []

        def paint() -> None:
            app.canvas.fill(ui.rgb(ui.NIGHT))
            app._draw_screen(app.canvas)

        for step in scenario["steps"]:
            kind, args = step[0], step[1:]
            if kind == "frames":
                for _ in range(args[0]):
                    app.t += DT
                    app.update(DT)
                    paint()
            elif kind == "snap":
                pictures.append(app.canvas.copy())
            elif kind == "key":
                post(app, pygame.KEYDOWN, key=KEYS[args[0]], mod=0, unicode="")
            elif kind == "move":
                post(app, pygame.MOUSEMOTION, pos=tuple(args), rel=(0, 0), buttons=(0, 0, 0))
            elif kind == "click":
                post(app, pygame.MOUSEMOTION, pos=tuple(args), rel=(0, 0), buttons=(0, 0, 0))
                post(app, pygame.MOUSEBUTTONDOWN, pos=tuple(args), button=1)
            elif kind == "wheel":
                post(app, pygame.MOUSEWHEEL, x=0, y=args[0])
            elif kind == "quit":
                post(app, pygame.QUIT)
        w, h = ui.CANVAS_SIZE
        strip = pygame.Surface((w, h * len(pictures)))
        for k, picture in enumerate(pictures):
            strip.blit(picture, (0, k * h))
        base.write_png(f"menu_{scenario['name']}", strip)
        print(scenario["name"], len(pictures))
        pygame.quit()


if __name__ == "__main__":
    every = scenarios()
    for one in every:
        if len(sys.argv) < 2 or one["name"] in sys.argv[1:]:
            follow(one)
    base.write_json("menu", every)
