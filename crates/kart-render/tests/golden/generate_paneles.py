# ruff: noqa: E402, E501, I001
"""Record what the Python HUD paints, for ``tests/hud.rs`` to compare with.

    uv run python crates/kart-render/tests/golden/generate_paneles.py

Each picture is a strip of 320x180 frames, one per state, on a flat background: the inputs are
built here and, the same, in the Rust test.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

# By path: the simulation has a ``generate`` module too. It sets the path and where tracks start.
spec = importlib.util.spec_from_file_location(
    "render_golden", Path(__file__).parent / "generate.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

import pygame

from kartlab.render import pixelui as ui
from kartlab.render.hud import Hud
from kartlab.render.scene import KartVisual
from kartlab.render.view import HudInfo, TrialHud
from kartlab.sim.kart import KartState
from kartlab.sim.tracksets import resolve_track

BACKGROUND = 30
DT = 1.0 / 60.0
LONG = "Hay versiones nuevas en el entrenamiento y otra más que no cabe en el lienzo del juego"


def canvas() -> pygame.Surface:
    surface = pygame.Surface(ui.CANVAS_SIZE)
    surface.fill(ui.rgb(BACKGROUND))
    return surface


def write_strip(name: str, frames: list[pygame.Surface]) -> None:
    w, h = ui.CANVAS_SIZE
    strip = pygame.Surface((w, h * len(frames)))
    for k, frame in enumerate(frames):
        strip.blit(frame, (0, k * h))
    base.write_png(name, strip)


def make_hud(track_name: str = "harbor", camera: str = "chase", variant: str = "day"):
    track = resolve_track(track_name)
    game = SimpleNamespace(
        track=track,
        camera_name=camera,
        world=SimpleNamespace(variant=variant, light_mode=False),
        timings={},
    )
    return Hud(game), track


def karts(track, count: int) -> list[KartVisual]:
    return [
        KartVisual(KartState(*track.pose_at(30.0 + 47.0 * k, 2.0 - k)), k) for k in range(count)
    ]


FULL = dict(
    laps=1,
    lap_time=62.5,
    best_lap=61.0,
    speed=31.0,
    label="Conducción libre",
    extra=["Puerto", "Contrarreloj, fantasma", "H: ayuda"],
)


def panels() -> None:
    frames = []

    def add(info, count=1, now=10.0, track="harbor", camera="chase", variant="day"):
        hud, road = make_hud(track, camera, variant)
        surface = canvas()
        hud.draw(surface, karts(road, count), info, DT, now)
        frames.append(surface)

    add(HudInfo())
    add(HudInfo(**FULL, trial=TrialHud(60.0, 61.2, -0.42)), 3, camera="broadcast", variant="night")
    for record, last, delta in (
        (None, None, None),
        (60.0, None, None),
        (60.0, 60.0, 0.003),
        (60.0, 61.5, 1.5),
        (60.0, 60.0, -0.001),
        (71.11, 111.11, 12.34),
    ):
        add(HudInfo(**FULL, trial=TrialHud(record, last, delta)))
    add(HudInfo(lap_panel=False, label_panel=False))
    add(HudInfo(lap_panel=False, label="Carrera contra la IA"))
    add(HudInfo(lap_panel=False, label_panel=False, trial=TrialHud(46.22, 46.22, -0.42)))
    add(
        HudInfo(
            label="Una versión con un nombre larguísimo",
            ramp=9,
            extra=[LONG, "H: ayuda"],
            speed=123.0,
        ),
        camera="top",
        variant="sunset",
    )
    for now in (0.0, 0.3, 0.69):
        add(HudInfo(**FULL, trial=TrialHud(60.0, 61.2, -0.42)), now=now)
    add(HudInfo(label="Lazo"), 4, track="tracks/ocho.json")
    # The speed eases towards its value.
    hud, track = make_hud()
    for k, speed in enumerate((0.0, 31.0, 31.0, 31.0, 31.0, 31.0, 31.0, 31.0)):
        surface = canvas()
        hud.draw(surface, karts(track, 1), HudInfo(speed=speed), DT, 10.0)
        if k in (1, 7):
            frames.append(surface)
    write_strip("hud_panels", frames)


BLOCKS = {
    "none": [],
    "top": [(100, 0, 120, 20)],
    "half": [(0, 0, 320, 95)],
    "all_but_right": [(0, 0, 215, 180), (215, 0, 105, 120)],
    "everything": [(0, 0, 320, 100), (0, 100, 320, 80)],
}


def notices() -> None:
    frames = []

    def add(text, age, blocks="none", start=100.0):
        hud, track = make_hud()
        hud.notify(text, start)
        surface = canvas()
        hud.draw(surface, karts(track, 1), HudInfo(), DT, start + age)
        for rect in BLOCKS[blocks]:
            hud.reserve(rect)
        hud.draw_notice(surface, start + age)
        frames.append(surface)

    for age in (0.0, 0.1, 0.2, 1.5, 2.8, 2.95, 3.0, 3.1):
        add("Nueva versión: 401k pasos", age)
    add(LONG, 1.0)
    for blocks in ("top", "half", "all_but_right", "everything"):
        add("Sin récord", 1.0, blocks)
        add("Sin récord", 0.1, blocks)
    write_strip("hud_notices", frames)


def diagnostics() -> None:
    frames = []
    cases = (
        (None, {"suelo": 1.234, "interfaz": 0.45}, False),
        (
            59.6,
            {
                "cielo": 0.05,
                "suelo": 1.25,
                "sprites": 2.0,
                "chispas": 0.0,
                "interfaz": 0.4,
                "escalado": 1.9,
            },
            False,
        ),
        (30.0, {f"parte{k}": 10.0 + k for k in range(9)}, True),
        (0.0, {}, False),
    )
    for fps, timings, light in cases:
        hud, _ = make_hud()
        hud.game.timings = timings
        hud.game.world.light_mode = light
        surface = canvas()
        hud.draw_diagnostics(surface, fps)
        frames.append(surface)
    write_strip("hud_diagnostics", frames)


if __name__ == "__main__":
    import os

    pygame.display.init()
    pygame.display.set_mode((320, 180))
    os.chdir(base.REPO)
    panels()
    notices()
    diagnostics()
