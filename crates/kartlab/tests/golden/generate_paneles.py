# ruff: noqa: E402, E501, I001
"""Record what the Python panels paint, for ``tests/panels.rs`` to compare with.

    uv run python crates/kartlab/tests/golden/generate_paneles.py

Each picture is a strip of 320x180 frames, one per state, on a flat background: the inputs are
built here and, the same, in the Rust test.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[3] / "kart-render" / "tests" / "golden"))

import generate_paneles as hud_base  # first: it sets the path

base = hud_base.base

import numpy as np
import pygame

from kartlab.render import pixelui as ui
from kartlab.show.brain import BrainPanel
from kartlab.show.charts import RewardChart
from kartlab.show.overlays import Overlays, build_help
from kartlab.show.racehud import RaceHud
from kartlab.show.title import MenuEntry, TitleScreen, veil

HERE = Path(__file__).parent
canvas = hud_base.canvas


def write_strip(name: str, frames: list[pygame.Surface]) -> None:
    base.HERE = HERE
    hud_base.write_strip(name, frames)


def stage(blocks=()):
    """A canvas with its HUD, the overlays over it and the race HUD."""
    hud, _ = hud_base.make_hud()
    game = SimpleNamespace(canvas=canvas(), hud=hud)
    for rect in blocks:
        hud.reserve(rect)
    ov = Overlays(game)
    return game.canvas, ov, RaceHud(ov)


STANDINGS = [
    (1, "IA 1", "2/3"),
    (2, "IA 2", "2/3"),
    (3, "Tú", "1/3"),
    (0, "1,5M pasos", "META"),
    (4, "IA 4", "1/3"),
]
LONG = "Una versión entrenada durante muchísimo más tiempo que todas las anteriores juntas"
NAMES = ["Sin entrenar", "20k pasos", "100k pasos", "401k pasos"]
MANY = [f"{k * 100}k pasos" for k in range(1, 9)]


def overlays() -> None:
    frames = []
    for amount in (0.0, 0.1, 0.2, 0.5, 0.75, 1.0, 1.7):
        surface, ov, _ = stage()
        ov.dim(amount)
        frames.append(surface)
    for age in (-0.1, 0.0, 0.05, 0.2, 0.45, 1.0, 1.7, 1.99, 2.0):
        surface, ov, _ = stage()
        ov.card("Versión 3 de 8", ["401k pasos", "Ya da la vuelta entera"], age)
        frames.append(surface)
    for title, lines, blocks in (
        ("Sin entrenar", [], []),
        (LONG, [LONG], []),
        ("Progresión", ["Desde sin entrenar"], [(60, 30, 200, 70)]),
        ("Progresión", ["Desde sin entrenar"], [(0, 0, 200, 180), (220, 60, 100, 60)]),
    ):
        surface, ov, _ = stage(blocks)
        ov.card(title, lines, 1.0, 4.0)
        frames.append(surface)
    for steps, subtitle in (
        (0, "pasos de entrenamiento"),
        (1503232, "pasos de entrenamiento"),
        (20000000, "x"),
    ):
        surface, ov, _ = stage()
        ov.counter(steps, subtitle)
        frames.append(surface)
    for rows, focus, at in (
        (STANDINGS, None, (3, 3)),
        (STANDINGS, 2, (3, 3)),
        (STANDINGS[:1], 0, (100, 60)),
        ([(9, LONG, "5/5")], None, (3, 3)),
    ):
        surface, ov, _ = stage()
        ov.standings(rows, at, focus)
        frames.append(surface)
    for names, current in (
        (NAMES, 0),
        (NAMES, 2),
        (NAMES, 3),
        (NAMES[:1], 0),
        (MANY, 4),
        (MANY + MANY, 11),
    ):
        surface, ov, _ = stage()
        ov.timeline(names, current)
        frames.append(surface)
    for rows, marker, size in (([], 0, (92, 56)), (CHART_ROWS, 120_000, (92, 56))):
        surface, ov, _ = stage()
        ov.chart_panel(RewardChart(size, log_x=True), SimpleNamespace(rows=rows, version=1), marker)
        frames.append(surface)
    write_strip("overlays", frames)


HELP = [
    ("W / ↑", "Acelerar", False),
    ("S / ↓", "Frenar", False),
    ("Mayús", "Derrapar", False),
    ("", "", False),
    ("H", "Ayuda", False),
]
HELP_2 = [
    ("Cámaras", "", True),
    ("C", "Cambiar de cámara", False),
    ("V", "Día, atardecer, noche", False),
    ("Esc", "Salir", False),
    ("F11", "Pantalla completa", False),
    ("R", "Volver a empezar", False),
    ("Ver", "", True),
    ("B", "Cerebro", False),
]


def help_plates() -> None:
    frames = []
    for title, columns in (
        (None, [HELP, HELP_2]),
        ("Ayuda", [HELP, HELP_2]),
        ("Un título", [HELP_2]),
        (None, [HELP_2, HELP_2, HELP_2]),
    ):
        surface = canvas()
        surface.blit(build_help(title, columns), (0, 0))
        frames.append(surface)
    write_strip("help", frames)


def race() -> None:
    frames = []
    for place in (1, 2, 3, 4, 5):
        surface, _, hud = stage()
        hud.position(place, 5, 5.0)
        frames.append(surface)
    for age in (-1.0, 0.0, 0.1, 0.2, 0.29, 0.3):
        surface, _, hud = stage()
        hud.position(8, 12, age)
        frames.append(surface)
    for args, blocks in (
        ((1, 3, "0:10,00", "0:10,00"), []),
        ((2, 3, "1:23,45", "0:30,12", "0:29,80"), []),
        ((2, 3, "1:23,45", "0:30,12", "0:29,80"), [(3, 3, 110, 40)]),
        ((2, 3, "1:23,45", "0:30,12"), [(220, 3, 97, 40)]),
        ((10, 10, "12:23,45", "1:30,12", "1:29,80"), [(3, 3, 80, 40), (230, 3, 87, 40)]),
    ):
        surface, _, hud = stage(blocks)
        hud.lap_counter(*args)
        frames.append(surface)
    for number, blocks, y in (
        (0, [], None),
        (30, [], None),
        (59, [], None),
        (60, [], None),
        (121, [], None),
        (179, [], None),
        (180, [], None),
        (200, [], None),
        (233, [], None),
        (234, [], None),
        (20, [(100, 40, 120, 60)], None),
        (182, [(0, 0, 320, 100)], None),
        (20, [], 105),
        (190, [(100, 90, 120, 30)], 105),
    ):
        surface, _, hud = stage(blocks)
        hud.sign_y = y
        hud.countdown(number, 180, 60)
        frames.append(surface)
    from kartlab.render import bigtext

    for text, look, ages, y in (
        ("ÚLTIMA VUELTA", bigtext.AMBER, (-0.1, 0.0, 0.1, 1.0, 2.2, 2.45, 2.5), None),
        ("¡META!", bigtext.GREEN, (0.0, 1.0, 2.3), None),
        ("¡META!", bigtext.GOLD, (1.0,), 105),
    ):
        for age in ages:
            surface, _, hud = stage()
            hud.sign_y = y
            hud.banner(text, age, look=look)
            frames.append(surface)
    surface, _, hud = stage([(3, 3, 140, 70), (180, 3, 137, 60)])
    hud.banner("ÚLTIMA VUELTA", 1.0)
    frames.append(surface)
    write_strip("race", frames)


ROWS = [(f"{i}º  IA {i}  1:2{i},45  mejor 0:4{i},10", ui.TEXT) for i in range(1, 8)]
ROWS.append(("1º  Tú  1:20,00  mejor 0:40,00", ui.YELLOW))
TRIAL_ROWS = [
    ("Total  1:20,00", ui.TEXT),
    ("Mejor vuelta   0:26,10", ui.YELLOW),
    ("¡Nuevo récord!", ui.GREEN),
    ("Antes: 1:21,50", ui.STONE_LIGHT),
]


def results() -> None:
    frames = []
    for title, place, lines, age, blocks in (
        ("Resultados", 1, ROWS, 1.0, []),
        ("Resultados", None, TRIAL_ROWS, 1.0, []),
        ("Meta", 4, TRIAL_ROWS, 1.0, []),
        ("Meta", 2, TRIAL_ROWS, 0.0, []),
        ("Meta", 2, TRIAL_ROWS, 0.1, []),
        ("Meta", 3, TRIAL_ROWS, 0.3, []),
        ("Meta", None, [("Una frase sola", ui.TEXT)], 1.0, []),
        ("Meta", 1, TRIAL_ROWS, 1.0, [(0, 0, 130, 60), (200, 100, 120, 80)]),
        ("Meta", None, TRIAL_ROWS, 1.0, [(100, 0, 120, 75)]),
        ("Resultados", 8, ROWS, 1.0, [(0, 0, 320, 30)]),
    ):
        surface, _, hud = stage(blocks)
        hud.results(title, place, lines, "Intro repetir, Esc salir", age)
        frames.append(surface)
    write_strip("results", frames)


def observation(n=11, extra=True, rays=None, speed=0.62, error=0.3, slip=-0.2, wheel=0.5):
    rays = rays if rays is not None else [(k + 1) / n for k in range(n)]
    tail = [speed, math.sin(error), math.cos(error), 0.1, 0.2]
    if extra:
        tail += [wheel, slip]
    return np.array([*rays, *tail], dtype=np.float32)


def history(values) -> deque:
    return deque(values, maxlen=150)


def wave(count, offset=0.0, scale=1.0):
    return [offset + scale * math.sin(k / 9.0) + 0.002 * k for k in range(count)]


def brain() -> None:
    frames = []

    def driver(obs, action=(0.0, 0.0), values=(), value=True):
        return SimpleNamespace(
            last_obs=obs,
            action=action,
            values=history(values),
            version=SimpleNamespace(value=(lambda o: 0) if value else None),
        )

    def add(subject, times=1, panel=None, at=(3, 20)):
        panel = panel or BrainPanel()
        for _ in range(times):
            surface = canvas()
            panel.draw(surface, at, subject)
        frames.append(surface)

    add(driver(None))
    add(driver(observation()[:15]))
    add(driver(observation(), (0.4, 0.7), value=False))
    add(driver(observation(), (-0.4, -0.7)))
    add(driver(observation(), (0.0, 0.0), [1.0]))
    add(driver(observation(), (1.0, 1.0), [1.0, 1.4]))
    add(driver(observation(), (-1.0, -1.0), wave(40, 5.0, 2.0)))
    add(driver(observation(), (0.004, 0.0), wave(150, 20.0, 6.0)), 25)
    add(driver(observation(), (0.006, -0.004), wave(150, -0.2, 3.0)), 6)
    add(driver(observation(), (0.0, 0.5), [-8.0] * 60), 30)
    add(driver(observation(), (0.0, 0.5), [0.0] * 60), 3)
    add(
        driver(
            observation(rays=[0.0] * 11, speed=2.5, error=math.pi - 0.01, slip=1.0, wheel=-1.0),
            (3.0, -3.0),
        )
    )
    add(driver(observation(rays=[1.0] * 11, speed=-0.1, error=-math.pi / 2, slip=-1.0, wheel=1.0)))
    add(
        driver(
            observation(rays=[-1.0, 2.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.0, 1.0, 0.5, 0.05], error=0.001)
        )
    )
    add(driver(observation(extra=False, error=-0.7)))
    add(driver(observation(5)), panel=BrainPanel(5, 90.0, 40.0))
    add(driver(observation(1)), panel=BrainPanel(1, 180.0, 60.0))
    add(driver(observation(21)), panel=BrainPanel(21, 270.0, 120.0))
    panel = BrainPanel()
    panel.open(0.0)
    area = pygame.Rect(0, 0, 320, 180)
    for side, now, top, bottom in (
        ("left", 0.0, 20, 170),
        ("left", 0.1, 20, 170),
        ("left", 1.0, 3, 177),
        ("right", 0.1, 45, 157),
        ("right", 1.0, 50, 100),
    ):
        add(
            driver(observation(), (0.2, 0.3)),
            panel=panel,
            at=panel.position(area, side, top, bottom, now),
        )
    write_strip("brain", frames)


CHART_ROWS = [{"steps": 10_000.0 * k, "reward_mean": float(k * k - 3)} for k in range(1, 30)]
MANY_ROWS = [
    {"steps": 4096.0 * k, "reward_mean": 40.0 * math.log(k) - 90.0 + 8.0 * math.sin(k / 3.0)}
    for k in range(1, 500)
]


def chart() -> None:
    frames = []

    def add(rows, marker, size=(88, 54), log_x=False):
        surface = canvas()
        surface.blit(RewardChart(size, log_x=log_x).draw(rows, 1, marker), (7, 5))
        frames.append(surface)

    for log_x in (False, True):
        add([], None, log_x=log_x)
        add(CHART_ROWS[:1], 10_000, log_x=log_x)
        add(CHART_ROWS[:2], 15_000, log_x=log_x)
        add(CHART_ROWS, None, log_x=log_x)
        add(CHART_ROWS, 0, log_x=log_x)
        add(CHART_ROWS, 120_000, (92, 56), log_x=log_x)
        add(MANY_ROWS, 1_000_000, (160, 90), log_x=log_x)
        add(MANY_ROWS, 90_000_000, (92, 56), log_x=log_x)
    flat = [{"steps": 1000.0 * k, "reward_mean": 5.0} for k in range(1, 5)]
    add(flat, None, (60, 40))
    holes = [
        {"steps": 1000.0 * k, "reward_mean": math.nan if k % 3 == 0 else -0.3 * k}
        for k in range(1, 12)
    ]
    add(holes, 4000, (60, 40), True)
    add(
        [{"steps": 0.0, "reward_mean": -0.3}, {"steps": 1.0, "reward_mean": -0.2}],
        0,
        (88, 40),
        True,
    )
    write_strip("chart", frames)


ENTRIES = [
    MenuEntry("watch", "Ver a la IA", "Mira conducir a una versión"),
    MenuEntry("race", "Carrera de versiones", "Las versiones corren juntas"),
    MenuEntry("progression", "Progresión", "Desde sin entrenar hasta la última"),
    MenuEntry("vsai", "Carrera contra la IA", "Corre contra karts de la IA"),
]


def title() -> None:
    frames = []
    screen = TitleScreen(ENTRIES)
    hint = "↑↓ elegir, Intro empezar, H ayuda"
    for now, selected, run_line in (
        (0.0, 0, ""),
        (0.3, 0, ""),
        (0.55, 0, "random-tracks, 4 nov"),
        (0.75, 0, ""),
        (1.0, 1, ""),
        (1.3, 2, ""),
        (2.0, 3, "random-tracks, 4 nov"),
        (5.0, 0, ""),
        (5.2, 0, ""),
        (5.45, 1, ""),
        (5.9, 0, LONG),
        (10.3, 0, ""),
    ):
        screen.selected = selected
        surface = canvas()
        screen.draw(surface, now, run_line, "8 versiones, hasta 1,5M pasos", hint)
        frames.append(surface)
    for extra in (0, 70, 120):
        surface = canvas()
        veil(surface, extra)
        frames.append(surface)
    write_strip("title", frames)


if __name__ == "__main__":
    import os

    pygame.display.init()
    pygame.display.set_mode((320, 180))
    os.chdir(base.REPO)
    for part in (overlays, help_plates, race, results, brain, chart, title):
        part()
