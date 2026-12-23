# ruff: noqa: E402, E501, I001
"""Record what the Python version paints, for the Rust tests to compare with.

Run from the root of the repository, with all the parts or only some:

    uv run python crates/kart-render/tests/golden/generate.py [part ...]

Pictures are PNG files of the 320x180 canvas; numbers go to JSON files. Tracks start where the
Rust version starts them (see ``tied_straightest_index`` in the generator of ``kart-core``).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

HERE = Path(__file__).parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "crates" / "kart-core" / "tests" / "golden"))

import generate as core_golden

import kartlab.sim.track as track_module
from kartlab.render import bigtext, palette, pixelfont
from kartlab.render import pixelui as ui
from kartlab.render.camera import BroadcastCamera, ChaseCamera, TopCamera
from kartlab.render.floor import Projection

track_module._straightest_index = core_golden.tied_straightest_index


def write_json(name: str, data) -> None:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (HERE / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def write_png(name: str, surface: pygame.Surface) -> None:
    pygame.image.save(surface, str(HERE / f"{name}.png"))


# -- shapes ----------------------------------------------------------------------------------

SHAPE_W, SHAPE_H = 60, 40


def primitives() -> None:
    """Random shapes, most of them partly outside, as one integer of 60 bits per row."""
    rng = random.Random(7)
    white = (255, 255, 255)
    cases = []

    def point(spread: float = 12.0):
        x, y = rng.uniform(-spread, SHAPE_W + spread), rng.uniform(-spread, SHAPE_H + spread)
        return (round(x, 2), round(y, 2)) if rng.random() < 0.7 else (int(x), int(y))

    for kind in ("line", "polygon", "circle", "ellipse"):
        for number in range({"line": 160, "polygon": 200, "circle": 40, "ellipse": 60}[kind]):
            surface = pygame.Surface((SHAPE_W, SHAPE_H))
            if kind == "line":
                a, b, width = point(), point(), rng.choice((1, 1, 1, 2, 3, 4, 5))
                if number % 8 == 0:  # flat and upright lines
                    b = (b[0], a[1]) if number % 16 else (a[0], b[1])
                pygame.draw.line(surface, white, a, b, width)
                data = {"points": [a, b], "width": width}
            elif kind == "polygon":
                points = [point(30.0) for _ in range(rng.choice((3, 4, 4, 5, 7)))]
                if number % 5 == 0:  # flat edges
                    points[1] = (points[1][0], points[0][1])
                pygame.draw.polygon(surface, white, points)
                data = {"points": points}
            elif kind == "circle":
                center, radius = point(), 1 + number % 14
                pygame.draw.circle(surface, white, center, radius)
                data = {"points": [center], "width": radius}
            else:
                rect = [
                    rng.randint(-5, 30),
                    rng.randint(-5, 20),
                    rng.randint(6, 44),
                    rng.randint(6, 30),
                ]
                pygame.draw.ellipse(surface, white, rect)
                data = {"rect": rect}
            lit = pygame.surfarray.array3d(surface)[..., 0] > 0
            rows = [sum(1 << x for x in np.flatnonzero(lit[:, y]).tolist()) for y in range(SHAPE_H)]
            cases.append({"kind": kind, **data, "rows": rows})
    write_json("primitives", cases)


# -- palette ---------------------------------------------------------------------------------


def palettes() -> None:
    colours = palette.game_palette()
    samples = np.random.default_rng(3).integers(0, 256, (400, 3)).astype(np.uint8)
    write_json(
        "palette",
        {
            "remap": {v: colours.remap(v).tolist() for v in palette.VARIANTS},
            "fog": {v: colours.fog_table(v).tolist() for v in palette.VARIANTS},
            "samples": samples.tolist(),
            "quantized": colours.quantize(samples).tolist(),
        },
    )


# -- text and interface ----------------------------------------------------------------------

TEXTS = [
    "Vuelta 3 de 5", "¡YA! ¿Pingüino? Ñandú", "1.503.232 pasos", "MEJOR 0:46,22", "a",
    "Un kart que aprende a conducir sin ver nunca un píxel de la pantalla",
    "runs/2026-11-04_2159_random-tracks/checkpoints", "línea uno\nlínea dos\n\n", "",
    "− – — ‑ · × ° º ª « » … ← → ↑ ↓ ✓ ✗ ■ ▸ ñ € ☃",
]  # fmt: skip


def interface() -> None:
    data = []
    for value in TEXTS:
        data.append(
            {
                "text": value,
                "widths": [pixelfont.measure(value, s, t) for s in (1, 3) for t in (False, True)],
                "wrap": [pixelfont.wrap(value, w) for w in (40, 90, 150)],
                "clip": pixelfont.wrap_clip(value, 70, 2),
                "short": [pixelfont.ellipsize(value, w) for w in (30, 80)],
                "tail": pixelfont.ellipsize(value, 80, keep="end"),
            }
        )
    clocks = [None, 0.0, 9.994, 59.999, 61.5, 125.255, 3601.0]
    decimals = [0.05, -0.04, 1.25, 2.35, -12.345, 0.5]
    write_json(
        "text",
        {
            "texts": data,
            "glyphs": {c: list(pixelfont.glyph_rows(c)) for c in pixelfont.known_characters()},
            "clocks": [[c, ui.fmt_clock(c)] for c in clocks],
            "decimals": [[d, ui.fmt_decimal(d, 1), ui.fmt_decimal(d, 2)] for d in decimals],
            "counts": [[c, ui.fmt_count(c)] for c in (0, 999, 1000, 1503232)],
        },
    )

    canvas = pygame.Surface(ui.CANVAS_SIZE)
    canvas.fill(ui.rgb(30))
    ui.plate(canvas, (4, 4, 80, 40))
    ui.text(canvas, "Vuelta 3", 8, 8, ui.YELLOW)
    ui.text(canvas, "0:46,22", 8, 20, ui.WHITE, 2, tabular=True)
    ui.text(
        canvas, "¡Ñandú!", 150, 10, ui.TEXT, 2, outline=ui.NIGHT, shadow=ui.STONE, align="center"
    )
    ui.text(canvas, "Récord", 316, 10, ui.GREEN, outline=ui.NIGHT, align="right")
    ui.text(canvas, "fuera del lienzo", -20, 176, ui.RED, 1, shadow=ui.NIGHT)
    ui.tag(canvas, "IA", 90, 30)
    ui.caption(canvas, "Pulsa Intro", 160, 50)
    ui.keycap(canvas, "ESC", 200, 40)
    ui.box(canvas, (230, 30, 40, 20), ui.CYAN)
    for k, value in enumerate((0.0, 0.33, 1.0, 1.7)):
        ui.bar(canvas, (4, 60 + 8 * k, 60, 6), value, ui.ORANGE)
    for k, value in enumerate((0.0, 0.33, -0.5, -1.7)):
        ui.bar(canvas, (70, 60 + 8 * k, 61, 6), value, ui.CYAN, centered=True)
    for k, name in enumerate(ui._ICONS):
        ui.icon(canvas, name, 140 + 9 * k, 62, ui.WHITE, ui.NIGHT if k % 2 else None)
    for level in range(6):
        ui.dither(canvas, (140 + 25 * level, 75, 23, 17), level, ui.NAVY)
    ui.dither(canvas, (300, 150, 60, 60), 2)
    ui.paragraph(canvas, TEXTS[5], 4, 100, 120, ui.WHITE)
    rolling = ui.Rolling()
    for step, (value, now) in enumerate(
        ((98, 0.0), (99, 1.0), (100, 1.03), (100, 1.05), (100, 2.0))
    ):
        rolling.draw(canvas, value, 150, 100 + 14 * step, ui.WHITE, 1, now)
    write_png("ui", canvas)


def lettering() -> None:
    canvas = pygame.Surface(ui.CANVAS_SIZE)
    canvas.fill(ui.rgb(47))
    bigtext.draw(canvas, "3", 5, bigtext.GOLD, center=(30, 30))
    bigtext.draw(canvas, "Última vuelta", 2, bigtext.AMBER, center=(150, 30), bold=False)
    bigtext.draw(canvas, "¡META!", 3, bigtext.GREEN, center=(250, 60), bold=False)
    bigtext.draw(canvas, "º", 2, bigtext.SILVER, topright=(319, 1))
    bigtext.countdown(canvas, 20, 180, 60, avoid=[(120, 40, 60, 60)])
    bigtext.countdown(canvas, 184, 180, 60, y=110, avoid=[(0, 90, 40, 20)])
    bigtext.banner(canvas, "ÚLTIMA VUELTA", 0.1, y=150)
    write_png("bigtext", canvas)
    panels = [
        (3, 3, 62, 42),
        (3, 47, 70, 40),
        (110, 3, 100, 30),
        (250, 155, 67, 22),
        (3, 137, 40, 40),
    ]
    places = []
    for text in ("3", "¡YA!", "¡META!", "ÚLTIMA VUELTA"):
        for cell, share, y in ((6, 0.7, 68), (4, 0.85, 56)):
            for pop in (0, 3):
                for count in range(len(panels) + 1):
                    spot = bigtext.place_sign(text, cell, pop, share, (160, y), panels[:count])
                    places.append([text, cell, pop, share, y, count, spot[0], *spot[1]])
    write_json("signs", {"panels": panels, "places": places})


# -- cameras ---------------------------------------------------------------------------------


def cameras() -> None:
    """A kart swerving along two tracks, one of them with a bridge, seen by every camera."""
    from kartlab.sim.kart import KartState
    from kartlab.sim.tracksets import resolve_track

    out = {}
    for name in ("harbor", "tracks/ocho.json"):
        track = resolve_track(name)
        rigs = {"chase": ChaseCamera(), "broadcast": BroadcastCamera(), "top": TopCamera()}
        karts, poses, seen = [], {key: [] for key in rigs}, []
        for k in range(240):
            lateral = 3.0 * math.sin(k / 15.0)
            x, y, heading = track.pose_at((k * 3.0) % track.length, lateral)
            kart = KartState(x, y, heading + 0.4 * math.sin(k / 9.0))
            karts.append([kart.x, kart.y, kart.heading])
            for key, rig in rigs.items():
                pose = rig.update(kart, 1 / 20, track)
                poses[key].append([pose.x, pose.y, pose.heading, pose.z])
                if k % 24 == 0:
                    points = [(x + 5, y, 0.0), (x, y - 9, 1.5), (x - 20, y + 30, 3.0)]
                    projection = Projection(320, 180, rig.lens)
                    seen.append(
                        [
                            key,
                            k,
                            points,
                            [[float(v) for v in projection.project(pose, *p)] for p in points],
                        ]
                    )
        out[name] = {"karts": karts, "poses": poses, "projected": seen}
    write_json("cameras", out)


PARTS = {
    "primitives": primitives,
    "palette": palettes,
    "interface": interface,
    "lettering": lettering,
    "cameras": cameras,
}

if __name__ == "__main__":
    pygame.display.init()
    pygame.display.set_mode((320, 180))
    os.chdir(REPO)
    for part in sys.argv[1:] or PARTS:
        PARTS[part]()
        print(part)
