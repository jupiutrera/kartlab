# ruff: noqa: E402, I001
"""Record what the Python version paints of the bridge and of the top-down view.

Run from the root of the repository, with all the parts or only some:

    uv run python crates/kart-render/tests/golden/generate_puente.py [bridge] [topdown] [gallery]
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import os
import sys
from pathlib import Path

# The generator of this crate, under another name: the one of kart-core is also "generate".
_spec = importlib.util.spec_from_file_location(
    "render_golden", Path(__file__).with_name("generate.py")
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)  # pins the start line rule and puts src in the path

import pygame

from kartlab.render.bridge import BridgeRenderer
from kartlab.render.camera import BROADCAST, CHASE, CameraPose
from kartlab.render.floor import Projection
from kartlab.render.palette import game_palette
from kartlab.render.scene import SUN
from kartlab.render.topdown import TopDownView
from kartlab.show import gallery
from kartlab.sim.drift import DriftState
from kartlab.sim.kart import KartState
from kartlab.sim.tracksets import resolve_track

# The tiles of a sheet of pictures, left to right and top to bottom.
COLUMNS = 8


def sheet(tiles: list[pygame.Surface], columns: int = COLUMNS) -> pygame.Surface:
    width, height = tiles[0].get_size()
    out = pygame.Surface((columns * width, math.ceil(len(tiles) / columns) * height))
    for k, tile in enumerate(tiles):
        out.blit(tile, ((k % columns) * width, (k // columns) * height))
    return out


# -- the bridge ------------------------------------------------------------------------------

BACKGROUND = 30  # a flat ink behind the bridge
LENSES = {"chase": CHASE, "broadcast": BROADCAST}
KART_INKS = (16, 47, 52, 41, 9)
SKEW = 0.002  # rad


def bridge_poses(track):
    """(name, lens, x, y, heading, z): all the places worth looking from."""
    lv = track.levels
    poses = []

    def along(name, s, back=0.0, lateral=0.0, z=None, lens="chase", turn=0.0, road=True):
        x, y, heading = track.pose_at(s, lateral)
        h = heading + turn
        if z is None:
            z = lv.height_at(s % track.length) if road else 0.0
        poses.append((name, lens, x - back * math.cos(h), y - back * math.sin(h), h, z))

    reach, deck = lv.reach, lv.deck_half
    duck = lv.ceiling - 0.4 - CHASE.height
    # Up one ramp, over the deck and down the other.
    for k, d in enumerate((-reach - 15, -reach + 3, -deck - 12, -deck - 4)):
        along(f"ramp up {k}", lv.s_over + d, back=8, lateral=(0, 1.5, -2, 3)[k])
    for d in (-6.0, 0.0, 7.0):
        along(f"deck {d:.0f}", lv.s_over + d, back=8)
    along("deck from its edge", lv.s_over - 2, back=4, lateral=4.5)
    along("deck across", lv.s_over, back=6, turn=0.9, z=lv.deck_height)
    for d in (deck + 3, deck + 18):
        along(f"ramp down {d:.0f}", lv.s_over + d, back=8)
    along("ramp backwards", lv.s_over + reach + 6, back=8, turn=math.pi, road=False)
    along("deck backwards", lv.s_over + 5, back=8, turn=math.pi)
    # Facing the mouths of the tunnel, near and far.
    for d in (150, 95, 60, 40, 24, 16, 11, 8):
        along(f"mouth at {d}", lv.s_under - d, road=False)
    along("mouth from the side of the road", lv.s_under - 18, lateral=4.5, road=False)
    along("mouth at an angle", lv.s_under - 20, turn=0.35, road=False)
    for d in (14, 34, 70):
        along(f"other mouth at {d}", lv.s_under + d, turn=math.pi, road=False)
    # Inside.
    for d in (-6.0, -2.0, 0.0, 3.0, 7.0):
        along(f"inside {d:.0f}", lv.s_under + d, z=duck)
    along("inside looking at a wall", lv.s_under, z=duck, turn=0.8)
    along("inside looking back", lv.s_under + 2, z=duck, turn=math.pi)
    along("under the deck, half ducked", lv.s_under - 5.5, z=duck / 2)
    # The painted lines and the far halves from a long way off.
    for d in (130, 190):
        along(f"bridge at {d}", lv.s_over - d, road=False)
    # From the side, on the grass around the crossing.
    cx, cy, upper = track.pose_at(lv.s_over)
    for k, (angle, far, turn) in enumerate(
        (
            (90, 16, 0.0),
            (90, 34, 0.2),
            (-90, 24, 0.0),
            (55, 28, -0.3),
            (-130, 40, 0.1),
            (140, 70, 0),
        )
    ):
        a = upper + math.radians(angle)
        x, y = cx + far * math.cos(a), cy + far * math.sin(a)
        poses.append((f"side {k}", "chase", x, y, a + math.pi + turn, 0.0))
    # From the height of the broadcast camera.
    for k, (d, turn) in enumerate(((-55, 0.0), (-25, 0.0), (0, 0.6), (30, math.pi))):
        along(f"broadcast over {k}", lv.s_over + d, back=28, lens="broadcast", turn=turn)
    for d, turn in ((-40, 0.0), (-12, 0.0), (20, math.pi)):
        along(
            f"broadcast under {d}", lv.s_under + d, back=28, lens="broadcast", turn=turn, road=False
        )
    a = upper + math.radians(100)
    poses.append(
        (
            "broadcast side",
            "broadcast",
            cx + 30 * math.cos(a),
            cy + 30 * math.sin(a),
            a + math.pi,
            0,
        )
    )
    return poses


def bridge() -> None:
    track = resolve_track("tracks/ocho_puente.json")
    colours = game_palette()
    surface = pygame.Surface((320, 180))
    variant = "day"

    def rgb(ink, fog):
        index = int(colours.fog_table(variant)[fog * 64 + ink])
        return tuple(int(c) for c in colours.rgb[index])

    renderer = BridgeRenderer(track, surface, rgb, SUN)
    poses = bridge_poses(track)
    views = []
    tiles = []
    for number, (name, lens_name, x, y, heading, z) in enumerate(poses):
        lens = LENSES[lens_name]
        # Exactly along a road both its sides are as deep as each other and rounding noise
        # picks the far one, differently in every maths library: never quite along it.
        heading += SKEW
        lights = ["day", "night"] + (["sunset"] if number % 7 == 0 else [])
        for variant in lights:
            renderer.set_variant(variant)
            pose = CameraPose(x, y, heading, z)
            parts = renderer.prepare(pose, Projection(320, 180, lens), lens)
            parts.sort(key=lambda d: (-d[0], d[1]))
            surface.fill(tuple(int(c) for c in colours.rgb[BACKGROUND]))
            for _, _, (fn, *args) in parts:
                fn(*args)
            tiles.append(surface.copy())
            views.append(
                {
                    "name": name,
                    "lens": lens_name,
                    "variant": variant,
                    "pose": [x, y, heading, z],
                    "parts": [[float(depth), order] for depth, order, _ in parts],
                    "inside": bool(renderer.camera_in_tunnel),
                    "bias": renderer.kart_bias(pose),
                }
            )
    base.write_json("bridge", {"columns": COLUMNS, "views": views})
    base.write_png("bridge", sheet(tiles))


# -- the top-down view -----------------------------------------------------------------------

TOP_TRACKS = {
    "harbor": "harbor",
    "eval7": "eval:7",
    "eight": "tracks/ocho.json",
    "bridge": "tracks/ocho_puente.json",
}


def drifts():
    """A sweep at every stage and the push after it."""
    return [
        DriftState(active=True, direction=1.0, time=0.1),
        DriftState(active=True, direction=-1.0, time=1.3),
        DriftState(active=True, direction=1.0, time=3.03),
        DriftState(push_left=1.1, push_total=1.2, push_speed=6.0, push_id=3),
        DriftState(push_left=0.3, push_total=0.9, push_speed=2.5, push_id=8),
    ]


def top_scene(track, s, follow, size):
    """Five karts a few metres apart around arc position s, one of each sweep, and a trail."""
    karts = []
    for k, drift in enumerate(drifts()):
        at = (s + 9.0 * k) % track.length
        x, y, heading = track.pose_at(at, (-3.0, 2.0, 0.0, 3.0, -2.0)[k])
        heading += (0.0, 0.5, -0.4, 2.2, 0.1)[k]
        road = 0.0 if track.levels is None else float(track.levels.height_at(at))
        lift = 0.5 if k == 1 else 0.0
        karts.append((x, y, heading, KART_INKS[k], lift, road, drift))
    camera = track.pose_at(s + 18.0)[:2]
    trail = [track.pose_at(s - 60.0 + 3.0 * i, 1.0)[:2] for i in range(21)]
    return {"follow": follow, "size": size, "camera": camera, "karts": karts, "trail": trail}


def topdown() -> None:
    data = {}
    for name, choice in TOP_TRACKS.items():
        track = resolve_track(choice)
        lv = track.levels
        if lv is not None:  # on the ramps and the deck, and in the tunnel
            spots = [lv.s_over - 25.0, lv.s_over - 4.0, lv.s_under - 20.0, lv.s_under - 4.0]
        elif track.crossings:
            spots = [track.crossings[0].s_a - 20.0, track.crossings[0].s_b - 20.0, 5.0, 300.0]
        else:
            spots = [5.0, 0.23 * track.length, 0.51 * track.length, 0.78 * track.length]
        scenes = [top_scene(track, s, True, (320, 180)) for s in spots]
        scenes += [top_scene(track, s, False, (320, 180)) for s in spots[::2]]
        scenes += [top_scene(track, spots[1], k, (224, 180)) for k in (True, False)]
        tiles = []
        views = {}
        for scene in scenes:
            size = scene["size"]
            view = views.get(size) or views.setdefault(size, TopDownView(track, size, pixel=True))
            karts = [
                (KartState(x, y, h), colour(ink), lift, drift, road)
                for x, y, h, ink, lift, road, drift in scene["karts"]
            ]
            tile = pygame.Surface((320, 180))
            target = tile.subsurface(pygame.Rect((0, 0), size))
            view.draw(target, karts, scene["camera"], scene["follow"], scene["trail"])
            scene["at"] = view.to_screen(*scene["camera"])
            tiles.append(tile)
        for scene in scenes:
            scene["karts"] = [
                [x, y, h, ink, lift, road, dataclasses.asdict(d) | {"params": None}]
                for x, y, h, ink, lift, road, d in scene["karts"]
            ]
        view = views[(320, 180)]
        data[name] = {"track": choice, "scenes": scenes}
        base.write_png(f"topdown_{name}", sheet(tiles, 2))
        base.write_png(f"map_{name}", view.follow_map.surface)
    base.write_json("topdown", data)


def colour(ink):
    return tuple(int(c) for c in game_palette().rgb[ink])


# -- the gallery of tracks -------------------------------------------------------------------


def gallery_picture() -> None:
    out = base.REPO / "crates" / "kartlab" / "tests" / "golden" / "gallery.png"
    gallery.main(["--showcase", "--out", str(out)])
    pygame.display.init()
    pygame.display.set_mode((320, 180))


PARTS = {"bridge": bridge, "topdown": topdown, "gallery": gallery_picture}

if __name__ == "__main__":
    pygame.display.init()
    pygame.display.set_mode((320, 180))
    os.chdir(base.REPO)
    for part in sys.argv[1:] or PARTS:
        PARTS[part]()
        print(part)
