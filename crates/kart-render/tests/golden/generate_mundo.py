# ruff: noqa: E402
"""Record what the Python version paints of the pseudo-3D world, for ``tests/world.rs``.

    uv run python crates/kart-render/tests/golden/generate_mundo.py

``mundo.json`` holds the scenes (so both versions draw exactly the same numbers), a hash of every
frame, the scenery and hashes of the floor textures. A few frames are also kept as pictures.
Particles are left out: their normal draws differ between the two versions.
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pygame

# Both golden folders call their script ``generate.py``: load the one next door by another name.
# It puts ``src`` on the path and patches the start line rule.
_spec = importlib.util.spec_from_file_location(
    "render_golden", Path(__file__).with_name("generate.py")
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

import kartlab.render.scene as scene_module
from kartlab.render.camera import BROADCAST, CHASE, TOP, CameraPose
from kartlab.render.scene import KartVisual, WorldRenderer
from kartlab.render.sprites import SpriteBank
from kartlab.sim.kart import KartState
from kartlab.sim.tracksets import resolve_track


def _roomier_side(*values, key=None):
    """``max`` for the scene: on a straight both sides of the grandstand have the same room, and
    the Rust version does not let the rounding of the track decide (it takes the first)."""
    if key is None:
        return max(*values)
    (room,) = values
    return 1.0 if room[1.0] > room[-1.0] + 1e-6 else -1.0


scene_module.max = _roomier_side
SpriteBank.BUDGET_MS = math.inf  # every sprite at its own size, however long it takes
LENSES = {"chase": CHASE, "broadcast": BROADCAST, "top": TOP}
BEHIND = {"chase": 8.0, "broadcast": 28.0, "top": 0.0}
TRACKS = ["harbor", "canyon", "plateau", "eval:7"]
# The frames also kept as pictures, to look at them and to see where a difference is.
PICTURES = {
    "harbor-chase-day",
    "canyon-broadcast-sunset",
    "plateau-top-night",
    "eval7-chase-night-light",
    "raised-3.5",
    "karts-day",
    "karts-night-light",
    "karts-broadcast",
    "karts-top",
    "ghosts-day",
    "ghosts-night",
    "airborne",
    "rays-chase",
    "skids",
}
STRIP = 128


def fnv(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def camera(track, lens: str, s: float, z: float = 0.0) -> list[float]:
    """A camera looking along the road from behind arc position ``s``."""
    x, y, heading = track.pose_at(s)
    if lens == "top":
        heading = math.pi / 2
    back = BEHIND[lens]
    return [x - back * math.cos(heading), y - back * math.sin(heading), heading, z]


def kart(track, s, lateral=0.0, turn=0.0, **extra) -> dict:
    x, y, heading = track.pose_at(s, lateral)
    return {"pose": [x, y, heading + turn], **extra}


def visual(spec: dict) -> KartVisual:
    state = KartState(*spec["pose"])
    state.vx, state.vy = spec.get("velocity", (0.0, 0.0))
    return KartVisual(
        state,
        spec.get("ramp", 0),
        label=spec.get("label"),
        ghost=spec.get("ghost", False),
        lift=spec.get("lift", 0.0),
        ground=spec.get("ground", 0.0),
        trail=[tuple(p) for p in spec.get("trail", [])],
    )


def scenes(tracks) -> list[dict]:
    out = []

    def add(name, track, lens, pose, variant="day", light=False, karts=(), now=0.0, **extra):
        out.append(
            {
                "name": name,
                "track": track,
                "lens": lens,
                "variant": variant,
                "light": light,
                "pose": pose,
                "karts": list(karts),
                "now": now,
                **extra,
            }  # fmt: skip
        )

    for i, name in enumerate(TRACKS):
        track = tracks[name]
        short = name.replace(":", "")
        for j, lens in enumerate(LENSES):
            pose = camera(track, lens, 60.0 + 170.0 * j + 40.0 * i)
            for variant in ("day", "sunset", "night"):
                for light in (False, True):
                    suffix = "-light" if light else ""
                    add(f"{short}-{lens}-{variant}{suffix}", name, lens, pose, variant, light,
                        now=3.7 * i + j)  # fmt: skip

    harbor = tracks["harbor"]
    # Cameras above and below their lens: the floor tables are scaled and the mipmaps move.
    for z in (3.5, -1.5, 9.0):
        add(f"raised-{z}", "harbor", "chase", camera(harbor, "chase", 210.0, z))
    # Many headings, for the panorama.
    for k in range(6):
        pose = camera(harbor, "chase", 20.0)
        pose[2] = -3.0 + 1.2 * k
        add(f"turn-{k}", "harbor", "chase", pose, ("day", "sunset", "night")[k % 3], now=41.3 * k)

    s = 100.0
    crowd = [
        kart(harbor, s, 0.0, 0.0, ramp=0, label="Manual"),
        kart(harbor, s + 3.0, 2.4, 0.9, ramp=1, label="1,5 M pasos"),
        kart(harbor, s + 3.0, -2.4, -1.7, ramp=2, label="Récord"),
        kart(harbor, s + 9.0, 1.0, 2.9, ramp=3),
        kart(harbor, s + 16.0, -3.0, 1.6, ramp=4, label="Cuatro"),
        kart(harbor, s + 27.0, 3.0, -0.6, ramp=5, label="Cinco"),
        kart(harbor, s + 27.4, 2.6, 0.4, ramp=6, label="Seis"),
        kart(harbor, s + 55.0, 0.0, 0.2, ramp=7),
        kart(harbor, s + 120.0, 0.0, 0.2, ramp=9),
    ]
    add("karts-day", "harbor", "chase", camera(harbor, "chase", s), karts=crowd)
    add("karts-night-light", "harbor", "chase", camera(harbor, "chase", s), "night", True, crowd)
    add("karts-broadcast", "harbor", "broadcast", camera(harbor, "broadcast", s + 12), karts=crowd)
    add("karts-top", "harbor", "top", camera(harbor, "top", s + 12), "sunset", karts=crowd)
    add("karts-close", "harbor", "chase", camera(harbor, "chase", s + 5.5), karts=crowd[:4])
    ghosts = [
        kart(harbor, s + 4.0, 1.5, 0.3, ramp=1, ghost=True, label="Fantasma",
             trail=[list(harbor.pose_at(s + 3.0 - 0.8 * k, 1.5)[:2]) for k in range(14)]),
        kart(harbor, s + 5.0, 1.2, 0.0, ramp=4, ghost=True),
        kart(harbor, s + 30.0, 0.0, 0.0, ramp=2, ghost=True),
        kart(harbor, s + 1.0, -1.5, 0.0, ramp=0),
    ]  # fmt: skip
    add("ghosts-day", "harbor", "chase", camera(harbor, "chase", s), karts=ghosts)
    add("ghosts-night", "harbor", "chase", camera(harbor, "chase", s), "night", karts=ghosts)
    airborne = [
        kart(harbor, s, -2.0, 0.0, ramp=0, lift=0.1),
        kart(harbor, s + 2.0, 0.5, 0.4, ramp=1, lift=0.5, label="Aire"),
        kart(harbor, s + 4.0, 2.5, 0.0, ramp=2, lift=1.4),
        kart(harbor, s + 12.0, 0.0, 0.0, ramp=3, ground=2.0),
        kart(harbor, s + 20.0, -2.0, 0.0, ramp=4, ground=1.0, lift=0.3),
    ]
    add("airborne", "harbor", "chase", camera(harbor, "chase", s), karts=airborne)
    lengths = [4.0, 9.0, 14.0, 22.0, 35.0, 60.0, 41.0, 27.0, 18.0, 6.0, 2.0]
    x, y, heading = harbor.pose_at(s)
    rays = {"x": x, "y": y, "heading": heading, "ground": 0.0, "range": 60.0,
            "angles": [float(a) for a in np.linspace(-math.pi / 2, math.pi / 2, 11)],
            "lengths": lengths}  # fmt: skip
    for lens in LENSES:
        add(f"rays-{lens}", "harbor", lens, camera(harbor, lens, s),
            karts=[kart(harbor, s)], rays=rays)  # fmt: skip
    # A skid: the marks are stamped before the frame.
    skids = []
    for k in range(40):
        item = kart(harbor, 300.0 + 0.35 * k, -2.0 + 0.1 * k, 0.5)
        heading = item["pose"][2]
        item["velocity"] = [-math.sin(heading) * 5.0, math.cos(heading) * 5.0]
        skids.append(item)
    add("skids", "harbor", "chase", camera(harbor, "chase", 303.0),
        karts=[kart(harbor, 314.0, 2.0)], skids=skids)  # fmt: skip
    return out


def draw(world: WorldRenderer, scene: dict) -> None:
    for item in scene.get("skids", []):
        world.update_effects([visual(item)], 1 / 60)
    assert not world.particles.items
    world.set_variant(scene["variant"])
    world.set_light_mode(scene["light"])
    world.set_lens(LENSES[scene["lens"]])
    world.show_rays, world.ray_lengths = [], None
    rays = scene.get("rays")
    if rays is not None:
        world.show_rays = [(rays["x"], rays["y"], rays["heading"])]
        world.ray_angles = np.array(rays["angles"])
        world.ray_lengths = np.array(rays["lengths"])
        world.ray_range, world.ray_ground = rays["range"], rays["ground"]
    world.render(CameraPose(*scene["pose"]), [visual(k) for k in scene["karts"]], scene["now"])


def texture_record(world: WorldRenderer) -> dict:
    base_level = world.texture.levels[0]
    return {
        "origin": [float(v) for v in world.texture.origin],
        "sizes": [[lvl.shape[1], lvl.shape[0]] for lvl in world.texture.levels],
        "strips": [
            fnv(base_level[r : r + STRIP].tobytes()) for r in range(0, len(base_level), STRIP)
        ],  # fmt: skip
        "mips": [fnv(lvl.tobytes()) for lvl in world.texture.levels[1:]],
        "props": [[p.kind, p.x, p.y, p.seed] for p in world.props],
    }


def main() -> None:
    pygame.display.init()
    pygame.display.set_mode((320, 180))
    os.chdir(base.REPO)
    tracks = {name: resolve_track(name) for name in [*TRACKS, "tracks/ocho.json"]}
    worlds = {name: WorldRenderer(track, CHASE) for name, track in tracks.items()}
    textures = {name: texture_record(world) for name, world in worlds.items()}
    frames = scenes(tracks)
    for scene in frames:
        world = worlds[scene["track"]]
        if "skids" in scene:  # they change the texture
            world = WorldRenderer(tracks[scene["track"]], CHASE)
        draw(world, scene)
        scene["hash"] = fnv(world.world_array().tobytes())
        if scene["name"] in PICTURES:
            base.write_png(f"mundo-{scene['name']}", world.world)
    base.write_json("mundo", {"textures": textures, "frames": frames})


if __name__ == "__main__":
    main()
