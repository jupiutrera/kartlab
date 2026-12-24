"""Frames of the whole 3D world on the bridge track, with karts over it and under it."""

import math
import os

import generate_mundo as m
import pygame

pygame.display.init()
pygame.display.set_mode((320, 180))
os.chdir(m.base.REPO)
track = m.resolve_track("tracks/ocho_puente.json")
lv = track.levels


def camera(lens, s, z=0.0, turn=0.002):
    x, y, heading = track.pose_at(s)
    heading += turn
    back = m.BEHIND[lens]
    return [x - back * math.cos(heading), y - back * math.sin(heading), heading, z]


def kart(s, lateral=0.0, ramp=0):
    spec = m.kart(track, s % track.length, lateral, ramp=ramp, label=f"K{ramp}")
    spec["ground"] = float(track.height_at(s % track.length)) if abs(s - lv.s_over) < 60 else 0.0
    return spec


crowd = [
    kart(lv.s_over - 30, 1.0, 0), kart(lv.s_over, -2.0, 1), kart(lv.s_over + 4, 2.0, 2),
    kart(lv.s_under - 12, 0.0, 3), kart(lv.s_under + 1, 1.5, 4), kart(lv.s_under + 14, -1.0, 5),
]  # fmt: skip
duck = lv.ceiling - 0.4 - m.CHASE.height
scenes = []
world = m.WorldRenderer(track, m.CHASE)  # seed 0, as the Rust test builds it
spots = [
    ("chase", lv.s_over - 40, None), ("chase", lv.s_over - 6, None), ("chase", lv.s_over + 3, None),
    ("chase", lv.s_under - 40, 0.0), ("chase", lv.s_under - 16, 0.0), ("chase", lv.s_under, duck),
    ("chase", lv.s_under + 5, duck), ("broadcast", lv.s_over - 10, None),
    ("broadcast", lv.s_under - 10, 0.0), ("chase", lv.s_over - 90, None),
]  # fmt: skip
for number, (lens, s, z) in enumerate(spots):
    for variant in ("day", "night"):
        height = float(track.height_at(s)) if z is None else z
        scene = {"name": f"bridge-{number}-{variant}", "lens": lens, "variant": variant,
                 "light": False, "pose": camera(lens, s, height), "karts": crowd, "now": 1.0,
                 "track": "tracks/ocho_puente.json"}  # fmt: skip
        m.draw(world, scene)
        scene["hash"] = m.fnv(world.world_array().tobytes())
        scenes.append(scene)
m.base.write_json("bridge_world", {"textures": {}, "frames": scenes})
