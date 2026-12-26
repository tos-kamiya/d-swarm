# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001  (Blender script full of coordinates, not a package)
"""Model the bosses of the enemy stronghold and the round columns of its second room.

The commands are those of assets/enemy/build_enemies.py, with this script instead. The square towers of the first
room are in assets/planet/build_planet.py, as they are the energy towers of the planet.

Axes: +Y is forward (toward the player) and +Z is up. The export turns them into the game's +Z forward and +Y up.
The three bosses share their structure: an eye in a dark core, held between white shells. There are as many shells as
pods, and they lie between the pods, which come close to the core when the boss squeezes past a pillar.
"""

from __future__ import annotations

import math
import sys
from itertools import pairwise
from pathlib import Path

from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_kit import MIRROR, around_up, block, box, cage, place, polar, run, tube

from dswarm.cover import COLUMN_RADIUS, GUN_COLUMN_NOTCHES, GUN_COLUMN_RADIUS
from dswarm.tuning import GUN_COLUMN_GUN_SIDE, STRONGHOLD_VAULT_HEIGHT, STRONGHOLD_WALL_HEIGHT

# --- Bosses ---


def add_eye(radius, y, sides=8):
    """Add the eye that looks at the player, in a dark socket."""
    tube("machine", (0, y - 1.1, 0), (0, y, 0), radius * 1.75, radius * 1.45, sides=sides)
    tube("black", (0, y - 0.1, 0), (0, y + 0.12, 0), radius * 1.25, radius * 1.15, sides=sides)
    tube("lamp", (0, y, 0), (0, y + 0.3, 0), radius, radius * 0.55, sides=sides)


def between_pods(count):
    """Return the turns that bring something at the top to the gaps between the pods, the first of which is at +X."""
    return tuple(Matrix.Rotation(-(math.tau * (i + 0.5) / count - math.pi / 2), 4, "Y") for i in range(count))


def mirrored(points):
    return [(s * x, y, z) for x, y, z in points for s in (-1, 1)]


def add_engine(y, radius):
    """Add the drive on the far side."""
    tube("machine", (0, y, 0), (0, y + 1.0, 0), radius * 0.85, radius * 1.25)
    tube("lamp", (0, y - 0.05, 0), (0, y + 0.1, 0), radius * 0.6)


def build_warden():
    """The guard of the first room: an eye behind three broad shields."""
    tube("machine", (0, -1.9, 0), (0, 0.1, 0), 1.5, 2.2, sides=6)
    tube("machine", (0, 0.1, 0), (0, 1.3, 0), 2.2, 1.6, sides=6)
    add_eye(0.85, 1.6)
    add_engine(-2.7, 1.2)
    turns = between_pods(3)
    shield = [(1.05, 1.7, 1.35), (2.2, 0.75, 1.75), (1.9, 0.0, 3.55), (0.75, 0.2, 4.2)]
    shield += [(0.9, 0.7, 1.35), (2.0, -0.35, 1.75), (1.75, -0.7, 3.4), (0.7, -0.6, 4.05)]
    block("ceramic", mirrored(shield), turns)
    # Lit slit in each shield, and a rear plate
    block("black", mirrored([(0.26, 1.35, 1.95), (0.26, 0.55, 3.45), (0.26, 0.9, 1.95), (0.26, 0.1, 3.45)]), turns)
    block("lamp", mirrored([(0.10, 1.41, 2.1), (0.10, 0.63, 3.3), (0.10, 1.0, 2.1), (0.10, 0.2, 3.3)]), turns)
    rear = [(0.7, -0.9, 1.6), (1.5, -1.0, 1.7), (0.6, -2.6, 1.15), (0.6, -1.0, 2.6), (0.4, -2.4, 1.7)]
    block("ceramic", mirrored(rear), turns)
    # Guide lines
    cage([turn @ Vector((x, 0.3, 4.3)) for turn in turns for x in (-1.9, 1.9)] + [(0, 2.9, 0), (0, -3.1, 0)])


def build_crusher():
    """The brute of the second room: four thick claws that reach forward around its eye."""
    tube("machine", (0, -2.0, 0), (0, 0.6, 0), 1.9, 2.4)
    add_eye(0.8, 1.2)
    add_engine(-2.8, 1.4)
    turns = between_pods(4)
    arm = [(0.95, -1.6, 1.6), (1.15, -1.2, 2.9), (0.95, 0.8, 1.9), (1.15, 0.6, 3.9), (0.8, -0.9, 3.6)]
    block("ceramic", mirrored(arm), turns)
    joint = [(0.7, 0.5, 2.1), (0.7, 0.5, 3.6), (0.7, 1.3, 2.2), (0.7, 1.3, 3.5)]
    block("machine", mirrored(joint), turns)
    claw = [(1.05, 1.0, 2.1), (1.15, 1.0, 3.95), (0.8, 2.3, 1.85), (0.8, 2.4, 3.4), (0.22, 4.1, 1.2)]
    block("ceramic", mirrored(claw), turns)
    # Lit wrists
    box("lamp", (0, 0.88, 3.52), (0.9, 0.22, 0.2), turns)
    # Guide lines
    cage([turn @ Vector((0, y, z)) for turn in turns for y, z in ((4.4, 2.0), (0.8, 5.0), (-3.0, 2.2))])


def build_overmind():
    """The mind of the stronghold: a big lit core inside a star of five shells, with a second ring behind."""
    tube("machine", (0, -2.2, 0), (0, -0.2, 0), 2.0, 2.7, sides=10)
    tube("machine", (0, -0.2, 0), (0, 0.7, 0), 2.7, 2.3, sides=10)
    tube("lamp", (0, 0.6, 0), (0, 1.5, 0), 1.9, 1.5, sides=10)
    tube("lamp", (0, 1.5, 0), (0, 2.1, 0), 1.5, 0.7, sides=10)
    add_engine(-3.1, 1.5)
    turns = between_pods(5)
    # Dark ribs hold the core
    rib = [(0.2, 0.5, 2.5), (0.2, 1.7, 1.75), (0.2, 2.35, 0.55), (0.2, 2.1, 0.45), (0.2, 0.5, 1.7)]
    block("machine", mirrored(rib), turns)
    tube("machine", (0, 2.0, 0), (0, 2.5, 0), 0.62, 0.45, sides=10)
    petal = [(0.8, 1.35, 2.0), (1.35, 0.35, 2.3), (1.1, 0.0, 3.6), (0.12, -0.6, 5.0)]
    petal += [(0.7, 0.5, 2.0), (1.2, -0.45, 2.3), (0.95, -0.6, 3.5)]
    block("ceramic", mirrored(petal), turns)
    # Second ring behind, over the paths of the pods
    behind = tuple(turn @ Matrix.Rotation(math.pi / 5, 4, "Y") for turn in turns)
    fin = [(0.75, -0.9, 1.9), (0.85, -1.3, 2.6), (0.1, -3.4, 3.3), (0.6, -2.4, 1.7)]
    block("ceramic", mirrored(fin), behind)
    box("lamp", (0, -0.55, 2.72), (0.7, 0.3, 0.12), behind)
    # Guide lines
    cage([*(turn @ Vector((0, -0.6, 5.2)) for turn in turns), (0, 2.8, 0), (0, -3.4, 0)])


def build_pod():
    """A gun that circles the boss: a short barrel between two white shells."""
    tube("machine", (0, -1.0, 0), (0, 0.6, 0), 0.62, 0.72)
    tube("black", (0, 0.5, 0), (0, 1.35, 0), 0.36, 0.32)
    tube("lamp", (0, 1.2, 0), (0, 1.41, 0), 0.22)
    shell = [
        (0.24, 1.0, 0.5),
        (0.24, 1.0, -0.5),
        (0.24, -1.1, 0.8),
        (0.24, -1.1, -0.8),
        (0.24, 0.0, 1.15),
        (0.24, 0.0, -1.15),
    ]
    shell += [(1.25, 0.1, 0.45), (1.25, 0.1, -0.45), (1.1, -0.9, 0.35), (1.1, -0.9, -0.35)]
    block("ceramic", [(x + 0.1, y, z) for x, y, z in shell], MIRROR)
    tube("lamp", (0, -1.12, 0), (0, -0.95, 0), 0.42)
    cage([(1.5, 0, 0), (-1.5, 0, 0), (0, 0, 1.4), (0, 0, -1.4), (0, 1.6, 0), (0, -1.35, 0)])


# --- Columns of the second room ---

HEIGHT = STRONGHOLD_WALL_HEIGHT + STRONGHOLD_VAULT_HEIGHT
SIDES = 12
THIN_SEGMENT = 2.5


def hexagon(radius, z):
    return [(*polar(radius, d + 180 / SIDES, 0)[::2], z) for d in range(0, 360, 60)]


def add_drum(radius, low, high):
    """Add a segment of dark armor plates around the machinery of a column."""
    # Only strips behind the joints, as nothing else of the machinery can be seen
    strips = around_up(SIDES // 2, 180 / (SIDES // 2))
    box("machine", (radius - 0.32, 0, (low + high) / 2), (0.1, 0.5, high - low), strips)
    gap = 0.10
    for turn in around_up(SIDES // 2):
        # Each plate covers two of the twelve sides
        points = [
            turn @ Vector((r * math.cos(t), r * math.sin(t), z))
            for r, inset in ((radius, 0.05), (radius - 0.35, 0.05))
            for t in (-math.pi / 6 + inset, 0, math.pi / 6 - inset)
            for z in (low + gap, high - gap)
        ]
        block("armor", points)


def add_collar(radius, z):
    tube("black", (0, 0, z - 0.45), (0, 0, z + 0.45), radius - 0.08, sides=SIDES)
    # Only a rim, as the game cuts the columns open where they pass the player
    half = math.pi / SIDES
    side = (0.12, 2 * (radius - 0.03) * math.sin(half), 0.2)
    box("lamp", ((radius - 0.03) * math.cos(half) - 0.06, 0, z), side, around_up(SIDES))


def column_guides(radius, low, high):
    cage([p for z in (low, high) for p in hexagon(radius + 0.35, z)])


def build_column():
    """A shield of the second room: plates of dark armor around a conduit, with lit joints."""
    joints = (0.45, 11.0, 22.5, HEIGHT - 0.45)
    for low, high in pairwise(joints):
        add_drum(COLUMN_RADIUS, low + 0.45, high - 0.45)
    for z in joints:
        add_collar(COLUMN_RADIUS, z)
    column_guides(COLUMN_RADIUS, 0.05, HEIGHT - 0.05)


def build_gun_column():
    """The column that rises out of the floor, with two niches on its front half for two guns each."""
    radius = GUN_COLUMN_RADIUS
    solid = [(0.0, GUN_COLUMN_NOTCHES[0][0])]
    solid += [(below[1], above[0]) for below, above in pairwise(GUN_COLUMN_NOTCHES)]
    solid += [(GUN_COLUMN_NOTCHES[-1][1], HEIGHT)]
    for bottom, top in solid:
        for z in (bottom + 0.45, top - 0.45):
            add_collar(radius, z)
        if top - bottom > THIN_SEGMENT:
            add_drum(radius, bottom + 0.9, top - 0.9)
        else:  # Too thin for plates
            tube("black", (0, 0, bottom + 0.9), (0, 0, top - 0.9), radius - 0.3, sides=SIDES)
        column_guides(radius, max(0.05, bottom), min(HEIGHT - 0.05, top))
    for low, high in GUN_COLUMN_NOTCHES:
        add_gun_niche(radius, low, high)


def add_gun_niche(radius, low, high):
    # Rear half behind the niche. The forward direction +Y is open
    half = [math.pi + math.pi * i / 6 for i in range(7)]
    block("armor", [(radius * math.cos(t), min(-0.12, radius * math.sin(t)), z) for t in half for z in (low, high)])
    block("machine", [(s * (radius - 0.25), y, z) for s in (-1, 1) for y in (-0.6, -0.02) for z in (low, high)])
    # Mounts of the guns, lit from both ends of the niche
    middle = (low + high) / 2
    for s in (-1, 1):
        box("black", (s * GUN_COLUMN_GUN_SIDE, -0.05, middle), (2.3, 0.14, high - low - 2.0))
        for z in (low + 0.5, high - 0.5):
            box("lamp", (s * GUN_COLUMN_GUN_SIDE, 0.0, z), (1.7, 0.08, 0.16))


# --- Previews of what the game puts together ---


def add_pods(count, reach):
    for i in range(count):
        t = math.tau * i / count
        place(build_pod, (reach * math.cos(t), 0, reach * math.sin(t)))


def build_warden_scene():
    build_warden()
    add_pods(3, 5.0)


def build_crusher_scene():
    build_crusher()
    add_pods(4, 5.4)


def build_overmind_scene():
    build_overmind()
    add_pods(5, 5.8)


# Builder, radius that the preview has to show, and color of the guide lines as displayed
STRONGHOLD = {
    "warden": (build_warden, 3.9, (0.72, 0.78, 1.0)),
    "crusher": (build_crusher, 4.0, (1.0, 0.30, 0.36)),
    "overmind": (build_overmind, 4.5, (0.86, 0.52, 1.0)),
    "boss_pod": (build_pod, 1.6, (1.0, 0.85, 0.42)),
    "column": (build_column, 15.0, (0.92, 0.72, 0.60)),
    "gun_column": (build_gun_column, 15.0, (0.92, 0.72, 0.60)),
    "warden_scene": (build_warden_scene, 5.4, (0.72, 0.78, 1.0)),
    "crusher_scene": (build_crusher_scene, 5.6, (1.0, 0.30, 0.36)),
    "overmind_scene": (build_overmind_scene, 6.2, (0.86, 0.52, 1.0)),
}
SCENES = ("warden_scene", "crusher_scene", "overmind_scene")
CENTERS = {"column": (0, 0, HEIGHT / 2), "gun_column": (0, 0, HEIGHT / 2)}
# Distance at which surfaces darken each other, where the default is too small for the size of the model
OCCLUSION_REACH = {"warden": 0.8, "crusher": 0.8, "overmind": 0.9, "column": 1.0, "gun_column": 1.2}

# Shapes with sequences in dswarm.wreck, and what their wrecks are built from
WRECKS = {
    "warden": build_warden,
    "crusher": build_crusher,
    "overmind": build_overmind,
    "boss_pod": build_pod,
}

run(STRONGHOLD, centers=CENTERS, preview_only=SCENES, reach=OCCLUSION_REACH, wrecks=WRECKS)
