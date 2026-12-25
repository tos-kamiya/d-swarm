# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001, PLR2004  (Blender script full of coordinates, not a package)
"""Model the workstations of the arsenal, the second room of the enemy stronghold.

The commands are those of assets/enemy/build_enemies.py, with this script instead.

Every workstation holds half-built weapons of the earlier stages. They are the models of the other scripts with some
of their parts left out, so export this script again after changing those. Their lamps are still dark, which sets
them apart from the enemies that fight.

Axes: +Y is forward, away from the center of the room, and +Z is up from the floor.
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

from mathutils import Matrix, Vector

ASSETS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ASSETS), *(str(ASSETS / name) for name in ("enemy", "fleet", "planet", "stronghold"))]
import model_kit  # noqa: E402
from model_kit import LINES, STATE, M, block, box, run, strokes, tube  # noqa: E402

model_kit.run = lambda *_args, **_options: None  # The scripts below would run their own command lines
enemies, fleet, planet, bosses = (
    importlib.import_module(name) for name in ("build_enemies", "build_fleet", "build_planet", "build_stronghold")
)

PAD = 0.3  # Height of the platforms


def move(x, y, z):
    return Matrix.Translation((x, y, z))


def unfinished(build, position, fate, turn=None):
    """Add a weapon without some of its parts.

    fate gets the material and the center of each part. It returns whether the part is mounted already, or how far
    away it still hangs.
    """
    known, first = set(STATE.collection.objects), len(LINES)
    build()
    del LINES[first:]
    base = move(*position) @ (turn or Matrix())
    for obj in set(STATE.collection.objects) - known:
        material = obj.data.materials[0].name
        center = sum((v.co for v in obj.data.vertices), Vector()) / len(obj.data.vertices)
        found = fate(material, center)
        if found is False or material == "rock":
            STATE.collection.objects.unlink(obj)
            continue
        if material == "lamp":
            obj.data.materials[0] = M["black"]
        obj.data.transform(base if found is True else base @ found)


def add_platform(width, depth):
    """Add the dark platform of a workstation, with a lit edge at the front and at the rear."""
    w, d = width / 2, depth / 2
    outline = [(w, d - 1), (w - 1, d), (1 - w, d), (-w, d - 1), (-w, 1 - d), (1 - w, -d), (w - 1, -d), (w, 1 - d)]
    block("black", [(x, y, 0.0) for x, y in outline] + [(x * 0.97, y * 0.97, PAD) for x, y in outline])
    for s in (-1, 1):
        box("lamp", (0, s * (d * 0.97 - 0.25), PAD), (width - 3.0, 0.14, 0.1))
    strokes([(x, y, PAD) for x, y in outline], closed=True)


def add_arm(foot, elbow, tip):
    """Add a slender assembly arm: dark links between white joints, and a glowing tool."""
    foot, elbow, tip = Vector(foot), Vector(elbow), Vector(tip)
    tube("machine", foot, foot + Vector((0, 0, 0.7)), 0.75, 0.55)
    shoulder = foot + Vector((0, 0, 0.9))
    tube("ceramic", shoulder - Vector((0.45, 0, 0)), shoulder + Vector((0.45, 0, 0)), 0.42)
    tube("machine", shoulder, elbow, 0.26, 0.20, sides=6)
    tube("ceramic", elbow - Vector((0.32, 0, 0)), elbow + Vector((0.32, 0, 0)), 0.32)
    wrist = elbow.lerp(tip, 0.86)
    tube("machine", elbow, wrist, 0.18, 0.13, sides=6)
    tube("black", wrist, tip, 0.20, 0.08, sides=6)
    tube("lamp", tip - (tip - wrist).normalized() * 0.05, tip + (tip - wrist).normalized() * 0.12, 0.09, sides=6)


# --- High weapons, on the outer ring ---


def build_work_cannon():
    """The cannon of the laser tower with two of its four petals, and its cap on the ground."""
    add_platform(12.5, 9.0)

    def fate(material, c):
        if material != "ceramic":
            return True
        if c.z > 2.0:
            return move(4.6, 1.6, -4.85)
        return True if c.x < 0 else move(1.3, 0.9, 0.35) if c.y > 0 else False

    unfinished(enemies.build_laser_cannon, (-1.0, 0, PAD + 2.8), fate)
    add_arm((4.6, -2.4, PAD), (4.4, -0.8, 4.3), (3.0, 1.6, 3.6))


def build_work_howitzer():
    """Two howitzers: one waits for its second shell and its muzzle, the other for nearly everything."""
    add_platform(12.5, 8.0)

    def nearly(material, c):
        if material == "ceramic":
            return c.x > 0.5
        return material == "machine"

    unfinished(planet.build_howitzer, (-3.1, 0, PAD + 2.4), nearly)
    unfinished(planet.build_howitzer, (3.1, 0, PAD + 2.4), lambda m, c: m == "machine" and c.z < -0.2)
    # The muzzle lies between them
    tube("ceramic", (0, 1.6, PAD), (0, 1.6, PAD + 0.9), 0.66, 0.60)
    tube("black", (0, 1.6, PAD + 0.9), (0, 1.6, PAD + 0.93), 0.46)
    add_arm((0, -2.8, PAD), (-0.6, -1.4, 3.9), (-2.5, 0.2, 3.3))


def build_work_robot():
    """The mining robot with the shell on one side only."""
    add_platform(12.5, 8.0)

    def fate(material, c):
        # Without the shins of the bare side, their spikes would float
        return c.x > -0.1 or (material != "ceramic" and c.x > -3.1)

    unfinished(enemies.build_robot, (0.6, 0, PAD + 1.95), fate)
    add_arm((-4.8, -1.6, PAD), (-4.4, -0.8, 3.6), (-2.2, 0.2, 2.9))


def build_work_leech():
    """The hull leech on a stand, with the legs of one side and half of its armor."""
    add_platform(12.5, 9.0)

    def fate(material, c):
        if abs(c.x) > 1.7:
            return c.x > 0  # Legs
        if material == "ceramic" and c.z > 2.1:
            return c.x > 0 and c.y < 0
        if material == "ceramic" and c.x < 0 and c.y > 0:
            return move(-1.5, 0.6, 0.2)
        return c.z < 3.4

    unfinished(fleet.build_leech, (-0.6, 0, PAD + 1.5), fate)
    box("machine", (-0.6, 0, PAD + 0.95), (2.2, 2.2, 1.9))
    add_arm((-4.8, -2.0, PAD), (-4.6, -0.8, 3.9), (-3.4, 1.2, 3.4))


def build_work_crusher():
    """The boss of this very room, lying on its back with half of its arms and without claws."""
    add_platform(12.5, 9.5)

    def fate(material, c):
        if material == "ceramic" and c.y > 0.9:
            return False
        if material in ("ceramic", "machine", "lamp") and abs(c.x) > 1.0 and c.x < 0:
            return move(-1.5, 0.3, 0) if material == "ceramic" and c.z > 0 else False
        return True

    unfinished(bosses.build_crusher, (0.4, 0, PAD + 2.8), fate, Matrix.Rotation(math.pi / 2, 4, "X"))
    for x in (-1.2, 1.2):
        for y in (-1.2, 1.2):
            box("machine", (0.4 + x, y, PAD + 0.4), (0.4, 0.4, 0.9))
    add_arm((-5.0, 1.8, PAD), (-4.7, 0.6, 4.2), (-3.0, -1.4, 3.6))


# --- Low weapons, on the inner ring ---


def in_rows(count, step_x, step_y):
    """Return the places of some weapons in two rows."""
    columns = count // 2
    return [((k % columns - (columns - 1) / 2) * step_x, (0.5 - k // columns) * step_y) for k in range(count)]


def build_work_tanks():
    """Walkers at six stages of the assembly line: body, legs, shells, and cannon."""
    add_platform(9.6, 6.6)

    def at_stage(stage):
        def fate(material, c):
            if material == "ceramic" and abs(c.x) < 0.45:
                return stage >= (2 if c.x > 0 else 3)
            if abs(c.x) > 0.3:
                return stage >= 1
            return c.z < 0.75 or stage >= 4

        return fate

    for stage, (x, y) in zip((0, 1, 2, 5, 4, 3), in_rows(6, 2.8, 2.9), strict=True):
        unfinished(enemies.build_tank, (x, y, PAD + (0.0 if stage else -0.05)), at_stage(stage))
        if stage == 0:
            box("machine", (x, y, PAD + 0.15), (0.5, 0.6, 0.35))


def build_work_fighters():
    """Fighters on posts: bare cores, and some with the first of their shells."""
    add_platform(11.4, 6.8)

    def at_stage(stage):
        def fate(material, c):
            if material == "ceramic":
                return stage >= (1 if c.z < 0 else 2 if c.x > 0 else 3)
            return material != "black" or stage >= 1

        return fate

    for stage, (x, y) in zip((0, 1, 2, 3, 2, 1), in_rows(6, 3.4, 3.0), strict=True):
        unfinished(enemies.build_fighter, (x, y, PAD + 1.0), at_stage(stage))
        tube("machine", (x, y, PAD), (x, y, PAD + 0.6), 0.32, 0.18, sides=6)


def build_work_turrets():
    """Triple guns of the warships, from the bare mount to the last one."""
    add_platform(12.0, 4.6)

    def at_stage(stage):
        def fate(material, c):
            if material == "ceramic":
                return stage == 2 or (c.x > 0 and stage == 1)
            return material == "machine" or stage == 2

        return fate

    for stage, x in enumerate((-3.9, 0, 3.9)):
        unfinished(fleet.build_heavy_turret, (x, 0, PAD), at_stage(stage))


def build_work_bomber():
    """A bomber on trestles, clad on one side only."""
    add_platform(11.4, 6.4)

    def fate(material, c):
        if material == "ceramic" and c.x < 0:
            return move(-0.5, -0.2, 0.55) if c.z > 0.1 else False
        return material != "lamp" or c.z > -0.2

    unfinished(planet.build_bomber, (0, -0.2, PAD + 1.35), fate)
    for x in (-2.4, 2.4):
        box("machine", (x, -1.4, PAD + 0.6), (0.4, 0.5, 1.2))
    add_arm((-4.6, 2.0, PAD), (-3.9, 1.2, 2.6), (-2.6, 0.1, 2.3))


GUIDE = (0.62, 0.72, 0.82)
ARSENAL = {
    "work_cannon": (build_work_cannon, 7.0, GUIDE),
    "work_howitzer": (build_work_howitzer, 7.0, GUIDE),
    "work_robot": (build_work_robot, 7.0, GUIDE),
    "work_leech": (build_work_leech, 7.0, GUIDE),
    "work_crusher": (build_work_crusher, 7.0, GUIDE),
    "work_tanks": (build_work_tanks, 5.5, GUIDE),
    "work_fighters": (build_work_fighters, 6.0, GUIDE),
    "work_turrets": (build_work_turrets, 6.0, GUIDE),
    "work_bomber": (build_work_bomber, 6.0, GUIDE),
}

run(ARSENAL, centers=dict.fromkeys(ARSENAL, (0, 0, 1.6)), reach=dict.fromkeys(ARSENAL, 0.8))
