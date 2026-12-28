# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001, PLR2004  (Blender script full of coordinates, not a package)
"""Model the ships of the fleet stage and the units on them, and render previews or export them for the game.

The command line and the axes are those of assets/enemy/build_enemies.py.

All ships share one build: a dark drum with twelve facets, clad in rows of plates that follow WARSHIP_PLATES of the
game, because the units on the hull stand on them. What a ship is for shows in its front and in the parts on its facets.
Parts on the plates stay low, since the squadron flies close to the hull. The plates are a dark
armor, so that the pale ceramic of the units stands out against them. Unarmed ships are bare metal.
Units stand on z = 0 with +Z away from the hull.
"""

from __future__ import annotations

import math
import sys
from functools import partial
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_kit import (
    MIRROR,
    STATE,
    around_up,
    block,
    box,
    broken_block,
    cage,
    place,
    render_previews,
    rock,
    run,
    strokes,
    tube,
)

from dswarm.geometry import WARSHIP_FACETS, WARSHIP_PLATES, warship_hull_radius
from dswarm.world import GameWorld

RADIUS, LENGTH = 18.0, 155.0
STEP = math.tau / WARSHIP_FACETS
CORE = 16.6
HATCH_RADIUS, HATCH_ARC = RADIUS * 1.058, math.radians(34)
FOUR = tuple(a @ b for a in MIRROR for b in (Matrix(), Matrix.Scale(-1, 4, (0, 1, 0))))


# --- Units ---


def build_turret():
    """A single gun: four ceramic shells around a dark mount, and a bare barrel."""
    block("machine", [(x, y, z) for z, w in ((0.0, 0.66), (0.62, 0.40)) for x in (-w, w) for y in (-w, w)])
    shell = [
        *((0.07, 0.07, 0.0), (0.80, 0.07, 0.0), (0.80, 0.80, 0.0), (0.07, 0.80, 0.0)),
        *((0.12, 0.12, 0.74), (0.46, 0.12, 0.70), (0.46, 0.46, 0.64), (0.12, 0.46, 0.70)),
    ]
    block("ceramic", shell, FOUR)
    tube("machine", (0, 0, 0.5), (0, 0, 1.02), 0.23, 0.19)
    tube("black", (0, 0, 1.0), (0, 0, 1.66), 0.115, 0.10, sides=6)
    tube("lamp", (0, 0, 1.62), (0, 0, 1.73), 0.13, sides=6)
    # Guide lines
    cage([(x, y, z) for z, r in ((0.02, 0.88), (0.80, 0.52)) for x in (-r, r) for y in (-r, r)])


def build_small_turret():
    """A flat gun of the cut faces: three ceramic shells around a short emitter."""
    tube("machine", (0, 0, 0), (0, 0, 0.42), 0.58, 0.40, sides=6)
    for turn in around_up(3, 30):
        shell = [(0.70, -0.28, 0), (0.70, 0.28, 0), (0.30, -0.24, 0), (0.30, 0.24, 0)]
        block("ceramic", [turn @ Vector(p) for p in [*shell, (0.32, -0.16, 0.60), (0.32, 0.16, 0.60), (0.2, 0, 0.6)]])
    tube("black", (0, 0, 0.4), (0, 0, 0.88), 0.14, 0.12, sides=6)
    tube("lamp", (0, 0, 0.84), (0, 0, 0.95), 0.15, sides=6)
    # Guide lines
    cage(
        [
            (r * math.cos(i * math.tau / 3), r * math.sin(i * math.tau / 3), z)
            for z, r in ((0.02, 0.9), (0.66, 0.42))
            for i in range(3)
        ]
    )


def build_heavy_turret():
    """A triple gun: a wide mount under two thick ceramic slopes, with a third gun that stands out."""
    block("machine", [(x, y, z) for z, a, b in ((0.0, 1.45, 1.1), (0.95, 1.1, 0.8)) for x in (-a, a) for y in (-b, b)])
    slope = [
        *((0.10, -1.40, 0.0), (1.65, -1.25, 0.0), (1.65, 1.25, 0.0), (0.10, 1.40, 0.0)),
        *((0.10, -1.05, 1.0), (1.30, -0.85, 1.0), (1.30, 0.85, 1.0), (0.10, 1.05, 1.0)),
    ]
    block("ceramic", slope, MIRROR)
    box("machine", (0, 0, 1.2), (2.1, 1.3, 0.6))
    block(
        "ceramic", [(x, y, z) for z, w in ((1.05, 0.95), (1.62, 0.55)) for x in (0.86, 1.22) for y in (-w, w)], MIRROR
    )
    for x, top in ((-0.54, 2.66), (0.0, 3.0), (0.54, 2.66)):
        tube("machine", (x, 0, 1.4), (x, 0, 1.95), 0.24, 0.20)
        tube("black", (x, 0, 1.9), (x, 0, top), 0.15, 0.13, sides=6)
        tube("lamp", (x, 0, top - 0.04), (x, 0, top + 0.07), 0.165, sides=6)
    # Guide lines
    cage([(x * a, y * b, z) for z, x, y in ((0.02, 1.75, 1.5), (1.7, 1.25, 0.95)) for a in (-1, 1) for b in (-1, 1)])


def build_hatch_drone():
    """The small fighter that sits on hulls and hatch doors, nose toward the front: a split dart with bent wings."""
    dart = [
        (0.03, 1.26, 0.15),
        (0.03, -0.55, 0.12),
        (0.30, -0.42, 0.12),
        (0.03, -0.12, 0.46),
        (0.03, -0.62, 0.38),
        (0.20, -0.42, 0.32),
    ]
    block("ceramic", dart, MIRROR)
    block(
        "machine",
        [(x, y, z) for y, w in ((0.95, 0.04), (-0.35, 0.24), (-0.66, 0.18)) for x in (-w, w) for z in (0.03, 0.17)],
    )
    block(
        "ceramic",
        [
            (0.30, 0.05, 0.10),
            (0.30, -0.5, 0.10),
            (0.84, -0.42, 0.02),
            (0.84, -0.76, 0.02),
            (0.30, 0.05, 0.16),
            (0.30, -0.5, 0.17),
        ],
        MIRROR,
    )
    box("lamp", (0, 0.52, 0.20), (0.05, 0.42, 0.10))
    tube("black", (0, -0.6, 0.22), (0, -0.78, 0.22), 0.17, 0.14, sides=6)
    tube("lamp", (0, -0.76, 0.22), (0, -0.80, 0.22), 0.10, sides=6)
    # Guide lines
    cage([(0, 1.34, 0.12), (-0.94, -0.72, 0.05), (0.94, -0.72, 0.05), (0, -0.35, 0.56)])


def build_broken_repair_bot():
    build_repair_bot(body_cuts=(((0.15, 1, 0.2), -0.097),))


def build_repair_bot(body_cuts=()):
    """An unarmed worker of bare metal that clings to a pillar, with two tool arms toward the front.

    Its body is cut into chunks by planes.
    """
    broken_block("steel", [(x, y, z) for x in (-0.6, 0.6) for y in (-0.93, 0.43) for z in (0.44, 1.06)], body_cuts)
    for y in (-0.62, 0.12):
        box("tarnish", (0, y, 0.75), (1.28, 0.16, 0.70))
    box("steel", (0, 0.70, 0.95), (0.62, 0.44, 0.46))
    box("lamp", (0, 0.93, 0.98), (0.40, 0.04, 0.12))
    for x, y in ((0.70, -0.70), (0.70, 0.12)):
        tube("machine", (x - 0.1, y, 0.6), (x + 0.02, y, 0.0), 0.12, 0.09, sides=4, copies=MIRROR)
    tube("machine", (0.62, 0.1, 0.72), (0.84, 0.85, 0.62), 0.10, sides=6, copies=MIRROR)
    tube("tarnish", (0.84, 0.80, 0.62), (0.60, 1.52, 0.38), 0.09, 0.07, sides=6, copies=MIRROR)
    tube("lamp", (0.62, 1.48, 0.40), (0.585, 1.62, 0.35), 0.07, sides=6)
    box("machine", (-0.60, 1.55, 0.36), (0.30, 0.16, 0.10))
    # Guide lines
    cage([(x, y, z) for x in (-0.72, 0.72) for y in (-1.02, 1.0) for z in (0.3, 1.26)])


def build_broken_leech():
    build_leech(core_cuts=(((1, 0.25, 0.2), 0.4),))


def build_leech(core_cuts=()):
    """The boss: a crab grown huge, whose body is a cube of eight ceramic corners around a lit core.

    The dark core is cut into chunks by planes.
    """
    low, high = 0.3, 3.9
    mid = (low + high) / 2
    core = [(x, y, mid + z) for x in (-1.5, 1.5) for y in (-1.5, 1.5) for z in (-1.5, 1.5)]
    broken_block("machine", core, core_cuts)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                a, b, c = 0.17, 1.8, 1.45
                corner = [
                    (b, b, c),
                    (b, c, b),
                    (c, b, b),
                    (a, b, b),
                    (b, a, b),
                    (b, b, a),
                    (a, a, c),
                    (a, c, a),
                    (c, a, a),
                ]
                points = [*corner, (a, b, a), (b, a, a), (a, a, b)]
                block("ceramic", [(sx * x, sy * y, mid + sz * z) for x, y, z in points])
    for turn in around_up(4):
        block(
            "lamp", [turn @ Vector((x, y, mid + z)) for x in (-0.55, 0.55) for y in (1.4, 1.62) for z in (-0.11, 0.11)]
        )
        block(
            "lamp", [turn @ Vector((x, y, mid + z)) for x in (-0.11, 0.11) for y in (1.4, 1.62) for z in (-0.55, 0.55)]
        )
    tube("black", (0, 0, high - 0.4), (0, 0, high + 0.12), 0.75, 0.62)
    tube("lamp", (0, 0, high + 0.05), (0, 0, high + 0.2), 0.42)
    for y, y_knee, y_foot in ((1.25, 1.9, 2.3), (0.0, 0.0, 0.0), (-1.25, -1.9, -2.3)):
        root, knee, foot = Vector((1.6, y, 1.6)), Vector((3.7, y_knee, 2.5)), Vector((5.2, y_foot, -1.5))
        tube("machine", root, knee, 0.34, 0.28, sides=6, copies=MIRROR)
        along = (knee - root).normalized()
        tube("black", knee - along * 0.35, knee + along * 0.35, 0.44, sides=6, copies=MIRROR)
        tube("ceramic", knee.lerp(foot, 0.08), knee.lerp(foot, 0.74), 0.50, 0.30, sides=4, copies=MIRROR)
        tube("machine", knee.lerp(foot, 0.72), foot, 0.20, 0.08, sides=4, copies=MIRROR)
        strokes([(4.05, y_knee * 1.05, 2.75), (5.6, y_foot * 1.05, -1.4)], MIRROR)
    # Guide lines
    cage([(x, y, mid + z) for x in (-2, 2) for y in (-2, 2) for z in (-2, 2)])


# --- Hull ---


def at(angle, r, s):
    """Return a point of the hull from the game's hull angle, the distance from the axis, and that from the front."""
    return Vector((-r * math.cos(angle), -s, r * math.sin(angle)))


def sections():
    """Return (index, start, end, plate scales by parity of the facet) of the rows of plates."""
    start, found = 0.0, []
    for i, (end, even, odd) in enumerate(WARSHIP_PLATES):
        found.append((i, start * LENGTH, end * LENGTH, (even, odd)))
        start = end
    return found


def on_facet(f, t, s, h):
    """Return a point h above the plate of a facet, t meters beside its middle line."""
    s0, s1, scales = next(row[1:] for row in sections() if s <= row[2] or row[2] == LENGTH)
    lead, trail = scales[f % 2]
    share = min(1.0, max(0.0, (s - s0) / (s1 - s0)))
    up = (f + 0.5) * STEP
    r = RADIUS * (lead + (trail - lead) * share) * math.cos(STEP / 2) + h
    side = Vector((math.sin(up), 0, math.cos(up)))
    return at(up, r, s) + side * t


def slab(material, f, across, along, heights, bevel=0.0):
    """Lay a part on a plate, with its upper face smaller by the bevel."""
    points = []
    for h, b in ((heights[0], 0.0), (heights[1], bevel)):
        points += [on_facet(f, t, s, h) for t in (across[0] + b, across[1] - b) for s in (along[0] + b, along[1] - b)]
    block(material, points)


def rod(material, f, across, along, height, radius, sides=8):
    """Run a tube over a facet."""
    tube(
        material,
        on_facet(f, across[0], along[0], height),
        on_facet(f, across[1], along[1], height),
        radius,
        sides=sides,
    )


ALL_FACETS = tuple(range(WARSHIP_FACETS))


def core(facets=ALL_FACETS, front=1.2):
    """Add the dark drum under the plates."""
    for f in facets:
        corners = [at(a * STEP, r, s) for a in (f, f + 1) for r in (0.0, CORE) for s in (front, LENGTH - 1.0)]
        block("machine", corners)


def plates(material_of, facets=ALL_FACETS):
    """Clad the drum. material_of returns the material by section and facet, or None for an open spot."""
    for i, s0, s1, scales in sections():
        for f in facets:
            material = material_of(i, f)
            if material is None:
                continue
            lead, trail = scales[f % 2]
            gap = 0.10 / RADIUS
            points = []
            for s, scale in ((s0 + (0.3 if i else 0.0), lead), (s1 - 0.3, trail)):
                points += [at(a, r, s) for a in (f * STEP + gap, (f + 1) * STEP - gap) for r in (RADIUS * scale, 16.0)]
            block(material, points)


def joints(facets):
    """Cut a few dark joints into plain plates, so that they do not look like one blank wall."""
    for i, s0, s1, _ in sections():
        for f in facets:
            middle = s0 + (s1 - s0) * (0.35 if (i + f) % 2 else 0.6)
            slab("black", f, (-4.3, 4.3), (middle - 0.16, middle + 0.16), (-0.1, 0.04))
            slab("black", f, (-0.14, 0.14), (middle, s1 - 0.4), (-0.1, 0.04))
            if (i + f) % 3 == 0:
                slab("machine", f, (1.2, 3.4), (s0 + 1.2, s0 + 3.2), (-0.1, 0.07))


def hull_guides():
    """Draw rings around the seams, and a few lines along the hull, that show how far away it is and how it turns."""
    seams = [0.0, *(s1 for _, _, s1, _ in sections())]
    rim = RADIUS * 1.05
    for s in seams:
        strokes([at(f * STEP, rim, s) for f in range(WARSHIP_FACETS)], closed=True)
    for f in range(0, WARSHIP_FACETS, 2):
        strokes([at(f * STEP, rim, 0), at(f * STEP, rim, LENGTH)])


def ring_part(material, r0, r1, front, back, start, stop, bevel=0.0):
    """Add a piece of a ring on the front of the hull, between two angles in degrees."""
    a0, a1 = math.radians(start), math.radians(stop)
    points = [at(a, r, back) for a in (a0, a1) for r in (r0, r1)]
    points += [at(a, r, front) for a in (a0 + bevel / r1, a1 - bevel / r1) for r in (r0 + bevel, r1 - bevel)]
    block(material, points)


def disc(material, center, radius, front, back, sides=12):
    """Add a round plate that faces the front."""
    c = Vector(center)
    tube(material, c + Vector((0, -back, 0)), c + Vector((0, -front, 0)), radius, sides=sides)


def rim(material, start=-0.25):
    """Add the ring of twelve blocks that all ships have around their front."""
    for f in range(WARSHIP_FACETS):
        ring_part(material, 15.0, 17.7, start, 1.6, f * 30 + 0.6, f * 30 + 29.4, 0.3)


# --- Ships ---


def build_gunship():
    """The ship with the main guns: four muzzles in the front, each fed by a line of lit coils along the hull."""
    core()
    feeds = (1, 4, 7, 10)
    plates(lambda _i, f: "machine" if f in feeds else "armor")
    joints([f for f in range(WARSHIP_FACETS) if f not in feeds])
    for f in feeds:
        for _, s0, s1, _ in sections():
            for t in (-2.4, 1.5):
                slab("armor", f, (t, t + 0.9), (s0 + 0.6, s1 - 0.6), (-0.1, 0.45), 0.15)
            count = max(1, round((s1 - s0) / 4.5))
            for k in range(count):
                middle = s0 + (k + 0.5) * (s1 - s0) / count
                slab("black", f, (-1.3, 1.3), (middle - 1.5, middle + 1.5), (0.0, 0.16))
                slab("lamp", f, (-0.95, 0.95), (middle - 0.35, middle + 0.35), (0.0, 0.26))
    rim("armor")
    for mount in (45, 135, 225, 315):
        c = at(math.radians(mount), 11.0, 0)
        for turn in range(8):
            points = []
            for a in (turn * 45 + 1.5, turn * 45 + 43.5):
                d = Vector((math.cos(math.radians(a)), 0, math.sin(math.radians(a))))
                points += [c + d * r + Vector((0, y, 0)) for r, y in ((3.0, 0.5), (3.6, 0.7), (4.1, -1.2), (3.0, -1.2))]
            block("armor", points)
        disc("black", c, 3.1, 1.0, 1.4)
        disc("machine", c, 2.3, 0.75, 1.1)
        disc("lamp", c, 1.75, 0.7, 1.0)
        # Shoulder between two muzzles
        ring_part("armor", 5.6, 14.6, 0.35, 1.3, mount + 45 - 13, mount + 45 + 13, 0.4)
    disc("armor", (0, 0, 0), 4.9, 0.0, 1.3, sides=8)
    disc("machine", (0, 0, 0), 2.6, -0.4, 1.0, sides=8)
    hull_guides()


def build_repair_ship():
    """The unarmed repair ship: an open frame of thin metal with plates missing, and a dock with cranes in front."""
    core()

    def plate_of(i, f):
        return ("steel" if (i + f) % 4 else "tarnish") if (i * 5 + f * 3) % 7 not in (0, 2, 4) else None

    plates(plate_of)
    for i, s0, s1, _ in sections():
        for f in range(WARSHIP_FACETS):
            # Longerons between all facets, and braces where the plate is missing
            tube("steel", at(f * STEP, 17.5, s0 + 0.3), at(f * STEP, 17.5, s1 - 0.3), 0.20, sides=4)
            if plate_of(i, f) is not None:
                continue
            bays = max(1, round((s1 - s0) / 9))
            for k in range(bays):
                a, b = s0 + 0.5 + k * (s1 - s0 - 1) / bays, s0 + 0.5 + (k + 1) * (s1 - s0 - 1) / bays
                for t in (-4.0, 4.0):
                    rod("steel", f, (t, -t), (a, b), -0.25, 0.13, 4)
            for t in (-2.2, 1.6):
                rod("tarnish", f, (t, t), (s0 + 1, s1 - 1), -0.42, 0.34, 6)
        for f in range(WARSHIP_FACETS):
            tube("tarnish", at(f * STEP, 17.6, s0 + 0.2), at((f + 1) * STEP, 17.6, s0 + 0.2), 0.24, sides=4)
    # Dock: a wheel of girders in front of a dark well
    disc("black", (0, 0, 0), 14.8, 1.0, 1.4)
    for f in range(WARSHIP_FACETS):
        for r, s in ((16.6, 0.1), (15.0, 0.4), (8.6, 0.0)):
            tube("steel", at(f * STEP, r, s), at((f + 1) * STEP, r, s), 0.26, sides=4)
        tube("tarnish", at(f * STEP, 16.6, 0.1), at((f + 0.5) * STEP, 15.0, 0.4), 0.14, sides=4)
        tube("tarnish", at((f + 1) * STEP, 16.6, 0.1), at((f + 0.5) * STEP, 15.0, 0.4), 0.14, sides=4)
    for f in range(0, WARSHIP_FACETS, 2):
        for d in (-0.05, 0.05):
            tube("steel", at(f * STEP + d, 15.0, 0.3), at(f * STEP + d * 2, 4.2, 0.0), 0.20, sides=4)
        for k in range(5):
            r = 5.4 + 2 * k
            tube("tarnish", at(f * STEP - 0.08, r, 0.2), at(f * STEP + 0.08, r + 1.4, 0.2), 0.10, sides=4)
        block("steel", [at(f * STEP + a, r, s) for a in (-0.14, 0.14) for r in (10.0, 12.0) for s in (-0.6, 0.6)])
        block("lamp", [at(f * STEP + a, r, s) for a in (-0.05, 0.05) for r in (10.7, 11.3) for s in (-0.66, 0)])
    disc("tarnish", (0, 0, 0), 4.3, -0.2, 1.2, sides=8)
    disc("steel", (0, 0, 0), 2.9, -0.7, 0.5, sides=8)
    disc("lamp", (0, 0, 0), 0.9, -0.78, 0.0, sides=8)
    hull_guides()


PILLAR_LENGTH = 30.0  # The game moves the outer half to stretch or shorten the pillar


def build_pillar(length=PILLAR_LENGTH):
    """A pillar of the repair ship, from the hull outward: a thin crane boom with a collar and a lit end."""
    tube("tarnish", (0, 0, 0), (0, 0, 2.4), 0.95, 0.55, sides=6)
    tube("steel", (0, 0, 2.0), (0, 0, length - 1.2), 0.38)
    for z in (4.0, length - 4.0):
        tube("tarnish", (0, 0, z - 0.5), (0, 0, z + 0.5), 0.47)
    tube("machine", (0, 0, length - 1.3), (0, 0, length - 0.35), 0.44)
    tube("lamp", (0, 0, length - 0.4), (0, 0, length), 0.40, 0.30)
    # Guide lines
    strokes([(0.5, 0, 2.4), (0.5, 0, length)], MIRROR)


def build_mining_ship():
    """The mining mothership: an asteroid in the jaws of its front, and tanks, pipes, and ore bins between the plates."""
    core(front=5.0)
    tanks = (0, 3, 6, 9)
    pipes = (2, 5, 8, 11)
    bins = {(3, 0), (5, 6), (6, 3), (3, 6), (8, 0), (1, 9), (6, 9), (8, 3)}
    plates(lambda _i, f: None if f in tanks else "machine" if f in pipes else "armor")
    for i, s0, s1, _ in sections():
        for f in tanks:
            if (i, f) in bins:
                # Open bin full of ore
                for t in (-4.2, 3.7):
                    slab("tarnish", f, (t, t + 0.5), (s0 + 0.5, s1 - 0.5), (-1.2, 0.15))
                for s in (s0 + 0.5, s1 - 1.0):
                    slab("tarnish", f, (-4.2, 4.2), (s, s + 0.5), (-1.2, 0.15))
                count = max(2, round((s1 - s0) / 3.4))
                for k in range(count):
                    for t in (-1.8, 1.7):
                        s = s0 + 2.2 + k * (s1 - s0 - 4.4) / (count - 1)
                        rock(
                            on_facet(f, t + 0.5 * math.sin(k * 2.1 + t), s, -1.15),
                            1.55 + 0.25 * math.sin(k * 3 + t),
                            k * 1.3 + t,
                            subdivisions=1,
                        )
                continue
            for t in (-2.15, 2.15):
                a, b = s0 + 0.9, s1 - 0.9
                rod("steel", f, (t, t), (a + 0.8, b - 0.8), -1.75, 1.85, 10)
                for s, d in ((a, 1), (b, -1)):
                    near, far = on_facet(f, t, s, -1.75), on_facet(f, t, s + d * 0.85, -1.75)
                    tube("steel", near, far, 1.1, 1.85, sides=10)
                for s in (a + 2.0, b - 2.0):
                    tube("tarnish", on_facet(f, t, s - 0.25, -1.75), on_facet(f, t, s + 0.25, -1.75), 1.95, sides=10)
        for f in pipes:
            for t, r, m in ((-2.6, 0.30, "steel"), (-1.8, 0.30, "tarnish"), (1.9, 0.42, "steel")):
                rod(m, f, (t, t), (s0 + 0.2, s1 - 0.2), 0.12, r, 6)
            slab("tarnish", f, (-3.2, 2.7), (s0 + 1.2, s0 + 1.9), (0.0, 0.5), 0.1)
            if i % 3 == 1:
                slab("armor", f, (-0.9, 1.0), (s0 + 3, s0 + 5.5), (0.0, 0.55), 0.2)
                slab("lamp", f, (-0.5, 0.6), (s0 + 3.6, s0 + 3.9), (0.4, 0.62))
    # Jaws around the next asteroid
    rim("tarnish", 0.4)
    for f in range(WARSHIP_FACETS):
        ring_part("machine", 10.6, 15.4, 2.2, 5.2, f * 30, f * 30 + 30)
    disc("black", (0, 0, 0), 10.8, 4.6, 5.2)
    rock((0, 0.6, 0), 8.0, 0.7, subdivisions=3)
    for k in range(6):
        base = math.radians(k * 60)
        w = 0.17
        claw = [
            (16.2, -0.2, 1.0),
            (12.6, 1.8, 1.0),
            (13.2, -4.2, 0.9),
            (10.6, -3.4, 0.9),
            (7.0, -8.0, 0.25),
            (6.4, -7.4, 0.25),
        ]
        block("armor", [at(base + d * w * n, r, s) for r, s, n in claw[:4] for d in (-1, 1)])
        block("armor", [at(base + d * w * n, r, s) for r, s, n in claw[2:] for d in (-1, 1)])
        mid = base + math.radians(30)
        tube("machine", at(mid, 14.0, 3.0), at(mid, 10.2, -0.6), 1.0, 0.7, sides=6)
        tube("lamp", at(mid, 10.4, -0.4), at(mid, 10.0, -0.8), 0.45, sides=6)
    hull_guides()


def build_carrier():
    """The carrier: hangar mouths in the front, and flight decks with lit edges along the hull."""
    core(front=3.0)
    decks = (0, 3, 6, 9)
    plates(lambda _i, f: "machine" if f in decks else "armor")
    for i, s0, s1, _ in sections():
        for f in decks:
            slab("black", f, (-2.9, 2.9), (s0 + 0.35, s1 - 0.35), (-0.1, 0.05))
            for sign in (-1, 1):
                slab("armor", f, tuple(sorted((sign * 3.45, sign * 4.35))), (s0 + 0.5, s1 - 0.5), (-0.1, 0.24), 0.08)
            count = max(2, round((s1 - s0) / 3.2))
            for k in range(count):
                s = s0 + (k + 0.5) * (s1 - s0) / count
                for t in (-3.15, 3.15):
                    slab("lamp", f, (t - 0.12, t + 0.12), (s - 0.55, s + 0.55), (0.0, 0.10))
                slab("armor", f, (-0.12, 0.12), (s - 0.8, s + 0.8), (0.0, 0.08))
        # Blast shields folded into the plates beside the decks
        for f in range(WARSHIP_FACETS):
            if f not in decks and (i + f) % 3 == 0:
                slab("machine", f, (-2.6, 2.6), (s0 + 1.6, s0 + 3.4), (-0.1, 0.10))
                slab("armor", f, (-2.2, 2.2), (s0 + 1.9, s0 + 3.1), (0.0, 0.30), 0.12)
    joints([f for f in range(WARSHIP_FACETS) if f not in decks])
    rim("armor")
    disc("black", (0, 0, 0), 15.0, 2.6, 3.0)
    for k in range(6):
        middle = k * 60 + 15
        # Mouth with its lit runway, between two armored jambs
        ring_part("armor", 5.4, 14.9, 0.0, 2.8, middle + 21, middle + 39, 0.45)
        a = math.radians(middle)
        for r0 in (6.6, 8.8, 11.0, 13.2):
            for d in (-1, 1):
                w = d * 2.0 / r0
                block(
                    "lamp",
                    [at(a + w + e, r, s) for e in (-0.18 / r0, 0.18 / r0) for r in (r0, r0 + 1.3) for s in (2.4, 2.7)],
                )
        ring_part("machine", 14.0, 15.0, 0.6, 2.8, middle - 20, middle + 20)
        place(build_hatch_drone, at(a, 10.0, 2.55), 1.6, launch_turn(a))
    disc("armor", (0, 0, 0), 5.2, 0.0, 2.8, sides=6)
    disc("machine", (0, 0, 0), 3.0, -0.4, 1.0, sides=6)
    disc("lamp", (0, 0, 0), 1.0, -0.5, 0.0, sides=6)
    hull_guides()


def launch_turn(angle):
    """Return the turn of a fighter that sits in a hangar mouth with its nose outward and its back to the front."""
    out, up = at(angle, 1, 0), Vector((0, 1, 0))
    return Matrix((out.cross(up), out, up)).transposed().to_4x4()


def build_ironclad():
    """The heavily armed ship: a second layer of thick wedges on the plates, and a front of stacked shields."""
    core()
    plates(lambda _i, f: "armor" if f % 2 == 0 else "machine")
    for i, s0, s1, _ in sections():
        for f in range(WARSHIP_FACETS):
            if f % 2:
                middle = (s0 + s1) / 2
                for a, b in ((s0 + 0.5, middle - 0.3), (middle + 0.3, s1 - 0.5)):
                    for sign in (-1, 1):
                        slab("armor", f, tuple(sorted((sign * 0.35, sign * 4.1))), (a, b), (-0.1, 0.42), 0.32)
                slab("black", f, (-0.3, 0.3), (s0 + 0.5, s1 - 0.5), (0.0, 0.08))
            elif i % 2:
                slab("black", f, (-3.4, 3.4), (s0 + 1.0, s0 + 1.5), (-0.1, 0.06))
                slab("black", f, (-3.4, 3.4), (s0 + 2.0, s0 + 2.5), (-0.1, 0.06))
    rim("armor", -0.2)
    for k in range(6):
        ring_part("armor", 9.0, 14.7, -0.9, 1.4, k * 60 + 2, k * 60 + 58, 0.7)
        ring_part("armor", 3.6, 8.7, -1.9, 1.4, k * 60 + 34, k * 60 + 86, 0.6)
    disc("black", (0, 0, 0), 3.3, 0.2, 1.4, sides=6)
    disc("lamp", (0, 0, 0), 1.5, 0.0, 0.6, sides=6)
    for k in range(3):
        a = math.radians(k * 120 + 30)
        ring_part("lamp", 10.0, 13.5, -0.1, 0.8, k * 120 - 0.8, k * 120 + 0.8)
        tube("black", at(a, 1.9, 0.5), at(a, 1.9, -1.6), 0.5, sides=6)
    hull_guides()


def build_split_wedge(index=0):
    """A quarter of the ship that splits: plain plates outside, and decks full of machines on the two cut faces."""
    first = 1 + index * 3
    facets = range(first, first + 3)
    middle = (first + 1.5) * STEP
    known = set(STATE.collection.objects)
    core(facets)
    plates(lambda i, f: "machine" if (i * 2 + f) % 5 == 0 else "armor", facets)
    for f in facets:
        ring_part("armor", 1.2, 14.6, 0.2, 1.3, f * 30 + 1, f * 30 + 29, 0.4)
        ring_part("armor", 15.0, 17.7, -0.25, 1.6, f * 30 + 0.6, f * 30 + 29.4, 0.3)
    for edge, side in ((first * STEP, -1), ((first + 3) * STEP, 1)):
        normal = Vector((math.sin(edge), 0, math.cos(edge))) * side

        def wall(material, r0, r1, s0, s1, h, edge=edge, normal=normal):
            block(material, [at(edge, r, s) + normal * d for r in (r0, r1) for s in (s0, s1) for d in (-0.05, h)])

        wall("lamp", 0.15, 0.50, 1.5, LENGTH - 1.5, 0.10)
        for deck in (5.6, 11.3):
            wall("steel", deck - 0.2, deck + 0.2, 1.4, LENGTH - 1.4, 0.16)
        wall("armor", 15.9, 16.9, 0.8, LENGTH - 0.8, 0.12)
        for i, s0, s1, _ in sections():
            wall("steel", 0.6, 16.0, s0 + 0.0 + (1.2 if i == 0 else 0), s0 + 0.35 + (1.2 if i == 0 else 0), 0.16)
            cells = max(1, round((s1 - s0) / 6))
            for k in range(cells):
                a, b = s0 + 0.8 + k * (s1 - s0 - 1) / cells, s0 + 0.3 + (k + 1) * (s1 - s0 - 1) / cells
                for band, (r0, r1) in enumerate(((0.9, 5.2), (6.0, 10.9), (11.7, 15.6))):
                    kind = (i * 3 + k * 2 + band * 5 + index + side) % 6
                    if kind in (0, 3):
                        wall("black", r0, r1, a, b, 0.04)
                        wall("lamp", r0 + 0.4, r0 + 0.65, a + 0.4, b - 0.4, 0.07)
                    elif kind == 1:
                        wall("tarnish", r0, r1, a, b, 0.05)
                    elif kind == 4:
                        for part in range(3):
                            w = (r1 - r0) / 3
                            wall("steel", r0 + part * w + 0.12, r0 + (part + 1) * w - 0.12, a, b, 0.08)
    # The game centers every wedge on its +X
    for obj in set(STATE.collection.objects) - known:
        obj.data.transform(Matrix.Rotation(-middle, 4, "Y"))
    # Guide lines
    half = 1.5 * STEP
    for end in (0.0, LENGTH):
        strokes([at(0, 0, end), *(at(half * k / 1.5, RADIUS * 1.02, end) for k in (-1.5, -0.5, 0.5, 1.5))], closed=True)
    for corner in (at(0, 0, 0), at(-half, RADIUS * 1.02, 0), at(half, RADIUS * 1.02, 0)):
        strokes([corner, corner + Vector((0, -LENGTH, 0))])


# --- Hatches: the hinge lies on the origin, along the hull, and the door extends toward the game's +X ---


def hatch_point(phi, r, z):
    return Vector((-r * math.sin(phi), z, r * math.cos(phi) - HATCH_RADIUS))


def hatch_block(material, phi, r, z):
    block(material, [hatch_point(a, b, c) for a in phi for b in r for c in z])


def build_hatch_bay(depth=7.2, rows=2):
    """The launch bay under a hatch: a dark well with a lit line per row of fighters, in an armored frame."""
    parts = 6
    half = depth / 2
    for k in range(parts):
        phi = (HATCH_ARC * k / parts, HATCH_ARC * (k + 1) / parts)
        hatch_block("black", phi, (HATCH_RADIUS - 2.2, HATCH_RADIUS - 0.14), (-half, half))
        inner = (phi[0] + 0.012, phi[1] - 0.012)
        for sign in (-1, 1):
            hatch_block(
                "armor", inner, (HATCH_RADIUS - 2.3, HATCH_RADIUS + 0.18), sorted((sign * half, sign * (half + 0.35)))
            )
        for z in (0.0,) if rows == 1 else (-0.23 * depth, 0.23 * depth):
            hatch_block("lamp", inner, (HATCH_RADIUS - 0.2, HATCH_RADIUS - 0.09), (z - 0.1, z + 0.1))
    hatch_block(
        "armor",
        (HATCH_ARC, HATCH_ARC + 0.018),
        (HATCH_RADIUS - 2.3, HATCH_RADIUS + 0.18),
        (-half - 0.35, half + 0.35),
    )
    box("machine", (0.18, 0, 0.06), (0.8, depth + 0.3, 0.82))
    for y in (-half * 0.6, half * 0.6):
        box("armor", (0.18, y, 0.12), (0.95, depth * 0.18, 0.95))
    strokes(
        [
            hatch_point(HATCH_ARC, HATCH_RADIUS + 0.3, half + 0.4),
            hatch_point(HATCH_ARC, HATCH_RADIUS + 0.3, -half - 0.4),
        ]
    )


def build_hatch_door(depth=7.2, rows=2):
    """The door: curved armor plates outside, and dark rails with clamps for the fighters inside."""
    parts = 6
    half = depth / 2
    for k in range(parts):
        phi = (HATCH_ARC * k / parts, HATCH_ARC * (k + 1) / parts)
        hatch_block("machine", phi, (HATCH_RADIUS, HATCH_RADIUS + 0.3), (-half + 0.05, half - 0.05))
        inner = (phi[0] + 0.006, phi[1] - 0.006)
        for z in ((-half, -0.08), (0.08, half)):
            hatch_block("armor", inner, (HATCH_RADIUS + 0.22, HATCH_RADIUS + 0.58), z)
    for k in range(5):
        a = HATCH_ARC * (0.14 + 0.72 * k / 4)
        for z in (0.0,) if rows == 1 else (-0.23 * depth, 0.23 * depth):
            hatch_block("lamp", (a - 0.014, a + 0.014), (HATCH_RADIUS - 0.05, HATCH_RADIUS + 0.05), (z - 0.6, z + 0.6))
            hatch_block("steel", (a - 0.03, a + 0.03), (HATCH_RADIUS - 0.03, HATCH_RADIUS + 0.05), (z - 0.8, z + 0.8))
    hatch_block(
        "lamp",
        (HATCH_ARC - 0.004, HATCH_ARC + 0.004),
        (HATCH_RADIUS + 0.12, HATCH_RADIUS + 0.28),
        (-half * 0.8, half * 0.8),
    )
    # Guide lines
    for r in (HATCH_RADIUS + 0.7,):
        ends = [hatch_point(HATCH_ARC * k / 3, r, half) for k in range(4)]
        ends += [hatch_point(HATCH_ARC * k / 3, r, -half) for k in reversed(range(4))]
        strokes(ends, closed=True)


def build_hatch_bay_single():
    """The bay of the smaller hatch."""
    build_hatch_bay(3.8, 1)


def build_hatch_door_single():
    """The door of the smaller hatch."""
    build_hatch_door(3.8, 1)


# --- Previews: ships with their units, as the squadron passes them ---


def stand(angle, s, h=0.0):
    """Return the position on the hull surface and the turn of a unit there."""
    up = at(angle, 1, 0)
    ahead = Vector((0, 1, 0))
    turn = Matrix((ahead.cross(up), ahead, up)).transposed().to_4x4()
    return at(angle, warship_hull_radius(s, angle, RADIUS, LENGTH) + h, s), turn


def with_units(build, number):
    """Return a builder of a ship with everything the game mounts on it."""

    def build_all():
        build()
        world = WORLD
        for t in world.turrets:
            if t.cylinder_id == number and not t.is_cut_turret:
                spot, turn = stand(t.base_angle, t.s - world.station_cylinders[number - 1].s_start)
                place(build_heavy_turret if t.is_heavy else build_turret, spot, 1.0 if t.is_heavy else 1.25, turn)
        for e in world.enemies:
            if e.host_cylinder_id == number and e.kind == "hatch_drone" and e.host_hatch_id == 0:
                spot, turn = stand(e.host_base_angle, e.base_s - world.station_cylinders[number - 1].s_start, 0.08)
                place(build_hatch_drone, spot, 1.0, turn)
        for h in world.station_hatches:
            if h.cylinder_id == number:
                turn = stand(h.base_angle, 0)[1]
                spot = at(h.base_angle, HATCH_RADIUS, h.s_center - world.station_cylinders[number - 1].s_start)
                small = h.rows == 1
                place(build_hatch_bay_single if small else build_hatch_bay, spot, 1.0, turn)
                door = turn @ Matrix.Rotation(math.radians(105 if h.hatch_id in (1, 3) else 0), 4, "Y")
                place(build_hatch_door_single if small else build_hatch_door, spot, 1.0, door)
        if build is build_repair_ship:
            for p in world.repair_pillars:
                spot = at(p.base_angle, 16.5, p.s_local)
                place(lambda tip=p.tip_radius: build_pillar(tip - 16.5), spot, 1.0, stand(p.base_angle, p.s_local)[1])

    return build_all


def build_split_ship():
    """The ship as its quarters drift apart, with the guns on the cut faces."""
    for index in range(4):
        middle = (1 + index * 3 + 1.5) * STEP
        spread = at(middle, 9.0, 0)
        place(lambda index=index: build_split_wedge(index), spread, 1.0, Matrix.Rotation(middle, 4, "Y"))
        for t in WORLD.turrets:
            if t.is_cut_turret and t.cut_rel_slice == index:
                edge = middle + t.cut_side * math.pi / 4
                up = Vector((math.sin(edge), 0, math.cos(edge))) * t.cut_side
                ahead = Vector((0, 1, 0))
                turn = Matrix((ahead.cross(up), ahead, up)).transposed().to_4x4()
                start = WORLD.station_cylinders[t.cylinder_id - 1].s_start
                place(build_small_turret, spread + at(edge, t.cut_radial, t.s - start), 1.0, turn)


def preview(models, centers, out):
    """Render the units like other enemies, but the ships as the squadron sees them."""
    for model, _, lines, _ in models.values():
        model.hide_render = lines.hide_render = True
    render_previews({n: m for n, m in models.items() if m[1] < RADIUS}, centers, out)
    ships = {n: m for n, m in models.items() if m[1] >= RADIUS}
    if not ships:
        return
    scene, cam, lights = STATE.stage
    for model, _, lines, _ in models.values():
        model.hide_render = lines.hide_render = True
    for lamp, *_ in lights:
        lamp.hide_render = True
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.2
    fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "SUN"))
    fill.data.energy = 0.8
    scene.collection.objects.link(sun)
    scene.collection.objects.link(fill)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 3.0
    cam.data.clip_end = 600
    for name, (model, _, lines, _) in ships.items():
        model.hide_render = False
        side = SHIP_SIDES.get(name, 90)
        up = at(math.radians(side), 1, 0)
        across = up.cross(Vector((0, 1, 0)))
        sun.rotation_euler = (up * 1.0 + across * 0.7 + Vector((0, 0.9, 0))).to_track_quat("Z", "Y").to_euler()
        fill.rotation_euler = (up * 0.4 - across * 1.0 + Vector((0, 0.5, 0))).to_track_quat("Z", "Y").to_euler()
        shots = {
            "front": (up * 14 + Vector((0, 62, 0)) + across * 10, Vector((0, 0, 0)), 30),
            "near": (up * 34 + Vector((0, 28, 0)) + across * 8, up * 14 + Vector((0, -20, 0)), 24),
            "lane": (up * 29 + Vector((0, -30, 0)), up * 20 + Vector((0, -70, 0)), 22),
            "guide": (up * 34 + Vector((0, 28, 0)) + across * 8, up * 14 + Vector((0, -20, 0)), 24),
        }
        if name == "split_ship":
            # Into the gap between two quarters
            gap, across = at(math.radians(30), 1, 0), at(math.radians(120), 1, 0)
            up = across
            shots["near"] = (gap * 13 + Vector((0, 22, 0)), gap * 9 + Vector((0, -30, 0)), 20)
            shots["lane"] = (gap * 11 + Vector((0, -12, 0)), gap * 8 + Vector((0, -60, 0)), 18)
            shots["guide"] = shots["near"]
        for shot, (eye, target, lens) in shots.items():
            back = (eye - target).normalized()
            right = up.cross(back).normalized()
            turn = Matrix((right, back.cross(right), back)).transposed().to_4x4()
            cam.matrix_world = Matrix.Translation(eye) @ turn
            cam.data.lens = lens
            lines.hide_render = shot != "guide"
            scene.render.filepath = str(out / f"{name}_{shot}.png")
            bpy.ops.render.render(write_still=True)
        model.hide_render = lines.hide_render = True


PALE, RED = (1.0, 0.90, 0.52), (1.0, 0.45, 0.25)
SHIP = RADIUS * 2
FLEET = {
    "turret": (build_turret, 1.3, RED),
    "small_turret": (build_small_turret, 0.9, RED),
    "heavy_turret": (build_heavy_turret, 2.3, RED),
    "hatch_drone": (build_hatch_drone, 1.2, PALE),
    "repair_bot": (build_repair_bot, 1.5, (0.86, 0.90, 0.95)),
    "leech": (build_leech, 5.2, (0.96, 0.34, 0.22)),
    "gunship": (build_gunship, SHIP, (0.80, 0.42, 0.36)),
    "repair_ship": (build_repair_ship, SHIP, (0.72, 0.82, 0.92)),
    "mining_ship": (build_mining_ship, SHIP, (0.90, 0.72, 0.30)),
    "carrier": (build_carrier, SHIP, (0.36, 0.78, 0.74)),
    "ironclad": (build_ironclad, SHIP, (0.50, 0.58, 0.86)),
    # Pieces that the game puts together
    "repair_pillar": (build_pillar, 16.0, (0.72, 0.82, 0.92)),
    "hatch_bay": (build_hatch_bay, 8.0, (0.36, 0.78, 0.74)),
    "hatch_door": (build_hatch_door, 8.0, (0.36, 0.78, 0.74)),
    "hatch_bay_single": (build_hatch_bay_single, 8.0, (0.36, 0.78, 0.74)),
    "hatch_door_single": (build_hatch_door_single, 8.0, (0.36, 0.78, 0.74)),
    **{f"split_wedge_{i}": (partial(build_split_wedge, i), SHIP, (0.86, 0.60, 0.40)) for i in range(4)},
}
WORLD = None
if sys.argv[sys.argv.index("--") + 1] == "preview":
    WORLD = GameWorld(stage="fleet")
    for ship, number in (("gunship", 1), ("repair_ship", 2), ("mining_ship", 3), ("carrier", 4), ("ironclad", 6)):
        FLEET[ship] = (with_units(FLEET[ship][0], number), *FLEET[ship][1:])
    FLEET["hatch_carrier"] = (with_units(build_carrier, 5), *FLEET["carrier"][1:])
    FLEET["split_ship"] = (build_split_ship, SHIP, (0.86, 0.60, 0.40))
SHIP_SIDES = {"hatch_carrier": math.degrees(WORLD.station_hatches[1].base_angle) - 17} if WORLD else {}
CENTERS = {
    n: (0, 0, z)
    for n, z in (
        ("turret", 0.8),
        ("small_turret", 0.4),
        ("heavy_turret", 1.3),
        ("hatch_drone", 0.2),
        ("repair_bot", 0.6),
        ("leech", 1.4),
    )
}

# Shapes with sequences in dswarm.wreck, and what their wrecks are built from
WRECKS = {
    "turret": build_turret,
    "small_turret": build_small_turret,
    "heavy_turret": build_heavy_turret,
    "hatch_drone": build_hatch_drone,
    "repair_bot": build_broken_repair_bot,
    "leech": build_broken_leech,
}

run(
    FLEET,
    centers=CENTERS,
    reach={n: 2.5 for n, m in FLEET.items() if m[1] == SHIP},
    wrecks=WRECKS,
    preview=preview,
)
