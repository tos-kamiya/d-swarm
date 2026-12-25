# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001, PLR2004  (Blender script full of coordinates, not a package)
"""Model the rooms of the enemy stronghold, and the cranes and transporters in the first one.

The commands are those of assets/enemy/build_enemies.py, with this script instead.

The walls of the first and third room are thin sheet metal on a slim frame: buckled sheets, corrugated sheets, and
roller doors. The second room is clad in the dark armor of the warships instead, with glowing channels of energy that
run over its floor and up its ribs. The first room is a factory hall, whose slender cranes and low transporters move rocket stages and crates. All of them stay out of the
way of the squadron: the transporters lie under its path, and the jibs of the cranes hang above it.

Axes: +Y is forward and +Z is up. The export turns them into the game's +Z forward and +Y up.
"""

from __future__ import annotations

import math
import random
import sys
from itertools import pairwise
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_kit import MIRROR, STATE, aim, block, box, cage, link, place, render_previews, run, strokes, tube

from dswarm.cover import build_cover_towers
from dswarm.factory import CRANES, JIB_HEIGHT, JIB_REACH, TRANSPORTERS
from dswarm.world import (
    SHAFT_LASER_ROWS,
    SHAFT_RAIL_DEPTH,
    STRONGHOLD_OCULUS_RADIUS,
    STRONGHOLD_VAULT_HEIGHT,
    STRONGHOLD_WALL_HEIGHT,
)

HALF = 100.0  # Half width of the first room
ROOF_THICKNESS = 2.0
RIM_WIDTH = 1.2
HEIGHT = STRONGHOLD_WALL_HEIGHT + STRONGHOLD_VAULT_HEIGHT
DOME_RADIUS = 88.0
SHAFT_RADIUS = 70.0
SHAFT_BAND = 18.0  # Height of the model that repeats down the shaft
FRONT_BACK = (Matrix(), Matrix.Scale(-1, 4, (0, 1, 0)))
FOUR = tuple(a @ b for a in MIRROR for b in FRONT_BACK)


class Sheets:
    """Single-sided faces by material, as closed blocks would waste triangles on the backs of the walls."""

    def __init__(self):
        self.faces = {}

    def add(self, material, points, toward):
        """Add a flat face whose front looks toward a point."""
        points = [Vector(p) for p in points]
        normal = (points[1] - points[0]).cross(points[2] - points[0])
        if normal.dot(Vector(toward) - points[0]) < 0:
            points.reverse()
        self.faces.setdefault(material, []).append(points)

    def finish(self):
        for material, faces in self.faces.items():
            bm = bmesh.new()
            for points in faces:
                bm.faces.new([bm.verts.new(p) for p in points])
            link(material, bm, material)


def between(corners, u, v):
    """Return a point of a panel, given by its corners in the order of a circuit."""
    a, b, c, d = corners
    return a.lerp(b, u).lerp(d.lerp(c, u), v)


def add_buckled(sheets, corners, toward, rng, material="sheet", *, dent=0.42):
    """Add a thin sheet that has given way between its rivets: its middle is pushed in or out."""
    corners = [Vector(c) for c in corners]
    normal = (corners[1] - corners[0]).cross(corners[3] - corners[0]).normalized()
    if normal.dot(Vector(toward) - corners[0]) < 0:
        normal.negate()
    push = dent * rng.choice((-1.0, -0.7, 0.6, 1.0))
    inner = []
    for u, v in ((0.24, 0.24), (0.76, 0.24), (0.76, 0.76), (0.24, 0.76)):
        spot = between(corners, u + rng.uniform(-0.1, 0.1), v + rng.uniform(-0.1, 0.1))
        inner.append(spot + normal * push * rng.uniform(0.6, 1.2))
    for i in range(4):
        n = (i + 1) % 4
        sheets.add(material, (corners[i], corners[n], inner[n]), toward)
        sheets.add(material, (corners[i], inner[n], inner[i]), toward)
    split = rng.randrange(2)
    sheets.add(material, (inner[split], inner[split + 1], inner[split + 2]), toward)
    sheets.add(material, (inner[split], inner[split + 2], inner[(split + 3) % 4]), toward)


def add_corrugated(sheets, corners, toward, folds, material="sheet", *, depth=0.32):
    """Add a sheet with upright folds."""
    corners = [Vector(c) for c in corners]
    normal = (corners[1] - corners[0]).cross(corners[3] - corners[0]).normalized()
    if normal.dot(Vector(toward) - corners[0]) < 0:
        normal.negate()
    steps = [((k + side) / folds, depth * (k % 2)) for k in range(folds) for side in (0.18, 0.82)]
    steps = [(0.0, 0.0), *steps, (1.0, 0.0)]
    for (u0, d0), (u1, d1) in pairwise(steps):
        quad = [between(corners, u, v) + normal * d for u, d, v in ((u0, d0, 0), (u1, d1, 0), (u1, d1, 1), (u0, d0, 1))]
        sheets.add(material, quad, toward)


# --- First room: factory hall ---

BAY = 20.0  # Distance of the posts of a wall
GIRTS = (1.4, 11.5, 22.5, 32.8)  # Heights of the horizontal rails that hold the sheets
DOOR_BAYS = (2, 7)


def add_roller_door(sheets, x, toward):
    """Add a wide door of thin slats, slightly open."""
    half, low, high = 7.4, 1.0, 13.0
    slats = 12
    for k in range(slats):
        z0, z1 = (low + (high - low) * (k + s) / slats for s in (0, 1))
        middle = (z0 + z1) / 2
        for (za, da), (zb, db) in pairwise(((z0, 0.12), (middle, 0.42), (z1, 0.12))):
            quad = [(x - half, -da, za), (x + half, -da, za), (x + half, -db, zb), (x - half, -db, zb)]
            sheets.add("stained", quad, toward)
    sheets.add(
        "black", [(x - half, -0.1, 0), (x + half, -0.1, 0), (x + half, -0.1, low), (x - half, -0.1, low)], toward
    )
    for s in (-1, 1):
        box("machine", (x + s * (half + 0.45), -0.45, 7.2), (0.9, 0.9, 14.4))
        box("lamp", (x + s * (half + 0.45), -0.93, 11.6), (0.35, 0.08, 1.1))
    box("machine", (x, -0.8, 13.9), (2 * half + 1.8, 1.6, 1.8))
    box("steel", (x, -0.2, low), (2 * half, 0.7, 0.35))


def build_hall_wall():
    """One wall, 200 m wide, whose inner face looks toward -Y from the origin at the middle of its foot."""
    rng = random.Random(5)  # noqa: S311
    sheets = Sheets()
    bays = round(2 * HALF / BAY)
    for bay in range(bays):
        x0 = -HALF + BAY * bay
        toward = (x0 + BAY / 2, -50, HEIGHT / 2)
        has_door = bay in DOOR_BAYS
        for level, (low, high) in enumerate(pairwise(GIRTS)):
            if has_door and level == 0:
                for a, b in ((x0, x0 + 1.8), (x0 + BAY - 1.8, x0 + BAY)):
                    sheets.add("sheet", [(a, 0, low), (b, 0, low), (b, 0, high), (a, 0, high)], toward)
                continue
            for part in range(2):
                a, b = x0 + BAY / 2 * part, x0 + BAY / 2 * (part + 1)
                corners = [(a, 0, low), (b, 0, low), (b, 0, high), (a, 0, high)]
                material = "stained" if rng.random() < (0.45 if level == 0 else 0.2) else "sheet"
                if level == 1:
                    add_corrugated(sheets, corners, toward, 9, material)
                else:
                    add_buckled(sheets, corners, toward, rng, material)
        if has_door:
            add_roller_door(sheets, x0 + BAY / 2, toward)
        else:
            sheets.add(
                "machine", [(x0, -0.25, 0), (x0 + BAY, -0.25, 0), (x0 + BAY, -0.25, 1.4), (x0, -0.25, 1.4)], toward
            )
    sheets.add(
        "machine",
        [(-HALF, -0.1, GIRTS[-1]), (HALF, -0.1, GIRTS[-1]), (HALF, -0.1, HEIGHT), (-HALF, -0.1, HEIGHT)],
        (0, -50, 10),
    )
    sheets.finish()
    # Slim frame
    for i in range(bays + 1):
        x = -HALF + BAY * i
        box("steel", (x, -0.75, HEIGHT / 2), (0.55, 0.16, HEIGHT))
        box("tarnish", (x, -0.35, HEIGHT / 2), (0.2, 0.7, HEIGHT))
    for z in GIRTS[1:]:
        box("steel", (0, -0.40, z), (2 * HALF, 0.55, 0.3))
    # Pipes along the wall, over the doors
    for z, r in ((19.6, 0.42), (20.9, 0.28)):
        tube("tarnish", (-HALF, -1.35, z), (HALF, -1.35, z), r, sides=6)
    for i in range(bays):
        box("machine", (-HALF + BAY * (i + 0.5), -0.85, 20.2), (0.5, 1.7, 2.6))
    # Guide lines
    for z in (0.05, HEIGHT / 2, HEIGHT - 0.05):
        strokes([(-HALF, -1.0, z), (HALF, -1.0, z)])
    for i in range(bays + 1):
        x = -HALF + BAY * i
        strokes([(x, -1.0, 0), (x, -1.0, HEIGHT)])


def add_slab(sheets, material_of, z, toward, cells=10, *, hub="stained"):
    """Add a square floor or ceiling with a round opening."""
    step = 2 * HALF / cells
    lines = [-HALF + step * i for i in range(cells + 1)]
    for i in range(cells):
        for j in range(cells):
            x0, x1, y0, y1 = lines[i], lines[i + 1], lines[j], lines[j + 1]
            if max(abs(x0 + x1), abs(y0 + y1)) / 2 < step:
                continue
            sheets.add(material_of(i, j), [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], toward)
    sides = 32
    rim = []
    for k in range(sides):
        c, s = math.cos(math.tau * k / sides), math.sin(math.tau * k / sides)
        out = step / max(abs(c), abs(s))
        # The narrow ring confines the shade of the rim, which would smear over long triangles
        radii = (STRONGHOLD_OCULUS_RADIUS, STRONGHOLD_OCULUS_RADIUS + RIM_WIDTH, out)
        rim.append([(c * r, s * r, z) for r in radii])
    for one, two in pairwise([*rim, rim[0]]):
        for i in range(2):
            sheets.add(hub, [one[i], one[i + 1], two[i + 1], two[i]], toward)
    strokes([points[0] for points in rim], closed=True)


LANES = (-70.0, -42.0, 42.0, 70.0)  # Tracks of the transporters, in both directions


def build_hall_floor():
    sheets = Sheets()
    add_slab(sheets, lambda _i, _j: "floor", 0.0, (0, 0, 50), hub="floor")
    sheets.finish()
    # Joints of the slabs, and flush tracks of steel
    for i in range(1, 10):
        t = -HALF + 20 * i
        spans = [(-HALF, HALF)] if abs(t) > 1 else [(-HALF, -20), (20, HALF)]
        for a, b in spans:
            for turn in (Matrix(), Matrix.Rotation(math.pi / 2, 4, "Z")):
                block(
                    "black", [turn @ Vector((x, t + s * 0.12, z)) for x in (a, b) for s in (-1, 1) for z in (0, 0.08)]
                )
    for lane in LANES:
        for turn in (Matrix(), Matrix.Rotation(math.pi / 2, 4, "Z")):
            for side in (-3.6, 3.6):
                rail = [(x, lane + side + s * 0.45, z) for x in (-HALF, HALF) for s in (-1, 1) for z in (0, 0.14)]
                block("tarnish", [turn @ Vector(p) for p in rail])
    for i in range(6):
        t = -HALF + 40 * i
        strokes([(-HALF, t, 0.2), (HALF, t, 0.2)])
        strokes([(t, -HALF, 0.2), (t, HALF, 0.2)])


def build_hall_ceiling():
    sheets = Sheets()
    add_slab(sheets, lambda i, j: "stained" if (i * 7 + j * 3) % 5 == 0 else "sheet", 0.0, (0, 0, -50))
    sheets.finish()
    # Thin purlins, and trusses below them
    for i in range(1, 20):
        x = -HALF + 10 * i
        for a, b in [(-HALF, HALF)] if abs(x) > 19 else [(-HALF, -20), (20, HALF)]:
            box("tarnish", (x, (a + b) / 2, -0.2), (0.3, b - a, 0.4))
    for y in (-70, -42, -21, 21, 42, 70):
        for z in (-0.6, -2.6):
            box("steel", (0, y, z), (2 * HALF, 0.28, 0.28))
        for k in range(20):
            x = -HALF + 10 * k
            block(
                "steel",
                [(x + s * 0.14, y + t * 0.1, -2.6) for s in (-1, 1) for t in (-1, 1)]
                + [(x + 5 + s * 0.14, y + t * 0.1, -0.6) for s in (-1, 1) for t in (-1, 1)],
            )
            block(
                "steel",
                [(x + 5 + s * 0.14, y + t * 0.1, -0.6) for s in (-1, 1) for t in (-1, 1)]
                + [(x + 10 + s * 0.14, y + t * 0.1, -2.6) for s in (-1, 1) for t in (-1, 1)],
            )
    for i in range(6):
        t = -HALF + 40 * i
        strokes([(-HALF, t, -0.1), (HALF, t, -0.1)])
        strokes([(t, -HALF, -0.1), (t, HALF, -0.1)])


def build_hall_roof():
    """The roof as seen from above when the stage starts, 2 m over the ceiling, with the rim of its hatch."""
    sheets = Sheets()
    add_slab(sheets, lambda i, j: "stained" if (i * 3 + j * 7) % 4 == 0 else "sheet", 0.0, (0, 0, 50))
    ring = [on_circle(STRONGHOLD_OCULUS_RADIUS, 0, math.tau * k / 32) for k in range(33)]
    for a, b in pairwise(ring):
        down = Vector((0, 0, -ROOF_THICKNESS))
        sheets.add("machine", [a, b, b + down, a + down], (0, 0, -1))
    sheets.finish()
    for i in range(11):
        t = -HALF + 20 * i
        for a, b in [(-HALF, HALF)] if abs(t) > 1 else [(-HALF, -20), (20, HALF)]:
            box("tarnish", (t, (a + b) / 2, 0.15), (0.5, b - a, 0.3))
    for a, b in pairwise(ring):
        tube("steel", a, b, 0.35, sides=4)
        low, high = (Vector((0, 0, z)) for z in (-1.1, -0.9))
        block(
            "lamp", [p * 0.994 + z for p in (a, b) for z in (low, high)] + [p + z for p in (a, b) for z in (low, high)]
        )
    for i in range(6):
        t = -HALF + 40 * i
        strokes([(-HALF, t, 0.4), (HALF, t, 0.4)])
        strokes([(t, -HALF, 0.4), (t, HALF, 0.4)])


def add_truss(start, end, width, bays):
    """Add a slender beam with a triangular section between two points: white chords around a dark lattice."""
    a, b = Vector(start), Vector(end)
    axis = (b - a).normalized()
    side = axis.cross(Vector((0, 0, 1)))
    side = side.normalized() if side.length > 0.1 else Vector((1, 0, 0))
    up = side.cross(axis)
    chords = [side * width / 2, side * -width / 2, up * width * 0.85]
    for c in chords:
        tube("ceramic", a + c, b + c, width * 0.075, sides=4)
    for k in range(bays):
        p, q = a.lerp(b, k / bays), a.lerp(b, (k + 1) / bays)
        for i in range(3):
            tube("machine", p + chords[i], q + chords[(i + 1) % 3], width * 0.05, sides=3)


def build_crane():
    """A slender jib crane, with its foot at the origin and its jib toward +Y above the path of the squadron."""
    box("machine", (0, 0, 0.5), (4.4, 4.4, 1.0))
    box("ceramic", (0, 0, 1.3), (3.0, 3.0, 0.7))
    add_truss((0, 0, 1.5), (0, 0, JIB_HEIGHT - 0.6), 1.5, 11)
    tube("machine", (0, 0, JIB_HEIGHT - 0.9), (0, 0, JIB_HEIGHT + 0.1), 1.2, sides=8)
    add_truss((0, -7.0, JIB_HEIGHT + 0.5), (0, JIB_REACH, JIB_HEIGHT + 0.5), 1.2, 16)
    # Mast head with its stays, counterweight, and cabin
    head = Vector((0, 0, JIB_HEIGHT + 5.2))
    for x in (-0.4, 0.4):
        tube("ceramic", (x, 0, JIB_HEIGHT + 0.4), head, 0.14, sides=4)
    for y in (JIB_REACH * 0.55, JIB_REACH * 0.95, -6.6):
        tube("black", head, (0, y, JIB_HEIGHT + 1.5), 0.07, sides=3)
    box("machine", (0, -6.2, JIB_HEIGHT - 0.3), (1.2, 1.6, 1.8))
    box("ceramic", (0.85, -6.2, JIB_HEIGHT - 0.3), (0.5, 2.0, 2.2), MIRROR)
    box("ceramic", (1.35, 0.6, JIB_HEIGHT - 0.9), (1.4, 1.9, 1.7))
    box("black", (1.35, 1.57, JIB_HEIGHT - 0.7), (1.1, 0.06, 0.8))
    box("lamp", (1.35, 1.62, JIB_HEIGHT - 0.7), (0.7, 0.06, 0.2))
    # Trolley and hook, pulled up all the way
    y = JIB_REACH * 0.72
    box("machine", (0, y, JIB_HEIGHT + 0.1), (1.5, 1.4, 0.5))
    for x in (-0.3, 0.3):
        tube("black", (x, y, JIB_HEIGHT - 1.6), (x, y, JIB_HEIGHT), 0.05, sides=3)
    box("ceramic", (0, y, JIB_HEIGHT - 1.9), (0.8, 0.5, 0.7))
    box("lamp", (0, JIB_REACH + 0.1, JIB_HEIGHT + 0.6), (0.4, 0.25, 0.4))
    box("lamp", head + Vector((0, 0, 0.1)), (0.35, 0.35, 0.35))
    # Guide lines
    strokes([(0, 0, 0), head, (0, JIB_REACH, JIB_HEIGHT), (0, -7, JIB_HEIGHT), head])


DECK = 2.1  # Height of the deck of a transporter


def build_transporter():
    """A low crawler: white plates on a dark frame with four pairs of tracks."""
    # Tracks
    for x in (2.9, 4.4):
        track = [
            (x + s * 0.55, 5.4 + y, z)
            for s in (-1, 1)
            for y, z in ((-2.4, 0.5), (-1.8, 0), (1.8, 0), (2.4, 0.5), (1.9, 1.2), (-1.9, 1.2))
        ]
        block("black", track, FOUR)
    box("machine", (3.65, 5.4, 1.15), (2.0, 1.6, 0.7), FOUR)
    # Deck
    box("machine", (0, 0, 1.5), (8.6, 15.4, 0.5))
    for y in (-5.2, 0, 5.2):
        box("ceramic", (0, y, DECK - 0.22), (9.6, 4.8, 0.44))
    box("machine", (4.9, 0, 1.5), (0.5, 3.2, 0.9), MIRROR)
    box("machine", (0, 0, 0.9), (3.4, 11.0, 0.8))
    # Low cabins at opposite corners
    for s in (-1, 1):
        box("ceramic", (s * 4.0, s * 7.4, DECK + 0.45), (1.6, 1.5, 1.3))
        box("black", (s * 4.0, s * 8.17, DECK + 0.5), (1.3, 0.06, 0.6))
        box("lamp", (s * 4.0, s * 8.21, DECK + 0.5), (0.8, 0.06, 0.2))
        box("lamp", (s * 4.0, s * 7.4, DECK + 1.15), (0.4, 0.4, 0.14))
    cage([(x, y, z) for x in (-5.2, 5.2) for y in (-8.2, 8.2) for z in (0.05, DECK)])


def build_rocket_load():
    """A rocket that lies on the deck: white shells around a dark core."""
    axis = DECK + 2.0
    for y in (-3.6, 3.2):
        block(
            "machine",
            [
                (x, y + s * 0.35, z)
                for s in (-1, 1)
                for x, z in ((-2.0, DECK), (2.0, DECK), (1.7, axis - 0.7), (-1.7, axis - 0.7))
            ],
        )
    for a, b, material in ((-5.0, -1.2, "ceramic"), (-0.9, 2.5, "ceramic"), (2.8, 4.6, "ceramic")):
        tube(material, (0, a, axis), (0, b, axis), 1.6, sides=10)
    tube("machine", (0, -5.1, axis), (0, 4.7, axis), 1.5, sides=10)
    tube("ceramic", (0, 4.8, axis), (0, 7.6, axis), 1.6, 0.35, sides=10)
    tube("machine", (0, -5.8, axis), (0, -5.1, axis), 1.1, 0.7, sides=8)
    tube("lamp", (0, -5.86, axis), (0, -5.7, axis), 0.6, sides=8)
    tube("lamp", (0, -1.12, axis), (0, -0.98, axis), 1.54, sides=10)
    cage([(x, y, z) for x in (-1.8, 1.8) for y in (-5.8, 4.7) for z in (axis - 1.8, axis + 1.8)])


def build_crate_load():
    """White crates held by dark frames."""
    for x, y, z, w, d, h in (
        (-1.9, -4.2, 0, 3.4, 4.6, 2.4),
        (2.0, -4.5, 0, 3.2, 4.0, 2.1),
        (0.2, 1.6, 0, 6.8, 4.8, 2.5),
        (-1.4, 1.6, 2.5, 3.0, 4.0, 1.3),
    ):
        center = Vector((x, y, DECK + z + h / 2))
        box("ceramic", center, (w, d, h - 0.1))
        for s in (-1, 1):
            box("lamp", center + Vector((s * w * 0.3, 0, 0)), (0.16, d + 0.22, 0.3))
            box("machine", center + Vector((s * w * 0.3, 0, 0)), (0.4, d + 0.16, h))
    cage([(x, y, z) for x in (-3.7, 3.7) for y in (-6.6, 4.1) for z in (DECK + 0.1, DECK + 2.6)])


# --- Second room: dome ---


def dome_profile(rings=6):
    profile = [(DOME_RADIUS, 0.0), (DOME_RADIUS, STRONGHOLD_WALL_HEIGHT / 2), (DOME_RADIUS, STRONGHOLD_WALL_HEIGHT)]
    for i in range(1, rings + 1):
        t = math.pi / 2 * i / rings
        r = STRONGHOLD_OCULUS_RADIUS + (DOME_RADIUS - STRONGHOLD_OCULUS_RADIUS) * math.cos(t)
        profile.append((r, STRONGHOLD_WALL_HEIGHT + STRONGHOLD_VAULT_HEIGHT * math.sin(t)))
    return profile


def on_circle(radius, height, turn):
    return Vector((radius * math.cos(turn), radius * math.sin(turn), height))


DOME_BAYS = 12  # Between the ribs, each of which continues a line of the floor
RIB_DEPTH = 2.2


def add_plate(sheets, material, corners, toward, *, gap=0.22, lift=0.55, bevel=0.45):
    """Add a thick plate of armor with sloping edges, apart from its neighbors."""
    corners = [Vector(c) for c in corners]
    normal = (corners[1] - corners[0]).cross(corners[3] - corners[0]).normalized()
    if normal.dot(Vector(toward) - corners[0]) < 0:
        normal.negate()

    def shrunk(margin):
        found = []
        for i, c in enumerate(corners):
            ahead, behind = (corners[(i + 1) % 4] - c).normalized(), (corners[i - 1] - c).normalized()
            found.append(c + (ahead + behind) * margin / ahead.cross(behind).length)
        return found

    # The dark ground is only laid in the gaps, as the export drops large faces whose middle is covered
    foot = shrunk(gap)
    face = [c + normal * lift for c in shrunk(gap + bevel)]
    sheets.add(material, face, toward)
    for i in range(4):
        n = (i + 1) % 4
        sheets.add("black", (corners[i], corners[n], foot[n], foot[i]), toward)
        edge = (foot[i] + foot[n]) / 2
        outside = edge + normal + (edge - sum(foot, Vector()) / 4).normalized()
        sheets.add(material, (foot[i], foot[n], face[n], face[i]), outside)


def add_machine_deck(sheets, corners, toward):
    """Add an open spot between the plates, with the machines behind them and a lit slot."""
    add_plate(sheets, "machine", corners, toward, lift=0.12, bevel=0.1)
    middle = between(corners, 0.5, 0.5)
    inward = Vector((-middle.x, -middle.y, 0)).normalized()
    for row in range(4):
        v = 0.2 + 0.2 * row
        bar = [between(corners, u, w) + inward * 0.4 for u, w in ((0.1, v), (0.9, v), (0.9, v + 0.07), (0.1, v + 0.07))]
        sheets.add("armor", bar, toward)
        if row == 1:
            slot = [(0.2, v + 0.105), (0.3, v + 0.105), (0.3, v + 0.125), (0.2, v + 0.125)]
            sheets.add("lamp", [between(corners, u, w) + inward * 0.3 for u, w in slot], toward)


def build_dome_wall():
    """The drum and the vault, clad like the warships: interlocking plates of dark armor between heavy ribs."""
    sheets = Sheets()
    profile = dome_profile()
    toward = (0, 0, 10)
    bay = math.tau / DOME_BAYS
    for k in range(DOME_BAYS):
        for level, ((r0, z0), (r1, z1)) in enumerate(pairwise(profile)):
            # Every bay is flat, or its slanted plates would be twisted
            start, stop = k * bay, (k + 1) * bay
            face = [
                on_circle(r0, z0, start),
                on_circle(r0, z0, stop),
                on_circle(r1, z1, stop),
                on_circle(r1, z1, start),
            ]
            # The seam in the middle of a bay swings from side to side, so that the plates interlock
            low, high = ((0.5 + (0.17 if (k + n) % 2 else -0.17)) for n in (level, level + 1))
            for half in range(2):
                a0, b0 = (0.0, low) if half == 0 else (low, 1.0)
                a1, b1 = (0.0, high) if half == 0 else (high, 1.0)
                corners = [between(face, u, v) for u, v in ((a0, 0), (b0, 0), (b1, 1), (a1, 1))]
                if level == 1 and half == k % 2 and k % 3 != 2:
                    add_machine_deck(sheets, corners, toward)
                else:
                    add_plate(sheets, "machine" if (level * 2 + k * 3 + half) % 7 == 0 else "armor", corners, toward)
    for k in range(DOME_BAYS):
        add_dome_rib(sheets, profile, bay * k)
    sheets.finish()
    for r, z in profile[1:3]:
        strokes([on_circle(r - 0.7, z, bay * k) for k in range(DOME_BAYS)], closed=True)


def add_dome_rib(sheets, profile, turn):
    """Add a rib with a channel of energy, open at its back, as the dome is see-through from above."""
    across = Vector((-math.sin(turn), math.cos(turn), 0))
    root = [on_circle(r, z, turn) for r, z in profile]
    crest = []
    for i, (r, z) in enumerate(profile):
        share = min(1.0, (len(profile) - 1 - i) / 2)  # Runs out toward the opening
        inward, down = (RIB_DEPTH, 0.0) if i < 2 else (1.8, 1.0) if i == 2 else (0.6, 1.7)
        crest.append(on_circle(r - inward * share, z - down * share, turn))
    toward = (0, 0, 4)
    lift = [(b - a).normalized() * 0.06 for a, b in zip(root[:-1], crest[:-1], strict=True)]
    lift.append(Vector((0, 0, -0.06)))
    # Slimmer toward the opening, where the ribs come close to each other
    slim = [1.0 if i < 5 else 1.0 - 0.18 * (i - 4) for i in range(len(profile))]
    for i in range(len(profile) - 1):
        a, b, c, d = root[i], root[i + 1], crest[i + 1], crest[i]
        for side in (-1, 1):
            (foot0, edge0, groove0), (foot1, edge1, groove1) = (
                [across * side * w * share for w in (2.1, 1.25, 0.5)] for share in slim[i : i + 2]
            )
            beside = a + across * side * 50 + (d + c - a - b)
            sheets.add("machine", [a + foot0, b + foot1, c + edge1, d + edge0], beside)
            sheets.add("armor", [d + edge0, c + edge1, c + groove1 + lift[i + 1], d + groove0 + lift[i]], toward)
        half0, half1 = (across * 0.5 * share for share in slim[i : i + 2])
        sheets.add("black", [d - half0, c - half1, c + half1, d + half0], toward)
        if i < 5:
            line = across * 0.17
            points = [d - line + lift[i], c - line + lift[i + 1], c + line + lift[i + 1], d + line + lift[i]]
            sheets.add("lamp", points, toward)
    strokes(crest)


# Channels of energy on the floor, as those on the towers: distance from the center and offset to the side, by width
FLOOR_CHANNELS = (
    (
        (
            0.44,
            ((15.2, 0.0), (27.0, 0.0), (29.2, 2.2), (43.0, 2.2), (47.4, -2.2), (60.0, -2.2), (62.2, 0.0), (86.0, 0.0)),
        ),
        (0.26, ((29.0, -2.0), (39.0, -2.0), (42.5, -5.5), (54.0, -5.5))),
        (0.26, ((65.0, 1.6), (70.0, 1.6), (73.0, 4.6), (81.0, 4.6))),
    ),
    (
        (0.44, ((15.2, 0.0), (34.0, 0.0), (36.4, -2.4), (52.0, -2.4), (54.4, 0.0), (71.0, 0.0), (86.0, 0.0))),
        (0.26, ((38.0, 1.4), (47.0, 1.4), (50.6, 5.0), (61.0, 5.0))),
        (0.26, ((58.0, -1.8), (66.0, -1.8), (69.4, -5.2), (78.0, -5.2))),
    ),
)


def add_floor_channel(sheets, turn, path, width):
    """Lay a lit line in a dark groove along a path of (distance, offset)."""
    points = [Vector((x, y, 0)) for x, y in path]
    for material, half, z in (("black", width / 2 + 0.5, 0.1), ("lamp", width / 2, 0.24)):
        sides = []
        for i, p in enumerate(points):
            ways = [(b - a).normalized() for a, b in pairwise(points[max(0, i - 1) : i + 2])]
            middle = (ways[0] + ways[-1]).normalized()
            normal = Vector((-middle.y, middle.x, 0))
            reach = half / middle.dot(ways[0])
            sides.append([turn @ (p + normal * reach * s + Vector((0, 0, z))) for s in (-1, 1)])
        for (a, b), (c, d) in pairwise(sides):
            sheets.add(material, [a, b, d, c], a + Vector((0, 0, 9)))


def build_dome_floor(segments=24):
    """The floor of the dome. The lines from its center are channels that feed the ribs of the wall with energy."""
    sheets = Sheets()
    radii = (STRONGHOLD_OCULUS_RADIUS, STRONGHOLD_OCULUS_RADIUS + RIM_WIDTH, 32.5, 51.0, 69.5, DOME_RADIUS)
    for k in range(segments):
        a, b = math.tau * k / segments, math.tau * (k + 1) / segments
        for r0, r1 in pairwise(radii):
            sheets.add(
                "floor", [on_circle(r0, 0, a), on_circle(r1, 0, a), on_circle(r1, 0, b), on_circle(r0, 0, b)], (0, 0, 9)
            )
    for k in range(DOME_BAYS):
        turn = Matrix.Rotation(math.tau * k / DOME_BAYS, 4, "Z")
        for width, path in FLOOR_CHANNELS[k % 2]:
            add_floor_channel(sheets, turn, path, width)
        strokes([turn @ Vector((x, y, 0.3)) for x, y in FLOOR_CHANNELS[k % 2][0][1]])
    sheets.finish()
    for i, r in enumerate(radii[:-1]):
        if i == 1:
            continue
        ring = [on_circle(r, 0.0, math.tau * k / segments) for k in range(segments + 1)]
        for a, b in pairwise(ring):
            tube("steel" if i == 0 else "black", a, b, 0.3 if i == 0 else 0.1, sides=4)
        if i % 2 == 0:
            strokes([p + Vector((0, 0, 0.3)) for p in ring])


# --- Third room: shaft ---


def build_shaft_ceiling(segments=SHAFT_LASER_ROWS * 4):
    """The ceiling of the shaft around the round opening."""
    sheets = Sheets()
    middle = (STRONGHOLD_OCULUS_RADIUS + SHAFT_RADIUS) / 2
    for k in range(segments):
        a, b = math.tau * k / segments, math.tau * (k + 1) / segments
        rim = STRONGHOLD_OCULUS_RADIUS + RIM_WIDTH
        for i, (r0, r1) in enumerate(((STRONGHOLD_OCULUS_RADIUS, rim), (rim, middle), (middle, SHAFT_RADIUS))):
            corners = [on_circle(r0, 0, a), on_circle(r1, 0, a), on_circle(r1, 0, b), on_circle(r0, 0, b)]
            sheets.add("stained" if (k + i) % 3 == 0 else "sheet", corners, (0, 0, -9))
        turn = Matrix.Rotation(a, 4, "Z")
        # Only the lower sides of the beams, as the ceiling is see-through from above
        ends = (STRONGHOLD_OCULUS_RADIUS, SHAFT_RADIUS)
        for side in (-0.5, 0.5):
            points = [(ends[0], side, 0), (ends[1], side, 0), (ends[1], 0, -0.9), (ends[0], 0, -0.9)]
            sheets.add("tarnish", [turn @ Vector(p) for p in points], turn @ Vector((middle, 0, -50)))
    sheets.finish()
    ring = [on_circle(STRONGHOLD_OCULUS_RADIUS, 0, math.tau * k / 32) for k in range(33)]
    for a, b in pairwise(ring):
        tube("steel", a, b, 0.35, sides=4)
    strokes(ring)


def build_shaft_wall(segments=SHAFT_LASER_ROWS * 4):
    """A ring of the shaft, which repeats all the way down, with the rails that carry the guns."""
    rng = random.Random(3)  # noqa: S311
    sheets = Sheets()
    for k in range(segments):
        a, b = math.tau * k / segments, math.tau * (k + 1) / segments
        for low, high in ((0.0, SHAFT_BAND / 2), (SHAFT_BAND / 2, SHAFT_BAND)):
            corners = [on_circle(SHAFT_RADIUS, z, t) for t, z in ((a, low), (b, low), (b, high), (a, high))]
            material = "stained" if rng.random() < 0.4 else "sheet"
            if low and k % 2:
                add_corrugated(sheets, corners, (0, 0, SHAFT_BAND / 2), 11, material)
            else:
                add_buckled(sheets, corners, (0, 0, SHAFT_BAND / 2), rng, material, dent=0.55)
    sheets.finish()
    ring = [on_circle(SHAFT_RADIUS - 0.4, 0, math.tau * k / segments) for k in range(segments)]
    for a, b in pairwise([*ring, ring[0]]):
        tube("steel", a, b, 0.32, sides=4)
    strokes(ring, closed=True)
    for k in range(segments):
        turn = Matrix.Rotation(math.tau * k / segments, 4, "Z")
        if k % 4:
            box("tarnish", (SHAFT_RADIUS - 0.35, 0, SHAFT_BAND / 2), (0.7, 0.5, SHAFT_BAND), (turn,))
        else:
            box(
                "machine",
                (SHAFT_RADIUS - SHAFT_RAIL_DEPTH / 2, 0, SHAFT_BAND / 2),
                (SHAFT_RAIL_DEPTH, 3.4, SHAFT_BAND),
                (turn,),
            )
            for s in (-1, 1):
                box(
                    "lamp",
                    (SHAFT_RADIUS - SHAFT_RAIL_DEPTH, s * 1.55, SHAFT_BAND / 2),
                    (0.08, 0.12, SHAFT_BAND * 0.8),
                    (turn,),
                )
        strokes([turn @ Vector((SHAFT_RADIUS - 1.0, 0, z)) for z in (0, SHAFT_BAND)])


# --- Previews of what the game puts together ---


def spot(x, z, y=0.0):
    """Turn a position in the game into one of this script."""
    return Vector((-x, z, y))


def build_hall_scene():
    for i in range(4):
        turn = Matrix.Rotation(math.pi / 2 * i, 4, "Z")
        place(build_hall_wall, turn @ Vector((0, HALF, 0)), turn=turn)
    build_hall_floor()
    place(build_hall_ceiling, (0, 0, HEIGHT))
    for cart in TRANSPORTERS:
        turn = Matrix.Rotation(cart.yaw, 4, "Z")
        place(build_transporter, spot(cart.x, cart.z), turn=turn)
        if cart.load:
            place(build_rocket_load if cart.load == "rocket" else build_crate_load, spot(cart.x, cart.z), turn=turn)
    for crane in CRANES:
        place(build_crane, spot(crane.x, crane.z), turn=Matrix.Rotation(crane.yaw, 4, "Z"))
    angle = math.radians(78.0) - 5.18
    for tower in build_cover_towers(floor_y=0, ceiling_height=HEIGHT, orbit_radius=74.0, start_angle=angle):
        at = spot(tower.base.x, tower.base.z)
        box("black", at + Vector((0, 0, HEIGHT / 2)), (4.8, 4.8, HEIGHT))
        for s in (-0.9, 0.9):
            for size in ((0.25, 4.86, HEIGHT - 6), (4.86, 0.25, HEIGHT - 6)):
                box("lamp", at + Vector((s if size[0] < 1 else 0, s if size[1] < 1 else 0, HEIGHT / 2)), size)


def build_dome_scene():
    build_dome_wall()
    build_dome_floor()
    for k in range(5):
        tube("armor", on_circle(66, 0, k * 1.257), on_circle(66, 34, k * 1.257), 3, sides=12)


def build_shaft_scene():
    for i in range(-5, 4):
        place(build_shaft_wall, (0, 0, SHAFT_BAND * i))


SHOTS = {  # Eye, target, and focal length
    "hall_scene": {
        "chase": (spot(77, 14, 18), spot(58, -48, 13), 20),
        "chase2": (spot(-14, -78, 18), spot(-66, -34, 12), 20),
        "corner": (spot(30, 76, 17), spot(84, 60, 14), 20),
        "above": (spot(-18, 26, 24), spot(-66, 66, 4), 20),
        "guide": (spot(77, 14, 18), spot(58, -48, 13), 20),
    },
    "dome_scene": {"chase": ((66, 12, 18), (40, -60, 13), 20), "guide": ((66, 12, 18), (40, -60, 13), 20)},
    "shaft_scene": {"chase": ((52, 10, 6), (20, -62, -6), 20), "guide": ((52, 10, 6), (20, -62, -6), 20)},
}


def preview(models, centers, out):
    """Render the cranes and transporters from all sides, but the rooms from the inside."""
    for model, _, lines, _ in models.values():
        model.hide_render = lines.hide_render = True
    render_previews({n: m for n, m in models.items() if n in CENTERS}, centers, out)
    scene, cam, lights = STATE.stage
    for model, _, lines, _ in models.values():
        model.hide_render = lines.hide_render = True
    for lamp, *_ in lights:
        lamp.hide_render = True
    # The game has no shadows either
    for energy, direction in ((3.0, (-0.45, 0.35, 0.82)), (0.8, (0.45, -0.35, -0.25)), (0.9, (0.8, -0.6, 0.3))):
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy = energy
        sun.data.use_shadow = False
        sun.rotation_euler = Vector(direction).to_track_quat("Z", "Y").to_euler()
        scene.collection.objects.link(sun)
    scene.render.resolution_x, scene.render.resolution_y = 720, 405
    cam.data.clip_end = 1500
    for name, shots in SHOTS.items():
        if name not in models:
            continue
        model, _, lines, _ = models[name]
        model.hide_render = False
        for shot, (eye, target, lens) in shots.items():
            cam.location = eye
            aim(cam, target)
            cam.data.lens = lens
            lines.hide_render = shot != "guide"
            scene.render.filepath = str(out / f"{name}_{shot}.png")
            bpy.ops.render.render(write_still=True)
        model.hide_render = lines.hide_render = True


def build_loaded_rocket():
    build_transporter()
    build_rocket_load()


def build_loaded_crates():
    build_transporter()
    build_crate_load()


ROOM = (0.60, 0.46, 0.42)
UNIT = (0.62, 0.72, 0.82)
# Builder, radius that the preview has to show, and color of the guide lines as displayed
ROOMS = {
    "hall_wall": (build_hall_wall, 12.0, ROOM),
    "hall_floor": (build_hall_floor, 12.0, ROOM),
    "hall_ceiling": (build_hall_ceiling, 12.0, ROOM),
    "hall_roof": (build_hall_roof, 12.0, ROOM),
    "crane": (build_crane, 18.0, UNIT),
    "transporter": (build_transporter, 8.0, UNIT),
    "rocket_load": (build_rocket_load, 8.0, UNIT),
    "crate_load": (build_crate_load, 8.0, UNIT),
    "dome_wall": (build_dome_wall, 12.0, ROOM),
    "dome_floor": (build_dome_floor, 12.0, ROOM),
    "shaft_ceiling": (build_shaft_ceiling, 12.0, ROOM),
    "shaft_wall": (build_shaft_wall, 12.0, ROOM),
    "loaded_rocket": (build_loaded_rocket, 8.0, UNIT),
    "loaded_crates": (build_loaded_crates, 8.0, UNIT),
    "hall_scene": (build_hall_scene, 12.0, ROOM),
    "dome_scene": (build_dome_scene, 12.0, ROOM),
    "shaft_scene": (build_shaft_scene, 12.0, ROOM),
}
PREVIEW_ONLY = ("loaded_rocket", "loaded_crates", *SHOTS)
CENTERS = {"crane": (0, 6, 15), "transporter": (0, 0, 1), "loaded_rocket": (0, 0, 2), "loaded_crates": (0, 0, 2)}
OCCLUSION_REACH = {"hall_wall": 1.5, "hall_ceiling": 1.5, "dome_wall": 1.5, "shaft_wall": 1.5, "transporter": 0.8}

run(ROOMS, centers=CENTERS, preview_only=PREVIEW_ONLY, reach=OCCLUSION_REACH, rooms=("dome_wall",), preview=preview)
