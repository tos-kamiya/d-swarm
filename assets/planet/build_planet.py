# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001  (Blender script full of coordinates, not a package)
"""Model the enemies and the energy towers of the planet stage, and render previews or export them for the game.

The towers in the first room of the stronghold are the same monoliths, so that they are modelled here as well.

The commands are those of assets/enemy/build_enemies.py, with this script instead.

Axes: +Y is forward and +Z is up. The export turns them into the game's +Z forward and +Y up.
The armed machines have white ceramic shells around a dark core. The fortress is dark armor, so that the white mortars
stand out on it. The square towers store energy for it: they are black monoliths with lit channels.
"""

from __future__ import annotations

import math
import sys
from itertools import pairwise
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_kit import (
    MIRROR,
    STATE,
    VIEWS,
    aim,
    around_up,
    block,
    box,
    broken_block,
    cage,
    place,
    render_previews,
    run,
    strokes,
    tube,
)

from dswarm.tuning import (
    SIEGE_BOSS_CORE_HEIGHT,
    SIEGE_DECK_HEIGHT,
    SIEGE_MORTAR_OFFSETS,
    SIEGE_RESERVE_DEPTH,
    SIEGE_RESERVE_OFFSETS,
    STRONGHOLD_VAULT_HEIGHT,
    STRONGHOLD_WALL_HEIGHT,
)

FOUR = tuple(a @ b for a in MIRROR for b in (Matrix(), Matrix.Scale(-1, 4, (0, 1, 0))))


def ring(radius, count, start=0.0):
    """Return points of a circle around the vertical axis."""
    turns = [math.radians(start) + math.tau * i / count for i in range(count)]
    return [(radius * math.cos(t), radius * math.sin(t)) for t in turns]


# --- Enemies ---


def build_broken_bomber():
    build_bomber(core_cuts=(((1, 0, 0), 0.75), ((1, 0, 0), -0.75)))


def build_bomber(core_cuts=()):
    """A wide, split wing that carries a rack of bombs between its shells. The player mostly sees it from below.

    The dark core of the wing is cut into chunks by planes.
    """
    wing = [
        *((0.62, 2.35, 0.12), (0.62, -1.35, 0.12), (4.5, -1.0, 0.12), (4.5, -1.75, 0.12), (2.2, -1.5, 0.12)),
        *((0.62, 0.7, 0.72), (0.62, -1.1, 0.72), (1.7, -0.4, 0.52), (1.7, -1.15, 0.52)),
    ]
    block("ceramic", wing, MIRROR)
    under = [
        *((0.95, 1.75, 0.0), (0.95, -1.2, 0.0), (3.9, -0.95, 0.0), (3.9, -1.55, 0.0)),
        *((0.95, 0.5, -0.50), (0.95, -1.0, -0.50), (1.8, -0.35, -0.38), (1.8, -1.05, -0.38)),
    ]
    block("ceramic", under, MIRROR)
    # Dark core with an eye
    core = [(0.62, 1.9), (1.0, 1.2), (4.2, -1.02), (4.2, -1.6), (0.9, -1.55)]
    broken_block("machine", [(s * x, y, z) for x, y in core for s in (-1, 1) for z in (0.0, 0.13)], core_cuts)
    block(
        "machine", [(x, y, z) for x in (-0.55, 0.55) for y, h in ((2.2, 0.15), (0.4, 0.6), (-1.7, 0.5)) for z in (0, h)]
    )
    box("black", (0, 2.15, 0.08), (0.95, 0.4, 0.26))
    box("lamp", (0, 2.36, 0.08), (0.6, 0.05, 0.1))
    # Bomb rack
    box("black", (0, 0.1, -0.1), (1.5, 2.7, 0.3))
    for y in (-0.85, 0.1, 1.05):
        tube("machine", (0, y, -0.75), (0, y, -0.2), 0.30, 0.40)
        tube("lamp", (0, y, -0.86), (0, y, -0.75), 0.16, 0.30)
        box("machine", (0, y - 0.47, -0.32), (1.6, 0.14, 0.5))
    # Engines
    for x in (0.55, 1.45):
        box("machine", (x, -1.62, 0.16), (0.66, 0.7, 0.44), MIRROR)
        box("lamp", (x, -1.985, 0.16), (0.44, 0.04, 0.22), MIRROR)
    # Guide lines
    cage([(0, 2.6, 0.1), (-4.7, -1.4, 0.1), (4.7, -1.4, 0.1), (0, -1.9, 0.1), (0, 0, 0.95), (0, 0, -0.95)])


def add_mortar(base, scale, shell_height):
    """Add a gun whose thick barrel points steeply up and forward, between two tall shells."""

    def at(x, y, z):
        return (x * scale, y * scale, base + z * scale)

    tube("machine", at(0, 0, 0), at(0, 0, 0.55), 1.75 * scale, 1.55 * scale)
    shell = [
        *((0.72, -1.55, 0.05), (0.72, 1.45, 0.05), (1.75, -1.05, 0.05), (1.75, 1.0, 0.05)),
        *((0.72, -1.0, shell_height), (0.72, 0.45, shell_height), (1.12, -0.75, shell_height - 0.15)),
        *((1.12, 0.25, shell_height - 0.15), (1.72, -0.7, 0.95), (1.72, 0.6, 0.95)),
    ]
    block("ceramic", [at(*p) for p in shell], MIRROR)
    # Barrel along the direction (0, 0.6, 0.8) from its pivot
    pivot = Vector((0, 0, 1.2))

    def along(d, x=0.0, up=0.0):
        return at(*(pivot + Vector((x, 0.6 * d - 0.8 * up, 0.8 * d + 0.6 * up))))

    tube("machine", along(-0.75), along(1.05), 0.70 * scale, 0.62 * scale)
    tube("black", along(1.0), along(2.45), 0.46 * scale, 0.46 * scale)
    tube("ceramic", along(1.9), along(2.75), 0.60 * scale, 0.66 * scale)
    tube("black", along(2.7), along(2.86), 0.60 * scale, 0.58 * scale)
    tube("lamp", along(2.8), along(2.92), 0.42 * scale)
    # Recoil cylinder on the rear side
    tube("machine", along(-0.3, up=0.68), along(1.6, up=0.62), 0.17 * scale, sides=6)
    cage(
        [at(*p) for p in ((1.85, 1.6, 0), (1.85, -1.65, 0), (-1.85, 1.6, 0), (-1.85, -1.65, 0))]
        + [at(x, y, shell_height + 0.05) for x in (-1.2, 1.2) for y in (-1.0, 0.45)]
    )


def build_howitzer():
    """A gun dug into the ground on four claws; its origin lies 1.4 above the ground."""
    tube("machine", (0, 0, -2.4), (0, 0, -0.9), 2.0, 1.8, sides=8)
    foot = [
        *((1.05, 0.65, -0.95), (0.65, 1.05, -0.95), (1.25, 0.85, -1.35), (0.85, 1.25, -1.35)),
        *((2.35, 1.95, -1.25), (1.95, 2.35, -1.25), (2.55, 2.05, -2.4), (2.05, 2.55, -2.4)),
    ]
    block("machine", foot, FOUR)
    add_mortar(-0.9, 1.0, 1.85)


def build_siege_mortar():
    """One of the big mortars of the fortress, centered on its hit sphere."""
    add_mortar(-2.4, 1.45, 2.05)
    # Shells of the magazine behind the gun
    box("machine", (0, -2.55, -1.55), (2.3, 1.1, 1.5))
    for x in (-0.65, 0.65):
        box("lamp", (x, -3.12, -1.45), (0.7, 0.04, 0.5))


def build_siege_reserve():
    """The mortar with the lift that raises it out of the deck."""
    build_siege_mortar()
    top, bottom = -2.3, -2.3 - SIEGE_RESERVE_DEPTH
    tube("armor", (0, 0, top - 0.9), (0, 0, top), 3.4, 3.2)
    tube("machine", (0, 0, bottom), (0, 0, top - 0.5), 2.5)
    for turn in around_up(4, 45):
        block(
            "steel", [turn @ Vector((x, y, z)) for x in (2.2, 2.95) for y in (-0.35, 0.35) for z in (bottom, top - 0.8)]
        )
    for k in range(1, 4):
        tube("lamp", (0, 0, top - 3.4 * k), (0, 0, top - 3.4 * k + 0.3), 2.62)


# --- Fortress ---

PYLONS = ((36.0, 34.0, 36.0), (46.0, 2.0, 48.0))  # Position and top of the towers beside the fortress, which feed it


def build_broken_fortress():
    build_fortress(plug_cuts=(((1, 0, 0), 0.0), ((0, 1, 0), 0.0)))


def build_fortress(plug_cuts=()):
    """The plug of the shaft: a dark armored mound, sockets for the mortars, and power lines from the towers.

    The mass under the armor is cut into chunks by planes.
    """
    deck = SIEGE_DECK_HEIGHT
    if plug_cuts:
        plug = [(x, y, z) for r, z in ((43.2, 1.0), (34.4, deck - 0.3)) for x, y in ring(r, 12, 15)]
        broken_block("machine", plug, plug_cuts)
    else:
        tube("machine", (0, 0, 1.0), (0, 0, deck - 0.3), 43.2, 34.4, sides=12)
    half = math.tau / 24
    for turn in around_up(12):

        def wedge(radius, height, gap, turn=turn):
            """Return the two corners of a facet at some radius, short of its joints."""
            y = radius * math.sin(half) - gap
            return [turn @ Vector((radius * math.cos(half), s * y, height)) for s in (-1, 1)]

        block(
            "armor",
            wedge(43.9, 1.0, 0.5)
            + wedge(42.6, 3.2, 0.9)
            + wedge(36.6, 7.4, 0.9)
            + wedge(34.9, 7.7, 0.5)
            + wedge(34.0, 1.0, 0.5),
        )
        block(
            "armor",
            wedge(34.2, deck - 0.5, 0.35)
            + wedge(14.0, deck - 0.5, 0.35)
            + wedge(33.8, deck, 0.6)
            + wedge(14.4, deck, 0.6),
        )
    for right, up, back in SIEGE_MORTAR_OFFSETS:
        tube("machine", (-right, back, deck - 0.4), (-right, back, up - 2.3), 3.9, 3.0)
        for turn in around_up(4, 45):
            plate = [
                turn @ Vector((x, y, z))
                for z, r in ((deck - 0.2, 4.3), (up - 2.6, 3.3))
                for x in (r - 0.8, r)
                for y in (-1.2, 1.2)
            ]
            block("armor", [p + Vector((-right, back, 0)) for p in plate])
    # Closed hatches over the reserve mortars, with lit rims
    for right, _, back in SIEGE_RESERVE_OFFSETS:
        tube("black", (-right, back, deck - 0.3), (-right, back, deck + 0.10), 3.9, sides=8)
        tube("lamp", (-right, back, deck), (-right, back, deck + 0.16), 3.6, sides=8)
        tube("machine", (-right, back, deck), (-right, back, deck + 0.24), 3.35, sides=8)
    # Central tower
    top = SIEGE_BOSS_CORE_HEIGHT - 3.6
    tube("machine", (0, 0, deck - 0.4), (0, 0, top), 12.0, 5.7, sides=8)
    for turn in around_up(4, 45):
        rib = [
            *((13.6, -2.6, deck - 0.2), (13.6, 2.6, deck - 0.2), (8.0, -3.4, deck - 0.2), (8.0, 3.4, deck - 0.2)),
            *((11.2, -2.2, 11.4), (11.2, 2.2, 11.4), (6.6, -1.6, top + 0.5), (6.6, 1.6, top + 0.5)),
            *((4.9, -1.6, top + 0.5), (4.9, 1.6, top + 0.5)),
        ]
        block("armor", [turn @ Vector(p) for p in rib])
    # Heavy power lines, over the deck and level across to the towers, as the ground rises around the shaft
    for (x, y, _), degrees in zip(PYLONS, (45, -15), strict=True):
        t = math.radians(degrees)
        path = [(math.cos(t) * r, math.sin(t) * r, z) for r, z in ((9.5, deck + 0.7), (33.6, deck + 0.7))]
        path.append((x, y, deck + 0.7))
        for matrix in MIRROR:
            for a, b in pairwise(path):
                tube("steel", matrix @ Vector(a), matrix @ Vector(b), 0.75, sides=8)
            box("tarnish", matrix @ Vector(path[1]), (2.2, 2.2, 2.2))
            for r in (15, 21, 27):
                p = matrix @ Vector((math.cos(t) * r, math.sin(t) * r, deck + 0.7))
                step = matrix @ Vector((math.cos(t) * 0.35, math.sin(t) * 0.35, 0))
                tube("tarnish", p - step * 1.8, p + step * 1.8, 1.0)
                tube("lamp", p - step, p + step, 1.06)
    # Guide lines
    for r, z in ((44.2, 1.1), (35.0, deck + 0.1)):
        strokes([(x, y, z) for x, y in ring(r, 12, 15)], closed=True)
    for (x0, y0), (x1, y1) in zip(ring(44.2, 12, 15), ring(35.0, 12, 15), strict=True):
        strokes([(x0, y0, 1.1), (x1, y1, deck + 0.1)])
    cage([(x, y, z) for r, z in ((13.8, deck), (6.9, top + 0.5)) for x, y in ring(r, 4, 45)])


def build_core():
    """The energy core on top of the fortress, around its hit sphere: a lit bulb in a dark cage."""
    tube("machine", (0, 0, -3.8), (0, 0, -2.6), 3.0, 2.6)
    tube("lamp", (0, 0, -2.8), (0, 0, 0), 1.9, 3.3)
    tube("lamp", (0, 0, 0), (0, 0, 2.6), 3.3, 1.8)
    tube("machine", (0, 0, 2.5), (0, 0, 3.4), 2.0, 1.4)
    tube("machine", (0, 0, -0.28), (0, 0, 0.28), 3.5)
    for turn in around_up(4):
        rib = [(1.9, -2.9), (3.5, 0), (1.9, 2.8), (1.5, 0)]
        block("machine", [turn @ Vector((x, y, z)) for x, z in rib for y in (-0.22, 0.22)])
    # Guide lines
    cage([*((x, y, 0) for x, y in ring(3.9, 8, 22.5)), (0, 0, 3.9), (0, 0, -3.9)])


def build_shutters():
    """The armor that closes around the core until all mortars are gone, and then sinks into the tower."""
    for turn in around_up(4, 45):
        petal = []
        for z, r, w in ((-3.5, 3.7, 1.9), (0.4, 4.5, 2.6), (2.6, 3.4, 1.8), (3.8, 1.6, 0.7)):
            petal += [turn @ Vector((x, y, z)) for x in (r - 0.7, r) for y in (-w, w)]
        block("ceramic", petal)


# --- Energy towers ---

TOWER_HALF = 2.4  # Half width of the obstacle
TOWER_LENGTH = 66.0  # Reaches the ground below the highest tower, even where the planet curves away
# Channels on two neighboring faces, as chains of (sideways, height below the top). The other two repeat them.
CHANNELS = (
    (
        (
            (-0.9, -2.2),
            (-0.9, -9.0),
            (0.3, -10.2),
            (0.3, -21.0),
            (-0.9, -22.2),
            (-0.9, -37.0),
            (0.0, -37.9),
            (0.0, -66.0),
        ),
        ((1.3, -5.5), (1.3, -14.5), (0.3, -15.5)),
        ((-1.6, -13.0), (-1.6, -27.0), (-0.9, -27.7)),
        ((1.4, -66.0), (1.4, -31.0), (0.4, -30.0), (0.4, -25.0)),
    ),
    (
        (
            (0.7, -1.2),
            (0.7, -6.0),
            (-0.5, -7.2),
            (-0.5, -17.5),
            (0.9, -18.9),
            (0.9, -33.0),
            (-0.3, -34.2),
            (-0.3, -66.0),
        ),
        ((-1.5, -3.8), (-1.5, -11.0), (-0.5, -12.0)),
        ((1.6, -10.0), (1.6, -23.5), (0.9, -24.2)),
        ((-1.4, -66.0), (-1.4, -28.0), (-0.5, -27.1), (-0.5, -22.0)),
    ),
)


def add_channel(turn, path, width, front):
    """Run a lit line with mitered bends over a face of a tower."""
    points = [Vector(p) for p in path]
    steps = [(b - a).normalized() for a, b in pairwise(points)]
    sides = []
    for before, after in zip([steps[0], *steps], [*steps, steps[-1]], strict=True):
        normal = Vector((-before.y - after.y, before.x + after.x)).normalized()
        sides.append(normal * (width / 2 / normal.dot(Vector((-before.y, before.x)))))
    for (a, da), (b, db) in pairwise(zip(points, sides, strict=True)):
        corners = [(x, *q) for q in (a + da, a - da, b + db, b - db) for x in (TOWER_HALF - 0.1, front)]
        block("lamp", [turn @ Vector(p) for p in corners])


def build_energy_tower():
    """A black monolith that stores energy, from its flat top at the origin down into the ground.

    Only the lit channels in its faces tell what it is.
    """
    wide, cut = TOWER_HALF - 0.04, TOWER_HALF - 0.24
    outline = [(a * x, b * y) for x, y in ((wide, cut), (cut, wide)) for a in (-1, 1) for b in (-1, 1)]
    block("black", [(x * k, y * k, z) for z, k in ((-TOWER_LENGTH, 1.0), (-0.2, 1.0), (0.0, 0.92)) for x, y in outline])
    for i, turn in enumerate(around_up(4)):
        for number, path in enumerate(CHANNELS[i % 2]):
            # The side channels lie a little deeper, so that they end cleanly at the main one
            width, front = (0.30, TOWER_HALF) if number == 0 else (0.18, TOWER_HALF - 0.012)
            add_channel(turn, path, width, front)
    # Guide lines
    r = TOWER_HALF + 0.06
    cage([(x, y, z) for x in (-r, r) for y in (-r, r) for z in (0.0, -TOWER_LENGTH)])


def build_energy_base():
    """The foot of a tower, at the height of the ground: a black plinth that collects the channels."""
    block(
        "black",
        [(a * r, b * r, z) for r, z in ((5.0, -10.0), (5.0, 0.3), (4.3, 0.9)) for a in (-1, 1) for b in (-1, 1)],
    )
    box("lamp", (0, 0, 0.9), (5.3, 5.3, 0.12))
    for turn in around_up(4):
        block(
            "lamp",
            [
                turn @ Vector((x, y, z))
                for x, z in ((2.5, 0.96), (4.32, 0.96), (4.32, 0.7), (2.5, 0.7))
                for y in (-0.15, 0.15)
            ],
        )
    # Guide lines
    strokes([(5.05, 5.05, 0.35), (-5.05, 5.05, 0.35), (-5.05, -5.05, 0.35), (5.05, -5.05, 0.35)], closed=True)


HALL_HEIGHT = STRONGHOLD_WALL_HEIGHT + STRONGHOLD_VAULT_HEIGHT
HALL_SOCKET = 0.9  # Height of the plinths at both ends


def cut_channel(path, lowest):
    """Return the part of a channel above some depth."""
    kept = []
    for (x0, z0), (x1, z1) in pairwise(path):
        if max(z0, z1) <= lowest:
            continue
        ends = [
            (x0 + (x1 - x0) * t, z0 + (z1 - z0) * t)
            for t in ((lowest - z0) / (z1 - z0) if z0 < lowest else 0, (lowest - z0) / (z1 - z0) if z1 < lowest else 1)
        ]
        kept += ends if not kept else ends[1:]
    return kept


def build_hall_tower():
    """The monolith as a pillar of the stronghold, from the floor at the origin up to the ceiling."""
    wide, cut = TOWER_HALF - 0.04, TOWER_HALF - 0.24
    outline = [(a * x, b * y) for x, y in ((wide, cut), (cut, wide)) for a in (-1, 1) for b in (-1, 1)]
    block("black", [(x, y, z) for z in (0.1, HALL_HEIGHT - 0.1) for x, y in outline])
    lift = Matrix.Translation((0, 0, HALL_HEIGHT))
    for i, turn in enumerate(around_up(4)):
        for number, path in enumerate(CHANNELS[i % 2]):
            width, front = (0.30, TOWER_HALF) if number == 0 else (0.18, TOWER_HALF - 0.012)
            add_channel(lift @ turn, cut_channel(path, HALL_SOCKET - HALL_HEIGHT), width, front)
    # Plinths that connect it to the floor and the ceiling
    for end, up in ((0.0, 1), (HALL_HEIGHT, -1)):
        plinth = [
            (a * r, b * r, end + up * z)
            for r, z in ((3.7, 0.02), (3.7, 0.4), (3.2, HALL_SOCKET))
            for a in (-1, 1)
            for b in (-1, 1)
        ]
        block("black", plinth)
        # Only a rim, as the game cuts the tower open where it passes the player
        box("lamp", (0, TOWER_HALF + 0.09, end + up * HALL_SOCKET), (5.16, 0.18, 0.12), around_up(4))
    # Guide lines
    r = TOWER_HALF + 0.06
    cage([(x, y, z) for x in (-r, r) for y in (-r, r) for z in (0.05, HALL_HEIGHT - 0.05)])


# --- Previews of what the game puts together ---


def tower_at(x, y, top, scale=1.0):
    """Stand a tower on the ground at the height 0."""
    place(build_energy_tower, (x, y, top), scale)
    place(build_energy_base, (x, y, 0), scale)


def build_towers_scene():
    """Some towers of the plains."""
    tower_at(-13, 0, 40)
    tower_at(12, 16, 21)
    tower_at(13, -45, 44)
    tower_at(-70, -90, 29)
    tower_at(80, -120, 43)
    box("rock", (0, -150, -0.5), (900, 500, 1.0))


def build_siege_scene(*, is_open=False):
    """The fortress as the squadron hovers in front of it."""
    build_fortress()
    place(build_core, (0, 0, SIEGE_BOSS_CORE_HEIGHT))
    if is_open:
        for right, up, back in SIEGE_RESERVE_OFFSETS[:3]:
            place(build_siege_reserve, (-right, back, up))
    else:
        place(build_shutters, (0, 0, SIEGE_BOSS_CORE_HEIGHT))
        for right, up, back in SIEGE_MORTAR_OFFSETS:
            place(build_siege_mortar, (-right, back, up))
    for x, y, top in PYLONS:
        for s in (-1, 1):
            tower_at(s * x, y, top, scale=2.8 / TOWER_HALF)
    box("rock", (0, 0, -0.5), (900, 700, 1.0))


def build_siege_open():
    """The same with the core open, and with reserve mortars raised, to show both at once."""
    build_siege_scene(is_open=True)


SHOTS = {  # Eye, target, and focal length
    "towers_scene": {
        "view": ((4, 62, 17), (0, -20, 17), 24),
        "near": ((3, 24, 12), (13, -45, 21), 24),
        "guide": ((4, 62, 17), (0, -20, 17), 24),
    },
    "siege_scene": {
        "view": ((0, 92, 27), (0, 0, 15), 26),
        "near": ((-22, 52, 25), (-4, 4, 12), 26),
        "guide": ((0, 92, 27), (0, 0, 15), 26),
    },
    "siege_open": {"near": ((-22, 52, 25), (-4, 4, 12), 26), "view": ((0, 92, 27), (0, 0, 15), 26)},
}


def preview(models, centers, out):
    """Render single models from all sides, but the scenes as the squadron sees them."""
    VIEWS["below"] = (0.30, -0.95, -0.42)  # How the player sees the bombers
    for model, _, lines, _ in models.values():
        model.hide_render = lines.hide_render = True
    render_previews({n: m for n, m in models.items() if n not in SHOTS}, centers, out)
    scene, cam, lights = STATE.stage
    for model, _, lines, _ in models.values():
        model.hide_render = lines.hide_render = True
    for lamp, *_ in lights:
        lamp.hide_render = True
    for energy, direction in ((3.2, (0.45, 0.35, 0.82)), (0.6, (-0.8, 0.6, 0.3))):
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy = energy
        sun.rotation_euler = Vector(direction).to_track_quat("Z", "Y").to_euler()
        scene.collection.objects.link(sun)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 3.0
    scene.render.resolution_x, scene.render.resolution_y = 640, 400
    cam.data.clip_end = 1500
    for name, (model, _, lines, _) in models.items():
        model.hide_render = False
        for shot, (eye, target, lens) in SHOTS.get(name, {}).items():
            cam.location = eye
            aim(cam, target)
            cam.data.lens = lens
            lines.hide_render = shot != "guide"
            scene.render.filepath = str(out / f"{name}_{shot}.png")
            bpy.ops.render.render(write_still=True)
        model.hide_render = lines.hide_render = True


PLANT = (0.72, 0.82, 0.92)
# Builder, radius that the preview has to show, and color of the guide lines as displayed
PLANET = {
    "bomber": (build_bomber, 3.6, (0.98, 0.52, 0.42)),
    "howitzer": (build_howitzer, 3.4, (1.0, 0.76, 0.40)),
    "siege_mortar": (build_siege_mortar, 3.9, (1.0, 0.76, 0.40)),
    "siege_reserve": (build_siege_reserve, 9.0, (1.0, 0.76, 0.40)),
    "siege_fortress": (build_fortress, 46.0, (0.66, 0.52, 0.56)),
    "siege_core": (build_core, 4.4, (1.0, 0.60, 0.26)),
    "siege_shutters": (build_shutters, 4.6, (1.0, 0.60, 0.26)),
    "energy_tower": (build_energy_tower, 30.0, PLANT),
    "energy_base": (build_energy_base, 5.5, PLANT),
    "hall_tower": (build_hall_tower, 15.0, PLANT),
    "towers_scene": (build_towers_scene, 12.0, PLANT),
    "siege_scene": (build_siege_scene, 14.0, (0.80, 0.68, 0.66)),
    "siege_open": (build_siege_open, 14.0, (0.80, 0.68, 0.66)),
}
CENTERS = {
    "howitzer": (0, 0.2, 0.1),
    "siege_mortar": (0, 0, -0.2),
    "siege_reserve": (0, 0, -7.0),
    "energy_tower": (0, 0, -28.0),
    "energy_base": (0, 0, 0.6),
    "hall_tower": (0, 0, 17.0),
}
# Distance at which surfaces darken each other, where the default is too small for the size of the model
OCCLUSION_REACH = {
    "siege_mortar": 0.8,
    "siege_reserve": 1.2,
    "siege_fortress": 4.0,
    "siege_core": 1.0,
    "siege_shutters": 1.0,
    "energy_tower": 1.2,
    "energy_base": 1.2,
    "hall_tower": 1.2,
}

# Shapes with sequences in dswarm.wreck, and what their wrecks are built from
WRECKS = {
    "bomber": build_broken_bomber,
    "howitzer": build_howitzer,
    "siege_mortar": build_siege_mortar,
    "siege_reserve": build_siege_reserve,
    "siege_fortress": build_broken_fortress,
    "siege_core": build_core,
}

run(PLANET, centers=CENTERS, preview_only=tuple(SHOTS), reach=OCCLUSION_REACH, wrecks=WRECKS, preview=preview)
