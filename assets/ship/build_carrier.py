# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001  (Blender script full of coordinates, not a package)
"""A carrier built in haste with what was at hand: three flight decks around a hull that nobody finished.

Same commands and axes as build_ship.py:

PYTHONPATH=$(hatch run python -c "import pathlib, pyglet; print(pathlib.Path(pyglet.__file__).parents[1])") \
    blender -b --factory-startup -P assets/ship/build_carrier.py -- export src/dswarm/assets

Replace 'export src/dswarm/assets' with 'preview previews/carrier' for the overview and deck views.
Deck 01 is on top. Looking forward from astern, deck numbers increase clockwise.
"""

from __future__ import annotations

import math
import sys
from itertools import pairwise
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_kit
from build_ship import build_player, build_wingman
from export_model import toward_minus_z
from model_kit import MIRROR, STATE, add_pipe, around, block, box, link, place, render_previews, run, tube

HANGAR_LENGTH = 42
SHAFT_ROOF = 17.5  # Hardly higher than the plates beside it
CAR_ROOF = 17.18
FRAME_TOP = SHAFT_ROOF  # Of the coil frames over the catapult
HEX = around(6)  # The faces of the hull
FACES = HEX[::2]  # Those with a flight deck
GAPS = HEX[1::2]  # Those left open, with tanks and cargo strapped to the frame
SIDES = tuple(turn @ mirror for turn in FACES for mirror in MIRROR)
GAP_SIDES = tuple(turn @ mirror for turn in GAPS for mirror in MIRROR)
# Whatever plates could be found, in the order of the sides. None leaves the ribs bare
DECK_PLATES = (
    "ceramic",
    "sheet",
    "ceramic",
    "ceramic",
    None,
    "ceramic",
    "stained",
    "ceramic",
    "ceramic",
    "sheet",
    None,
)
GAP_PLATES = (None, "stained", None, "sheet", None, None, "ceramic")
BLUE = (0.035, 0.56, 1.0)
PAINT = (0.93, 0.155, 0.028)


def drum(material, rear, front, a, b):
    """Hexagonal drum with the given distances from the axis to the flats."""
    block(material, [turn @ Vector((h / math.sqrt(3), y, h)) for h, y in ((a, rear), (b, front)) for turn in HEX])


def panel(material, outline, base, top, copies=SIDES):
    block(material, [(x, y, z) for x, y in outline for z in (base, top)], copies)


def shoulder(rear, front, height, copies, plates, shift):
    """Plate the corners of the hull with mismatched sheets. Where there is none, the ribs and stringers show."""
    outline = [(4.2, rear + 1.1), (5.3, rear), (8.55, rear), (8.55, front - 1.3), (7.4, front), (4.2, front)]
    points = [(x, y, 15.05) for x, y in outline] + [(min(x, 7.85), y, height) for x, y in outline]
    for i, turn in enumerate(copies):
        material = plates[(i * 4 + shift) % len(plates)]
        if material is None:
            count = max(2, round((front - rear) / 2.6))
            for k in range(count):
                y = rear + 0.5 + (front - rear - 1.0) * k / (count - 1)
                box("steel", (6.2, y, 15.95), (3.9, 0.24, 0.75), (turn,))
            for x in (4.6, 7.6):
                box("tarnish", (x, (rear + front) / 2, 16.3), (0.26, front - rear, 0.26), (turn,))
            tube("steel", (4.6, rear + 0.5, 16.3), (7.6, front - 0.5, 16.3), 0.12, sides=4, copies=(turn,))
            continue
        block(material, points, (turn,))
        for y in (rear + 1.5, front - 1.5):
            box("machine", (5.45, y, height), (1.1, 0.22, 0.05), (turn,))


def patch(turn, x, y, height, size, angle, material):
    """Weld a scrap of metal over a joint, not quite straight."""
    place_on = turn @ Matrix.Translation((x, y, height)) @ Matrix.Rotation(math.radians(angle), 4, "Z")
    box(material, (0, 0, 0), (*size, 0.14), (place_on,))
    for sx in (-1, 1):
        for sy in (-1, 1):
            box("black", (sx * (size[0] / 2 - 0.2), sy * (size[1] / 2 - 0.2), 0.08), (0.16, 0.16, 0.06), (place_on,))


def deck_number(number, turn):
    """Square-cut stencil in two halves, painted on the dark apron behind the launch shoe."""
    # The underline marks the stern side even when the carrier rolls.
    box("ceramic", (0, -37.72, SHAFT_ROOF), (5.94, 0.29, 0.06), (turn,))
    for x, digit in ((-1.63, 0), (1.63, number)):
        segments = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg")[digit]
        for name, y in (("a", 2.23), ("g", 0), ("d", -2.23)):
            if name in segments:
                for sign in (-1, 1):
                    box("ceramic", (x + sign * 0.54, -34.78 + y, SHAFT_ROOF), (0.94, 0.50, 0.05), (turn,))
        for name, side, row in (("b", 1, 1), ("c", 1, -1), ("e", -1, -1), ("f", -1, 1)):
            if name in segments:
                box("ceramic", (x + side * 1.05, -34.78 + row * 1.11, SHAFT_ROOF), (0.51, 2.08, 0.055), (turn,))


def elevators():
    """A fixed shaft on each face, as low as the plates beside it, and a car of thin sheets that moves inside.

    The number is on the roof of the shaft. Both are open toward the bow, without doors. The floor of the car stops
    flush with the deck.
    """
    for number, turn in enumerate(FACES, 1):
        pair = tuple(turn @ mirror for mirror in MIRROR)
        # The shaft is a part of its own, as the exporter would drop the walls that the raised car hides.
        STATE.part = f"shaft_{number:02}"
        ceiling = SHAFT_ROOF - 0.25
        box("machine", (3.69, -35, (10.65 + ceiling) / 2), (1.18, 8, ceiling - 10.65), pair)
        box("machine", (0, -39.1, (10.65 + ceiling) / 2), (8.56, 0.2, ceiling - 10.65), (turn,))
        for y in (-37, -33):
            box("steel", (3.06, y, 14), (0.08, 0.3, 6.4), pair)
            tube("machine", (2.3, y, 11), (2.3, y, 11.3), 0.4, copies=pair)
        box("armor", (0, -35, SHAFT_ROOF - 0.125), (8.6, 8.4, 0.25), (turn,))
        box("floor", (0, -35, SHAFT_ROOF), (7.7, 7.0, 0.03), (turn,))
        box("paint", (4.05, -35, SHAFT_ROOF), (0.24, 8.2, 0.05), pair)
        for y in (-38.8, -31.2):
            box("paint", (0, y, SHAFT_ROOF), (7.86, 0.53, 0.05), (turn,))
            for x in range(-3, 4):
                panel(
                    "black",
                    [(x - 0.22 + d + v, y + v) for d in (0, 0.43) for v in (-0.26, 0.26)],
                    SHAFT_ROOF + 0.01,
                    SHAFT_ROOF + 0.04,
                    (turn,),
                )
        box("lamp", (0, -30.79, SHAFT_ROOF - 0.125), (4.6, 0.04, 0.11), (turn,))
        box("paint", (3.2, -30.98, (16 + ceiling) / 2), (0.2, 0.06, ceiling - 16), pair)
        deck_number(number, turn)

        # The car clears the ceiling of the shaft by a hand, and the ships clear its own roof.
        STATE.part = f"lift_{number:02}"
        for y in (-37, -33):
            tube("steel", (2.3, y, 10), (2.3, y, 15.8), 0.22, copies=pair)
        box("machine", (0, -35, 15.87), (5.9, 7.9, 0.2), (turn,))
        box("floor", (0, -35, 15.985), (5.8, 7.9, 0.03), (turn,))
        box("steel", (1.55, -35, 16.02), (0.45, 7.9, 0.06), pair)
        box("sheet", (2.925, -35, 16.56), (0.05, 7.9, 1.18), pair)
        box("sheet", (0, -38.925, 16.56), (5.8, 0.05, 1.18), (turn,))
        box("sheet", (0, -35, CAR_ROOF - 0.02), (5.9, 7.9, 0.04), (turn,))
        # Pressed ribs stiffen the sheets
        for y in (-38, -36.5, -35, -33.5, -32):
            box("tarnish", (2.885, y, 16.55), (0.05, 0.14, 1.1), pair)
        for x in (0.6, 1.8):
            box("tarnish", (x, -38.885, 16.55), (0.14, 0.05, 1.1), pair)
        # A bright rim and low lamps show the car on its way up in the dark
        box("ceramic", (0, -31.04, CAR_ROOF - 0.035), (5.9, 0.06, 0.07), (turn,))
        box("ceramic", (2.915, -31.04, 16.55), (0.07, 0.06, 1.14), pair)
        box("lamp", (0, -38.84, 16.3), (4.6, 0.04, 0.09), (turn,))
        box("lamp", (2.84, -35, 16.3), (0.04, 6.4, 0.07), pair)
        STATE.part = None


def accelerator():
    """Echo the asteroid mass driver's paired rails and three coil frames. Some of the jackets are missing."""
    box("machine", (2.38, 5.5, 16.38), (0.48, 62, 0.84), SIDES)
    for n, (start, end) in enumerate(((-22, -6), (-4, 11), (13, 26), (28, 36.5))):
        for i, turn in enumerate(SIDES):
            material = ("ceramic", "sheet", None, "ceramic", "stained")[(2 * i + 3 * n) % 5]
            if material is None:
                # The coils lie open
                for y in range(int(start) + 1, int(end), 2):
                    box("tarnish", (2.72, y, 16.5), (0.4, 0.9, 0.95), (turn,))
                continue
            block(
                material,
                [(2.55, y, z) for y in (start, end) for z in (16, 17.1)]
                + [(3.0, y, z) for y in (start + 0.35, end - 0.35) for z in (16.2, 16.85)],
                (turn,),
            )
    for y in (-5, 12, 27):
        # As low as the shafts of the elevators. The ships pass below, and the camera above
        box("machine", (3.54, y, (15.85 + FRAME_TOP) / 2), (0.52, 0.86, FRAME_TOP - 15.85), SIDES)
        box("machine", (0, y, FRAME_TOP - 0.16), (7.6, 0.86, 0.32), FACES)
        box("steel", (3.54, y, 16.42), (0.92, 1.28, 0.98), SIDES)
        for side in (-1, 1):
            box("lamp", (0, y + side * 0.43, FRAME_TOP - 0.16), (3.9, 0.06, 0.14), FACES)
        box("lamp", (0, y + 0.1, FRAME_TOP), (3.9, 0.2, 0.04), FACES)
        tube("armor", (3.54, y - 1.7, 16.1), (3.54, y, FRAME_TOP - 0.2), 0.18, sides=4, copies=SIDES)


def build_catapult():
    """Repeat plates, ribs and lights along the rails, which rush past the camera behind the ships.

    A model of its own for the first deck, in the place where the carrier has it. The game only draws it while the
    camera rides along there, as nobody would notice these details from farther away.

    The ships cover up to 1.4 m between two frames of the game. What stands out comes every 4 m, as it would seem to
    run backward if it were closer together.
    """
    for y in range(-19, 36, 4):
        box("armor", (0, y, 16), (2.16, 1.9, 0.03))
        # Above the way of the clamps, which slide aside up to the wall when they open
        for dy in (-1, 1):
            box("sheet", (2.06, y + dy, 16.65), (0.16, 0.3, 0.3), MIRROR)
        box("lamp", (2.12, y, 16.66), (0.05, 1.1, 0.1), MIRROR)
        # Capacitors on top of the coils, each with a light toward the stern
        block(
            "sheet",
            [
                (x, y + dy, z)
                for x, z in ((2.2, 16.8), (2.52, 16.8), (2.26, 17.12), (2.46, 17.12))
                for dy in (-0.5, 0.3)
            ],
            MIRROR,
        )
        box("lamp", (2.36, y - 0.51, 16.97), (0.16, 0.04, 0.16), MIRROR)
    # Light posts between the coil frames
    for y in (-16, -10.5, 0.5, 6.25, 17, 22, 32):
        block(
            "machine",
            [(x, y + dy, z) for x, z in ((3.3, 16), (3.7, 16), (3.45, 17.45), (3.7, 17.45)) for dy in (-0.16, 0.16)],
            MIRROR,
        )
        box("lamp", (3.57, y - 0.17, 17.1), (0.12, 0.04, 0.5), MIRROR)
    for y in (-5, 12, 27):
        # Windings around the ends of the beam, and marks and lights on the side of the camera, which is above it
        for x in (2.25, 2.7, 3.15, 3.6):
            box("tarnish", (x, y, FRAME_TOP - 0.16), (0.24, 1.02, 0.44), MIRROR)
        box("lamp", (3.26, y, 17.06), (0.04, 0.6, 0.2), MIRROR)
        for x in (0.3, 0.9, 1.5):
            block(
                "paint",
                [(x + d + v, y - 0.24 + v, z) for d in (-0.15, 0.15) for v in (-0.13, 0.13) for z in (17.4, 17.515)],
                MIRROR,
            )
    # Burnt by the engines behind the launch shoe
    panel("black", [(0.1, -26.3), (0.5, -26.3), (0.75, -28.4), (0.45, -30.6), (0.2, -30.6)], 15.99, 16.012, MIRROR)


# Outline of a clamp seen from astern: place across the deck, height, and material of the facets up to the next corner.
# It starts at the rail, goes up the outer side, and comes back around the jaws, which are open toward the wing
CLAMP_OUTLINE = (
    (1.30, 16.11, "machine"),
    (1.74, 16.11, "machine"),
    (1.84, 16.24, "armor"),
    (1.80, 16.42, "machine"),
    (1.67, 16.52, "sheet"),
    (1.66, 16.70, "sheet"),
    (1.54, 16.84, "armor"),
    (1.30, 16.85, "paint"),
    (0.96, 16.77, "paint"),
    (0.93, 16.68, "steel"),
    (1.24, 16.665, "black"),
    (1.33, 16.60, "black"),
    (1.24, 16.54, "steel"),
    (0.94, 16.535, "steel"),
    (0.95, 16.45, "armor"),
    (1.20, 16.36, "armor"),
)
CLAMP_JAWS = range(8, 16)  # Corners that reach for the wing
CLAMP_ZIGZAG = range(2, 8)  # Corners of the outer side
# Its cross sections from astern: place along the rail, reach of the jaws, height, and width, as shares of the outline
CLAMP_SECTIONS = (
    (-0.94, 0.0, 0.42, 0.72),
    (-0.68, 0.1, 0.80, 1.0),
    (-0.42, 0.45, 0.88, 0.90),
    (-0.20, 1.0, 1.0, 1.0),
    (0.08, 1.0, 1.0, 0.91),
    (0.36, 1.0, 1.0, 1.0),
    (0.60, 0.35, 0.80, 0.88),
    (0.94, 0.0, 0.36, 0.66),
)


def clamp(turn, sign):
    """A single closed body of many facets, which rides on the rail and has the wing tip between its jaws."""
    shell = bmesh.new()
    rings = []
    for k, (y, reach, height, width) in enumerate(CLAMP_SECTIONS):
        ring = []
        for i, (place_across, z, _) in enumerate(CLAMP_OUTLINE):
            middle, share = (1.36, reach) if i in CLAMP_JAWS else (1.42, width)
            x = middle + (place_across - middle) * share
            # The outer edges run in a zigzag, so that the facets catch the light one by one
            zigzag = 0.07 * (-1) ** (i + k) if i in CLAMP_ZIGZAG and 0 < k < len(CLAMP_SECTIONS) - 1 else 0
            ring.append(shell.verts.new(turn @ Vector((sign * x, y + zigzag - 24, 16.11 + (z - 16.11) * height))))
        rings.append(ring)
    materials = {}
    for k, (near, far) in enumerate(pairwise(rings)):
        for i, (_, _, material) in enumerate(CLAMP_OUTLINE):
            j = (i + 1) % len(CLAMP_OUTLINE)
            corners = (near[i], near[j], far[j], far[i])
            # Every other square is folded along its other diagonal
            a, b, c, d = corners if (i + k) % 2 else (*corners[1:], corners[0])
            for face in ((a, b, c), (a, c, d)):
                materials[shell.faces.new(face)] = material
    for ring in (rings[0], rings[-1]):
        materials[shell.faces.new(ring)] = "armor"
    bmesh.ops.recalc_face_normals(shell, faces=shell.faces)
    for material in sorted(set(materials.values())):
        mesh = bmesh.new()
        for face, its_material in materials.items():
            if its_material == material:
                mesh.faces.new([mesh.verts.new(vert.co) for vert in face.verts])
        link(material, mesh, material)
    shell.free()


def flight_decks():
    box("floor", (0, 2.75, 15.62), (8.6, 67.5, 0.76), FACES)
    box("floor", (0, -40.75, 15.62), (8.6, 3.5, 0.76), FACES)
    elevators()
    accelerator()
    box("ceramic", (3.97, 2.25, 16), (0.14, 66.5, 0.05), SIDES)
    # Two rails flank the shuttle. Keep the center free all the way to the lip.
    box("black", (1.55, 2.75, 16), (0.8, 67.5, 0.09), SIDES)
    box("steel", (1.55, 2.75, 16.055), (0.45, 67.5, 0.08), SIDES)
    box("machine", (1.55, 2.75, 16.10), (0.19, 67.5, 0.04), SIDES)
    for y in range(-28, 36, 4):
        box("lamp", (3.15, y, 16.02), (0.19, 1.45, 0.07), SIDES)
    for y in (-30, -28.65, 31, 32.35, 33.7):
        panel("ceramic", [(0.04, y), (1.06, y - 0.67), (1.06, y - 0.25), (0.04, y + 0.42)], 15.99, 16.035)
    for y in range(-17, 34, 4):
        box("steel", (0, y, 16), (0.12, 1.4, 0.06), FACES)
    box("armor", (0, -24, 16.09), (2.22, 4.3, 0.22), FACES)
    for y in (-25.7, -22.3):
        box("paint", (0, y, 16.20), (1.85, 0.23, 0.04), FACES)
    for n, turn in enumerate(FACES, 1):
        for side, sign in (("port", -1), ("starboard", 1)):
            STATE.part = f"clamp_{n:02}_{side}"
            clamp(turn, sign)
    STATE.part = None


def hull():
    drum("machine", -47 - HANGAR_LENGTH, -39, 15.65, 15.65)
    drum("machine", -39, -31, 11, 11)
    drum("machine", -31, -21, 15.65, 15.65)
    block(
        "machine",
        [(x, y, z) for y in (-39, -31) for x, z in ((4.1, 10.8), (4.1, 15.65), (9, 15.65), (6.3, 10.8))],
        (*SIDES, *GAP_SIDES),
    )
    # Three hangar bays abaft the elevators, with paired access panels and cooling slots.
    for bay, start in enumerate(range(-45 - HANGAR_LENGTH, -45, 14)):
        shoulder(start, start + 13.68, 17.1, SIDES, DECK_PLATES, bay * 3)
        shoulder(start, start + 13.68, 16.7, GAP_SIDES, GAP_PLATES, bay * 2)
        for i, turn in enumerate(SIDES):
            material = ("ceramic", "ceramic", "stained", "ceramic", "sheet")[(i * 2 + bay) % 5]
            block(
                material,
                [
                    (x, start + y, z)
                    for x, z in ((0.14, 15.4), (0.14, 17.55), (3.45, 17.55), (4.28, 16.7), (4.28, 15.4))
                    for y in (0.42, 12.7)
                ],
                (turn,),
            )
        box("armor", (1.9, start + 10.35, 17.55), (2.75, 3.25, 0.08), SIDES)
        for y in (9.25, 10.35, 11.45):
            box("black", (1.9, start + y, 17.6), (2.4, 0.49, 0.06), SIDES)
        box("lamp", (0, start + 13.33, 16.1), (4.1, 0.21, 1.05), FACES[bay : bay + 1])
    for n, (a, b, height) in enumerate(((-45, -30, 17.35), (-29.7, -20, 16.85), (-19.7, -13, 16.5))):
        shoulder(a, b, height, SIDES, DECK_PLATES, 1 + 5 * n)
        shoulder(a, b, height - 0.4, GAP_SIDES, GAP_PLATES, 1 + 3 * n)
    for turn, x, y, height, size, angle, material in (
        (FACES[0], 2.4, -52.5, 17.62, (3.0, 2.3), 7, "tarnish"),
        (FACES[0], -2.0, -66.0, 17.62, (2.2, 3.4), -5, "sheet"),
        (FACES[0], -1.6, -82.0, 17.62, (2.6, 2.0), 11, "stained"),
        (FACES[1], 1.8, -70.0, 17.62, (2.4, 3.0), -8, "tarnish"),
        (FACES[1], -2.1, -55.5, 17.62, (3.0, 1.8), 5, "sheet"),
        (FACES[1], 2.0, -83.5, 17.62, (2.0, 2.4), 14, "stained"),
        (FACES[2], 1.9, -60.0, 17.62, (2.6, 2.6), 9, "sheet"),
        (FACES[2], -2.0, -78.0, 17.62, (3.0, 2.0), -6, "tarnish"),
    ):
        patch(turn, x, y, height, size, angle, material)
    # Trusses down the six ridges carry the loads that a finished shell would.
    for i, ridge in enumerate(around(6, 30)):
        tube("black", (0, -46 - HANGAR_LENGTH, 17.35), (0, -13, 17.35), 0.7, copies=(ridge,))
        for side in (-1, 1):
            tube(
                "steel" if i % 2 else "tarnish",
                (side * 0.8, -45 - HANGAR_LENGTH, 18.1),
                (side * 0.8, -13, 18.1),
                0.16,
                sides=6,
                copies=(ridge,),
            )
        for k, y in enumerate(range(-44 - HANGAR_LENGTH, -18, 6)):
            box("armor", (0, y, 18.0), (2.0, 0.5, 0.6), (ridge,))
            tube("steel", (-0.8, y, 18.1), (0.8, y + 6, 18.1), 0.1, sides=4, copies=(ridge,))
            if (k + 2 * i) % 5 == 0:
                box("lamp", (0, y, 18.33), (1.0, 0.26, 0.06), (ridge,))
    open_faces()


def tank(turn, material, x, rear, front, radius):
    """Strap a propellant tank to the frame."""
    z = 16.1 + radius
    tube(material, (x, rear, z), (x, front, z), radius, sides=14, copies=(turn,))
    for end, sign in ((rear, -1), (front, 1)):
        tube(material, (x, end, z), (x, end + sign * radius * 0.45, z), radius, radius * 0.55, sides=14, copies=(turn,))
        tube("machine", (x, end, z), (x, end + sign * radius * 0.7, z), radius * 0.2, sides=6, copies=(turn,))
    count = max(2, round((front - rear) / 8))
    for k in range(count):
        y = rear + 1.5 + (front - rear - 3.0) * k / (count - 1)
        tube("machine", (x, y - 0.22, z), (x, y + 0.22, z), radius * 1.05, sides=14, copies=(turn,))
        for side in (-1, 1):
            tube(
                "steel",
                (x + side * radius * 1.35, y, 15.6),
                (x + side * radius * 0.9, y, z),
                0.16,
                sides=4,
                copies=(turn,),
            )


def open_faces():
    """Fill the three faces that never got their decks: bare frames, borrowed tanks and lashed-down cargo."""
    for y in range(-43 - HANGAR_LENGTH, -40, 7):
        box("steel", (0, y, 15.95), (8.6, 0.3, 0.7), GAPS)
    for x in (-2.9, 2.9):
        box("tarnish", (x, -65.5, 16.3), (0.28, 47, 0.28), GAPS)
    tank(GAPS[0], "ceramic", 0, -84, -49, 2.9)
    tank(GAPS[1], "stained", -1.9, -85, -62, 1.75)
    tank(GAPS[1], "ceramic", 1.95, -82, -52, 1.75)
    tank(GAPS[2], "stained", 0, -72, -47, 2.9)
    tank(GAPS[2], "tarnish", 0, -85, -78, 2.4)
    # Containers over the wells of the elevators that were never fitted
    box("floor", (0, -35, 15.75), (8.2, 8, 0.3), GAPS)
    for face, x, y, size, material in (
        (0, -1.9, -34.0, (3.2, 7.0, 2.7), "stained"),
        (0, 1.9, -36.0, (3.2, 6.0, 2.7), "sheet"),
        (0, 0.6, -25.5, (4.4, 5.5, 2.4), "tarnish"),
        (1, 0.0, -35.0, (5.6, 6.6, 3.0), "sheet"),
        (1, -1.6, -26.0, (3.0, 6.4, 2.5), "ceramic"),
        (2, 1.7, -35.0, (3.2, 7.2, 2.7), "ceramic"),
        (2, -2.0, -33.5, (3.0, 5.0, 2.2), "stained"),
        (2, 0.4, -24.5, (5.0, 3.6, 2.6), "stained"),
    ):
        turn = (GAPS[face],)
        z = 15.9 + size[2] / 2
        box(material, (x, y, z), size, turn)
        for dy in (-0.3, 0.3):
            box("black", (x, y + dy * size[1], z), (size[0] + 0.12, 0.2, size[2] + 0.12), turn)
        box("paint", (x, y, 15.9 + size[2]), (size[0] * 0.5, 0.5, 0.06), turn)
    # Fuel and power run outside the shell
    for n, turn in enumerate(GAPS):
        add_pipe(
            [turn @ Vector(p) for p in ((3.6, -88, 17.2), (3.6, -45, 17.2), (4.0, -40, 18.2), (4.0, -13, 17.0))], 0.24
        )
        if n != 1:
            add_pipe([turn @ Vector(p) for p in ((-3.7, -70, 17.1), (-3.7, -42, 17.1), (-3.9, -20, 17.0))], 0.17)


def deck_supports():
    """Close the machinery drum ahead of the elevators. Leave daylight between the three cantilevers."""
    # Leave a real recess ahead of each elevator. Keep the central 6 m clear of the knees.
    drum("machine", -21, -12.2, 10.8, 10.8)
    block(
        "armor", [(x, y, z) for y in (-21, -12.2) for x, z in ((3, 10.8), (6.23, 10.8), (9, 15.65), (3, 15.65))], SIDES
    )
    box("machine", (0, -16.6, 13.2), (13.5, 8.8, 4.8), GAPS)
    box("machine", (0, -16.6, 15.04), (6.1, 8.8, 1.18), FACES)
    drum("black", -12.2, -11.9, 10.8, 10.8)
    drum("steel", -11.9, -11.6, 9.8, 9.6)
    drum("machine", -11.6, -11.3, 8.9, 8.9)
    drum("armor", -11.3, -11, 6.2, 6.2)
    box("lamp", (0, -11.27, 7.58), (4.7, 0.12, 0.35), FACES)
    block(
        "machine",
        [(x, y, z) for x in (4.14, 5.12) for y, z in ((-12.2, 10.95), (-12.2, 15.6), (12, 15.6), (8, 14.2))],
        SIDES,
    )
    box("steel", (4.52, 12, 14.91), (0.84, 49, 0.72), SIDES)
    # Low ceramic edge guards end flush with the flat cut across the launch rails.
    for n, (rear, front) in enumerate(((-13, -2), (-1.8, 11), (11.2, 24), (24.2, 36.5))):
        for i, turn in enumerate(SIDES):
            material = ("ceramic", "stained", "ceramic", None, "sheet", "ceramic", None)[(3 * i + 2 * n) % 7]
            if material is None:
                for k in range(5):
                    box("steel", (4.85, rear + 0.6 + (front - rear - 1.2) * k / 4, 15.6), (1.2, 0.22, 0.6), (turn,))
                continue
            block(
                material,
                [
                    (x, y, z)
                    for y in (rear, front)
                    for x, z in ((4.18, 16.14), (5.06, 16.14), (5.52, 15.8), (5.52, 15.14), (4.18, 15.14))
                ],
                (turn,),
            )
    # Girders added between the decks, as each of them is too weak alone. They pass outside the recovery paths.
    for i, turn in enumerate(FACES):
        after = FACES[(i + 1) % 3]
        near, far = Vector((4.6, 0, 15.0)), Vector((-4.6, 0, 15.0))
        for y in (2, 20):
            along = Vector((0, y, 0))
            tube("steel", turn @ (near + along), after @ (far + along), 0.36, sides=6)
            tube("tarnish", turn @ (near + along + Vector((0, 2.2, 0))), after @ (far + along), 0.2, sides=4)
        tube("tarnish", turn @ Vector((4.6, 2, 15.0)), after @ Vector((-4.6, 20, 15.0)), 0.22, sides=4)
        tube("steel", GAPS[i] @ Vector((-3, -12, 14.5)), turn @ Vector((4.6, 2, 15.0)), 0.3, sides=6)
        tube("steel", GAPS[i] @ Vector((3, -12, 14.5)), after @ Vector((-4.6, 2, 15.0)), 0.3, sides=6)
    box("paint", (4.61, 34.6, 16.14), (0.84, 1.1, 0.05), SIDES)
    box("black", (0, 36.1, 14.98), (8.55, 0.8, 0.65), FACES)
    box("lamp", (1.5, 36.46, 15.65), (2.4, 0.12, 0.21), SIDES)


def recovery_decks():
    """The underside faces the axis. Returning pilots approach from +Y and fly towards the hangar."""
    box("floor", (0, 12.15, 14.9), (8.5, 48.7, 0.9), FACES)
    box("ceramic", (2.87, 12, 14.45), (0.12, 48, 0.05), SIDES)
    for y in range(-10, 35, 4):
        box("lamp", (3.13, y, 14.45), (0.16, 1.2, 0.07), SIDES)
    # Threshold bars, touchdown blocks and a broken centerline. Chevrons point inboard.
    for x in (0.36, 1.02, 1.68, 2.34):
        box("ceramic", (x, 34.3, 14.45), (0.39, 2.7, 0.05), SIDES)
    for y in (26, 21, 16):
        box("ceramic", (2.0, y, 14.45), (0.72, 2.6, 0.05), SIDES)
    for y in range(-6, 31, 4):
        box("ceramic", (0, y, 14.45), (0.16, 2, 0.05), FACES)
    for y in (29, 13, 9, 1, -3, -7):
        panel("paint", [(0.32, y), (1.5, y + 0.75), (1.5, y + 1.22), (0.32, y + 0.47)], 14.4, 14.46)
    box("paint", (0, -9.5, 14.45), (5.5, 0.22, 0.06), FACES)

    # Three independent arresting stations, with empty channels for the net attachments.
    for y in (11, 4, -3):
        box("armor", (3.8, y, 14.12), (1.0, 1.85, 0.8), SIDES)
        box("machine", (3.8, y, 12.36), (0.5, 0.68, 3.55), SIDES)
        box("steel", (3.53, y, 12.32), (0.12, 0.43, 3.06), SIDES)
        box("black", (3.46, y, 12.32), (0.05, 0.15, 2.87), SIDES)
        for z in (11, 13.6):
            box("paint", (3.8, y, z), (0.64, 0.83, 0.26), SIDES)
        box("lamp", (3.8, y, 10.54), (0.52, 0.7, 0.14), SIDES)
        block(
            "armor", [(x, y + dy, z) for x in (3.69, 3.96) for dy, z in ((-2.3, 14.45), (0, 14.45), (0, 11.4))], SIDES
        )


def hangar_doors():
    """Sliding leaves at the end of each recovery strip, with fixed jambs and a lit lintel."""
    box("ceramic", (3.28, -12.05, 12.65), (0.59, 0.56, 3.64), SIDES)
    box("lamp", (3.25, -11.76, 12.62), (0.13, 0.05, 2.72), SIDES)
    box("armor", (0, -11.7, 10.65), (7.1, 1.12, 0.52), FACES)
    box("lamp", (0, -11.13, 10.65), (5.8, 0.05, 0.13), FACES)
    for n, turn in enumerate(FACES, 1):
        for side, sign in (("port", -1), ("starboard", 1)):
            STATE.part = f"hatch_{n:02}_{side}"
            box("machine", (sign * 1.5, -12.56, 12.63), (3, 0.36, 3.65), (turn,))
            box("steel", (sign * 1.54, -12.34, 12.62), (2.7, 0.12, 3.28), (turn,))
            box("paint", (sign * 1.54, -12.26, 12.62), (2.7, 0.06, 0.49), (turn,))
            for z in (11.66, 13.58):
                box("armor", (sign * 1.54, -12.26, z), (2.28, 0.06, 0.16), (turn,))
    STATE.part = None


def stern():
    aft = -HANGAR_LENGTH
    drum("armor", aft - 49, aft - 46.8, 16.55, 16.55)
    drum("machine", aft - 50.5, aft - 49, 15.5, 16.2)
    drum("black", aft - 51, aft - 50.5, 14.9, 14.9)
    for z, radius, copies in ((0, 6.9, FACES[:1]), (11.35, 3.45, FACES)):
        # Concentric stepped bells with a dark throat and a central plug. The engines are off.
        for material, y, end, a, b in (
            ("steel", 0, 0.28, 1, 0.96),
            ("machine", 0.28, 0.72, 0.94, 0.78),
            ("armor", 0.72, 1.04, 0.78, 0.9),
            ("black", 1.04, 1.1, 0.92, 0.92),
            ("machine", 1.1, 1.13, 0.8, 0.8),
            ("black", 1.13, 1.15, 0.59, 0.59),
            ("tarnish", 1.15, 1.17, 0.45, 0.45),
            ("machine", 1.17, 1.18, 0.32, 0.32),
        ):
            tube(
                material,
                (0, aft - 51 - y * radius, z),
                (0, aft - 51 - end * radius, z),
                radius * a,
                radius * b,
                sides=12,
                copies=copies,
            )
    # Mounts for three more engines, which never came
    for i, turn in enumerate(GAPS):
        tube("machine", (0, aft - 51, 11.35), (0, aft - 52.4, 11.35), 3.3, 3.1, sides=12, copies=(turn,))
        tube("black", (0, aft - 52.4, 11.35), (0, aft - 52.45, 11.35), 2.7, sides=12, copies=(turn,))
        if i == 1:
            box("stained", (0.3, aft - 52.6, 11.5), (5.2, 0.16, 4.4), (turn,))
        else:
            for x, z in ((2.6, 0), (0, 2.6)):
                tube("steel", (-x, aft - 52.6, 11.35 - z), (x, aft - 52.6, 11.35 + z), 0.2, sides=4, copies=(turn,))
    for turn, material in zip(around(6, 30), ("ceramic", "sheet", "ceramic", "stained", None, "ceramic"), strict=True):
        if material:
            box(material, (0, aft - 50.3, 14.35), (4.8, 4.8, 3.1), (turn,))
        else:
            box("steel", (0, aft - 50.3, 14.35), (0.4, 4.6, 2.9), (turn,))


def build():
    hull()
    flight_decks()
    deck_supports()
    recovery_decks()
    hangar_doors()
    stern()


def preview(models, _centers, out):
    scene = STATE.stage[0]
    if "catapult" in models:  # Only for the opening
        scene.collection.children.unlink(models.pop("catapult")[0])
    scene.render.resolution_x, scene.render.resolution_y = 1280, 800
    scene.cycles.samples = 16
    model_kit.VIEWS = {
        "aft": (1.15, -1.1, 0.54),
        "bow": (-1, 1, 0.62),
        "profile": (-1, 0.08, 0.15),
        "front": (0.15, 1, 0.1),
    }
    render_previews(models, {"hex_carrier": (0, -11 - HANGAR_LENGTH / 2, 0)}, out)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "hex_carrier.blend"), compress=True)
    model_kit.VIEWS = {"engines": (0, -1, 0.01)}
    model, _, guides, lines = models["hex_carrier"]
    render_previews({"hex_carrier": (model, 22, guides, lines)}, {"hex_carrier": (0, -51 - HANGAR_LENGTH, 0)}, out)
    model_kit.VIEWS = {"lift": (0.74, -0.83, 0.56)}
    render_previews({"hex_carrier": (model, 8, guides, lines)}, {"hex_carrier": (0, -35, 17.7)}, out)
    model_kit.VIEWS = {"coils": (-1, 1.28, 0.62)}
    render_previews({"hex_carrier": (model, 20, guides, lines)}, {"hex_carrier": (0, 13, 17)}, out)
    # Look down the lower deck from inside the three arms, with the runway under the pilot.
    _, camera, lights = STATE.stage
    for light, *_ in lights:
        light.hide_render = True
    for y in (-7, 9, 26):
        light = bpy.data.objects.new("Deck fill", bpy.data.lights.new("Deck fill", "AREA"))
        scene.collection.objects.link(light)
        light.location = (0, y, -7)
        light.data.energy = 480
        light.data.size = 8
    for name, eye, target in (("recovery", (1.6, 40, -8), (0, 18, -12.8)), ("hatch", (0.8, 0, -11.1), (0, -12, -12.8))):
        camera.location = eye
        camera.data.lens = 32
        model_kit.aim(camera, target)
        scene.render.filepath = str(out / f"hex_carrier_{name}.png")
        bpy.ops.render.render(write_still=True)
    for light in scene.objects:
        if light.type == "LIGHT":
            light.hide_render = light.name.startswith("Deck fill")
    # Show scale and clearance with the squadron on its three launch shoes, only in the preview.
    for i, turn in enumerate(FACES):
        place(build_player if i == 0 else build_wingman, turn @ Vector((0, -24, 16.55)), turn=turn)
    model_kit.VIEWS = {"deck": (0.14, -0.85, 1)}
    render_previews({"hex_carrier": (model, 17, guides, lines)}, {"hex_carrier": (0, -27, 16)}, out)
    model_kit.VIEWS = {"launch": (-0.42, -1, 0.38)}
    render_previews({"hex_carrier": (model, 5, guides, lines)}, {"hex_carrier": (0, -24, 16.6)}, out)


run(
    {"hex_carrier": (build, 58, BLUE), "catapult": (build_catapult, 30, BLUE)},
    axes=toward_minus_z,
    reach={"hex_carrier": 2.8, "catapult": 2.8},
    lamps={"lamp": (BLUE, 3.2), "engine": (BLUE, 2.2), "paint": (PAINT, 0)},
    part_of=lambda name, _x: name.split(".")[0] if name.startswith(("clamp_", "lift_", "shaft_", "hatch_")) else "hull",
    keep=("lift_", "shaft_"),
    preview=preview,
)
