# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001, PLR2004  (Blender script full of coordinates, not a package)
"""Six flight decks around a common armored keel. Same commands and axes as build_ship.py.

PYTHONPATH=$(hatch run python -c "import pathlib, pyglet; print(pathlib.Path(pyglet.__file__).parents[1])") \
    blender -b --factory-startup -P assets/ship/build_carrier.py -- export src/dswarm/assets

Replace 'export src/dswarm/assets' with 'preview previews/carrier' for the overview and deck views.
Deck 01 is on top. Looking forward from astern, deck numbers increase clockwise.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_kit
from build_ship import build_player, build_wingman
from export_model import toward_minus_z
from model_kit import MIRROR, STATE, around, block, box, place, render_previews, run, tube

FACES = around(6)
SIDES = tuple(turn @ mirror for turn in FACES for mirror in MIRROR)
BLUE = (0.035, 0.56, 1.0)
PAINT = (0.93, 0.155, 0.028)


def drum(material, rear, front, a, b):
    """Hexagonal drum with the given distances from the axis to the flats."""
    block(material, [turn @ Vector((h / math.sqrt(3), y, h)) for h, y in ((a, rear), (b, front)) for turn in FACES])


def panel(material, outline, base, top, copies=SIDES):
    block(material, [(x, y, z) for x, y in outline for z in (base, top)], copies)


def shoulder(rear, front, height):
    """Cut the corners off each ceramic plate, bevel its outside and leave the rib exposed."""
    outline = [(4.2, rear + 1.1), (5.3, rear), (8.55, rear), (8.55, front - 1.3), (7.4, front), (4.2, front)]
    block("ceramic", [(x, y, 15.05) for x, y in outline] + [(min(x, 7.85), y, height) for x, y in outline], SIDES)
    for y in (rear + 1.5, front - 1.5):
        box("machine", (5.45, y, height), (1.1, 0.22, 0.05), SIDES)
    if rear < -40:
        return
    box("steel", (7.22, (rear + front) / 2, height), (0.22, front - rear - 2.0, 0.05), SIDES)


def deck_number(number, turn):
    """Square-cut stencil in two halves, painted on the dark apron behind the launch shoe."""
    for x, digit in ((-1.63, 0), (1.63, number)):
        segments = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg")[digit]
        for name, y in (("a", 2.23), ("g", 0), ("d", -2.23)):
            if name in segments:
                for sign in (-1, 1):
                    box("ceramic", (x + sign * 0.54, -35 + y, 16), (0.94, 0.50, 0.05), (turn,))
        for name, side, row in (("b", 1, 1), ("c", 1, -1), ("e", -1, -1), ("f", -1, 1)):
            if name in segments:
                box("ceramic", (x + side * 1.05, -35 + row * 1.11, 16), (0.51, 2.08, 0.055), (turn,))


def flight_decks():
    box("floor", (0, -3, 15.62), (8.6, 79, 0.76), FACES)
    for number, turn in enumerate(FACES, 1):
        deck_number(number, turn)
    box("ceramic", (3.64, -3, 16), (0.14, 77, 0.05), SIDES)
    box("paint", (0, -38.8, 16), (6.2, 0.42, 0.06), FACES)
    # Two rails flank the shuttle. Keep the center free all the way to the lip.
    box("black", (1.55, 2.5, 16), (0.8, 67, 0.09), SIDES)
    box("steel", (1.55, 2.5, 16.055), (0.45, 67, 0.08), SIDES)
    box("machine", (1.55, 2.5, 16.10), (0.19, 67, 0.04), SIDES)
    for y in range(-28, 36, 4):
        box("lamp", (3.12, y, 16.02), (0.19, 1.45, 0.07), SIDES)
    for y in range(-17, 31, 5):
        box("steel", (0, y, 16), (0.12, 2.5, 0.06), FACES)
    for y in (-30, -28.65, 31, 32.35, 33.7):
        panel("ceramic", [(0.04, y), (1.06, y - 0.67), (1.06, y - 0.25), (0.04, y + 0.42)], 15.99, 16.035)
    box("armor", (0, -24, 16.09), (2.22, 4.3, 0.22), FACES)
    for y in (-25.7, -22.3):
        box("paint", (0, y, 16.20), (1.85, 0.23, 0.04), FACES)
    for n, turn in enumerate(FACES, 1):
        for side, sign in (("port", -1), ("starboard", 1)):
            STATE.part = f"clamp_{n:02}_{side}"
            box("machine", (sign * 1.55, -24, 16.31), (0.67, 1.92, 0.41), (turn,))
            box("paint", (sign * 1.41, -24, 16.55), (0.26, 1.46, 0.14), (turn,))
    STATE.part = None


def hull():
    drum("machine", -47, -13, 15.65, 15.65)
    for a, b, height in (
        (-45, -30, 17.35),
        (-29.7, -20, 16.85),
        (-19.7, -13, 16.5),
    ):
        shoulder(a, b, height)
    # Lifeboat-orange bands and black heat vents repeat around the stern.
    box("paint", (6.02, -33, 17.35), (3.65, 1.95, 0.05), SIDES)
    box("paint", (6.02, -34.6, 17.35), (3.65, 0.35, 0.05), SIDES)
    box("black", (6.06, -39.4, 17.35), (2.77, 5.5, 0.08), SIDES)
    for y in range(-42, -36):
        box("armor", (6.06, y + 0.15, 17.47), (2.42, 0.42, 0.23), SIDES)
    # Recessed service trusses down the six ridges, like the machinery between enemy hull plates.
    ridges = around(6, 30)
    tube("black", (0, -46, 17.55), (0, -13, 17.55), 0.93, copies=ridges)
    for side in (-1, 1):
        tube("steel", (side * 0.68, -45, 18), (side * 0.68, -13, 18), 0.17, sides=6, copies=ridges)
    for y in range(-44, -18, 6):
        box("armor", (0, y, 18.14), (2.18, 1.08, 0.8), ridges)
        box("lamp", (0, y, 18.55), (1.35, 0.29, 0.05), ridges)
        panel("machine", [(-0.8, y + 0.4), (0.8, y + 4.9), (0.8, y + 5.6), (-0.8, y + 1.1)], 18, 18.42, ridges)


def deck_supports():
    """Close the machinery drum halfway along the ship. Leave daylight between the six cantilevers."""
    drum("armor", -13.1, -12.2, 15.6, 14.9)
    drum("black", -12.2, -11.9, 10.8, 10.8)
    drum("steel", -11.9, -11.6, 9.8, 9.6)
    drum("machine", -11.6, -11.3, 8.9, 8.9)
    drum("armor", -11.3, -11, 6.2, 6.2)
    box("lamp", (0, -11.27, 7.58), (4.7, 0.12, 0.35), FACES)
    # Deep triangular knees carry the bending load back into the bulkhead.
    block(
        "machine", [(x, y, z) for x in (2.4, 3.68) for y, z in ((-13, 10.5), (-13, 15.6), (12, 15.6), (8, 14.2))], SIDES
    )
    box("armor", (2.95, 11.75, 14.91), (1.4, 49.5, 1.0), SIDES)
    box("steel", (2.95, 11.75, 14.36), (1.7, 49.5, 0.20), SIDES)
    for y in range(-9, 36, 6):
        box("machine", (0, y, 15.03), (5.2, 0.63, 0.62), FACES)
    # Low ceramic edge guards end flush with the flat cut across the launch rails.
    for rear, front in ((-13, -2), (-1.8, 11), (11.2, 24), (24.2, 36.5)):
        block(
            "ceramic",
            [
                (x, y, z)
                for y in (rear, front)
                for x, z in ((4.18, 16.14), (5.06, 16.14), (5.52, 15.8), (5.52, 15.14), (4.18, 15.14))
            ],
            SIDES,
        )
    box("paint", (4.61, 34.6, 16.14), (0.84, 1.1, 0.05), SIDES)
    box("black", (0, 36.1, 14.98), (8.55, 0.8, 0.65), FACES)
    box("lamp", (1.5, 36.46, 15.65), (2.4, 0.12, 0.21), SIDES)


def stern():
    drum("armor", -49, -46.8, 16.55, 16.55)
    drum("machine", -50.5, -49, 15.5, 16.2)
    drum("black", -51, -50.5, 14.9, 14.9)
    for z, radius, copies in ((0, 6.9, (Matrix(),)), (11.35, 3.45, FACES)):
        # Concentric stepped bells with a bright throat and a dark central plug.
        for material, y, end, a, b in (
            ("steel", 0, 0.28, 1, 0.96),
            ("machine", 0.28, 0.72, 0.94, 0.78),
            ("armor", 0.72, 1.04, 0.78, 0.9),
            ("black", 1.04, 1.1, 0.92, 0.92),
            ("lamp", 1.1, 1.13, 0.8, 0.8),
            ("machine", 1.13, 1.15, 0.59, 0.59),
            ("lamp", 1.15, 1.17, 0.45, 0.45),
            ("core", 1.17, 1.18, 0.32, 0.32),
        ):
            tube(
                material,
                (0, -51 - y * radius, z),
                (0, -51 - end * radius, z),
                radius * a,
                radius * b,
                sides=12,
                copies=copies,
            )
    for turn in around(6, 30):
        box("ceramic", (0, -50.3, 14.35), (4.8, 4.8, 3.1), (turn,))
        box("paint", (0, -52.73, 14.35), (1.25, 0.1, 3.1), (turn,))


def build():
    hull()
    flight_decks()
    deck_supports()
    stern()


def preview(models, _centers, out):
    scene = STATE.stage[0]
    scene.render.resolution_x, scene.render.resolution_y = 1280, 800
    scene.cycles.samples = 16
    model_kit.VIEWS = {
        "aft": (1.15, -1.1, 0.54),
        "bow": (-1, 1, 0.62),
        "profile": (-1, 0.08, 0.15),
        "front": (0.15, 1, 0.1),
    }
    render_previews(models, {"hex_carrier": (0, -11, 0)}, out)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "hex_carrier.blend"), compress=True)
    model_kit.VIEWS = {"engines": (0, -1, 0.01)}
    model, _, guides, lines = models["hex_carrier"]
    render_previews({"hex_carrier": (model, 22, guides, lines)}, {"hex_carrier": (0, -51, 0)}, out)
    # Show scale and clearance with the squadron on its six launch shoes, only in the preview.
    for i, turn in enumerate(FACES):
        place(build_player if i == 0 else build_wingman, turn @ Vector((0, -24, 16.55)), turn=turn)
    model_kit.VIEWS = {"deck": (0.14, -0.85, 1)}
    render_previews({"hex_carrier": (model, 17, guides, lines)}, {"hex_carrier": (0, -27, 16)}, out)
    model_kit.VIEWS = {"launch": (-0.42, -1, 0.38)}
    render_previews({"hex_carrier": (model, 5, guides, lines)}, {"hex_carrier": (0, -24, 16.6)}, out)


run(
    {"hex_carrier": (build, 42, BLUE)},
    axes=toward_minus_z,
    reach={"hex_carrier": 2.8},
    lamps={"lamp": (BLUE, 3.2), "engine": (BLUE, 2.2), "core": ((0.55, 0.92, 1), 4), "paint": (PAINT, 0)},
    part_of=lambda name, _x: name.split(".")[0] if name.startswith("clamp_") else "hull",
    preview=preview,
)
