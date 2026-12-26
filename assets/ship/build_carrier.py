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
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_kit
from build_ship import build_player, build_wingman
from export_model import toward_minus_z
from model_kit import MIRROR, STATE, around, block, box, place, render_previews, run, tube

HANGAR_LENGTH = 42
LIFT_HEIGHT = 19.0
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
    # The underline marks the stern side even when the carrier rolls.
    box("ceramic", (0, -37.72, LIFT_HEIGHT), (5.94, 0.29, 0.06), (turn,))
    for x, digit in ((-1.63, 0), (1.63, number)):
        segments = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg")[digit]
        for name, y in (("a", 2.23), ("g", 0), ("d", -2.23)):
            if name in segments:
                for sign in (-1, 1):
                    box("ceramic", (x + sign * 0.54, -34.78 + y, LIFT_HEIGHT), (0.94, 0.50, 0.05), (turn,))
        for name, side, row in (("b", 1, 1), ("c", 1, -1), ("e", -1, -1), ("f", -1, 1)):
            if name in segments:
                box("ceramic", (x + side * 1.05, -34.78 + row * 1.11, LIFT_HEIGHT), (0.51, 2.08, 0.055), (turn,))


def elevators():
    """A box on each face that rises out of a well in the hangar drum. Its floor stops flush with the deck.

    The number is on the roof. The doors face the bow, and slide behind the jambs next to them.
    """
    for number, turn in enumerate(FACES, 1):
        pair = tuple(turn @ mirror for mirror in MIRROR)
        # Stationary guide tracks and hydraulic rams down the sides of the shaft.
        box("black", (3.97, -35, 13.35), (0.52, 8, 5.4), pair)
        for y in (-37.8, -32.2):
            tube("machine", (2.9, y, 11), (2.9, y, 11.3), 0.43, copies=pair)
        STATE.part = f"lift_{number:02}"
        for y in (-37.8, -32.2):
            tube("steel", (2.9, y, 10), (2.9, y, 15.6), 0.25, copies=pair)
        box("machine", (0, -35, 15.72), (7.3, 7.7, 0.5), (turn,))
        box("floor", (0, -35, 15.985), (6.7, 7.6, 0.03), (turn,))
        box("steel", (1.55, -35, 16.02), (0.45, 7.6, 0.06), pair)
        box("armor", (3.5, -35, 16.96), (0.3, 7.7, 1.98), pair)
        box("armor", (0, -38.7, 16.96), (7.0, 0.3, 1.98), (turn,))
        box("armor", (2.615, -31.32, 16.96), (1.47, 0.34, 1.98), pair)
        box("paint", (1.79, -31.31, 16.96), (0.18, 0.36, 1.98), pair)
        box("lamp", (0, -31.15, 18.22), (3.4, 0.04, 0.16), (turn,))
        box("lamp", (0, -38.53, 17.45), (5.2, 0.05, 0.2), (turn,))
        box("lamp", (3.33, -35, 17.45), (0.05, 6.2, 0.14), pair)
        box("machine", (0, -35, 18.24), (7.12, 7.5, 0.57), (turn,))
        box("armor", (0, -35, 18.75), (7.32, 7.72, 0.5), (turn,))
        box("floor", (0, -35, 18.99), (6.48, 6.18, 0.04), (turn,))
        box("paint", (3.39, -35, LIFT_HEIGHT), (0.24, 7.7, 0.04), pair)
        for y in (-38.38, -31.62):
            box("paint", (0, y, LIFT_HEIGHT), (6.42, 0.53, 0.04), (turn,))
            for x in (-2.55, -1.55, -0.55, 0.45, 1.45, 2.45):
                panel(
                    "black",
                    [(x + d + v, y + v) for d in (0, 0.43) for v in (-0.26, 0.26)],
                    LIFT_HEIGHT + 0.01,
                    LIFT_HEIGHT + 0.04,
                    (turn,),
                )
        box("lamp", (3.67, -35, 18.74), (0.05, 3.8, 0.15), pair)
        deck_number(number, turn)
        for side, sign in (("port", -1), ("starboard", 1)):
            STATE.part = f"door_{number:02}_{side}"
            box("machine", (sign * 0.9, -31.62, 16.96), (1.8, 0.2, 1.94), (turn,))
            box("ceramic", (sign * 0.9, -31.5, 16.96), (1.56, 0.06, 1.66), (turn,))
            box("paint", (sign * 0.9, -31.46, 16.6), (1.56, 0.04, 0.3), (turn,))
        STATE.part = None


def accelerator():
    """Echo the asteroid mass driver's paired rails, four ceramic jackets and three coil frames."""
    box("machine", (2.38, 5.5, 16.38), (0.48, 62, 0.84), SIDES)
    for start, end in ((-22, -6), (-4, 11), (13, 26), (28, 36.5)):
        block(
            "ceramic",
            [(2.55, y, z) for y in (start, end) for z in (16, 17.1)]
            + [(3.0, y, z) for y in (start + 0.35, end - 0.35) for z in (16.2, 16.85)],
            SIDES,
        )
    for y in (-5, 12, 27):
        box("machine", (3.54, y, 17.9), (0.52, 0.86, 4.1), SIDES)
        box("machine", (0, y, 19.85), (7.6, 0.86, 0.58), FACES)
        box("steel", (3.54, y, 16.42), (0.92, 1.28, 0.98), SIDES)
        for side in (-1, 1):
            box("lamp", (0, y + side * 0.43, 19.85), (3.9, 0.06, 0.23), FACES)
        tube("armor", (3.54, y - 2.4, 16.1), (3.54, y, 19.4), 0.18, sides=4, copies=SIDES)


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
            # A carriage on the rail. Its two fingers close above and below the wing tip.
            box("machine", (sign * 1.55, -24, 16.29), (0.6, 1.92, 0.37), (turn,))
            box("armor", (sign * 1.4, -23.93, 16.64), (0.36, 1.1, 0.42), (turn,))
            box("steel", (sign * 1.1, -23.93, 16.485), (0.34, 0.5, 0.11), (turn,))
            box("paint", (sign * 1.17, -23.93, 16.75), (0.48, 0.6, 0.17), (turn,))
    STATE.part = None


def hull():
    drum("machine", -47 - HANGAR_LENGTH, -39, 15.65, 15.65)
    drum("machine", -39, -31, 11, 11)
    drum("machine", -31, -21, 15.65, 15.65)
    block(
        "machine",
        [(x, y, z) for y in (-39, -31) for x, z in ((4.1, 10.8), (4.1, 15.65), (9, 15.65), (6.3, 10.8))],
        SIDES,
    )
    # Three armored hangar bays abaft the elevators, with paired access panels and cooling slots.
    for start in range(-45 - HANGAR_LENGTH, -45, 14):
        shoulder(start, start + 13.68, 17.1)
        block(
            "ceramic",
            [
                (x, start + y, z)
                for x, z in ((0.14, 15.4), (0.14, 17.55), (3.45, 17.55), (4.28, 16.7), (4.28, 15.4))
                for y in (0.42, 12.7)
            ],
            SIDES,
        )
        box("armor", (1.9, start + 10.35, 17.55), (2.75, 3.25, 0.08), SIDES)
        for y in (9.25, 10.35, 11.45):
            box("black", (1.9, start + y, 17.6), (2.4, 0.49, 0.06), SIDES)
        box("paint", (5.98, start + 3.1, 17.1), (1.85, 0.72, 0.05), SIDES)
        box("lamp", (0, start + 13.33, 16.1), (4.1, 0.21, 1.05), FACES)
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
    tube("black", (0, -46 - HANGAR_LENGTH, 17.55), (0, -13, 17.55), 0.93, copies=ridges)
    for side in (-1, 1):
        tube("steel", (side * 0.68, -45 - HANGAR_LENGTH, 18), (side * 0.68, -13, 18), 0.17, sides=6, copies=ridges)
    for y in range(-44 - HANGAR_LENGTH, -18, 6):
        box("armor", (0, y, 18.14), (2.18, 1.08, 0.8), ridges)
        box("lamp", (0, y, 18.55), (1.35, 0.29, 0.05), ridges)
        panel("machine", [(-0.8, y + 0.4), (0.8, y + 4.9), (0.8, y + 5.6), (-0.8, y + 1.1)], 18, 18.42, ridges)


def deck_supports():
    """Close the machinery drum ahead of the elevators. Leave daylight between the six cantilevers."""
    # Leave a real recess behind each pair of doors. Keep the central 6 m clear of the knees.
    drum("machine", -21, -12.2, 10.8, 10.8)
    block(
        "armor", [(x, y, z) for y in (-21, -12.2) for x, z in ((3, 10.8), (6.23, 10.8), (9, 15.65), (3, 15.65))], SIDES
    )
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
                (0, aft - 51 - y * radius, z),
                (0, aft - 51 - end * radius, z),
                radius * a,
                radius * b,
                sides=12,
                copies=copies,
            )
    for turn in around(6, 30):
        box("ceramic", (0, aft - 50.3, 14.35), (4.8, 4.8, 3.1), (turn,))
        box("paint", (0, aft - 52.73, 14.35), (1.25, 0.1, 3.1), (turn,))


def build():
    hull()
    flight_decks()
    deck_supports()
    recovery_decks()
    hangar_doors()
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
    render_previews(models, {"hex_carrier": (0, -11 - HANGAR_LENGTH / 2, 0)}, out)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "hex_carrier.blend"), compress=True)
    model_kit.VIEWS = {"engines": (0, -1, 0.01)}
    model, _, guides, lines = models["hex_carrier"]
    render_previews({"hex_carrier": (model, 22, guides, lines)}, {"hex_carrier": (0, -51 - HANGAR_LENGTH, 0)}, out)
    model_kit.VIEWS = {"lift": (0.74, -0.83, 0.56)}
    render_previews({"hex_carrier": (model, 8, guides, lines)}, {"hex_carrier": (0, -35, 17.7)}, out)
    model_kit.VIEWS = {"coils": (-1, 1.28, 0.62)}
    render_previews({"hex_carrier": (model, 20, guides, lines)}, {"hex_carrier": (0, 13, 17)}, out)
    # Look down the lower deck from inside the six arms, with the runway under the pilot.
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
    # Show scale and clearance with the squadron on its six launch shoes, only in the preview.
    for i, turn in enumerate(FACES):
        place(build_player if i == 0 else build_wingman, turn @ Vector((0, -24, 16.55)), turn=turn)
    model_kit.VIEWS = {"deck": (0.14, -0.85, 1)}
    render_previews({"hex_carrier": (model, 17, guides, lines)}, {"hex_carrier": (0, -27, 16)}, out)
    model_kit.VIEWS = {"launch": (-0.42, -1, 0.38)}
    render_previews({"hex_carrier": (model, 5, guides, lines)}, {"hex_carrier": (0, -24, 16.6)}, out)


run(
    {"hex_carrier": (build, 58, BLUE)},
    axes=toward_minus_z,
    reach={"hex_carrier": 2.8},
    lamps={"lamp": (BLUE, 3.2), "engine": (BLUE, 2.2), "core": ((0.55, 0.92, 1), 4), "paint": (PAINT, 0)},
    part_of=lambda name, _x: name.split(".")[0] if name.startswith(("clamp_", "lift_", "door_", "hatch_")) else "hull",
    keep=("lift_", "door_"),
    preview=preview,
)
