# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001  (Blender script full of coordinates, not a package)
"""Model the player ship and its unmanned wingman, and render previews or export them for the game.

PYTHONPATH must name the directory of pyglet, as for assets/enemy/build_enemies.py:

PYTHONPATH=$(hatch run python -c "import pathlib, pyglet; print(pathlib.Path(pyglet.__file__).parents[1])") \
    blender -b --factory-startup -P assets/ship/build_ship.py -- preview OUTPUT_DIR [NAME ...]

Export: the same with -- export src/dswarm/assets

Axes: +Y is forward and +Z is up. The export turns them into the game's -Z forward and +Y up.
The ships are built like the enemies: white ceramic shells around a dark grey core. Only their blue lamps set them
apart, because orange ones belong to the enemies.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_kit
from export_model import toward_minus_z
from model_kit import MIRROR, STATE, block, box, run, tube

BLUE = (0.05, 0.55, 1.0)
GROOVE = 0.030  # Half the width of the gap between the left and right shells

# --- Shapes ---


def slab(outline, low, high):
    return [(x, y, z) for x, y in outline for z in (low, high)]


def add_missile(index, x, tail, z):
    """Hang a pair of missiles, which stay parts of their own."""
    STATE.part = f"missile_{index}"
    tube("black", (x, tail, z), (x, tail + 0.10, z), 0.040, sides=6, copies=MIRROR)
    tube("machine", (x, tail + 0.10, z), (x, tail + 0.36, z), 0.044, sides=6, copies=MIRROR)
    tube("ceramic", (x, tail + 0.36, z), (x, tail + 0.56, z), 0.046, 0.014, sides=6, copies=MIRROR)
    STATE.part = None


def add_gun(x, y0, y1, z):
    box("machine", (x, y0, z), (0.10, 0.28, 0.10), MIRROR)
    tube("black", (x, y0, z), (x, y1, z), 0.034, sides=6, copies=MIRROR)
    tube("lamp", (x, y1 - 0.005, z), (x, y1 + 0.012, z), 0.020, sides=6, copies=MIRROR)


def add_ear(front, root, angle, length, chord, sweep):
    """Add a pair of bare stubs that carry a diamond-shaped ceramic blade each."""
    along = Vector((math.cos(math.radians(angle)), 0, math.sin(math.radians(angle))))
    across = Vector((-along.z, 0, along.x))

    def corners(t, half, trim):
        lead, trail = front - sweep * t - trim, front - chord + sweep * t + trim
        base = Vector(root) + along * t
        middle = base + Vector((0, lead + (trail - lead) * 0.35, 0))
        ends = [base + Vector((0, y, 0)) for y in (lead, trail)]
        return [*ends, middle + across * half, middle - across * half]

    block("machine", corners(-0.08, 0.022, 0.10) + corners(0.10, 0.022, 0.08), MIRROR)
    block("ceramic", corners(0.05, 0.032, 0) + corners(length, 0.008, 0), MIRROR)


# --- Rear half that both ships share ---


def add_engines():
    x = 0.295
    block("machine", [(x + a, y, z) for a in (-0.125, 0.115) for y in (0.08, -0.92) for z in (-0.06, 0.18)], MIRROR)
    box("black", (x, 0.09, 0.055), (0.20, 0.03, 0.15), MIRROR)
    upper = [
        *((0.175, 0.24, 0.10), (0.420, 0.16, 0.10), (0.445, -0.72, 0.085), (0.175, -0.78, 0.085)),
        *((0.200, 0.10, 0.235), (0.360, 0.06, 0.235), (0.375, -0.66, 0.250), (0.200, -0.72, 0.250)),
    ]
    block("ceramic", upper, MIRROR)
    lower = [
        *((0.190, 0.14, 0.02), (0.425, 0.06, 0.02), (0.440, -0.66, 0.02), (0.190, -0.70, 0.02)),
        *((0.215, 0.00, -0.10), (0.370, -0.04, -0.10), (0.370, -0.56, -0.10), (0.215, -0.60, -0.10)),
    ]
    block("ceramic", lower, MIRROR)
    box("lamp", (0.410, -0.36, 0.0525), (0.030, 0.34, 0.034), MIRROR)
    box("black", (x, -0.96, 0.06), (0.215, 0.18, 0.215), MIRROR)
    box("engine", (x, -1.052, 0.06), (0.150, 0.012, 0.150), MIRROR)


def add_wings():
    """Hang swept-forward blades on bare spars."""
    block("machine", slab([(0.36, -0.16), (0.36, -0.66), (0.70, -0.24), (0.70, -0.60)], -0.012, 0.050), MIRROR)
    blade = [
        *(
            (1.13, 0.66, 0.075),
            (0.60, -0.10, 0.075),
            (0.60, -0.10, -0.025),
            (0.86, -0.16, 0.105),
            (0.86, -0.16, -0.025),
        ),
        *((1.10, -0.10, 0.065), (0.62, -0.76, 0.060), (0.62, -0.76, -0.010), (0.84, -0.70, 0.045)),
    ]
    block("ceramic", blade, MIRROR)
    box("black", (0.985, 0.03, 0.065), (0.085, 0.13, 0.085), MIRROR)


def add_tail():
    """Cover the hull between the engines."""
    block(
        "ceramic",
        [
            *((GROOVE, 0.10, 0.12), (0.135, 0.10, 0.12), (GROOVE, -0.72, 0.12), (0.135, -0.72, 0.12)),
            *((GROOVE, 0.06, 0.265), (0.095, 0.04, 0.255), (GROOVE, -0.55, 0.285), (0.095, -0.55, 0.275)),
        ],
        MIRROR,
    )
    box("lamp", (0, -0.28, 0.215), (0.050, 0.52, 0.030))
    block(
        "ceramic",
        [
            (x, y, z)
            for y, w, low in ((-0.02, 0.13, -0.16), (-0.62, 0.11, -0.17))
            for x, z in ((-w, -0.09), (w, -0.09), (-w * 0.6, low), (w * 0.6, low))
        ],
    )


# --- Ships ---


def build_player():
    """Build a beak of three shells, a visor in the seam, two engine blocks, and swept-forward blades."""
    block(
        "machine", [(x, y, z) for y, w, h in ((1.60, 0.03, 0.02), (0.40, 0.17, 0.10)) for x in (-w, w) for z in (-h, h)]
    )
    block("machine", slab([(0.15, 0.45), (0.15, -0.88), (-0.15, 0.45), (-0.15, -0.88)], -0.10, 0.18))
    upper = [
        *((GROOVE, 1.96, 0.025), (0.055, 1.92, 0.025), (0.225, 0.66, 0.035), (0.170, 0.17, 0.060)),
        *(
            (GROOVE, 0.17, 0.060),
            (GROOVE, 0.74, 0.250),
            (0.095, 0.66, 0.240),
            (GROOVE, 0.17, 0.225),
            (0.10, 0.17, 0.205),
        ),
    ]
    block("ceramic", upper, MIRROR)
    # The canopy is a black strip in the groove between the shells, with the lit visor at its front
    block(
        "black",
        [
            (x, y, z)
            for x in (-0.032, 0.032)
            for y, z in ((1.30, 0.03), (0.30, 0.10), (1.25, 0.125), (0.74, 0.225), (0.30, 0.205))
        ],
    )
    block(
        "lamp",
        [(x, y, z) for x in (-0.031, 0.031) for y, z in ((1.24, 0.110), (0.92, 0.180), (1.24, 0.140), (0.92, 0.208))],
    )
    lower = [
        *(
            (0, 1.72, -0.030),
            (0.205, 0.62, -0.030),
            (-0.205, 0.62, -0.030),
            (0.15, 0.05, -0.050),
            (-0.15, 0.05, -0.050),
        ),
        *((0.09, 0.55, -0.180), (-0.09, 0.55, -0.180), (0.09, 0.05, -0.165), (-0.09, 0.05, -0.165)),
    ]
    block("ceramic", lower)
    block(
        "lamp",
        [(x, y, z) for y, x0 in ((1.20, 0.128), (0.72, 0.200)) for x in (x0 - 0.06, x0) for z in (-0.022, 0.024)],
        MIRROR,
    )
    add_ear(1.16, (0.17, 0, 0.055), 22, 0.44, 0.52, 0.48)
    add_engines()
    add_tail()
    add_wings()
    add_gun(0.31, 0.12, 0.82, -0.155)
    for index, place in enumerate(((0.07, -0.60, -0.215), (0.66, -0.66, -0.085), (0.82, -0.56, -0.075))):
        add_missile(index, *place)


def build_wingman():
    """Build the same rear with a blunt split head, a sensor eye in the seam, and upright ears."""
    block("machine", slab([(0.15, 0.45), (0.15, -0.88), (-0.15, 0.45), (-0.15, -0.88)], -0.10, 0.18))
    block("machine", slab([(0.09, 0.98), (0.16, 0.40), (-0.09, 0.98), (-0.16, 0.40)], -0.045, 0.050))
    upper = [
        *(
            (GROOVE, 1.04, 0.040),
            (0.120, 1.00, 0.040),
            (0.215, 0.52, 0.045),
            (0.170, 0.17, 0.060),
            (GROOVE, 0.17, 0.060),
        ),
        *((GROOVE, 0.52, 0.235), (0.095, 0.46, 0.225), (GROOVE, 0.17, 0.240), (0.10, 0.17, 0.220)),
    ]
    block("ceramic", upper, MIRROR)
    lower = [
        (s * x, y, z)
        for s in (-1, 1)
        for x, y, z in (
            (0.115, 0.98, -0.035),
            (0.200, 0.50, -0.035),
            (0.15, 0.05, -0.05),
            (0.08, 0.48, -0.17),
            (0.09, 0.05, -0.165),
        )
    ]
    block("ceramic", lower)
    box("black", (0, 0.985, 0.0), (0.20, 0.04, 0.070))
    box("lamp", (0, 1.008, 0.0), (0.13, 0.012, 0.040))
    add_ear(0.62, (0.10, 0, 0.175), 55, 0.30, 0.40, 0.55)
    add_engines()
    add_tail()
    add_wings()
    add_gun(0.31, 0.10, 0.62, -0.155)


# --- Previews and export ---


def part_name(object_name, center_x):
    match = re.match(r"missile_\d", object_name)
    return f"{match.group()}_{'right' if center_x > 0 else 'left'}" if match else "hull"


if __name__ == "__main__":
    model_kit.VIEWS.update(
        {"chase": (0, -0.90, 0.42), "top": (0, -0.02, 1), "side": (-1, 0.02, 0.06), "under": (-0.55, 0.6, -0.7)}
    )
    run(
        {"player": (build_player, 1.65, BLUE), "wingman": (build_wingman, 1.30, BLUE)},
        wrecks={"player": build_player},
        centers={"player": (0, 0.42, 0)},
        lamps={"lamp": (BLUE, 2.2), "engine": (BLUE, 2.2)},
        axes=toward_minus_z,
        part_of=part_name,
    )
