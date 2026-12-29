# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""The first lunar camp, the city built around it and the ruins left by the raid."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from dswarm.geometry import moon_terrain_height
from dswarm.models import BlockModel, Material, SolidModel
from dswarm.tuning import MOON_ROOF

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dswarm.geometry import CraterRidge

# The carrier's steel, sheet metal and armor, with faded blue markings on the ruins.
RUIN_BLUE = (0.022, 0.095, 0.14)
PALETTE = (
    Material("concrete", (0.38, 0.38, 0.37), 0.1, 0.8, 0),
    Material("shell", (0.8, 0.79, 0.76), 0.0, 0.32, 0),
    Material("steel", (0.5, 0.52, 0.54), 0.4, 0.42, 0),
    Material("sheet", (0.36, 0.35, 0.33), 0.45, 0.48, 0),
    Material("armor", (0.17, 0.185, 0.21), 0.2, 0.5, 0),
    Material("road", (0.085, 0.085, 0.095), 0.1, 0.8, 0),
    Material("char", (0.045, 0.04, 0.04), 0.1, 0.9, 0),
    Material("glass", (0.035, 0.095, 0.15), 0.55, 0.3, 0),
    Material("paint", RUIN_BLUE, 0.1, 0.85, 0),
    Material("lamp", RUIN_BLUE, 0, 0.7, 0.12),
)


def build_moon_city(ridges: Sequence[CraterRidge]) -> SolidModel:
    """Bake the whole settlement into one draw, leaving a low corridor down the middle."""
    city = BlockModel(PALETTE)
    box = city.box
    rng = random.Random(73)  # noqa: S311

    # Only the main street is paved. Leave gaps in the kerbs for traffic crossing the dust.
    junction = MOON_ROOF[2] + 10
    radius = 29.0
    box("road", (0, 0.08, junction), (8, 0.3, 56))
    for side in (-1, 1):
        for edge in (-3.8, 3.8):
            box("concrete", (edge, 0.23, junction + side * 16), (0.32, 0.18, 24))
        for offset in range(2, 28, 4):
            box("paint", (0, 0.24, junction + side * offset), (0.18, 0.04, 2))

    x: float
    z: float
    dz: float
    dx: float
    # Ribbed pressure cabins and their narrow passageways along the original landing strip.
    for side in (-1, 1):
        for z in (junction + 22, junction + 10):
            x = side * 9
            if side == 1 and z == junction + 10:
                # The breach exposes the ribs of one cabin.
                y = moon_terrain_height(x, z, ridges)
                box("char", (x, y, z), (4.5, 1.2, 8))
                for dz in (-3, -1, 1, 3):
                    box("paint", (x + side, y + 1, z + dz), (0.2, 2.6, 0.22), rng.uniform(-0.8, 0.8))
                box("shell", (x - side, y + 0.8, z), (3, 0.24, 6), side * 0.65)
                continue
            y = moon_terrain_height(x, z, ridges)
            box("concrete", (x, y, z), (4.5, 1.5, 8))
            box("shell", (x, y + 1, z), (3.8, 1.5, 7.6))
            box("glass", (x, y + 1.1, z), (3.86, 0.48, 7.66))
            box("shell", (x, y + 1.84, z), (3, 0.4, 7.6))
            for dz in (-3.5, 0, 3.5):
                box("paint", (x, y + 1.1, z + dz), (4, 2.1, 0.28))
            if z == junction + 22:
                box("concrete", (x, y + 0.36, z - 6), (1.8, 1.5, 5))

    # Only the steel cap reaches the roof. Coplanar glazing and trim would flicker from above.
    x, roof, z = MOON_ROOF
    slab_height = 0.28
    wall = roof - slab_height
    box("steel", (x, roof - slab_height / 2, z), (5.4, slab_height, 6))
    box("glass", (x, (wall - 1) / 2, z), (4.8, wall + 1, 5))
    for floor in range(1, 14):
        box("steel", (x, roof - slab_height / 2 - floor * 1.1, z), (5.4, slab_height, 5.6))
    box("paint", (x - 1.55, wall / 2, z), (0.8, wall, 5.8))
    for dx in (0, 1, 2):
        box("sheet", (x + dx, wall / 2, z), (0.12, wall, 5.25))

    # Sheared floors, blackened lift cores, snapped columns and collapsed wall panels.
    for side in (-1, 1):
        for block in (-22, -10, 10, 22):
            for lane in (9, 17, 25):
                if math.hypot(lane, block) > radius:
                    continue
                x = side * lane
                z = junction + block
                if lane == abs(MOON_ROOF[0]) and (block > 0 or (x, z) == (MOON_ROOF[0], MOON_ROOF[2])):
                    continue  # The pressure cabins and the surviving tower occupy these lots.
                # Vary the footprint once per building, then break off different lengths of each slab.
                width = rng.uniform(3.6, 7.2)
                depth = rng.uniform(4.2, 9.6)
                x += rng.uniform(-0.5, 0.5)
                z += rng.uniform(-0.8, 0.8)
                y = moon_terrain_height(x, z, ridges)
                levels = rng.choice((1, 2, 2, 3, 4, 5, 7, 8))
                top = y + levels
                core = depth * 0.64
                box("char", (x, y + (levels - 1) / 2, z), (width * 0.4, levels + 1, core))
                for level in range(1, levels):
                    h = top - level
                    slab = width * rng.uniform(0.7, 1)
                    box("sheet", (x, h, z), (slab, 0.22, depth))
                    if rng.choice((True, False)):
                        box("glass", (x, h - 0.5, z), (slab - 0.4, 0.85, depth - 0.6))
                lean = rng.choice((-1, 1))
                for dx in (-0.35 * width, 0.35 * width):
                    for dz in (-0.4 * depth, 0.4 * depth):
                        height = levels + rng.uniform(0, 1.8)
                        box("steel", (x + dx, y + height / 2, z + dz), (0.3, height, 0.35), rng.uniform(-0.26, 0.26))
                # Split the roof in two. One side hangs from the core, the other has hit the ground.
                box(
                    "armor",
                    (x + lean * width * 0.2, top - 0.35, z),
                    (width * 0.6, 0.34, depth),
                    -lean * rng.uniform(0.3, 1),
                )
                box("concrete", (x - lean * width * 0.42, y + 0.7, z), (width * 0.55, 0.48, depth * 0.7), lean * 0.54)
                for _ in range(6):
                    dx, dz = rng.uniform(-3, 3), rng.uniform(-3, 3)
                    box("char", (x + dx, y + 0.5, z + dz), (2, 1, 1.6), rng.uniform(-1, 1))
                if rng.choice((True, False)):
                    box("lamp", (x, top + 0.02, z), (0.46, 0.1, 2))
                    box("lamp", (x, top - 0.35, z + core / 2 + 0.01), (0.55, 0.7, 0.1))

    for _ in range(90):
        x = rng.choice((-1, 1)) * rng.uniform(5.5, 28)
        z = junction + rng.choice((-1, 1)) * rng.uniform(5.5, 26)
        if math.hypot(x, z - junction) > radius:
            continue
        y = moon_terrain_height(x, z, ridges)
        box(
            rng.choice(("sheet", "char", "steel")),
            (x, y, z),
            (rng.uniform(0.4, 3), 0.62, 1.2),
            rng.uniform(-0.8, 0.8),
        )
    return city.build()
