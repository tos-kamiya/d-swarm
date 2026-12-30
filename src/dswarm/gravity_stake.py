# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Small alien devices that steer rocks by gravity: a low stake in the rock, and a hazy ring of light around it."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3

from dswarm.geometry import compute_rock_face_pose
from dswarm.graphics import build_basis_matrix
from dswarm.models import BlockModel, Material, SolidModel

if TYPE_CHECKING:
    from dswarm.geometry import RockFace

PALETTE = (
    Material("ceramic", (0.80, 0.79, 0.76), 0.0, 0.32, 0),
    Material("black", (0.018, 0.019, 0.022), 0.4, 0.55, 0),
)
STAKE_SIDES = 6
# Material, then height and radius of the lower and of the upper end. The shaft is sunk into the rock.
STAKE_PARTS = (
    ("black", (-0.40, 0.12), (0.30, 0.13)),
    ("ceramic", (0.30, 0.19), (0.50, 0.15)),
    ("ceramic", (0.50, 0.15), (0.58, 0.06)),
)

STAKE_SIZE_RATIO = 0.20  # Scale of the model for each meter of the radius of the rock
STAKE_SIZE_RANGE = (0.3, 1.4)

HALO_COLOR = (1.0, 0.42, 0.10)
HALO_HEIGHT = 0.34
HALO_RADIUS = 0.60
HALO_CORE = 0.02  # Half the thickness of the innermost shell of light
HALO_HAZE = 0.20  # How much thicker the outermost one is
HALO_OPACITY = 0.41  # Of all shells together
HALO_PULSE_TIME = 4.5  # Seconds
HALO_LEVELS = (0.5, 1.0)


def build_gravity_stake() -> SolidModel:
    """Return the stake, which stands along +Y on the surface of a rock at the origin."""
    model = BlockModel(PALETTE)
    for material, (low, low_radius), (high, high_radius) in STAKE_PARTS:
        bottom, top = _ring(low, low_radius), _ring(high, high_radius)
        for i in range(STAKE_SIDES):
            j = (i + 1) % STAKE_SIDES
            model.triangle(material, bottom[i], top[i], top[j])
            model.triangle(material, bottom[i], top[j], bottom[j])
            model.triangle(material, Vec3(0.0, high, 0.0), top[j], top[i])
            model.triangle(material, Vec3(0.0, low, 0.0), bottom[i], bottom[j])
    return model.build()


def _ring(height: float, radius: float) -> list[Vec3]:
    angles = (math.tau * i / STAKE_SIDES for i in range(STAKE_SIDES))
    return [Vec3(radius * math.cos(a), height, radius * math.sin(a)) for a in angles]


def build_gravity_halo(shells: int = 7, sides: int = 32, tube_sides: int = 6) -> tuple[list[float], list[float]]:
    """Return positions and colors of the ring of light: faint shells in one another, so that it has no hard edge."""
    weights = [(1.0 - i / shells) ** 1.3 for i in range(shells)]
    positions: list[float] = []
    colors: list[float] = []
    for shell, weight in enumerate(weights):
        tube = HALO_CORE + HALO_HAZE * shell / (shells - 1)
        alpha = HALO_OPACITY * weight / sum(weights)
        for i in range(sides):
            for j in range(tube_sides):
                for side, turn in ((i, j), (i, j + 1), (i + 1, j + 1), (i, j), (i + 1, j + 1), (i + 1, j)):
                    around, across = math.tau * side / sides, math.tau * turn / tube_sides
                    r = HALO_RADIUS + tube * math.cos(across)
                    y = HALO_HEIGHT + tube * math.sin(across)
                    positions.extend((r * math.cos(around), y, r * math.sin(around)))
                    colors.extend((*HALO_COLOR, alpha))
    return positions, colors


def gravity_stake_matrix(
    position: Vec3, rot_x: float, rot_y: float, scale: Vec3, radius: float, face: RockFace
) -> Mat4:
    """Return the place of the stake and its ring on a rock, with which they turn."""
    foot, normal, tangent = compute_rock_face_pose(position, rot_x, rot_y, scale, face)
    low, high = STAKE_SIZE_RANGE
    size = max(low, min(high, radius * STAKE_SIZE_RATIO))
    return build_basis_matrix(foot, tangent, normal, normal.cross(tangent), scale=Vec3(size, size, size))


def halo_level(elapsed: float, phase: float) -> float:
    """Return the brightness of the ring, which slowly swells and fades."""
    low, high = HALO_LEVELS
    return low + (high - low) * (0.5 + 0.5 * math.sin(math.tau * elapsed / HALO_PULSE_TIME + phase))
