# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""The rest of the alien fleet, far around the ships that the player fights (scenery without collisions).

Battle formations like that of the first warship of the stage float at scattered places many kilometers away. They fly
the same way as the squadron, a little slower or faster, so that they slowly drift past each other. A box with a lamp at
its front does for a ship, and a light for each of the craft between them. Everything follows from the time since the
start of the stage, and the places are relative to the camera, as the squadron covers next to nothing of the way to them.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from pyglet.math import Mat4, Vec3

from dswarm.allies import AlliedView, Color, Flash, Streak
from dswarm.graphics import LineMeshData, build_basis_matrix
from dswarm.tuning import FLEET_FORMATION_PITCH, FLEET_FORMATION_SIZE, STATION_RADIUS, STATION_SEGMENT_LENGTH

LAMP_COLOR: Color = (1.0, 0.54, 0.18)  # Orange like all lights of the enemy, unlike the stars
RIM_COLOR: Color = (0.62, 0.32, 0.13)  # Of the front, on which the lamp shines
SIDE_COLORS: tuple[Color, ...] = ((0.20, 0.21, 0.23), (0.14, 0.15, 0.165), (0.08, 0.085, 0.095), (0.14, 0.15, 0.165))
CRAFT_COLOR: Color = (1.0, 0.80, 0.48)

SHIP_RADIUS = 1.4 * STATION_RADIUS  # Wider than the ships close by, or they would be less than a pixel
LAMP_RISE = 4.0  # By which the middle of the front stands out
DRAWN_AHEAD = 2000.0  # Everything is drawn this far ahead at a smaller scale, to be within the view of the camera

GROUP_COUNT = 11
DISTANCES = (10000.0, 30000.0)
DRIFTS = (12.0, 30.0)  # Speed relative to the squadron, in either direction
DRIFT_TIME = 240.0  # The groups drift ever less after it, so that none of them gets out of the view in a long fight
# Places on the screen, as the tangents of the angles to the course: all clear of the middle, where the targets are
VIEW_RIGHT = 0.92
VIEW_UP = (-0.40, 0.52)
VIEW_MIDDLE = 0.30
VIEW_GAP = 0.17  # Between two groups

# Opacity of the nearest and of the farthest formations: faint, as even the ships close by come out of the haze late
OPACITIES = (0.32, 0.16)
CRAFT_ALPHA = 0.6
CRAFT_PER_GROUP = 2
CRAFT_PERIOD = 13.0  # From one ship to another
CRAFT_TRAIL = 0.45
CRAFT_DETOUR = 120.0


@dataclass(frozen=True, slots=True)
class FarGroup:
    """A formation of ships. The place is at the start of the stage, relative to the camera and the course."""

    right: float
    up: float
    ahead: float
    drift: float  # Negative = the squadron overtakes them


def _scatter_groups() -> tuple[FarGroup, ...]:
    rng = random.Random(20)  # noqa: S311
    views: list[tuple[float, float]] = []
    groups: list[FarGroup] = []
    while len(groups) < GROUP_COUNT:
        x, y = rng.uniform(-VIEW_RIGHT, VIEW_RIGHT), rng.uniform(*VIEW_UP)
        if math.hypot(x, y) < VIEW_MIDDLE or any(math.dist((x, y), other) < VIEW_GAP for other in views):
            continue
        views.append((x, y))
        ahead = rng.uniform(*DISTANCES)
        groups.append(FarGroup(x * ahead, y * ahead, ahead, rng.choice((-1.0, 1.0)) * rng.uniform(*DRIFTS)))
    return tuple(groups)


FAR_GROUPS = _scatter_groups()
SLOTS = tuple(
    Vec3(
        (col - FLEET_FORMATION_SIZE // 2) * FLEET_FORMATION_PITCH,
        (row - FLEET_FORMATION_SIZE // 2) * FLEET_FORMATION_PITCH,
        0.0,
    )
    for row in range(FLEET_FORMATION_SIZE)
    for col in range(FLEET_FORMATION_SIZE)
)


def build_far_group_mesh() -> LineMeshData:
    """Build a formation, each ship a box of twelve triangles without a rear, which is never seen.

    The fronts are in the plane through the origin, and the ships reach from there toward -Z.
    """
    positions: list[float] = []
    colors: list[float] = []
    r, far = SHIP_RADIUS, -STATION_SEGMENT_LENGTH
    corners = ((-r, r), (r, r), (r, -r), (-r, -r))  # Clockwise from the upper left, seen from behind the squadron
    for x, y, _ in SLOTS:
        for (ax, ay), (bx, by), side in zip(corners, (*corners[1:], corners[0]), SIDE_COLORS, strict=True):
            a, b = (x + ax, y + ay), (x + bx, y + by)
            positions += (x, y, LAMP_RISE, *b, 0.0, *a, 0.0)
            colors += (*LAMP_COLOR, 1.0, *RIM_COLOR, 1.0, *RIM_COLOR, 1.0)
            positions += (*a, 0.0, *b, 0.0, *b, far, *a, 0.0, *b, far, *a, far)
            colors += (*side, 1.0) * 6
    return LineMeshData(positions=tuple(positions), colors=tuple(colors))


@dataclass(frozen=True, slots=True)
class FarFleetView:
    """All that is seen of the far fleet at an instant."""

    groups: tuple[tuple[Mat4, float], ...]  # Where to draw the mesh of a formation, and its opacity
    lights: AlliedView


def group_place(group: FarGroup, time: float) -> Vec3:
    """Return where the middle of a formation is, as (right, up, ahead) of the camera along the course."""
    return Vec3(group.right, group.up, group.ahead + group.drift * DRIFT_TIME * (1.0 - math.exp(-time / DRIFT_TIME)))


def craft_place(group: int, craft: int, time: float) -> tuple[Vec3, float]:
    """Return where a small craft on its way between two ships is in its formation, and how bright its light is."""
    flight = time / CRAFT_PERIOD + craft / CRAFT_PER_GROUP + group * 0.37
    number = math.floor(flight)
    t = flight - number
    rng = random.Random(group * 1_000_003 + craft * 10_007 + number)  # noqa: S311
    start, end = rng.sample(SLOTS, 2)
    detour = Vec3(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), 0.0) * (CRAFT_DETOUR * math.sin(math.pi * t))
    return start.lerp(end, t * t * (3.0 - 2.0 * t)) + detour, min(1.0, 6.0 * t, 6.0 * (1.0 - t))


def far_fleet_view(time: float, eye: Vec3, course: Vec3) -> FarFleetView:
    """Return the far formations and the lights of their craft at a time since the start of the stage, around an eye."""
    right = course.cross(Vec3(0.0, 1.0, 0.0)).normalize()
    up = right.cross(course)
    groups = []
    lights = AlliedView()
    for index, group in enumerate(FAR_GROUPS):
        place = group_place(group, time)
        scale = DRAWN_AHEAD / place.z
        middle = eye + (right * place.x + up * place.y + course * place.z) * scale
        haze = max(0.0, min(1.0, (place.z - DISTANCES[0]) / (DISTANCES[1] - DISTANCES[0])))
        opacity = OPACITIES[0] + (OPACITIES[1] - OPACITIES[0]) * haze
        groups.append((build_basis_matrix(middle, right, up, course, Vec3(scale, scale, scale)), opacity))
        for craft in range(CRAFT_PER_GROUP):
            now, light = craft_place(index, craft, time)
            # Its trail starts where it was on the same flight, as its light is out at both ends of it
            before, _ = craft_place(index, craft, time - CRAFT_TRAIL * light)
            head, tail = (middle + (right * p.x + up * p.y) * scale for p in (now, before))
            alpha = CRAFT_ALPHA * light * opacity
            lights.streaks.append(Streak(tail, head, 1.5, CRAFT_COLOR, 0.0, alpha))
            lights.flashes.append(Flash(head, 2.0, CRAFT_COLOR, alpha))
    return FarFleetView(tuple(groups), lights)
