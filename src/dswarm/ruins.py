# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""What is left of the factory on the coast, in which the aliens have dug the shaft to their stronghold.

Only scenery of the planet stage, without collisions, far enough from the route. There is little of it, low and in the
colors of the soil, as it must not draw the eyes away from the enemies. The roads are painted by the ground shader.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyglet.math import Vec3

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

Color = tuple[float, float, float]
Spot = tuple[float, float]  # x, z

HARBOR: Spot = (-495.0, -570.0)  # Middle of the quay. The sea lies to the left of it
HARBOR_REACH = (110.0, 260.0)  # The coast is straight up to the first distance, and natural from the second one on

# Start, end, and half the width of the pavement
PAVEMENTS: tuple[tuple[Spot, Spot, float], ...] = (
    # From the shaft to the harbor
    ((-44.0, -742.0), (-190.0, -690.0), 5.0),
    ((-190.0, -690.0), (-330.0, -575.0), 5.0),
    ((-330.0, -575.0), (-495.0, -570.0), 5.0),
    # Along the coast, and the long one beside the route
    ((-400.0, -573.0), (-385.0, -840.0), 4.0),
    ((-190.0, -690.0), (-165.0, -380.0), 4.0),
    ((-165.0, -380.0), (-205.0, 60.0), 4.0),
    ((-205.0, 60.0), (-160.0, 480.0), 4.0),
    # Inland
    ((40.0, -790.0), (190.0, -900.0), 5.0),
    # Yards: the quay, the tanks, and the halls around the shaft
    ((-497.0, -650.0), (-497.0, -490.0), 17.0),
    ((-300.0, -655.0), (-225.0, -655.0), 30.0),
    ((-110.0, -800.0), (-60.0, -850.0), 26.0),
    ((95.0, -800.0), (130.0, -760.0), 22.0),
)

CONCRETE: Color = (0.44, 0.41, 0.38)
RUST: Color = (0.36, 0.26, 0.21)

# Center, radius, and height of the tanks, whose walls are torn
TANKS: tuple[tuple[Spot, float, float], ...] = (
    ((-305.0, -668.0), 13.0, 9.0),
    ((-268.0, -640.0), 13.0, 5.0),
    ((-232.0, -670.0), 10.0, 7.0),
    ((150.0, -985.0), 14.0, 9.0),
)
# Place, height, and radius at the foot of the chimneys, which have lost their tops
CHIMNEYS: tuple[tuple[Spot, float, float], ...] = (
    ((-205.0, -745.0), 27.0, 3.0),
    ((-95.0, -985.0), 34.0, 3.4),
)
# Piers in the harbor: z, and the parts between which the sea has broken them, as distances from the quay
PIERS: tuple[tuple[float, tuple[tuple[float, float], ...]], ...] = (
    (-625.0, ((0.0, 70.0), (84.0, 120.0))),
    (-520.0, ((0.0, 48.0),)),
)
PIPE_RACK: tuple[Spot, Spot] = ((-345.0, -597.0), (-470.0, -594.0))
CRANE: Spot = (-497.0, -575.0)


@dataclass(slots=True)
class RuinMesh:
    """Triangles with flat normals, which face outward."""

    positions: list[float] = field(default_factory=list)
    normals: list[float] = field(default_factory=list)
    colors: list[float] = field(default_factory=list)

    def quad(self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: Color) -> None:
        """Add a quad, whose corners are counterclockwise as seen from the front."""
        normal = (b - a).cross(d - a).normalize()
        for corner in (a, b, c, a, c, d):
            self.positions.extend(corner)
            self.normals.extend(normal)
            self.colors.extend((*color, 1.0))  # Alpha: a built surface for the ground shader

    def beam(self, start: Vec3, end: Vec3, width: float, height: float, color: Color) -> None:
        """Add a box from one point to another one."""
        along = (end - start).normalize()
        up = Vec3(1.0, 0.0, 0.0) if abs(along.y) > 0.9 else Vec3(0.0, 1.0, 0.0)  # noqa: PLR2004
        side = along.cross(up).normalize()
        u, v = side * (width / 2.0), side.cross(along) * (height / 2.0)
        ring = (u * -1.0 - v, u - v, u + v, v - u)
        for i in range(4):
            p, q = ring[i], ring[(i + 1) % 4]
            self.quad(start + q, start + p, end + p, end + q, color)
        a, b, c, d = ring
        self.quad(end + d, end + c, end + b, end + a, color)
        self.quad(start + a, start + b, start + c, start + d, color)


def _add_tank(mesh: RuinMesh, foot: Vec3, radius: float, height: float, rng: random.Random) -> None:
    sides = 16
    tear = rng.uniform(0.0, math.tau)
    points = [Vec3(math.cos(i * math.tau / sides), 0.0, math.sin(i * math.tau / sides)) * radius for i in range(sides)]
    tops = [
        height * max(0.12, min(1.0, 0.75 - 0.6 * math.cos(i * math.tau / sides - tear) + rng.uniform(-0.12, 0.12)))
        for i in range(sides)
    ]
    for i in range(sides):
        j = (i + 1) % sides
        a, b = foot + points[i], foot + points[j]
        c, d = b + Vec3(0.0, tops[j], 0.0), a + Vec3(0.0, tops[i], 0.0)
        a, b = a - Vec3(0.0, 2.0, 0.0), b - Vec3(0.0, 2.0, 0.0)
        mesh.quad(b, a, d, c, RUST)
        mesh.quad(a, b, c, d, (RUST[0] * 0.6, RUST[1] * 0.6, RUST[2] * 0.6))  # Inside


def _add_chimney(mesh: RuinMesh, foot: Vec3, height: float, radius: float, rng: random.Random) -> None:
    sides = 10
    points = [Vec3(math.cos(i * math.tau / sides), 0.0, math.sin(i * math.tau / sides)) * radius for i in range(sides)]
    tops = [height - rng.uniform(0.0, 5.0) for _ in points]
    for i in range(sides):
        j = (i + 1) % sides
        a, b = foot + points[i] - Vec3(0.0, 2.0, 0.0), foot + points[j] - Vec3(0.0, 2.0, 0.0)
        c, d = foot + points[j] * 0.7 + Vec3(0.0, tops[j], 0.0), foot + points[i] * 0.7 + Vec3(0.0, tops[i], 0.0)
        mesh.quad(b, a, d, c, CONCRETE)
        mesh.quad(a, b, c, d, (CONCRETE[0] * 0.5, CONCRETE[1] * 0.5, CONCRETE[2] * 0.5))


def _add_pipe_rack(mesh: RuinMesh, ground: Callable[[float, float], float]) -> None:
    (x0, z0), (x1, z1) = PIPE_RACK
    spans = 7
    lost = {2, 5}
    tops = []
    for i in range(spans + 1):
        x, z = x0 + (x1 - x0) * i / spans, z0 + (z1 - z0) * i / spans
        y = ground(x, z)
        tops.append(Vec3(x, y + 6.5, z))
        mesh.beam(Vec3(x, y - 2.0, z), tops[-1], 0.9, 0.9, CONCRETE)
    for i in range(spans):
        if i not in lost:
            mesh.beam(tops[i], tops[i + 1], 2.4, 1.0, RUST)
        else:  # One end has come down
            mesh.beam(tops[i], tops[i + 1] - Vec3(0.0, 6.2, 0.0), 2.0, 0.9, RUST)


def _add_crane(mesh: RuinMesh, foot: Vec3) -> None:
    """Add the gantry of a harbor crane, whose jib has broken down toward the sea."""
    deck = 17.0
    for x in (-6.0, 6.0):
        for z in (-7.0, 7.0):
            leg = foot + Vec3(x, 0.0, z)
            mesh.beam(leg - Vec3(0.0, 2.0, 0.0), leg + Vec3(-x * 0.3, deck, 0.0), 1.1, 1.1, RUST)
    for z in (-7.0, 7.0):
        mesh.beam(foot + Vec3(-10.0, deck, z), foot + Vec3(15.0, deck, z), 1.2, 1.6, RUST)
    for x in (-4.0, 4.0):
        mesh.beam(foot + Vec3(x, deck, -7.0), foot + Vec3(x, deck, 7.0), 1.2, 1.4, RUST)
    mesh.beam(foot + Vec3(-10.0, deck, 0.0), foot + Vec3(-27.0, -1.0, 2.0), 1.6, 1.4, RUST)


def build_ruins(ground: Callable[[float, float], float]) -> RuinMesh:
    """Build all that stands. The function tells the height of the ground at x and z."""
    rng = random.Random(3)  # noqa: S311
    mesh = RuinMesh()
    for (x, z), radius, height in TANKS:
        _add_tank(mesh, Vec3(x, ground(x, z), z), radius, height, rng)
    for (x, z), height, radius in CHIMNEYS:
        _add_chimney(mesh, Vec3(x, ground(x, z), z), height, radius, rng)
    _add_pipe_rack(mesh, ground)
    _add_crane(mesh, Vec3(CRANE[0], ground(*CRANE), CRANE[1]))
    quay = HARBOR[0] - 10.0
    for z, parts in PIERS:
        for near, far in parts:
            start, end = quay - near, quay - far
            mesh.beam(Vec3(start, ground(start, z) + 0.6, z), Vec3(end, ground(end, z) + 0.6, z), 9.0, 3.0, CONCRETE)
    return mesh


def pavement_glsl() -> str:
    """Return the places of the harbor and the pavements as constants for the ground shader."""

    def vector(values: Sequence[float]) -> str:
        return f"vec{len(values)}({', '.join(f'{v:.5f}' for v in values)})"

    count = len(PAVEMENTS)
    places: list[str] = []
    sizes: list[str] = []
    for (x0, z0), (x1, z1), half_width in PAVEMENTS:
        length = math.hypot(x1 - x0, z1 - z0)
        places.append(vector(((x0 + x1) / 2.0, (z0 + z1) / 2.0, (x1 - x0) / length, (z1 - z0) / length)))
        sizes.append(vector((length / 2.0, half_width)))
    margin = 40.0
    spots = [spot for start, end, _ in PAVEMENTS for spot in (start, end)]
    low = [min(s[i] for s in spots) - margin for i in (0, 1)]
    high = [max(s[i] for s in spots) + margin for i in (0, 1)]
    return f"""
const vec2 HARBOR = {vector(HARBOR)};
const vec2 HARBOR_REACH = {vector(HARBOR_REACH)};
const vec4 PAVEMENT_BOUNDS = {vector((*low, *high))};
const int PAVEMENTS = {count};
// Center and direction, and half the length and the width
const vec4 PAVEMENT_PLACES[{count}] = vec4[{count}]({", ".join(places)});
const vec2 PAVEMENT_SIZES[{count}] = vec2[{count}]({", ".join(sizes)});
"""
