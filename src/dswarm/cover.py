# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Thick pillars and low blocks of the Enemy Stronghold: obstacles to dodge and shields to hide behind."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pyglet.math import Vec3

from dswarm.geometry import ray_cylinder_intersect

if TYPE_CHECKING:
    from collections.abc import Iterable

CoverKind = Literal["pillar", "block"]

COVER_RISE_TIME = 1.6  # Seconds for the pillars to rise out of the floor when the squadron arrives
COVER_FIRST_ARC = 30.0  # Clear flight distance before the first pillar
COVER_SPACING_ARC = 21.0  # Flight distance between neighboring rows
COVER_BLOCK_HEIGHT = 14.0  # Low blocks end just below the flight level and can be flown over
_WORLD_UP = Vec3(0.0, 1.0, 0.0)

# Repeating rows of (kind, offset from the flight path, radius); every row leaves wide gaps to pass through
COVER_ROWS: tuple[tuple[tuple[CoverKind, float, float], ...], ...] = (
    (("pillar", -4.6, 2.8), ("pillar", 11.0, 2.6)),
    (("pillar", 4.4, 2.8), ("pillar", -11.5, 3.0)),
    (("pillar", -0.4, 2.6),),
    (("block", 4.6, 4.0), ("pillar", -8.5, 2.8)),
    (("pillar", -5.4, 3.0), ("pillar", 10.5, 2.6)),
    (("pillar", 5.4, 3.0), ("block", -6.0, 4.0)),
    (("pillar", 0.8, 2.6), ("pillar", -12.0, 2.8)),
    (("pillar", 8.0, 2.8), ("block", -3.0, 3.8)),
)


@dataclass(slots=True)
class CoverPillar:
    """Upright round obstacle standing in the flight path of a stronghold room."""

    pillar_id: int
    kind: CoverKind
    base: Vec3
    radius: float
    height: float
    angle: float  # Position along the circular flight path (rad)
    u: float  # Offset from the flight path
    rise: float = 0.0

    @property
    def current_height(self) -> float:
        return self.height * self.rise


def build_cover_pillars(
    *,
    floor_y: float,
    ceiling_height: float,
    orbit_radius: float,
    start_angle: float,
    first_id: int = 1,
) -> list[CoverPillar]:
    """Line the circular flight path of a room with cover, leaving the arrival point clear."""
    free_arc = math.tau * orbit_radius - 2.0 * COVER_FIRST_ARC
    count = int(free_arc / COVER_SPACING_ARC) + 1
    pillars: list[CoverPillar] = []
    for idx in range(count):
        angle = start_angle - (COVER_FIRST_ARC + free_arc * idx / max(1, count - 1)) / orbit_radius
        for kind, u, radius in COVER_ROWS[idx % len(COVER_ROWS)]:
            dist = orbit_radius + u
            pillars.append(
                CoverPillar(
                    pillar_id=first_id + len(pillars),
                    kind=kind,
                    base=Vec3(math.cos(angle) * dist, floor_y, math.sin(angle) * dist),
                    radius=radius,
                    height=ceiling_height if kind == "pillar" else COVER_BLOCK_HEIGHT,
                    angle=angle,
                    u=u,
                )
            )
    return pillars


def find_clear_offset(
    pillars: Iterable[CoverPillar], angle: float, orbit_radius: float, wanted_u: float, margin: float, reach: float
) -> float:
    """Return the offset closest to wanted_u at which a craft clears all full-height pillars within reach ahead."""
    walls = [
        (p.u, p.radius + margin)
        for p in pillars
        if p.kind == "pillar" and -(p.radius + margin) <= arc_ahead(angle, p, orbit_radius) < reach
    ]
    options = [wanted_u, *(u + side * gap for u, gap in walls for side in (-1.0, 1.0))]
    clear = [u for u in options if all(abs(u - wall_u) >= gap - 1e-6 for wall_u, gap in walls)]
    return min(clear, key=lambda u: abs(u - wanted_u), default=wanted_u)


def arc_ahead(player_angle: float, pillar: CoverPillar, orbit_radius: float) -> float:
    """Return the signed flight distance to a pillar; the flight direction is that of decreasing angles."""
    delta = math.remainder(player_angle - pillar.angle, math.tau)
    return delta * orbit_radius


def point_hits_cover(point: Vec3, radius: float, pillars: Iterable[CoverPillar]) -> CoverPillar | None:
    """Return the pillar overlapped by a sphere, or None."""
    for pillar in pillars:
        if point.y - radius > pillar.base.y + pillar.current_height or point.y + radius < pillar.base.y:
            continue
        if math.hypot(point.x - pillar.base.x, point.z - pillar.base.z) <= pillar.radius + radius:
            return pillar
    return None


def raycast_cover(
    origin: Vec3, direction: Vec3, pillars: Iterable[CoverPillar], max_distance: float
) -> tuple[float, CoverPillar] | None:
    """Return the distance to the first pillar hit by a unit ray and that pillar, or None."""
    best: tuple[float, CoverPillar] | None = None
    limit = max_distance
    for pillar in pillars:
        if pillar.current_height <= 0.0:
            continue
        hit = ray_cylinder_intersect(origin, direction, pillar.base, _WORLD_UP, pillar.radius, pillar.current_height)
        if hit is not None and hit.distance < limit:
            limit = hit.distance
            best = (hit.distance, pillar)
    return best


def cover_between(start: Vec3, end: Vec3, pillars: Iterable[CoverPillar]) -> CoverPillar | None:
    """Return the pillar that blocks the straight line between two points, or None when it is clear."""
    delta = end - start
    dist = delta.length()
    if dist <= 0.0:
        return None
    hit = raycast_cover(start, delta * (1.0 / dist), pillars, dist)
    return hit[1] if hit is not None else None
