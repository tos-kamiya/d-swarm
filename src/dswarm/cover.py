# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Towers and round columns of the Enemy Stronghold: obstacles to dodge and shields to hide behind."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pyglet.math import Vec3

from dswarm.geometry import ray_aabb_intersect, ray_cylinder_intersect

if TYPE_CHECKING:
    from collections.abc import Iterable

CoverKind = Literal["tower", "column", "gun_column"]

COVER_RISE_TIME = 1.6  # Seconds for a column to rise out of the floor
COVER_FIRST_ARC = 30.0  # Clear flight distance before the first tower
_WORLD_UP = Vec3(0.0, 1.0, 0.0)

# Square towers of the first room, which hold up its ceiling
TOWER_HALF_WIDTH = 2.4
TOWER_SPACING_ARC = 33.0  # Flight distance between neighboring towers on the track
TOWER_TRACK_OFFSETS = (-5.0, 6.0, 0.5, -9.0, 4.0, 9.5, -2.5)  # Repeating offsets from the flight path
TOWER_GRID_STEP = 28.0  # Grid of the towers that stand away from the track
TOWER_GRID_REACH = 3  # Grid steps from the center to the outermost towers
TOWER_TRACK_CLEARANCE = 13.5  # Free space on both sides of the flight path, apart from the towers on the track
TOWER_CENTER_CLEARANCE = 22.0  # Free space around the central shaft
DIVE_CENTER_CLEARANCE = 26.0  # The same once the boss is gone, for the dive into the shaft
DIVE_CLEARANCE = 19.0  # Free space on both sides of the course of that dive, for the wingmen and the camera too

# Plain round columns of the second room: a few shields at first, joined by columns that bring up guns
COLUMN_RADIUS = 3.0
COLUMN_OFFSETS = (-4.5, 4.5, -0.5, 5.5, -5.5)  # From the flight path, evenly spread around the room
GUN_COLUMN_RADIUS = 3.2
# Heights between which the front half is cut away to make room for guns: one notch below the squadron, one above
GUN_COLUMN_NOTCHES = ((8.0, 14.0), (16.0, 22.0))


@dataclass(slots=True)
class CoverPillar:
    """Upright obstacle in a stronghold room: a round column, or a square tower aligned with the room."""

    pillar_id: int
    kind: CoverKind
    base: Vec3
    radius: float  # Half the side length of a tower
    height: float
    angle: float  # Position along the circular flight path (rad)
    u: float  # Offset from the flight path
    rise: float = 0.0
    facing: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 1.0))  # Horizontal direction the notches open to
    retracting: bool = False
    is_waiting: bool = False  # Below the floor until the squadron comes close

    @property
    def current_height(self) -> float:
        return self.height * self.rise

    @property
    def slide_y(self) -> float:
        """Height of the foot of a gun column, which slides up out of the floor as a whole."""
        return self.base.y + self.height * (self.rise - 1.0)

    @property
    def notch_heights(self) -> tuple[tuple[float, float], ...]:
        """Current lower and upper ends of the notches of a gun column, from the bottom up."""
        return tuple((self.slide_y + low, self.slide_y + high) for low, high in GUN_COLUMN_NOTCHES)

    @property
    def outer_radius(self) -> float:
        """Radius of the circle around its cross-section."""
        return self.radius * math.sqrt(2.0) if self.kind == "tower" else self.radius


def build_cover_towers(
    *, floor_y: float, ceiling_height: float, orbit_radius: float, start_angle: float
) -> list[CoverPillar]:
    """Place square towers here and there in a square room, some of them on the circular flight path."""
    free_arc = math.tau * orbit_radius - 2.0 * COVER_FIRST_ARC
    count = int(free_arc / TOWER_SPACING_ARC) + 1
    spots: list[tuple[float, float]] = []
    for idx in range(count):
        angle = start_angle - (COVER_FIRST_ARC + free_arc * idx / max(1, count - 1)) / orbit_radius
        dist = orbit_radius + TOWER_TRACK_OFFSETS[idx % len(TOWER_TRACK_OFFSETS)]
        spots.append((math.cos(angle) * dist, math.sin(angle) * dist))
    track_gap = TOWER_TRACK_CLEARANCE + TOWER_HALF_WIDTH * math.sqrt(2.0)
    grid = [step * TOWER_GRID_STEP for step in range(-TOWER_GRID_REACH, TOWER_GRID_REACH + 1)]
    spots.extend(
        (x, z)
        for x in grid
        for z in grid
        if math.hypot(x, z) > TOWER_CENTER_CLEARANCE and abs(math.hypot(x, z) - orbit_radius) > track_gap
    )
    return [
        CoverPillar(
            pillar_id=idx,
            kind="tower",
            base=Vec3(x, floor_y, z),
            radius=TOWER_HALF_WIDTH,
            height=ceiling_height,
            angle=math.atan2(z, x),
            u=math.hypot(x, z) - orbit_radius,
            rise=1.0,  # Part of the building
        )
        for idx, (x, z) in enumerate(spots, start=1)
    ]


def build_first_columns(
    *, floor_y: float, ceiling_height: float, orbit_radius: float, start_angle: float
) -> list[CoverPillar]:
    """Place the few columns that shield from the boss, evenly around the flight path and off the arrival point."""
    columns: list[CoverPillar] = []
    for idx, u in enumerate(COLUMN_OFFSETS):
        angle = start_angle - math.tau * (idx + 0.5) / len(COLUMN_OFFSETS)
        dist = orbit_radius + u
        columns.append(
            CoverPillar(
                pillar_id=idx + 1,
                kind="column",
                base=Vec3(math.cos(angle) * dist, floor_y, math.sin(angle) * dist),
                radius=COLUMN_RADIUS,
                height=ceiling_height,
                angle=angle,
                u=u,
                rise=1.0,
            )
        )
    return columns


def build_gun_column(
    pillar_id: int, *, floor_y: float, ceiling_height: float, orbit_radius: float, angle: float, u: float
) -> CoverPillar:
    """Create a column still below the floor, whose notches open toward the approaching squadron."""
    dist = orbit_radius + u
    base = Vec3(math.cos(angle) * dist, floor_y, math.sin(angle) * dist)
    approach = angle + 25.0 / orbit_radius
    toward = Vec3(math.cos(approach) * orbit_radius - base.x, 0.0, math.sin(approach) * orbit_radius - base.z)
    return CoverPillar(
        pillar_id=pillar_id,
        kind="gun_column",
        base=base,
        radius=GUN_COLUMN_RADIUS,
        height=ceiling_height,
        angle=angle,
        u=u,
        facing=toward.normalize(),
    )


def split_for_dive(
    pillars: Iterable[CoverPillar], course: Iterable[Vec3]
) -> tuple[list[CoverPillar], list[CoverPillar]]:
    """Return the pillars that may stay, and those in the way of a dive from the track down the central shaft."""
    spots = list(course)
    staying: list[CoverPillar] = []
    blocking: list[CoverPillar] = []
    for pillar in pillars:
        near = math.hypot(pillar.base.x, pillar.base.z) - pillar.outer_radius < DIVE_CENTER_CLEARANCE or any(
            math.hypot(pillar.base.x - p.x, pillar.base.z - p.z) - pillar.outer_radius < DIVE_CLEARANCE for p in spots
        )
        (blocking if near else staying).append(pillar)
    return staying, blocking


def _is_in_notch(point: Vec3, radius: float, column: CoverPillar) -> bool:
    if (point - column.base).dot(column.facing) <= radius:
        return False
    return any(low < point.y - radius and point.y + radius < high for low, high in column.notch_heights)


def _raycast_top(origin: Vec3, direction: Vec3, column: CoverPillar) -> float | None:
    """Return the distance at which a unit ray enters a partly raised round column through its flat top."""
    above = origin.y - (column.base.y + column.current_height)
    if above <= 0.0 or direction.y >= -1e-9:  # noqa: PLR2004
        return None
    distance = -above / direction.y
    point = origin + direction * distance
    if math.hypot(point.x - column.base.x, point.z - column.base.z) > column.radius:
        return None
    return None if column.kind == "gun_column" and _is_in_notch(point, 0.0, column) else distance


def _raycast_gun_column(origin: Vec3, direction: Vec3, column: CoverPillar) -> float | None:
    """Return the distance to the first solid surface of a notched column along a unit ray."""
    hits: list[float] = []
    outer = ray_cylinder_intersect(origin, direction, column.base, _WORLD_UP, column.radius, column.current_height)
    if outer is not None and not _is_in_notch(outer.point, 0.0, column):
        hits.append(outer.distance)
    top = _raycast_top(origin, direction, column)
    if top is not None:
        hits.append(top)

    def add_plane(offset: float, speed: float, wall: tuple[float, float] | None = None) -> None:
        """Test the floor or ceiling of a notch, or its back wall between two heights, seen from the open side."""
        if speed >= -1e-9 or offset <= 0.0:  # noqa: PLR2004
            return
        distance = -offset / speed
        point = origin + direction * distance
        rel = point - column.base
        inside = wall[0] <= point.y <= wall[1] if wall is not None else rel.dot(column.facing) >= 0.0
        if inside and math.hypot(rel.x, rel.z) <= column.radius:
            hits.append(distance)

    for low, high in column.notch_heights:
        add_plane((origin - column.base).dot(column.facing), direction.dot(column.facing), (low, high))
        add_plane(origin.y - low, direction.y)
        add_plane(high - origin.y, -direction.y)
    return min(hits, default=None)


def tower_exit_shift(tower: CoverPillar, point: Vec3, direction: Vec3, margin: float) -> float:
    """Return how far a point inside a tower must move along a horizontal direction to be margin outside."""
    reach = tower.radius + margin
    shifts = [
        (reach - math.copysign(1.0, d) * offset) / abs(d)
        for d, offset in ((direction.x, point.x - tower.base.x), (direction.z, point.z - tower.base.z))
        if abs(d) > 1e-6  # noqa: PLR2004
    ]
    return max(0.0, min(shifts, default=0.0))


def find_clear_offset(
    pillars: Iterable[CoverPillar], angle: float, orbit_radius: float, wanted_u: float, margin: float, reach: float
) -> float:
    """Return the offset closest to wanted_u at which a craft clears all full-height pillars within reach ahead."""
    walls = [
        (p.u, p.outer_radius + margin)
        for p in pillars
        if -(p.outer_radius + margin) <= arc_ahead(angle, p, orbit_radius) < reach
    ]
    options = [wanted_u, *(u + side * gap for u, gap in walls for side in (-1.0, 1.0))]
    clear = [u for u in options if all(abs(u - wall_u) >= gap - 1e-6 for wall_u, gap in walls)]
    return min(clear, key=lambda u: abs(u - wanted_u), default=wanted_u)


def arc_ahead(player_angle: float, pillar: CoverPillar, orbit_radius: float) -> float:
    """Return the signed flight distance to a pillar; the flight direction is that of decreasing angles."""
    delta = math.remainder(player_angle - pillar.angle, math.tau)
    return delta * orbit_radius


def point_hits_cover(
    point: Vec3, radius: float, pillars: Iterable[CoverPillar], *, through_notch: bool = False
) -> CoverPillar | None:
    """Return the pillar overlapped by a sphere, or None. Shots may pass through a notch, but crafts may not."""
    for pillar in pillars:
        if point.y - radius > pillar.base.y + pillar.current_height or point.y + radius < pillar.base.y:
            continue
        dx, dz = abs(point.x - pillar.base.x), abs(point.z - pillar.base.z)
        if pillar.kind == "tower":
            if math.hypot(max(0.0, dx - pillar.radius), max(0.0, dz - pillar.radius)) <= radius:
                return pillar
        elif math.hypot(dx, dz) <= pillar.radius + radius and not (
            pillar.kind == "gun_column" and through_notch and _is_in_notch(point, radius, pillar)
        ):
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
        if pillar.kind == "gun_column":
            distance = _raycast_gun_column(origin, direction, pillar)
            if distance is not None and distance < limit:
                limit = distance
                best = (distance, pillar)
            continue
        # The line passes by the pillar as seen from above. The corners of a square one are 1.42 radii from its middle
        across = (pillar.base.x - origin.x) * direction.z - (pillar.base.z - origin.z) * direction.x
        if across * across > 2.25 * pillar.radius * pillar.radius * (direction.x**2 + direction.z**2):
            continue
        if pillar.kind == "tower":
            half_height = pillar.current_height * 0.5
            center = pillar.base + Vec3(0.0, half_height, 0.0)
            hit = ray_aabb_intersect(origin, direction, center, Vec3(pillar.radius, half_height, pillar.radius))
        else:
            hit = ray_cylinder_intersect(
                origin, direction, pillar.base, _WORLD_UP, pillar.radius, pillar.current_height
            )
            top = _raycast_top(origin, direction, pillar)
            if top is not None and top < limit:
                limit = top
                best = (top, pillar)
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
