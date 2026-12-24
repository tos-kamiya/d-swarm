# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Towers, thick pillars and low blocks of the Enemy Stronghold: obstacles to dodge and shields to hide behind."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pyglet.math import Vec3

from dswarm.geometry import ray_aabb_intersect, ray_cylinder_intersect

if TYPE_CHECKING:
    from collections.abc import Iterable

CoverKind = Literal["pillar", "block", "tower", "column", "gun_column"]

COVER_RISE_TIME = 1.6  # Seconds for the pillars to rise out of the floor when the squadron arrives
COVER_FIRST_ARC = 30.0  # Clear flight distance before the first pillar
COVER_SPACING_ARC = 21.0  # Flight distance between neighboring rows
COVER_BLOCK_HEIGHT = 14.0  # Low blocks end just below the flight level and can be flown over
_WORLD_UP = Vec3(0.0, 1.0, 0.0)

# Square towers of the first room, which hold up its ceiling
TOWER_HALF_WIDTH = 2.4
TOWER_SPACING_ARC = 33.0  # Flight distance between neighboring towers on the track
TOWER_TRACK_OFFSETS = (-5.0, 6.0, 0.5, -9.0, 4.0, 9.5, -2.5)  # Repeating offsets from the flight path
TOWER_GRID_STEP = 28.0  # Grid of the towers that stand away from the track
TOWER_GRID_REACH = 3  # Grid steps from the center to the outermost towers
TOWER_TRACK_CLEARANCE = 13.5  # Free space on both sides of the flight path, apart from the towers on the track
TOWER_CENTER_CLEARANCE = 22.0  # Free space around the central shaft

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

# Plain round columns of the second room: a few shields at first, joined by columns that bring up guns
COLUMN_RADIUS = 3.0
COLUMN_OFFSETS = (-4.5, 4.5, -0.5, 5.5, -5.5)  # From the flight path, evenly spread around the room
GUN_COLUMN_RADIUS = 3.2
GUN_COLUMN_NOTCH = (11.0, 19.0)  # Heights between which the front half is cut away to make room for guns


@dataclass(slots=True)
class CoverPillar:
    """Upright obstacle in a stronghold room: a round pillar or block, or a square tower aligned with the room."""

    pillar_id: int
    kind: CoverKind
    base: Vec3
    radius: float  # Half the side length of a tower
    height: float
    angle: float  # Position along the circular flight path (rad)
    u: float  # Offset from the flight path
    rise: float = 0.0
    facing: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 1.0))  # Horizontal direction the notch opens to
    retracting: bool = False

    @property
    def current_height(self) -> float:
        return self.height * self.rise

    @property
    def slide_y(self) -> float:
        """Height of the foot of a gun column, which slides up out of the floor as a whole."""
        return self.base.y + self.height * (self.rise - 1.0)

    @property
    def notch_heights(self) -> tuple[float, float]:
        """Current lower and upper end of the notch of a gun column."""
        return self.slide_y + GUN_COLUMN_NOTCH[0], self.slide_y + GUN_COLUMN_NOTCH[1]

    @property
    def is_column(self) -> bool:
        """Return True when it reaches the ceiling, so that it cannot be flown over."""
        return self.kind != "block"

    @property
    def outer_radius(self) -> float:
        """Radius of the circle around its cross-section."""
        return self.radius * math.sqrt(2.0) if self.kind == "tower" else self.radius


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
    """Create a column still below the floor, whose notch opens toward the approaching squadron."""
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


def _is_in_notch(point: Vec3, radius: float, column: CoverPillar) -> bool:
    low, high = column.notch_heights
    return low < point.y - radius and point.y + radius < high and (point - column.base).dot(column.facing) > radius


def _raycast_gun_column(origin: Vec3, direction: Vec3, column: CoverPillar) -> float | None:
    """Return the distance to the first solid surface of a notched column along a unit ray."""
    low, high = column.notch_heights
    hits: list[float] = []
    outer = ray_cylinder_intersect(origin, direction, column.base, _WORLD_UP, column.radius, column.current_height)
    if outer is not None and not _is_in_notch(outer.point, 0.0, column):
        hits.append(outer.distance)

    def add_plane(offset: float, speed: float, *, is_wall: bool) -> None:
        """Test the back wall, floor or ceiling of the notch, seen from its open side."""
        if speed >= -1e-9 or offset <= 0.0:  # noqa: PLR2004
            return
        distance = -offset / speed
        point = origin + direction * distance
        rel = point - column.base
        inside = low <= point.y <= high if is_wall else rel.dot(column.facing) >= 0.0
        if inside and math.hypot(rel.x, rel.z) <= column.radius:
            hits.append(distance)

    add_plane((origin - column.base).dot(column.facing), direction.dot(column.facing), is_wall=True)
    add_plane(origin.y - low, direction.y, is_wall=False)
    add_plane(high - origin.y, -direction.y, is_wall=False)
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
        if p.is_column and -(p.outer_radius + margin) <= arc_ahead(angle, p, orbit_radius) < reach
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
        if pillar.kind == "tower":
            half_height = pillar.current_height * 0.5
            center = pillar.base + Vec3(0.0, half_height, 0.0)
            hit = ray_aabb_intersect(origin, direction, center, Vec3(pillar.radius, half_height, pillar.radius))
        else:
            hit = ray_cylinder_intersect(
                origin, direction, pillar.base, _WORLD_UP, pillar.radius, pillar.current_height
            )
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
