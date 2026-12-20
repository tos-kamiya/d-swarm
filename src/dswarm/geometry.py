# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyglet.math import Vec3

if TYPE_CHECKING:
    from dswarm.rail import RailPath

EPSILON = 1e-6
PLANET_CENTER_X = 0.0
PLANET_CENTER_Z = -380.0


@dataclass(frozen=True, slots=True)
class TerrainTriangle:
    """Single flat-shaded terrain triangle with cached upward normal."""

    a: Vec3
    b: Vec3
    c: Vec3
    normal: Vec3
    color: tuple[float, float, float, float]
    center_xz: tuple[float, float]


@dataclass(frozen=True, slots=True)
class RayHit:
    """Result of a downward/dive raycast against planet surface or obstacles."""

    point: Vec3
    normal: Vec3
    distance: float
    is_obstacle: bool = False


@dataclass(frozen=True, slots=True)
class Obstacle:
    """Low-poly obstacle suspended in space or rising from the planet surface."""

    s: float
    u: float
    v: float
    position: Vec3
    radius: float  # Bounding sphere radius (used for rocks and broad-phase checks)
    half_extents: Vec3  # Half-size for box-shaped deck slabs / towers
    scale: Vec3
    kind: str  # "rock" or "tower"
    color: tuple[float, float, float, float]
    yaw: float = 0.0


def compute_face_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    """Compute unit normal for CCW triangle (a, b, c)."""
    n = (b - a).cross(c - a)
    length = n.length()
    if length < EPSILON:
        return Vec3(0.0, 1.0, 0.0)
    return n * (1.0 / length)


def ray_triangle_intersect(origin: Vec3, direction: Vec3, tri: TerrainTriangle) -> RayHit | None:
    """Möller-Trumbore ray-triangle intersection."""
    edge1 = tri.b - tri.a
    edge2 = tri.c - tri.a
    h = direction.cross(edge2)
    det = edge1.dot(h)
    if abs(det) < EPSILON:
        return None

    inv_det = 1.0 / det
    s_vec = origin - tri.a
    u = inv_det * s_vec.dot(h)
    if u < 0.0 or u > 1.0:
        return None

    q = s_vec.cross(edge1)
    v = inv_det * direction.dot(q)
    if v < 0.0 or u + v > 1.0:
        return None

    t = inv_det * edge2.dot(q)
    if t <= EPSILON:
        return None

    hit_point = origin + direction * t
    normal = tri.normal if tri.normal.dot(direction) <= 0.0 else tri.normal * -1.0
    return RayHit(point=hit_point, normal=normal, distance=t, is_obstacle=False)


def ray_sphere_intersect(origin: Vec3, direction: Vec3, center: Vec3, radius: float) -> RayHit | None:
    """Intersect a unit ray with a sphere."""
    oc = origin - center
    b = oc.dot(direction)
    c = oc.dot(oc) - radius * radius
    disc = b * b - c
    if disc < 0.0:
        return None
    t = -b - math.sqrt(disc)
    if t <= EPSILON:
        return None
    hit_point = origin + direction * t
    normal = hit_point - center
    n_len = normal.length()
    unit_n = normal * (1.0 / n_len) if n_len > EPSILON else direction * -1.0
    return RayHit(point=hit_point, normal=unit_n, distance=t, is_obstacle=True)


def ray_cylinder_intersect(
    origin: Vec3,
    direction: Vec3,
    axis_origin: Vec3,
    axis_dir: Vec3,
    radius: float,
    length: float,
) -> RayHit | None:
    """Intersect a ray with the outer wall of a finite cylinder along axis_dir in [0, length]."""
    oc = origin - axis_origin
    d_dot_a = direction.dot(axis_dir)
    oc_dot_a = oc.dot(axis_dir)
    d_perp = direction - axis_dir * d_dot_a
    oc_perp = oc - axis_dir * oc_dot_a

    a = d_perp.dot(d_perp)
    if a < EPSILON:
        return None
    b = oc_perp.dot(d_perp)
    c = oc_perp.dot(oc_perp) - radius * radius
    disc = b * b - a * c
    if disc < 0.0:
        return None

    t = (-b - math.sqrt(disc)) / a
    if t <= EPSILON:
        return None

    hit_point = origin + direction * t
    axial = (hit_point - axis_origin).dot(axis_dir)
    if axial < 0.0 or axial > length:
        return None

    radial = (hit_point - axis_origin) - axis_dir * axial
    r_len = radial.length()
    unit_n = radial * (1.0 / r_len) if r_len > EPSILON else direction * -1.0
    return RayHit(point=hit_point, normal=unit_n, distance=t, is_obstacle=True)


def ray_aabb_intersect(
    origin: Vec3,
    direction: Vec3,
    center: Vec3,
    half_extents: Vec3,
) -> RayHit | None:
    """Slab-method ray-AABB intersection returning hit point, face normal, and distance."""
    t_min = -1e9
    t_max = 1e9
    hit_axis = 1
    hit_sign = 1.0

    axes = (
        (origin.x, direction.x, center.x - half_extents.x, center.x + half_extents.x, 0),
        (origin.y, direction.y, center.y - half_extents.y, center.y + half_extents.y, 1),
        (origin.z, direction.z, center.z - half_extents.z, center.z + half_extents.z, 2),
    )
    for o_c, d_c, lo, hi, axis_idx in axes:
        if abs(d_c) < EPSILON:
            if o_c < lo or o_c > hi:
                return None
            continue
        inv_d = 1.0 / d_c
        t1 = (lo - o_c) * inv_d
        t2 = (hi - o_c) * inv_d
        sign = -1.0
        if t1 > t2:
            t1, t2 = t2, t1
            sign = 1.0
        if t1 > t_min:
            t_min = t1
            hit_axis = axis_idx
            hit_sign = sign
        t_max = min(t_max, t2)
        if t_min > t_max:
            return None

    if t_min <= EPSILON:
        return None

    hit_point = origin + direction * t_min
    if hit_axis == 0:
        normal = Vec3(hit_sign, 0.0, 0.0)
    elif hit_axis == 1:
        normal = Vec3(0.0, hit_sign, 0.0)
    else:
        normal = Vec3(0.0, 0.0, hit_sign)
    return RayHit(point=hit_point, normal=normal, distance=t_min, is_obstacle=True)


def point_hits_obstacle(point: Vec3, radius: float, obs: Obstacle) -> bool:
    """Return True if a sphere at point with given radius overlaps obstacle."""
    if obs.kind == "rock":
        return (point - obs.position).length() <= obs.radius + radius

    # Box-sphere overlap test for deck slabs and planetary towers
    dx = max(0.0, abs(point.x - obs.position.x) - obs.half_extents.x)
    dy = max(0.0, abs(point.y - obs.position.y) - obs.half_extents.y)
    dz = max(0.0, abs(point.z - obs.position.z) - obs.half_extents.z)
    return (dx * dx + dy * dy + dz * dz) <= radius * radius


def _planet_elevation(r: float, theta: float) -> float:
    """Deterministic low-poly planetary elevation: central fortress pit, crater rim, wide curved globe."""
    if r < 18.0:  # noqa: PLR2004
        pit_y = -24.0 + (r / 18.0) * 6.0
        return pit_y + math.sin(theta * 6.0) * 0.9
    if r < 38.0:  # noqa: PLR2004
        t = (r - 18.0) / 20.0
        rim = -18.0 + t * 30.0
        return rim + math.sin(theta * 5.0 + 0.6) * 2.8

    ridge = math.sin(theta * 5.0 + r * 0.03) * 5.0 + math.cos(theta * 3.0 - r * 0.025) * 4.0
    rim_falloff = max(0.0, 1.0 - (r - 38.0) / 60.0) * 10.0
    # Broad planetary curvature so the curved horizon sweeps across the upper screen
    curvature = -((r - 38.0) ** 2) / 920.0
    return 4.0 + rim_falloff + ridge + curvature


def _planet_band_color(r: float, theta: float) -> tuple[float, float, float, float]:
    """Color planet facets by feature: core pit, crater rim, continents, and curved dark crust."""
    if r < 16.0:  # noqa: PLR2004
        return (0.28, 0.20, 0.25, 1.0)  # Fortress pit floor/walls
    if r < 34.0:  # noqa: PLR2004
        return (0.50, 0.42, 0.36, 1.0)  # Crater rim rock
    continent = math.sin(theta * 3.0 + r * 0.018) + math.cos(theta * 2.0 - r * 0.015)
    if r < 145.0 and continent > -0.15:  # noqa: PLR2004
        return (0.40, 0.37, 0.34, 1.0)  # Continental rocky highlands
    return (0.18, 0.28, 0.44, 1.0)  # Deep planetary ocean / dark crust


class PlanetSurface:
    """Huge low-poly curved planetary globe/surface looming below the descending ship."""

    def __init__(self, center_x: float = PLANET_CENTER_X, center_z: float = PLANET_CENTER_Z) -> None:
        self.center_x = center_x
        self.center_z = center_z
        self.triangles: list[TerrainTriangle] = []
        self.edge_segments: list[tuple[Vec3, Vec3]] = []
        self._build_planet()

    def _build_planet(self) -> None:
        radii = [0.0, 16.0, 26.0, 38.0, 56.0, 80.0, 112.0, 150.0, 195.0, 248.0, 310.0, 380.0, 460.0]
        sectors = 28

        rings: list[list[Vec3]] = []
        for r in radii:
            ring: list[Vec3] = []
            for s_idx in range(sectors):
                theta = (2.0 * math.pi * s_idx) / sectors
                x = self.center_x + math.cos(theta) * r
                z = self.center_z + math.sin(theta) * r
                y = _planet_elevation(r, theta)
                ring.append(Vec3(x, y, z))
            rings.append(ring)

        # Build concentric faceted quads (+Y upward CCW normals: since angle increases from +X toward +Z,
        # going clockwise around +Y, (p00, p10, p11) has outward +Y normal!)
        for r_idx in range(len(radii) - 1):
            r_mid = (radii[r_idx] + radii[r_idx + 1]) * 0.5
            inner = rings[r_idx]
            outer = rings[r_idx + 1]
            for s_idx in range(sectors):
                next_s = (s_idx + 1) % sectors
                theta_mid = (2.0 * math.pi * (s_idx + 0.5)) / sectors
                base = _planet_band_color(r_mid, theta_mid)
                tint = 0.90 + 0.20 * (((r_idx * 5 + s_idx * 3) % 4) / 3.0)
                c1 = (base[0] * tint, base[1] * tint, base[2] * tint, 1.0)
                c2 = (base[0] * (tint * 0.92), base[1] * (tint * 0.92), base[2] * (tint * 0.92), 1.0)

                p00 = inner[s_idx]
                p01 = inner[next_s]
                p10 = outer[s_idx]
                p11 = outer[next_s]

                if r_idx == 0:
                    center_pt = Vec3(self.center_x, _planet_elevation(0.0, 0.0), self.center_z)
                    n = compute_face_normal(center_pt, p11, p10)
                    cx = (center_pt.x + p11.x + p10.x) / 3.0
                    cz = (center_pt.z + p11.z + p10.z) / 3.0
                    self.triangles.append(TerrainTriangle(center_pt, p11, p10, n, c1, (cx, cz)))
                    self.edge_segments.append((center_pt, p10))
                    self.edge_segments.append((p10, p11))
                else:
                    n1 = compute_face_normal(p00, p01, p11)
                    n2 = compute_face_normal(p00, p11, p10)
                    # Ensure normal points generally upward (+Y)
                    if n1.y < 0.0:
                        n1 = compute_face_normal(p00, p11, p01)
                        t1 = (p00, p11, p01)
                    else:
                        t1 = (p00, p01, p11)
                    if n2.y < 0.0:
                        n2 = compute_face_normal(p00, p10, p11)
                        t2 = (p00, p10, p11)
                    else:
                        t2 = (p00, p11, p10)

                    cx1 = (t1[0].x + t1[1].x + t1[2].x) / 3.0
                    cz1 = (t1[0].z + t1[1].z + t1[2].z) / 3.0
                    cx2 = (t2[0].x + t2[1].x + t2[2].x) / 3.0
                    cz2 = (t2[0].z + t2[1].z + t2[2].z) / 3.0

                    self.triangles.append(TerrainTriangle(t1[0], t1[1], t1[2], n1, c1, (cx1, cz1)))
                    self.triangles.append(TerrainTriangle(t2[0], t2[1], t2[2], n2, c2, (cx2, cz2)))

                    self.edge_segments.append((p00, p10))
                    self.edge_segments.append((p10, p11))

    def raycast(
        self,
        origin: Vec3,
        direction: Vec3,
        *,
        obstacles: list[Obstacle] | None = None,
        max_distance: float = 220.0,
    ) -> RayHit | None:
        """Cast a downward/dive ray against obstacles first and the planet surface below."""
        best_hit: RayHit | None = None

        if obstacles is not None:
            for obs in obstacles:
                if obs.kind == "rock":
                    hit = ray_sphere_intersect(origin, direction, obs.position, obs.radius)
                else:
                    hit = ray_aabb_intersect(origin, direction, obs.position, obs.half_extents)
                if (
                    hit is not None
                    and hit.distance <= max_distance
                    and (best_hit is None or hit.distance < best_hit.distance)
                ):
                    best_hit = hit

        # Broad-phase XZ proximity filter against planet surface triangles
        for tri in self.triangles:
            dx = tri.center_xz[0] - origin.x
            dz = tri.center_xz[1] - origin.z
            if dx * dx + dz * dz > 320.0 * 320.0:
                continue
            hit = ray_triangle_intersect(origin, direction, tri)
            if (
                hit is not None
                and hit.distance <= max_distance
                and (best_hit is None or hit.distance < best_hit.distance)
            ):
                best_hit = hit

        return best_hit


def build_prototype_obstacles(rail: RailPath) -> list[Obstacle]:
    """Place layered vertical-descent obstacles: floating asteroids, orbital station decks, and planetary towers."""
    total = rail.total_length
    obstacles: list[Obstacle] = []

    # 1) High-altitude floating asteroid layer (spaced in altitude & XZ so you weave downward through them)
    rock_specs: list[tuple[float, float, float, float, Vec3]] = [
        (0.18, -0.42, 0.20, 2.8, Vec3(3.1, 2.5, 2.9)),
        (0.22, 0.45, -0.22, 3.1, Vec3(3.4, 2.7, 3.0)),
        (0.26, -0.08, -0.35, 2.7, Vec3(2.9, 2.4, 2.8)),
        (0.30, 0.32, 0.32, 3.2, Vec3(3.5, 2.9, 3.1)),
        (0.35, -0.48, -0.10, 2.9, Vec3(3.2, 2.6, 3.0)),
        (0.39, 0.08, 0.12, 2.6, Vec3(2.8, 2.3, 2.7)),
    ]
    for idx, (frac, u_ratio, v_ratio, radius, scale) in enumerate(rock_specs):
        s = frac * total
        frame = rail.sample(s)
        u = u_ratio * frame.u_half
        v = v_ratio * frame.v_half
        pos = frame.to_world(u, v)
        obstacles.append(
            Obstacle(
                s=s,
                u=u,
                v=v,
                position=pos,
                radius=radius,
                half_extents=scale,
                scale=scale,
                kind="rock",
                color=(0.56, 0.47, 0.40, 1.0),
                yaw=idx * 0.85,
            )
        )

    # 2) Orbital station structural pillars (narrow choke gates using pillars, no flat deck plates)
    station_pillar_specs: list[tuple[float, float, float, float]] = [
        # (rail_frac, u_off, v_off, height)
        (0.47, -5.2, -1.0, 28.0),
        (0.47, 5.2, -1.0, 28.0),
        (0.55, -3.8, -0.5, 26.0),
        (0.55, 6.0, -0.5, 26.0),
        (0.62, -5.0, -0.8, 28.0),
        (0.62, 5.0, -0.8, 28.0),
    ]
    for frac, u_off, v_off, height in station_pillar_specs:
        s = frac * total
        frame = rail.sample(s)
        pos = frame.to_world(u_off, v_off)
        half_ext = Vec3(1.8, height * 0.5, 1.8)
        obstacles.append(
            Obstacle(
                s=s,
                u=u_off,
                v=v_off,
                position=pos,
                radius=half_ext.length(),
                half_extents=half_ext,
                scale=Vec3(half_ext.x * 2.0, height, half_ext.z * 2.0),
                kind="tower",
                color=(0.40, 0.49, 0.62, 1.0),
            )
        )

    # 3) Rising planetary fortress towers protruding straight UP from the planet surface along the final sweep
    tower_specs: list[tuple[float, float, float, float]] = [
        # (world_x, world_z, base_y, height)
        (-24.0, -255.0, -4.0, 56.0),
        (10.0, -268.0, -4.0, 52.0),
        (-22.0, -295.0, 0.0, 48.0),
        (14.0, -308.0, 2.0, 50.0),
        (-16.0, -338.0, 4.0, 44.0),
        (15.0, -342.0, 4.0, 44.0),
        (-11.0, -366.0, -6.0, 36.0),
        (11.0, -366.0, -6.0, 36.0),
    ]
    for wx, wz, base_y, height in tower_specs:
        half_ext = Vec3(2.4, height * 0.5, 2.4)
        pos = Vec3(wx, base_y + height * 0.5, wz)
        obstacles.append(
            Obstacle(
                s=total * 0.85,
                u=0.0,
                v=0.0,
                position=pos,
                radius=half_ext.length(),
                half_extents=half_ext,
                scale=Vec3(half_ext.x * 2.0, height, half_ext.z * 2.0),
                kind="tower",
                color=(0.44, 0.36, 0.42, 1.0),
            )
        )

    return obstacles


@dataclass(frozen=True, slots=True)
class CraterRidge:
    """Wide horizontal lunar crater rim wall spanning left-to-right across the flight corridor."""

    ridge_id: int
    s: float
    position: Vec3  # Base center (x = peak_offset_x, y=0, z)
    width: float
    depth: float
    height: float
    peak_offset_x: float = 0.0

    @property
    def aabb_center(self) -> Vec3:
        return Vec3(self.position.x, self.position.y + self.height * 0.5, self.position.z)

    @property
    def half_extents(self) -> Vec3:
        # Use effective upper-wall thickness (sloped walls taper toward the crest)
        return Vec3(self.width * 0.5, self.height * 0.5, self.depth * 0.32)


def build_moon_crater_ridges(rail: RailPath, rng: random.Random | None = None) -> list[CraterRidge]:
    """Place 5 wide horizon-spanning crater walls with randomized left/right peak offsets."""
    gen = rng if rng is not None else random.Random()  # noqa: S311
    specs: tuple[tuple[float, float, float, float], ...] = (
        # (s_pos, width, depth, height) — 350m wide so shifted peaks still span past both screen edges
        (112.0, 350.0, 14.0, 10.8),
        (204.0, 350.0, 14.5, 11.2),
        (296.0, 350.0, 15.0, 11.6),
        (388.0, 350.0, 15.0, 11.4),
        (478.0, 350.0, 15.5, 12.0),
    )
    sign = 1.0 if gen.random() < 0.5 else -1.0  # noqa: PLR2004
    ridges: list[CraterRidge] = []
    for rid, (s_pos, width, depth, height) in enumerate(specs, start=1):
        # Alternate sides with random magnitude so consecutive walls naturally shift left and right
        peak_x = sign * gen.uniform(12.0, 38.0)
        sign = -sign
        frame = rail.sample(min(rail.total_length - 20.0, s_pos))
        ridges.append(
            CraterRidge(
                ridge_id=rid,
                s=s_pos,
                position=Vec3(frame.position.x + peak_x, 0.0, frame.position.z),
                width=width,
                depth=depth,
                height=height,
                peak_offset_x=peak_x,
            )
        )
    return ridges
