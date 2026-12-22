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
PLANET_CENTER_Z = -760.0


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
    has_turret: bool = False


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


def closest_point_on_annular_sector_2d(
    px: float,
    py: float,
    r_in: float,
    r_out: float,
    half_arc: float,
) -> tuple[float, float, float, float, float]:
    """Return (signed_dist, qx, qy, nx, ny) from 2D point (px, py) to an annular sector.

    The sector spans radius [r_in, r_out] and angle [-half_arc, +half_arc] centered on +X.
    signed_dist <= 0 when inside the solid wall; (nx, ny) is the unit outward normal.
    """
    y_sign = 1.0 if py >= 0.0 else -1.0
    y_abs = abs(py)
    r = math.hypot(px, y_abs)
    phi = math.atan2(y_abs, px)
    ex = math.cos(half_arc)
    ey = math.sin(half_arc)
    wnx = -ey
    wny = ex

    if phi <= half_arc:
        if r_in <= r <= r_out:
            d_out = r_out - r
            d_in = r - r_in
            d_edge = px * ey - y_abs * ex
            if d_out <= d_edge and (r_in <= EPSILON or d_out <= d_in):
                ux, uy = (px / r, y_abs / r) if r > EPSILON else (1.0, 0.0)
                return (-d_out, r_out * ux, r_out * uy * y_sign, ux, uy * y_sign)
            if r_in > EPSILON and d_in <= d_edge:
                ux, uy = (px / r, y_abs / r) if r > EPSILON else (1.0, 0.0)
                return (-d_in, r_in * ux, r_in * uy * y_sign, -ux, -uy * y_sign)
            proj = max(r_in, min(r_out, px * ex + y_abs * ey))
            return (-d_edge, proj * ex, proj * ey * y_sign, wnx, wny * y_sign)
        if r > r_out:
            ux, uy = px / r, y_abs / r
            return (r - r_out, r_out * ux, r_out * uy * y_sign, ux, uy * y_sign)
        if r > EPSILON:
            ux, uy = px / r, y_abs / r
            return (r_in - r, r_in * ux, r_in * uy * y_sign, -ux, -uy * y_sign)
        return (r_in, r_in, 0.0, -1.0, 0.0)

    proj = max(r_in, min(r_out, px * ex + y_abs * ey))
    qx = proj * ex
    qy = proj * ey
    dx = px - qx
    dy = y_abs - qy
    dist = math.hypot(dx, dy)
    nx, ny = (dx / dist, dy / dist) if dist > EPSILON else (wnx, wny)
    return (dist, qx, qy * y_sign, nx, ny * y_sign)


def ray_annular_sector_prism_intersect(
    origin: Vec3,
    direction: Vec3,
    axis_origin: Vec3,
    axis_dir: Vec3,
    right: Vec3,
    up: Vec3,
    angle: float,
    r_in: float,
    r_out: float,
    half_arc: float,
    length: float,
) -> RayHit | None:
    """Intersect a ray with a finite longitudinal annular-sector prism along axis_dir in [0, length]."""
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    loc_x = right * cos_a + up * sin_a
    loc_y = right * (-sin_a) + up * cos_a

    oc = origin - axis_origin
    ox = oc.dot(loc_x)
    oy = oc.dot(loc_y)
    os_ = oc.dot(axis_dir)
    dx = direction.dot(loc_x)
    dy = direction.dot(loc_y)
    ds = direction.dot(axis_dir)

    t_min = -1e9
    t_max = 1e9
    enter_n: tuple[float, float, float] = (0.0, 0.0, -1.0)

    # 1. Axial slab: 0 <= s <= length
    if abs(ds) < EPSILON:
        if os_ < 0.0 or os_ > length:
            return None
    else:
        inv_ds = 1.0 / ds
        t0 = (0.0 - os_) * inv_ds
        t1 = (length - os_) * inv_ds
        n0 = (0.0, 0.0, -1.0)
        if t0 > t1:
            t0, t1 = t1, t0
            n0 = (0.0, 0.0, 1.0)
        if t0 > t_min:
            t_min = t0
            enter_n = n0
        t_max = min(t_max, t1)
        if t_min > t_max:
            return None

    # 2. Two radial wedge half-planes: (-sin_h) * x +/- cos_h * y <= 0
    sin_h = math.sin(half_arc)
    cos_h = math.cos(half_arc)
    for pnx, pny in ((-sin_h, cos_h), (-sin_h, -cos_h)):
        val = pnx * ox + pny * oy
        slope = pnx * dx + pny * dy
        if abs(slope) < EPSILON:
            if val > 0.0:
                return None
            continue
        t_plane = -val / slope
        if slope < 0.0:
            if t_plane > t_min:
                t_min = t_plane
                enter_n = (pnx, pny, 0.0)
        else:
            t_max = min(t_max, t_plane)
        if t_min > t_max:
            return None

    # 3. Outer cylinder: x^2 + y^2 <= r_out^2
    a = dx * dx + dy * dy
    b = ox * dx + oy * dy
    c_out = ox * ox + oy * oy - r_out * r_out
    if a < EPSILON:
        if c_out > 0.0:
            return None
    else:
        disc_out = b * b - a * c_out
        if disc_out < 0.0:
            return None
        sq_out = math.sqrt(disc_out)
        t0 = (-b - sq_out) / a
        t1 = (-b + sq_out) / a
        if t0 > t_min:
            t_min = t0
            hx = ox + dx * t0
            hy = oy + dy * t0
            hr = math.hypot(hx, hy)
            enter_n = (hx / hr, hy / hr, 0.0) if hr > EPSILON else (1.0, 0.0, 0.0)
        t_max = min(t_max, t1)
        if t_min > t_max or t_max <= EPSILON:
            return None

    # 4. Subtract inner hollow cylinder: x^2 + y^2 < r_in^2
    hit_t: float | None = None
    hit_n = enter_n
    if r_in > EPSILON:
        c_in = ox * ox + oy * oy - r_in * r_in
        if a < EPSILON:
            if c_in < 0.0:
                return None
            if t_min > EPSILON:
                hit_t = t_min
        else:
            disc_in = b * b - a * c_in
            if disc_in > 0.0:
                sq_in = math.sqrt(disc_in)
                ti0 = (-b - sq_in) / a
                ti1 = (-b + sq_in) / a
                first_hi = min(t_max, ti0)
                if t_min > EPSILON and t_min <= first_hi:
                    hit_t = t_min
                else:
                    t2 = max(t_min, ti1)
                    if t2 > EPSILON and t2 <= t_max:
                        hit_t = t2
                        if ti1 > t_min:
                            hx = ox + dx * ti1
                            hy = oy + dy * ti1
                            hr = math.hypot(hx, hy)
                            hit_n = (-hx / hr, -hy / hr, 0.0) if hr > EPSILON else (-1.0, 0.0, 0.0)
            elif t_min > EPSILON:
                hit_t = t_min
    elif t_min > EPSILON:
        hit_t = t_min

    if hit_t is None:
        return None

    hit_point = origin + direction * hit_t
    world_n = loc_x * hit_n[0] + loc_y * hit_n[1] + axis_dir * hit_n[2]
    n_len = world_n.length()
    unit_n = world_n * (1.0 / n_len) if n_len > EPSILON else direction * -1.0
    return RayHit(point=hit_point, normal=unit_n, distance=hit_t, is_obstacle=True)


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
    """Deterministic low-poly elevation for a huge near-flat planet with an underground base pit."""
    if r < 22.0:  # noqa: PLR2004
        pit_y = -34.0 + (r / 22.0) * 8.0
        return pit_y + math.sin(theta * 6.0) * 0.6
    if r < 46.0:  # noqa: PLR2004
        t = (r - 22.0) / 24.0
        rim = -26.0 + t * 34.0
        return rim + math.sin(theta * 6.0 + 0.4) * 1.4

    rim_falloff = max(0.0, 1.0 - (r - 46.0) / 48.0) * 7.0
    plains_wave = math.sin(theta * 5.0 + r * 0.012) * 1.4 + math.cos(theta * 3.0 - r * 0.010) * 1.1
    # Very large effective planetary radius (~18 km) so the surface reads as vast near-flat plains
    curvature = -((r - 46.0) ** 2) / 36000.0
    return 0.5 + rim_falloff + plains_wave + curvature


def _planet_band_color(r: float, theta: float) -> tuple[float, float, float, float]:
    """Color planet facets: underground base shaft, fortress rim, wide continental plains, distant seas."""
    if r < 22.0:  # noqa: PLR2004
        return (0.22, 0.15, 0.22, 1.0)  # Underground base entry shaft
    if r < 46.0:  # noqa: PLR2004
        return (0.48, 0.36, 0.34, 1.0)  # Armored fortress crater rim
    if r < 120.0:  # noqa: PLR2004
        return (0.36, 0.35, 0.38, 1.0)  # Outer fortress perimeter apron
    # Keep approach corridor (+Z side, theta near +pi/2) as broad continental plains
    corridor_bias = 0.55 * math.sin(theta)
    continent = math.sin(theta * 3.0 + r * 0.0045) + math.cos(theta * 2.0 - r * 0.0038) + corridor_bias
    if r < 720.0 or continent > -0.15:  # noqa: PLR2004
        if continent > 0.45:  # noqa: PLR2004
            return (0.40, 0.37, 0.32, 1.0)  # Sunlit rocky highlands
        return (0.33, 0.35, 0.31, 1.0)  # Vast flat planetary plains
    return (0.17, 0.27, 0.43, 1.0)  # Distant planetary ocean


class PlanetSurface:
    """Vast low-poly near-flat planetary surface culminating in an underground base shaft."""

    def __init__(self, center_x: float = PLANET_CENTER_X, center_z: float = PLANET_CENTER_Z) -> None:
        self.center_x = center_x
        self.center_z = center_z
        self.triangles: list[TerrainTriangle] = []
        self.edge_segments: list[tuple[Vec3, Vec3]] = []
        self._build_planet()

    def _build_planet(self) -> None:
        radii = [
            0.0,
            20.0,
            32.0,
            46.0,
            72.0,
            110.0,
            160.0,
            225.0,
            305.0,
            405.0,
            525.0,
            665.0,
            825.0,
            1010.0,
            1220.0,
            1450.0,
        ]
        sectors = 36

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
            if dx * dx + dz * dz > 480.0 * 480.0:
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
    """Place atmosphere-entry debris, orbital gate pillars, vast-plains defense towers, and base entrance pylons."""
    total = rail.total_length
    obstacles: list[Obstacle] = []

    # 1) High-altitude atmosphere-entry debris & floating rocks
    rock_specs: list[tuple[float, float, float, float, Vec3]] = [
        (0.12, -0.44, 0.20, 2.8, Vec3(3.1, 2.5, 2.9)),
        (0.16, 0.46, -0.22, 3.1, Vec3(3.4, 2.7, 3.0)),
        (0.20, -0.10, -0.34, 2.7, Vec3(2.9, 2.4, 2.8)),
        (0.24, 0.34, 0.30, 3.2, Vec3(3.5, 2.9, 3.1)),
        (0.28, -0.46, -0.10, 2.9, Vec3(3.2, 2.6, 3.0)),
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

    # 2) Upper-atmosphere defense relay pillars (narrow choke gates before leveling over the plains)
    gate_pillar_specs: list[tuple[float, float, float, float]] = [
        (0.34, -5.6, -1.0, 28.0),
        (0.34, 5.6, -1.0, 28.0),
        (0.40, -4.4, -0.6, 26.0),
        (0.40, 6.2, -0.6, 26.0),
    ]
    for frac, u_off, v_off, height in gate_pillar_specs:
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

    # 3) Rising defense towers across the vast near-flat plains leading toward the underground base
    # (rail_frac, u_offset, top_y, has_turret) — roughly 1 in 3 towers carries a rooftop turret
    plains_tower_specs: list[tuple[float, float, float, bool]] = [
        (0.47, -14.5, 40.0, False),
        (0.50, 13.5, 23.0, True),
        (0.55, -13.0, 42.0, False),
        (0.58, 14.0, 38.0, False),
        (0.64, -12.5, 24.0, True),
        (0.64, 13.5, 46.0, False),
        (0.71, -11.5, 42.0, False),
        (0.74, 11.5, 23.0, True),
        (0.80, -10.5, 48.0, False),
        (0.80, 10.5, 48.0, False),
    ]
    for frac, u_off, top_y, has_turret in plains_tower_specs:
        s = frac * total
        frame = rail.sample(s)
        base_pt = frame.to_world(u_off, 0.0)
        base_y = -12.0
        full_height = top_y - base_y
        half_ext = Vec3(2.4, full_height * 0.5, 2.4)
        pos = Vec3(base_pt.x, base_y + full_height * 0.5, base_pt.z)
        obstacles.append(
            Obstacle(
                s=s,
                u=u_off,
                v=0.0,
                position=pos,
                radius=half_ext.length(),
                half_extents=half_ext,
                scale=Vec3(half_ext.x * 2.0, full_height, half_ext.z * 2.0),
                kind="tower",
                color=(0.44, 0.36, 0.42, 1.0),
                has_turret=has_turret,
            )
        )

    # 4) Underground base shaft perimeter pylons framing the final dive entrance
    # (world_x, world_z, base_y, top_y, rail_frac, has_turret)
    entrance_specs: list[tuple[float, float, float, float, float, bool]] = [
        (-13.5, PLANET_CENTER_Z + 34.0, -12.0, 23.0, 0.88, True),
        (13.5, PLANET_CENTER_Z + 34.0, -12.0, 38.0, 0.88, False),
        (-24.0, PLANET_CENTER_Z + 12.0, -12.0, 48.0, 0.92, False),
        (24.0, PLANET_CENTER_Z + 12.0, -12.0, 26.0, 0.92, True),
    ]
    for wx, wz, base_y, top_y, frac, has_turret in entrance_specs:
        height = top_y - base_y
        half_ext = Vec3(2.8, height * 0.5, 2.8)
        pos = Vec3(wx, base_y + height * 0.5, wz)
        obstacles.append(
            Obstacle(
                s=total * frac,
                u=0.0,
                v=0.0,
                position=pos,
                radius=half_ext.length(),
                half_extents=half_ext,
                scale=Vec3(half_ext.x * 2.0, height, half_ext.z * 2.0),
                kind="tower",
                color=(0.54, 0.28, 0.32, 1.0),
                has_turret=has_turret,
            )
        )

    return obstacles


CRATER_WALL_PROFILE: tuple[tuple[float, float], ...] = (
    (-0.50, 0.62),
    (-0.22, 0.84),
    (-0.06, 1.08),
    (0.06, 1.08),
    (0.22, 0.84),
    (0.50, 0.62),
)
CRATER_WALL_TOP_Z_RATIO = 0.18
CRATER_WALL_BASE_Z_RATIO = 0.50
CRATER_WALL_MAX_HEIGHT_RATIO = 1.08


def moon_floor_height(x: float, z: float) -> float:
    """Return deterministic height of the lunar surface plain at world (x, z)."""
    valley = max(0.0, abs(x) - 26.0) * 0.14
    ripples = math.sin(x * 0.08 + z * 0.04) * 0.55 + math.cos(z * 0.07 - x * 0.05) * 0.45
    return max(0.0, valley + ripples * 0.55)


def _ray_raw_triangle_intersect(
    origin: Vec3,
    direction: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
) -> RayHit | None:
    """Möller-Trumbore ray-triangle intersection against raw vertices (a, b, c)."""
    edge1 = b - a
    edge2 = c - a
    h = direction.cross(edge2)
    det = edge1.dot(h)
    if abs(det) < EPSILON:
        return None
    inv_det = 1.0 / det
    s_vec = origin - a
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
    normal = compute_face_normal(a, b, c)
    if normal.dot(direction) > 0.0:
        normal = normal * -1.0
    return RayHit(point=hit_point, normal=normal, distance=t, is_obstacle=True)


def ray_crater_ridge_intersect(origin: Vec3, direction: Vec3, ridge: CraterRidge) -> RayHit | None:
    """Intersect a ray against the exact sloped, arched crater wall mesh of ``ridge``."""
    max_h = ridge.height * CRATER_WALL_MAX_HEIGHT_RATIO
    broad_center = Vec3(ridge.position.x, ridge.position.y + max_h * 0.5, ridge.position.z)
    broad_half = Vec3(ridge.width * 0.5, max_h * 0.5, ridge.depth * CRATER_WALL_BASE_Z_RATIO)
    if ray_aabb_intersect(origin, direction, broad_center, broad_half) is None:
        return None

    cx, cy, cz = ridge.position.x, ridge.position.y, ridge.position.z
    hz_base = ridge.depth * CRATER_WALL_BASE_Z_RATIO
    hz_top = ridge.depth * CRATER_WALL_TOP_Z_RATIO

    front_base = [Vec3(cx + rx * ridge.width, cy, cz + hz_base) for rx, _ in CRATER_WALL_PROFILE]
    front_top = [Vec3(cx + rx * ridge.width, cy + rh * ridge.height, cz + hz_top) for rx, rh in CRATER_WALL_PROFILE]
    back_top = [Vec3(cx + rx * ridge.width, cy + rh * ridge.height, cz - hz_top) for rx, rh in CRATER_WALL_PROFILE]
    back_base = [Vec3(cx + rx * ridge.width, cy, cz - hz_base) for rx, _ in CRATER_WALL_PROFILE]

    best_hit: RayHit | None = None
    seg_count = len(CRATER_WALL_PROFILE) - 1
    tris: list[tuple[Vec3, Vec3, Vec3]] = []
    for i in range(seg_count):
        tris.extend(
            (
                (front_base[i], front_base[i + 1], front_top[i + 1]),
                (front_base[i], front_top[i + 1], front_top[i]),
                (front_top[i], front_top[i + 1], back_top[i + 1]),
                (front_top[i], back_top[i + 1], back_top[i]),
                (back_top[i], back_top[i + 1], back_base[i + 1]),
                (back_top[i], back_base[i + 1], back_base[i]),
            )
        )
    tris.extend(
        (
            (back_base[0], front_base[0], front_top[0]),
            (back_base[0], front_top[0], back_top[0]),
            (front_base[-1], back_base[-1], back_top[-1]),
            (front_base[-1], back_top[-1], front_top[-1]),
        )
    )

    for a, b, c in tris:
        hit = _ray_raw_triangle_intersect(origin, direction, a, b, c)
        if hit is not None and (best_hit is None or hit.distance < best_hit.distance):
            best_hit = hit
    return best_hit


def ray_moon_floor_intersect(
    origin: Vec3,
    direction: Vec3,
    *,
    max_distance: float = 900.0,
) -> RayHit | None:
    """Intersect a ray with the lunar ground surface ``y = moon_floor_height(x, z)``."""
    step = 4.0
    prev_t = 0.0
    prev_diff = origin.y - moon_floor_height(origin.x, origin.z)
    if prev_diff <= 0.0:
        return None

    t = step
    while t <= max_distance:
        pt = origin + direction * t
        diff = pt.y - moon_floor_height(pt.x, pt.z)
        if diff <= 0.0:
            lo = prev_t
            hi = t
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                mp = origin + direction * mid
                if mp.y - moon_floor_height(mp.x, mp.z) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            hit_pt = origin + direction * hi
            eps = 0.5
            hx = (moon_floor_height(hit_pt.x + eps, hit_pt.z) - moon_floor_height(hit_pt.x - eps, hit_pt.z)) / (
                2.0 * eps
            )
            hz = (moon_floor_height(hit_pt.x, hit_pt.z + eps) - moon_floor_height(hit_pt.x, hit_pt.z - eps)) / (
                2.0 * eps
            )
            normal = Vec3(-hx, 1.0, -hz).normalize()
            return RayHit(point=hit_pt, normal=normal, distance=hi, is_obstacle=False)
        prev_t = t
        t += step
    return None


def raycast_moon_terrain(
    origin: Vec3,
    direction: Vec3,
    ridges: list[CraterRidge],
    *,
    max_distance: float = 900.0,
) -> RayHit | None:
    """Return the nearest intersection of a ray with any lunar crater wall or the lunar ground."""
    best_hit: RayHit | None = None
    best_dist = max_distance

    for ridge in ridges:
        hit = ray_crater_ridge_intersect(origin, direction, ridge)
        if hit is not None and hit.distance <= best_dist:
            best_hit = hit
            best_dist = hit.distance

    floor_hit = ray_moon_floor_intersect(origin, direction, max_distance=best_dist)
    if floor_hit is not None and floor_hit.distance <= best_dist:
        best_hit = floor_hit

    return best_hit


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


ROCK_VERTICES: tuple[Vec3, ...] = (
    Vec3(0.0, 1.05, 0.05),  # 0: top
    Vec3(0.05, -0.95, -0.05),  # 1: bot
    Vec3(0.05, 0.05, 1.0),  # 2: front
    Vec3(-0.08, -0.05, -1.02),  # 3: back
    Vec3(1.04, -0.06, 0.04),  # 4: right
    Vec3(-0.98, 0.08, -0.06),  # 5: left
)
ROCK_FACES: tuple[tuple[int, int, int], ...] = (
    (0, 2, 4),
    (0, 4, 3),
    (0, 3, 5),
    (0, 5, 2),
    (1, 4, 2),
    (1, 3, 4),
    (1, 5, 3),
    (1, 2, 5),
)


def rotate_euler_xy(vec: Vec3, rot_x: float, rot_y: float) -> Vec3:
    """Apply Mat4.from_rotation(rot_y, Y) @ Mat4.from_rotation(rot_x, X) to vec."""
    cx, sx = math.cos(rot_x), math.sin(rot_x)
    y1 = vec.y * cx - vec.z * sx
    z1 = vec.y * sx + vec.z * cx
    cy, sy = math.cos(rot_y), math.sin(rot_y)
    return Vec3(vec.x * cy + z1 * sy, y1, -vec.x * sy + z1 * cy)


def compute_rock_surface_pose(
    meteor_pos: Vec3,
    rot_x: float,
    rot_y: float,
    scale: Vec3,
    face_index: int,
) -> tuple[Vec3, Vec3, Vec3]:
    """Return (world_pos, outward_normal, face_tangent) at the centroid of a spinning rock facet."""
    i0, i1, i2 = ROCK_FACES[face_index % len(ROCK_FACES)]
    v0 = ROCK_VERTICES[i0]
    v1 = ROCK_VERTICES[i1]
    v2 = ROCK_VERTICES[i2]
    s0 = Vec3(v0.x * scale.x, v0.y * scale.y, v0.z * scale.z)
    s1 = Vec3(v1.x * scale.x, v1.y * scale.y, v1.z * scale.z)
    s2 = Vec3(v2.x * scale.x, v2.y * scale.y, v2.z * scale.z)
    local_pos = (s0 + s1 + s2) * (1.0 / 3.0)
    local_normal = compute_face_normal(s0, s1, s2)
    local_tangent = (s1 - s0).normalize()

    world_pos = meteor_pos + rotate_euler_xy(local_pos, rot_x, rot_y)
    world_normal = rotate_euler_xy(local_normal, rot_x, rot_y).normalize()
    world_tangent = rotate_euler_xy(local_tangent, rot_x, rot_y).normalize()
    return (world_pos, world_normal, world_tangent)
