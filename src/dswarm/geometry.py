# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import random
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypeAlias

from pyglet.math import Vec3

from dswarm.rail import planet_course_s

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dswarm.rail import RailPath

EPSILON = 1e-6
DEBRIS_CLOSING_SPEED = 24.0  # At which the craft catches up with the debris of the entry
PLANET_CENTER_X = 0.0
PLANET_CENTER_Z = -760.0
PLANET_RADII = (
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
)
PLANET_SECTORS = 36
PLANET_SHAFT_RADIUS = PLANET_RADII[1]  # Mouth of the shaft to the stronghold. It has a floor for rays, but looks open
PLANET_PIT_RADIUS = 46.0  # Rim of the pit around it
PLANET_PIT_SPOKES = 12  # Guide lines that run down the pit
# The rest of the planet, only seen from afar. The plains bulge a little out of it, and it meets their outer edge
PLANET_SPHERE_RADIUS = 100000.0
PLANET_SPHERE_CENTER = Vec3(PLANET_CENTER_X, -37.0 - PLANET_SPHERE_RADIUS, PLANET_CENTER_Z)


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


RockFace: TypeAlias = tuple[int, int, int]  # Indices of ROCK_VERTICES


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
    stake_face: RockFace | None = None  # Facet of a rock with its gravity stake
    pass_time: float | None = None  # Debris falls along with the craft, and passes it at this time of the entry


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
    # Plain numbers instead of vectors, as this runs for hundreds of guns in each frame
    dx, dy, dz = direction
    ax, ay, az = axis_dir
    ox = origin[0] - axis_origin[0]
    oy = origin[1] - axis_origin[1]
    oz = origin[2] - axis_origin[2]
    d_dot_a = dx * ax + dy * ay + dz * az
    oc_dot_a = ox * ax + oy * ay + oz * az
    dx -= ax * d_dot_a
    dy -= ay * d_dot_a
    dz -= az * d_dot_a
    ox -= ax * oc_dot_a
    oy -= ay * oc_dot_a
    oz -= az * oc_dot_a

    a = dx * dx + dy * dy + dz * dz
    if a < EPSILON:
        return None
    b = ox * dx + oy * dy + oz * dz
    c = ox * ox + oy * oy + oz * oz - radius * radius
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


WARSHIP_FACETS = 12
# Shingled armor sections along the warship hull: (end fraction of hull length, plate scales of even facets,
# plate scales of odd facets). Each plate is (leading edge, trailing edge), so it starts with a sharp raised lip
# facing the player and slopes down toward the next one. Section lengths are deliberately irregular.
WARSHIP_PLATES: tuple[tuple[float, tuple[float, float], tuple[float, float]], ...] = (
    (0.07, (1.000, 0.985), (1.000, 0.985)),
    (0.19, (1.045, 1.005), (0.990, 0.970)),
    (0.26, (1.000, 0.975), (1.040, 1.015)),
    (0.41, (1.045, 0.995), (1.010, 0.970)),
    (0.47, (0.985, 0.970), (1.045, 1.020)),
    (0.60, (1.015, 0.975), (1.045, 1.000)),
    (0.72, (1.045, 1.005), (0.995, 0.970)),
    (0.78, (0.985, 0.970), (1.040, 1.015)),
    (0.92, (1.045, 0.995), (1.010, 0.970)),
    (1.00, (1.000, 0.985), (1.000, 0.985)),
)

# Solid core lying just under the lowest point of any plate, for sightline tests that must not hide mounted units
WARSHIP_CORE_RATIO = 0.93


def warship_hull_radius(s_local: float, phi: float, radius: float, length: float) -> float:
    """Return the armor surface radius at axial offset s_local and hull-local angle phi."""
    step = 2.0 * math.pi / WARSHIP_FACETS
    facet_pos = (phi % (2.0 * math.pi)) / step
    facet = int(facet_pos) % WARSHIP_FACETS
    frac = max(0.0, min(1.0, s_local / max(1.0, length)))
    start = 0.0
    scale = 1.0
    for end, even, odd in WARSHIP_PLATES:
        if frac <= end:
            lead, trail = even if facet % 2 == 0 else odd
            scale = lead + (trail - lead) * (frac - start) / (end - start)
            break
        start = end
    # Facets are flat chords between corners, so the surface dips toward the facet middle
    from_mid = (facet_pos - int(facet_pos) - 0.5) * step
    return radius * scale * math.cos(step * 0.5) / math.cos(from_mid)


def point_to_segment_distance(point: Vec3, seg_a: Vec3, seg_b: Vec3) -> float:
    """Return shortest Euclidean distance from point to segment [seg_a, seg_b]."""
    ab = seg_b - seg_a
    ab_len_sq = ab.dot(ab)
    if ab_len_sq <= 1e-8:  # noqa: PLR2004
        return (point - seg_a).length()
    t = max(0.0, min(1.0, (point - seg_a).dot(ab) / ab_len_sq))
    closest = seg_a + ab * t
    return (point - closest).length()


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
    # Plain numbers instead of vectors, as this runs many times in each frame
    rx, ry, rz = right
    ux, uy, uz = up
    loc_x = Vec3(rx * cos_a + ux * sin_a, ry * cos_a + uy * sin_a, rz * cos_a + uz * sin_a)
    loc_y = Vec3(rx * -sin_a + ux * cos_a, ry * -sin_a + uy * cos_a, rz * -sin_a + uz * cos_a)

    oc = (origin[0] - axis_origin[0], origin[1] - axis_origin[1], origin[2] - axis_origin[2])
    ox = loc_x.dot(oc)
    oy = loc_y.dot(oc)
    os_ = axis_dir.dot(oc)
    dx = loc_x.dot(direction)
    dy = loc_y.dot(direction)
    ds = axis_dir.dot(direction)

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


def meadow_share(x: float, z: float) -> float:
    """Return a value that is positive where the plains are covered with grass, and negative where they are sand.

    Both cover half of the land, in patches about 150 m wide. The ground shader has the same formula.
    """
    return (
        math.sin(0.021 * x + 0.9 * math.sin(0.013 * z) + 0.6)
        + 0.8 * math.sin(0.017 * z + 1.1 * math.sin(0.012 * x) + 2.0)
        # Waves in other directions, so that no pattern repeats in the view from above
        + 0.9 * math.sin(0.0093 * x + 0.0071 * z + math.sin(0.0041 * z) + 1.0)
        + 0.8 * math.sin(0.0052 * x - 0.0083 * z + 4.0)
        + 0.6 * math.sin(0.0150 * z - 0.0130 * x + 2.7)
    )


def _planet_band_color(r: float) -> tuple[float, float, float, float]:
    """Color the planet: the base shaft and its armored rim. The alpha tells them from the natural ground."""
    if r < 22.0:  # noqa: PLR2004
        return (0.22, 0.15, 0.22, 1.0)  # Underground base entry shaft
    if r < 46.0:  # noqa: PLR2004
        return (0.48, 0.36, 0.34, 1.0)  # Armored fortress crater rim
    return (0.56, 0.47, 0.34, 0.0)  # Sand and grass, which the ground shader tells apart


def _bounding_sphere(tri: TerrainTriangle) -> tuple[float, float, float, float]:
    """Return the center (x, y, z) and the radius of a sphere around a triangle, a little larger than needed."""
    center = (tri.a + tri.b + tri.c) * (1.0 / 3.0)
    return (*center, max((corner - center).length() for corner in (tri.a, tri.b, tri.c)) + 0.01)


class PlanetSurface:
    """Vast low-poly near-flat planetary surface culminating in an underground base shaft."""

    def __init__(self, center_x: float = PLANET_CENTER_X, center_z: float = PLANET_CENTER_Z) -> None:
        self.center_x = center_x
        self.center_z = center_z
        self.triangles: list[TerrainTriangle] = []
        self.edge_segments: list[tuple[Vec3, Vec3]] = []
        self._build_planet()
        # Center and radius of a sphere around each triangle, to skip those far from a ray
        self._bounds = [(*_bounding_sphere(tri), tri) for tri in self.triangles]

    def height_at(self, x: float, z: float) -> float:
        """Return the approximate ground elevation under a point without casting a ray."""
        dx = x - self.center_x
        dz = z - self.center_z
        return _planet_elevation(math.hypot(dx, dz), math.atan2(dz, dx))

    def is_over_shaft(self, point: Vec3) -> bool:
        """Return True over the mouth of the shaft, where the ground looks open."""
        return math.hypot(point.x - self.center_x, point.z - self.center_z) < PLANET_SHAFT_RADIUS

    def surface_y(self, x: float, z: float) -> float:
        """Return the exact elevation of the facet under a point, much faster than a ray."""
        dx = x - self.center_x
        dz = z - self.center_z
        ring = max(0, bisect_right(PLANET_RADII, math.hypot(dx, dz)) - 1)
        sector = int((math.atan2(dz, dx) % math.tau) / math.tau * PLANET_SECTORS) % PLANET_SECTORS
        # The rings are polygons, so that a point just inside a circle may lie on the facets of the next ring
        for idx in (ring, ring + 1):
            first = sector if idx == 0 else PLANET_SECTORS * (2 * idx - 1) + 2 * sector
            for tri in self.triangles[first : first + (1 if idx == 0 else 2)]:
                corners = (tri.a, tri.b, tri.c)
                sides = [
                    (q.x - p.x) * (z - p.z) - (q.z - p.z) * (x - p.x)
                    for p, q in zip(corners, (*corners[1:], corners[0]), strict=True)
                ]
                if min(sides) >= -EPSILON or max(sides) <= EPSILON:
                    n = tri.normal
                    return tri.a.y - (n.x * (x - tri.a.x) + n.z * (z - tri.a.z)) / n.y
        return self.height_at(x, z)

    def _build_planet(self) -> None:
        radii = PLANET_RADII
        sectors = PLANET_SECTORS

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
                base = _planet_band_color(r_mid)
                tint = 0.90 + 0.20 * (((r_idx * 5 + s_idx * 3) % 4) / 3.0)
                c1 = (base[0] * tint, base[1] * tint, base[2] * tint, base[3])
                c2 = (base[0] * (tint * 0.92), base[1] * (tint * 0.92), base[2] * (tint * 0.92), base[3])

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

                    # Fewer lines in the pit, or they would crowd around the shaft
                    if r_mid > PLANET_PIT_RADIUS or s_idx % (sectors // PLANET_PIT_SPOKES) == 0:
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
        """Cast a unit ray against obstacles first and the planet surface below."""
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
        ox, oy, oz = origin
        ux, uy, uz = direction
        for cx, cy, cz, radius, tri in self._bounds:
            dx = cx - ox
            dy = cy - oy
            dz = cz - oz
            along = dx * ux + dy * uy + dz * uz
            if (
                along < -radius
                or along - radius > max_distance
                or dx * dx + dy * dy + dz * dz - along * along > radius * radius
            ):
                continue  # The ray passes by the sphere around the triangle
            dx = tri.center_xz[0] - ox
            dz = tri.center_xz[1] - oz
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
    """Place atmospheric entry debris, plains defense towers, and pylons around the base entrance."""
    obstacles: list[Obstacle] = []

    # 1) Debris that falls along with the craft, so that it can be dodged although both are fast. Gaps are wide
    # because the craft barely answers the stick
    rock_specs: list[tuple[float, float, float, float]] = [
        # (seconds until it passes, u_ratio, v_ratio, radius)
        (5.3, -0.50, 0.25, 2.6),
        (7.1, 0.48, -0.20, 2.8),
        (8.8, -0.12, -0.45, 2.5),
        (10.4, 0.40, 0.42, 2.9),
        (12.0, -0.52, -0.05, 2.7),
        (13.6, 0.10, 0.40, 2.6),
        (15.2, 0.55, -0.25, 2.8),
        (16.9, -0.35, 0.10, 2.7),
        # Spread silhouettes across the open sky above and below the entry formation.
        (5.1, -5.6, -2.9, 3.4),
        (6.5, 4.2, 1.7, 2.8),
        (9.8, -3.8, 2.2, 3.1),
        (11.3, 6.4, -3.2, 3.7),
        (14.0, -6.7, -2.0, 3.9),
        (16.0, 4.6, 0.9, 2.7),
        (18.7, -4.1, 1.2, 3.3),
    ]
    stake_rng = random.Random(5)  # noqa: S311
    for idx, (pass_time, u_ratio, v_ratio, radius) in enumerate(rock_specs):
        s = pass_time * DEBRIS_CLOSING_SPEED
        frame = rail.sample(s)
        u = u_ratio * frame.u_half
        v = v_ratio * frame.v_half
        scale = Vec3(radius * 1.10, radius * 0.90, radius * 1.03)
        obstacles.append(
            Obstacle(
                s=s,
                u=u,
                v=v,
                position=frame.to_world(u, v),
                radius=radius,
                half_extents=scale,
                scale=scale,
                kind="rock",
                color=(0.56, 0.47, 0.40, 1.0),
                yaw=idx * 0.85,
                stake_face=choose_stake_face(stake_rng),
                pass_time=pass_time,
            )
        )

    # 2) Defense towers over the plains, closing in on the flight path along the ground defense line
    # (rail_frac, u_offset, top_y, has_turret)
    plains_tower_specs: list[tuple[float, float, float, bool]] = [
        (0.44, -17.0, 40.0, False),
        (0.50, 17.0, 34.0, False),
        (0.565, -15.0, 42.0, False),
        (0.61, 13.5, 21.0, True),
        (0.645, -13.0, 40.0, False),
        (0.68, -12.5, 20.0, True),
        (0.71, 13.0, 44.0, False),
        (0.745, 11.5, 21.0, True),
        (0.78, -11.5, 42.0, False),
        (0.81, -12.0, 22.0, True),
        (0.835, 11.5, 46.0, False),
        # Break up the distant skyline with uneven groups of unarmed towers.
        (0.413, -108.0, 36.0, False),
        (0.462, 87.0, 29.0, False),
        (0.491, 71.0, 43.0, False),
        (0.532, -137.0, 39.0, False),
        (0.608, 157.0, 35.0, False),
        (0.683, -81.0, 27.0, False),
        (0.704, -124.0, 46.0, False),
        (0.781, 149.0, 39.0, False),
        (0.823, -93.0, 32.0, False),
        (0.867, 86.0, 42.0, False),
    ]
    for frac, u_off, top_y, has_turret in plains_tower_specs:
        s = planet_course_s(rail, frac)
        frame = rail.sample(s)
        base_pt = frame.to_world(u_off, 0.0)
        base_y = -34.0
        full_height = top_y - base_y
        half_ext = Vec3(2.4, full_height * 0.5, 2.4)
        obstacles.append(
            Obstacle(
                s=s,
                u=u_off,
                v=0.0,
                position=Vec3(base_pt.x, base_y + full_height * 0.5, base_pt.z),
                radius=half_ext.length(),
                half_extents=half_ext,
                scale=Vec3(half_ext.x * 2.0, full_height, half_ext.z * 2.0),
                kind="tower",
                color=(0.44, 0.36, 0.42, 1.0),
                has_turret=has_turret,
            )
        )

    # 3) Pylons framing the fortress that plugs the shaft, clear of the line of fire
    # (world_x, world_z, base_y, top_y)
    entrance_specs: list[tuple[float, float, float, float]] = [
        (-36.0, PLANET_CENTER_Z + 34.0, -12.0, 36.0),
        (36.0, PLANET_CENTER_Z + 34.0, -12.0, 36.0),
        (-46.0, PLANET_CENTER_Z + 2.0, -12.0, 48.0),
        (46.0, PLANET_CENTER_Z + 2.0, -12.0, 48.0),
    ]
    for wx, wz, base_y, top_y in entrance_specs:
        height = top_y - base_y
        half_ext = Vec3(2.8, height * 0.5, 2.8)
        obstacles.append(
            Obstacle(
                s=planet_course_s(rail, 0.95),
                u=0.0,
                v=0.0,
                position=Vec3(wx, base_y + height * 0.5, wz),
                radius=half_ext.length(),
                half_extents=half_ext,
                scale=Vec3(half_ext.x * 2.0, height, half_ext.z * 2.0),
                kind="tower",
                color=(0.54, 0.28, 0.32, 1.0),
            )
        )

    return obstacles


TOWER_FIELD_RADIUS = 1440.0  # Not beyond the plains
TOWER_FIELD_SPACING = 38.0  # Close to the shaft
TOWER_FIELD_THINNING = 400.0  # Over this distance, their number falls to 1/e
TOWER_FIELD_CLEARING = 80.0  # The fortress and its pylons stand within it
# Only the real towers stand this far on both sides of the route, as the others would fade out before the player's eyes.
# The lane narrows toward the shaft, which is still far away then
TOWER_FIELD_LANE = (36.0, 180.0)
TOWER_FIELD_LANE_GROWTH = 0.36  # Per distance from the shaft
TOWER_FIELD_COAST = -450.0  # The sea lies to the left of it
TOWER_FIELD_SHORE = 200.0  # Over this distance, they thin out toward the coast


@dataclass(frozen=True, slots=True)
class FieldTower:
    """A tower around the shaft of the planet stage that is only scenery for the view from above."""

    x: float
    z: float
    top: float
    half_width: float


def build_tower_field(route: Sequence[Vec3]) -> list[FieldTower]:
    """Scatter towers all around the shaft, or those along the route would seem to be the only ones on the planet."""
    rng = random.Random(8)  # noqa: S311
    towers: list[FieldTower] = []
    cells = math.ceil(TOWER_FIELD_RADIUS / TOWER_FIELD_SPACING)
    for column in range(-cells, cells + 1):
        for row in range(-cells, cells + 1):
            dx = (column + rng.uniform(-0.36, 0.36)) * TOWER_FIELD_SPACING
            dz = (row + rng.uniform(-0.36, 0.36)) * TOWER_FIELD_SPACING
            share, height, half_width = rng.random(), rng.uniform(26.0, 54.0), rng.uniform(2.4, 3.4)
            distance = math.hypot(dx, dz)
            # They thin out steadily away from the shaft, without an edge
            density = math.exp(-(distance - TOWER_FIELD_CLEARING) / TOWER_FIELD_THINNING)
            density *= min(1.0, (PLANET_CENTER_X + dx - TOWER_FIELD_COAST) / TOWER_FIELD_SHORE)
            if not TOWER_FIELD_CLEARING <= distance <= TOWER_FIELD_RADIUS or share > density:
                continue
            x, z = PLANET_CENTER_X + dx, PLANET_CENTER_Z + dz
            narrow, wide = TOWER_FIELD_LANE
            lane = max(narrow, min(wide, distance * TOWER_FIELD_LANE_GROWTH))
            if any(math.hypot(x - p.x, z - p.z) < lane for p in route):
                continue
            ground = _planet_elevation(distance, math.atan2(dz, dx))
            towers.append(FieldTower(x, z, ground + height, half_width))
    return towers


MOON_RIDGE_WALL_THRESHOLD = 1.2


def moon_floor_height(x: float, z: float) -> float:
    """Return deterministic base height of the lunar mare plain and outer basin rims at (x, z)."""
    valley = max(0.0, abs(x) - 26.0) * 0.19
    outer_hills = max(0.0, abs(x) - 38.0) * (
        0.12 * (0.5 + 0.5 * math.sin(z * 0.020 + x * 0.018)) + 0.07 * (0.5 + 0.5 * math.cos(z * 0.037 - x * 0.025))
    )
    undulation = (
        0.95 * math.sin(x * 0.038 + z * 0.024)
        + 0.80 * math.cos(z * 0.031 - x * 0.027)
        + 0.50 * math.sin(x * 0.095 - z * 0.068)
        + 0.30 * math.cos(x * 0.16 + z * 0.11)
    )
    return max(0.0, 0.70 + valley + outer_hills + undulation * 0.62)


def moon_ridge_center_z(x: float, ridge: CraterRidge) -> float:
    """Return the organically curved crater-rim crest Z coordinate at world X."""
    dx = x - ridge.position.x
    arc = ridge.curve_amount * min(2.6, (dx / 68.0) ** 2)
    meander = 7.5 * math.sin(x * 0.026 + ridge.phase) + 4.2 * math.cos(x * 0.056 - ridge.phase * 1.35)
    # Keep x near 0 aligned close to ridge.position.z when curve_amount == 0 (e.g. unit-test ridges)
    meander_scale = 0.18 if abs(ridge.curve_amount) < EPSILON else 1.0
    return ridge.position.z - arc + meander * meander_scale


def moon_ridge_crest_height(x: float, ridge: CraterRidge) -> float:
    """Return the natural undulating crest elevation of a lunar crater rim at world X."""
    dx = x - ridge.position.x
    half_w = max(1.0, ridge.width * 0.5)
    edge_t = abs(dx) / half_w
    if edge_t >= 1.0:
        return 0.0
    edge_fade = 1.0 if edge_t < 0.72 else 0.5 * (1.0 + math.cos(math.pi * (edge_t - 0.72) / 0.28))  # noqa: PLR2004

    # Prominent asymmetric main peak around peak_offset_x plus secondary crags and natural saddles
    main_peak = 0.34 * math.exp(-((dx / 30.0) ** 2))
    side_peak = 0.22 * math.exp(-(((dx + (46.0 if ridge.peak_offset_x >= 0.0 else -46.0)) / 34.0) ** 2))
    undul = (
        0.15 * math.sin(x * 0.048 + ridge.phase)
        + 0.10 * math.cos(x * 0.105 - ridge.phase * 0.85)
        + 0.05 * math.sin(x * 0.19 + ridge.phase * 1.6)
    )
    corridor_floor = 0.84 if abs(x) <= 22.0 else max(0.55, 0.84 - (abs(x) - 22.0) * 0.012)  # noqa: PLR2004
    crest_factor = max(corridor_floor, min(1.20, 0.74 + main_peak + side_peak + undul))
    # Keep the central corridor (|x| < 12) within a navigable cover height while peaks tower to the sides
    if abs(x) < 12.0 and abs(ridge.peak_offset_x) >= 10.0:  # noqa: PLR2004
        center_blend = 1.0 - abs(x) / 12.0
        max_center = 1.04 + 0.16 * (1.0 - center_blend)
        crest_factor = min(crest_factor, max_center)
    return ridge.height * crest_factor * edge_fade


def moon_ridge_elevation(x: float, z: float, ridge: CraterRidge) -> float:
    """Return the terrain elevation contribution of a single natural lunar crater rim at (x, z)."""
    if abs(z - ridge.position.z) > ridge.reach:
        return 0.0

    z_c = moon_ridge_center_z(x, ridge)
    dz = z - z_c
    width_var = 1.0 + 0.22 * math.sin(x * 0.042 - ridge.phase * 1.1) + 0.12 * math.cos(x * 0.095 + ridge.phase * 0.6)
    # Broad natural crater slopes (inner basin slope + wider outer ejecta apron)
    side_scale = 0.46 if dz >= 0.0 else 0.58
    half_d = max(3.0, ridge.depth * side_scale * width_var)
    u = abs(dz) / half_d
    if u >= 1.0:
        return 0.0

    crest_h = moon_ridge_crest_height(x, ridge)
    if crest_h <= EPSILON:
        return 0.0

    # Smooth geological bell slope that blends gently into the mare floor
    slope = (0.5 * (1.0 + math.cos(math.pi * u))) ** 1.45
    mid_band = 1.0 - abs(2.0 * u - 1.0)
    rock_detail = 1.0 + 0.11 * math.sin(x * 0.14 + z * 0.11 + ridge.phase) * mid_band
    return crest_h * slope * rock_detail


def moon_ridges_elevation(x: float, z: float, ridges: Sequence[CraterRidge]) -> float:
    """Return the combined terrain elevation contributed by lunar crater ridges at (x, z)."""
    lift = 0.0
    for ridge in ridges:
        if abs(z - ridge.position.z) <= ridge.reach:
            lift = max(lift, moon_ridge_elevation(x, z, ridge))
    return lift


def moon_terrain_ceiling(x: float, z: float, ridges: Sequence[CraterRidge] = ()) -> float:
    """Return a height that the lunar terrain at (x, z) never exceeds, much faster than its real height."""
    # The slopes at their steepest and all waves of moon_floor_height at their highest
    side = abs(x)
    ceiling = 2.3 + 0.19 * (max(0.0, side - 26.0) + max(0.0, side - 38.0))
    crest = 0.0
    for ridge in ridges:
        if ridge.height > crest and abs(z - ridge.position.z) <= ridge.reach:
            crest = ridge.height
    return ceiling + 1.34 * crest  # The highest crest factor (1.20) with the highest rock detail (1.11)


def moon_terrain_height(x: float, z: float, ridges: Sequence[CraterRidge] = ()) -> float:
    """Return total unified lunar terrain height (base mare plain + crater rim ridges) at (x, z)."""
    base = moon_floor_height(x, z)
    if not ridges:
        return base
    return base + moon_ridges_elevation(x, z, ridges)


def moon_terrain_normal(x: float, z: float, ridges: Sequence[CraterRidge] = (), eps: float = 0.8) -> Vec3:
    """Return unit outward surface normal of the unified lunar terrain at (x, z)."""
    hx = (moon_terrain_height(x + eps, z, ridges) - moon_terrain_height(x - eps, z, ridges)) / (2.0 * eps)
    hz = (moon_terrain_height(x, z + eps, ridges) - moon_terrain_height(x, z - eps, ridges)) / (2.0 * eps)
    return Vec3(-hx, 1.0, -hz).normalize()


def ray_moon_floor_intersect(
    origin: Vec3,
    direction: Vec3,
    *,
    max_distance: float = 2000.0,
    ridges: Sequence[CraterRidge] = (),
) -> RayHit | None:
    """Intersect a ray with the unified lunar terrain surface ``y = moon_terrain_height(x, z, ridges)``."""
    prev_t = 0.0
    prev_diff = origin.y - moon_terrain_height(origin.x, origin.z, ridges)
    if prev_diff <= 0.0:
        return None

    ox, oy, oz = origin
    dx, dy, dz = direction
    bands = [(r.position.z, r.depth * 1.15 + abs(r.curve_amount) * 2.5 + 14.0) for r in ridges]
    t = 0.0
    while t < max_distance:
        probe_z = oz + dz * t
        # Finer raymarch step near crater rim walls so no ridge crest can be skipped
        step = 4.5
        for band_z, reach in bands:
            if abs(probe_z - band_z) <= reach:
                step = 2.0
                break
        next_t = min(max_distance, t + step)
        x = ox + dx * next_t
        y = oy + dy * next_t
        z = oz + dz * next_t
        if y <= moon_terrain_ceiling(x, z, ridges) and y - moon_terrain_height(x, z, ridges) <= 0.0:
            lo = prev_t
            hi = next_t
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                mp = origin + direction * mid
                if mp.y - moon_terrain_height(mp.x, mp.z, ridges) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            hit_pt = origin + direction * hi
            normal = moon_terrain_normal(hit_pt.x, hit_pt.z, ridges, eps=0.6)
            is_ridge_wall = (
                bool(ridges) and moon_ridges_elevation(hit_pt.x, hit_pt.z, ridges) >= MOON_RIDGE_WALL_THRESHOLD
            )
            return RayHit(point=hit_pt, normal=normal, distance=hi, is_obstacle=is_ridge_wall)
        prev_t = next_t
        t = next_t
    return None


def raycast_moon_terrain(
    origin: Vec3,
    direction: Vec3,
    ridges: Sequence[CraterRidge],
    *,
    max_distance: float = 2000.0,
) -> RayHit | None:
    """Return the nearest intersection of a ray with the unified lunar terrain (rim ridges + ground)."""
    return ray_moon_floor_intersect(origin, direction, max_distance=max_distance, ridges=ridges)


@dataclass(frozen=True, slots=True)
class CraterRidge:
    """Natural lunar crater rim wall embedded in the continuous terrain heightmap."""

    ridge_id: int
    s: float
    position: Vec3  # Ridge peak center (x = peak_offset_x, y=0, z)
    width: float
    depth: float
    height: float
    peak_offset_x: float = 0.0
    phase: float = 0.0
    curve_amount: float = 16.0
    reach: float = field(init=False)  # How far from its middle along Z it can raise the terrain

    def __post_init__(self) -> None:
        object.__setattr__(self, "reach", self.depth * 1.15 + abs(self.curve_amount) * 2.7 + 16.0)

    @property
    def aabb_center(self) -> Vec3:
        return Vec3(self.position.x, self.position.y + self.height * 0.5, self.position.z)

    @property
    def half_extents(self) -> Vec3:
        # Broad bounding half-extents for compatibility
        return Vec3(self.width * 0.5, self.height * 0.5, self.depth * 0.5)


def build_moon_crater_ridges(rail: RailPath, rng: random.Random) -> list[CraterRidge]:
    """Place Wave 1 (3 ridges) + quiet mare pause + Wave 2 (5 ridges) along the lunar terrain."""
    specs: tuple[tuple[float, float, float, float], ...] = (
        # (s_pos, width, depth, height) — ~165m intra-wave spacing, 255m quiet pause before Wave 2
        # Wave 1 (tower silent)
        (155.0, 380.0, 58.0, 10.6),
        (320.0, 380.0, 60.0, 11.0),
        (485.0, 380.0, 62.0, 11.2),
        # Wave 2 (laser tower active)
        (740.0, 380.0, 58.0, 10.8),
        (905.0, 380.0, 62.0, 11.2),
        (1070.0, 380.0, 64.0, 11.6),
        (1235.0, 380.0, 64.0, 11.4),
        (1400.0, 380.0, 68.0, 12.0),
    )
    sign = 1.0 if rng.random() < 0.5 else -1.0  # noqa: PLR2004
    ridges: list[CraterRidge] = []
    for rid, (s_pos, width, depth, height) in enumerate(specs, start=1):
        # Alternate sides with random magnitude so consecutive crater rims naturally shift left and right
        peak_x = sign * rng.uniform(14.0, 42.0)
        sign = -sign
        phase = rng.uniform(0.0, math.tau)
        curve_amount = rng.uniform(16.0, 26.0)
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
                phase=phase,
                curve_amount=curve_amount,
            )
        )
    return ridges


MoonPlantKind = Literal["refinery", "collector"]


@dataclass(frozen=True, slots=True)
class MoonPlant:
    """Unarmed small industrial plant resting on the lunar valley floor between crater ridges."""

    plant_id: int
    s: float
    position: Vec3
    normal: Vec3
    yaw: float
    scale: float
    kind: MoonPlantKind


def build_moon_plants(
    rail: RailPath,
    ridges: Sequence[CraterRidge],
    rng: random.Random,
) -> list[MoonPlant]:
    """Place small unarmed mechanical plants on the lunar valley floors between crater rim ridges."""
    if not ridges:
        return []

    sorted_ridges = sorted(ridges, key=lambda r: r.s)
    # Build (s_min, s_max, count) spans strictly inside each valley basin between crater walls
    valley_spans: list[tuple[float, float, int]] = []
    if sorted_ridges[0].s > 110.0:  # noqa: PLR2004
        valley_spans.append((78.0, sorted_ridges[0].s - 46.0, 2))
    for i in range(len(sorted_ridges) - 1):
        r0 = sorted_ridges[i]
        r1 = sorted_ridges[i + 1]
        # Skip the wide quiet inter-wave mare pause so it stays clean and atmospheric
        if r1.s - r0.s > 240.0:  # noqa: PLR2004
            continue
        lo = r0.s + r0.depth * 0.65 + 14.0
        hi = r1.s - r1.depth * 0.65 - 14.0
        if hi > lo + 10.0:
            valley_spans.append((lo, hi, 3))
    last = sorted_ridges[-1]
    tail_lo = last.s + last.depth * 0.65 + 16.0
    tail_hi = min(rail.total_length - 28.0, last.s + 110.0)
    if tail_hi > tail_lo + 10.0:
        valley_spans.append((tail_lo, tail_hi, 2))

    kinds: tuple[MoonPlantKind, ...] = ("refinery", "collector")
    plants: list[MoonPlant] = []
    plant_id = 1
    for valley_idx, (s_lo, s_hi, count) in enumerate(valley_spans):
        s_mid = 0.5 * (s_lo + s_hi)
        for slot in range(count):
            frac = 0.5 if count == 1 else (slot + 0.5) / count
            s_pos = s_lo + (s_hi - s_lo) * frac + rng.uniform(-5.0, 5.0)
            s_pos = max(s_lo, min(s_hi, s_pos))
            # Distribute across left, center-offset, and right sides of the valley floor
            lane_sign = -1.0 if (valley_idx + slot) % 2 == 0 else 1.0
            u_off = lane_sign * rng.uniform(5.5, 21.0) if slot != 1 else rng.uniform(-7.0, 7.0)
            if s_hi < sorted_ridges[0].s:
                # Keep both plants and their patrols outside the ruins. Preserve the random sequence for later valleys.
                u_off = lane_sign * 37.0
            frame = rail.sample(s_pos)
            world_x = frame.position.x + u_off
            world_z = frame.position.z

            # Ensure the plant sits cleanly on the valley floor rather than on a ridge slope
            if moon_ridges_elevation(world_x, world_z, sorted_ridges) >= 0.8:  # noqa: PLR2004
                mid_frame = rail.sample(s_mid)
                s_pos = s_mid
                world_x = mid_frame.position.x + u_off
                world_z = mid_frame.position.z

            ground_y = moon_terrain_height(world_x, world_z, sorted_ridges)
            ground_n = moon_terrain_normal(world_x, world_z, sorted_ridges)
            plants.append(
                MoonPlant(
                    plant_id=plant_id,
                    s=s_pos,
                    position=Vec3(world_x, ground_y, world_z),
                    normal=ground_n,
                    yaw=rng.uniform(0.0, math.tau),
                    scale=rng.uniform(0.85, 1.18),
                    kind=kinds[(plant_id + valley_idx) % len(kinds)],
                )
            )
            plant_id += 1
    return plants


# Flat cuts (direction, distance from the center) that give the rock its broad faces
_ROCK_CUTS: tuple[tuple[Vec3, float], ...] = (
    (Vec3(0.75, 0.55, 0.35), 0.74),
    (Vec3(-0.60, 0.70, 0.40), 0.86),
    (Vec3(-0.80, -0.35, 0.45), 0.72),
    (Vec3(0.35, -0.80, 0.50), 0.82),
    (Vec3(0.55, -0.20, -0.80), 0.76),
    (Vec3(-0.45, 0.30, -0.85), 0.80),
)
# Hollows (direction, depth): each pushes in the nearest corner, whose neighbors stay as the rim
_ROCK_HOLLOWS: tuple[tuple[Vec3, float], ...] = (
    (Vec3(0.10, 0.25, 1.0), 0.20),
    (Vec3(0.95, -0.30, 0.10), 0.17),
    (Vec3(-0.10, 1.0, -0.30), 0.18),
    (Vec3(-1.0, 0.10, -0.15), 0.16),
    (Vec3(0.05, -0.75, -0.65), 0.18),
)


def build_broken_sphere(subdivisions: int, shift: float) -> tuple[list[Vec3], list[tuple[int, int, int]]]:
    """Return corners and outward faces of a unit sphere cut into irregular triangles.

    It starts from an icosahedron, splits each face into four per subdivision, and then shifts the corners sideways so
    that the facets differ in size like those of broken rock.
    """
    g = (1.0 + math.sqrt(5.0)) / 2.0
    corners = [
        Vec3(*p).normalize()
        for p in (
            *((-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g)),
            *((0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)),
        )
    ]
    faces: list[tuple[int, int, int]] = [
        *((0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2)),
        *((10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5)),
        *((2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)),
    ]
    middles: dict[tuple[int, int], int] = {}

    def middle(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key not in middles:
            middles[key] = len(corners)
            corners.append((corners[i] + corners[j]).normalize())
        return middles[key]

    for _ in range(subdivisions):
        split: list[tuple[int, int, int]] = []
        for i, j, k in faces:
            ij, jk, ki = middle(i, j), middle(j, k), middle(k, i)
            split += [(i, ij, ki), (j, jk, ij), (k, ki, jk), (ij, jk, ki)]
        faces = split
    shifted = [
        (d + Vec3(math.sin(i * 12.9), math.sin(i * 78.2 + 1.0), math.sin(i * 39.3 + 2.0)) * shift).normalize()
        for i, d in enumerate(corners)
    ]
    return shifted, faces


def _build_rock_shape() -> tuple[tuple[Vec3, ...], tuple[tuple[int, int, int], ...]]:
    """Return corners and outward faces of a lumpy rock that stays within about the unit sphere."""
    corners, faces = build_broken_sphere(1, 0.15)
    lengths: list[float] = []
    for d in corners:
        length = 0.96 + 0.09 * math.sin(3.1 * d.x + 2.3 * d.y + 0.6) + 0.05 * math.cos(5.3 * d.z - 3.1 * d.y)
        for direction, distance in _ROCK_CUTS:
            facing = d.dot(direction.normalize())
            if facing > EPSILON:
                length = min(length, distance / facing)
        lengths.append(length)
    for direction, depth in _ROCK_HOLLOWS:
        unit = direction.normalize()
        lengths[max(range(len(corners)), key=lambda i, unit=unit: corners[i].dot(unit))] -= depth  # type: ignore[misc]
    return tuple(d * length for d, length in zip(corners, lengths, strict=True)), tuple(faces)


ROCK_VERTICES, ROCK_FACES = _build_rock_shape()


def _smooth_min(a: float, b: float, k: float) -> float:
    """Return a smooth minimum so broad flat cuts meet with worn natural ridges."""
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * k * 0.25


def build_detailed_rock_shape(subdivisions: int = 3) -> tuple[tuple[Vec3, ...], tuple[tuple[int, int, int], ...]]:
    """Return a finely subdivided lumpy rock matching ROCK_VERTICES's overall silhouette."""
    shift = 0.045 if subdivisions >= 3 else 0.08  # noqa: PLR2004
    corners, faces = build_broken_sphere(subdivisions, shift)
    cuts = [(direction.normalize(), distance) for direction, distance in _ROCK_CUTS]
    hollows = [(direction.normalize(), depth) for direction, depth in _ROCK_HOLLOWS]
    points: list[Vec3] = []
    for d in corners:
        length = 0.96 + 0.09 * math.sin(3.1 * d.x + 2.3 * d.y + 0.6) + 0.05 * math.cos(5.3 * d.z - 3.1 * d.y)
        length += 0.022 * math.sin(11.3 * d.x - 7.1 * d.z) * math.cos(9.7 * d.y + 4.3 * d.x)
        for unit, distance in cuts:
            facing = d.dot(unit)
            if facing > EPSILON:
                length = _smooth_min(length, distance / facing, 0.14)
        for unit, depth in hollows:
            t = math.acos(max(-1.0, min(1.0, d.dot(unit)))) / 0.44
            if t < 1.0:
                length -= depth * 0.85 * (1.0 - t * t)
            length += 0.16 * depth * max(0.0, 1.0 - abs(t - 1.0) / 0.35)
        points.append(d * length)
    return tuple(points), tuple(faces)


# One direction per octant: crabs perch on the facets that these point at
_ROCK_PERCH_DIRECTIONS: tuple[Vec3, ...] = (
    Vec3(1.0, 1.0, 1.0),
    Vec3(1.0, 1.0, -1.0),
    Vec3(-1.0, 1.0, -1.0),
    Vec3(-1.0, 1.0, 1.0),
    Vec3(1.0, -1.0, 1.0),
    Vec3(1.0, -1.0, -1.0),
    Vec3(-1.0, -1.0, -1.0),
    Vec3(-1.0, -1.0, 1.0),
)


def _facet_toward(direction: Vec3) -> tuple[int, int, int]:
    def alignment(face: tuple[int, int, int]) -> float:
        i, j, k = face
        return (ROCK_VERTICES[i] + ROCK_VERTICES[j] + ROCK_VERTICES[k]).normalize().dot(direction)

    return max(ROCK_FACES, key=alignment)


ROCK_PERCHES: tuple[tuple[int, int, int], ...] = tuple(_facet_toward(d) for d in _ROCK_PERCH_DIRECTIONS)


def _facet_center(face: RockFace) -> Vec3:
    a, b, c = (ROCK_VERTICES[i] for i in face)
    return (a + b + c) * (1.0 / 3.0)


# Facets for the gravity stakes, out of reach of the crabs on the perches
STAKE_PERCH_CLEARANCE = 0.4  # On a rock of radius 1
STAKE_FACES: tuple[RockFace, ...] = tuple(
    face
    for face in ROCK_FACES
    if all((_facet_center(face) - _facet_center(p)).length() > STAKE_PERCH_CLEARANCE for p in ROCK_PERCHES)
)


def choose_stake_face(rng: random.Random) -> RockFace:
    """Return a random facet of a rock for its gravity stake."""
    return rng.choice(STAKE_FACES)


def rotate_euler_xy(vec: Vec3, rot_x: float, rot_y: float) -> Vec3:
    """Apply Mat4.from_rotation(rot_y, Y) @ Mat4.from_rotation(rot_x, X) to vec."""
    cx, sx = math.cos(rot_x), math.sin(rot_x)
    y1 = vec.y * cx - vec.z * sx
    z1 = vec.y * sx + vec.z * cx
    cy, sy = math.cos(rot_y), math.sin(rot_y)
    return Vec3(vec.x * cy + z1 * sy, y1, -vec.x * sy + z1 * cy)


def _closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    normal = (b - a).cross(c - a)
    if all((v - u).cross(p - u).dot(normal) >= 0.0 for u, v in ((a, b), (b, c), (c, a))):
        return p - normal * ((p - a).dot(normal) / normal.dot(normal))
    on_edges = []
    for u, v in ((a, b), (b, c), (c, a)):
        edge = v - u
        on_edges.append(u + edge * max(0.0, min(1.0, (p - u).dot(edge) / edge.dot(edge))))
    return min(on_edges, key=lambda q: (p - q).length())


def rock_surface_distance(point: Vec3, rock_pos: Vec3, rot_x: float, rot_y: float, scale: Vec3) -> float:
    """Return the distance from a point to the drawn surface of a spinning rock, negative inside the rock."""
    rel = point - rock_pos
    cy, sy = math.cos(rot_y), math.sin(rot_y)
    x, z = rel.x * cy - rel.z * sy, rel.x * sy + rel.z * cy
    cx, sx = math.cos(rot_x), math.sin(rot_x)
    local = Vec3(x, rel.y * cx + z * sx, -rel.y * sx + z * cx)

    corners = [Vec3(v.x * scale.x, v.y * scale.y, v.z * scale.z) for v in ROCK_VERTICES]
    nearest = math.inf
    inside = False
    for i, j, k in ROCK_FACES:
        a, b, c = corners[i], corners[j], corners[k]
        nearest = min(nearest, (local - _closest_point_on_triangle(local, a, b, c)).length())
        # The rock is star-shaped: only the facet that the point lies under or over tells inside from outside
        if all(u.cross(v).dot(local) >= 0.0 for u, v in ((a, b), (b, c), (c, a))):
            inside = inside or (local - a).dot((b - a).cross(c - a)) < 0.0
    return -nearest if inside else nearest


def compute_rock_surface_pose(
    meteor_pos: Vec3,
    rot_x: float,
    rot_y: float,
    scale: Vec3,
    perch_index: int,
) -> tuple[Vec3, Vec3, Vec3]:
    """Return (world_pos, outward_normal, face_tangent) at the centroid of a perch facet of a spinning rock."""
    return compute_rock_face_pose(meteor_pos, rot_x, rot_y, scale, ROCK_PERCHES[perch_index % len(ROCK_PERCHES)])


def compute_rock_face_pose(
    rock_pos: Vec3, rot_x: float, rot_y: float, scale: Vec3, face: RockFace
) -> tuple[Vec3, Vec3, Vec3]:
    """Return (world_pos, outward_normal, face_tangent) at the centroid of a facet of a spinning rock."""
    i0, i1, i2 = face
    v0 = ROCK_VERTICES[i0]
    v1 = ROCK_VERTICES[i1]
    v2 = ROCK_VERTICES[i2]
    s0 = Vec3(v0.x * scale.x, v0.y * scale.y, v0.z * scale.z)
    s1 = Vec3(v1.x * scale.x, v1.y * scale.y, v1.z * scale.z)
    s2 = Vec3(v2.x * scale.x, v2.y * scale.y, v2.z * scale.z)
    local_pos = (s0 + s1 + s2) * (1.0 / 3.0)
    local_normal = compute_face_normal(s0, s1, s2)
    local_tangent = (s1 - s0).normalize()

    world_pos = rock_pos + rotate_euler_xy(local_pos, rot_x, rot_y)
    world_normal = rotate_euler_xy(local_normal, rot_x, rot_y).normalize()
    world_tangent = rotate_euler_xy(local_tangent, rot_x, rot_y).normalize()
    return (world_pos, world_normal, world_tangent)
