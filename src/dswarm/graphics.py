# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyglet.graphics.shader import Shader, ShaderProgram
from pyglet.math import Mat4, Vec3

from dswarm.geometry import (
    CRATER_WALL_BASE_Z_RATIO,
    CRATER_WALL_PROFILE,
    CRATER_WALL_TOP_Z_RATIO,
    ROCK_FACES,
    ROCK_VERTICES,
    WARSHIP_FACETS,
    WARSHIP_PLATES,
    build_broken_sphere,
    compute_face_normal,
    moon_ridges_elevation,
    moon_terrain_height,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dswarm.geometry import CraterRidge, PlanetSurface

# --- Shaders (OpenGL 3.3 Core, WindowBlock UBO) ---

LIT_FOG_VERTEX_SHADER = """#version 330 core
in vec3 position;
in vec3 normal;
in vec4 color;

out vec3 v_normal;
out vec4 v_color;
out float v_view_dist;
out float v_plane_dist;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

uniform mat4 model;
uniform vec3 plane_origin;
uniform vec3 plane_normal;

void main()
{
    vec4 world_pos = model * vec4(position, 1.0);
    vec4 view_pos = window.view * world_pos;
    gl_Position = window.projection * view_pos;

    mat3 normal_matrix = transpose(inverse(mat3(model)));
    v_normal = normalize(normal_matrix * normal);
    v_color = color;
    v_view_dist = length(view_pos.xyz);
    v_plane_dist = dot(world_pos.xyz - plane_origin, plane_normal);
}
"""

LIT_FOG_FRAGMENT_SHADER = """#version 330 core
in vec3 v_normal;
in vec4 v_color;
in float v_view_dist;
in float v_plane_dist;

out vec4 frag_color;

uniform vec3 light_dir;
uniform vec4 tint_color;
uniform vec3 fog_color;
uniform float fog_near;
uniform float fog_far;
uniform float fog_max;
uniform float fog_enabled;
uniform float clip_mode;   // 0 = full, +1 = far side only (opaque), -1 = near side only (translucent)
uniform float near_alpha;

void main()
{
    if (clip_mode > 0.5 && v_plane_dist < 0.0) {
        discard;
    }
    if (clip_mode < -0.5 && v_plane_dist >= 0.0) {
        discard;
    }

    vec3 n = normalize(v_normal);
    vec3 l = normalize(light_dir);
    float diffuse = max(dot(n, l), 0.0);
    float back_fill = max(dot(n, -l), 0.0) * 0.14;
    float ambient = 0.24;
    float lighting = min(ambient + diffuse * 0.76 + back_fill, 1.0);

    vec3 base_rgb = v_color.rgb * tint_color.rgb * lighting;
    float alpha = v_color.a * tint_color.a;

    if (clip_mode > 0.5) {
        // Subtle glowing seam right where a meteor slices through the player's plane
        float seam = 1.0 - smoothstep(0.0, 0.38, v_plane_dist);
        base_rgb = mix(base_rgb, vec3(1.0, 0.58, 0.22), seam * 0.65);
    } else if (clip_mode < -0.5) {
        // Cool slightly desaturated translucent look for parts closer to the camera than the player
        base_rgb = mix(base_rgb, vec3(0.45, 0.62, 0.80), 0.25);
        alpha *= near_alpha;
    }

    float fog_factor = clamp((v_view_dist - fog_near) / max(fog_far - fog_near, 0.001), 0.0, 1.0);
    fog_factor = min(fog_factor * fog_factor, fog_max) * fog_enabled;

    vec3 final_rgb = mix(base_rgb, fog_color, fog_factor);
    frag_color = vec4(final_rgb, alpha);
}
"""

UNLIT_FOG_VERTEX_SHADER = """#version 330 core
in vec3 position;
in vec4 color;

out vec4 v_color;
out float v_view_dist;
out float v_plane_dist;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

uniform mat4 model;
uniform vec3 plane_origin;
uniform vec3 plane_normal;

void main()
{
    vec4 world_pos = model * vec4(position, 1.0);
    vec4 view_pos = window.view * world_pos;
    gl_Position = window.projection * view_pos;
    v_color = color;
    v_view_dist = length(view_pos.xyz);
    v_plane_dist = dot(world_pos.xyz - plane_origin, plane_normal);
}
"""

UNLIT_FOG_FRAGMENT_SHADER = """#version 330 core
in vec4 v_color;
in float v_view_dist;
in float v_plane_dist;

out vec4 frag_color;

uniform vec4 tint_color;
uniform vec3 fog_color;
uniform float fog_near;
uniform float fog_far;
uniform float fog_max;
uniform float fog_enabled;
uniform float clip_mode;
uniform float near_alpha;

void main()
{
    if (clip_mode > 0.5 && v_plane_dist < 0.0) {
        discard;
    }
    if (clip_mode < -0.5 && v_plane_dist >= 0.0) {
        discard;
    }

    vec3 base_rgb = v_color.rgb * tint_color.rgb;
    float alpha = v_color.a * tint_color.a;
    if (clip_mode < -0.5) {
        alpha *= near_alpha;
    }

    float fog_factor = clamp((v_view_dist - fog_near) / max(fog_far - fog_near, 0.001), 0.0, 1.0);
    fog_factor = min(fog_factor * fog_factor, fog_max) * fog_enabled;

    vec3 final_rgb = mix(base_rgb, fog_color, fog_factor);
    frag_color = vec4(final_rgb, alpha);
}
"""


SOLID_VERTEX_SHADER = """#version 330 core
in vec3 position;
in vec3 normal;
in vec3 color;
in vec4 surface;  // Metallic, roughness, glow, openness

out vec3 v_world_pos;
out vec3 v_normal;
out vec3 v_color;
out vec4 v_surface;
out float v_view_dist;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

uniform mat4 model;  // Rotation and translation only

void main()
{
    vec4 world_pos = model * vec4(position, 1.0);
    vec4 view_pos = window.view * world_pos;
    gl_Position = window.projection * view_pos;
    v_world_pos = world_pos.xyz;
    v_normal = mat3(model) * normal;
    v_color = color;
    v_surface = surface;
    v_view_dist = length(view_pos.xyz);
}
"""

SOLID_FRAGMENT_SHADER = """#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec3 v_color;
in vec4 v_surface;
in float v_view_dist;

out vec4 frag_color;

uniform vec3 camera_pos;
uniform vec3 light_dir;
uniform float flash;  // 0 = normal, 1 = white-hot (blinking after a hit)
uniform float ghost;  // 0 = solid, 1 = see-through with brighter rims
uniform vec3 fog_color;
uniform float fog_near;
uniform float fog_far;
uniform float fog_max;
uniform float fog_enabled;

const float PI = 3.14159265;

// Light from a direction, reflected diffusely and as a highlight (GGX)
vec3 shade(vec3 n, vec3 v, vec3 l, vec3 radiance, vec3 base, vec3 f0, float metallic, float roughness)
{
    float n_l = max(dot(n, l), 0.0);
    if (n_l <= 0.0) {
        return vec3(0.0);
    }
    vec3 h = normalize(v + l);
    float n_v = max(dot(n, v), 0.05);
    float n_h = max(dot(n, h), 0.0);
    float a2 = pow(roughness, 4.0);
    float d = n_h * n_h * (a2 - 1.0) + 1.0;
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(h, v), 0.0, 1.0), 5.0);
    float visible = 1.0 / ((n_v * (1.0 - k) + k) * (n_l * (1.0 - k) + k) * 4.0);
    vec3 highlight = fresnel * (a2 / (PI * d * d)) * visible;
    vec3 diffuse = (1.0 - fresnel) * (1.0 - metallic) * base / PI;
    return (diffuse + highlight) * radiance * n_l;
}

// Stand-in for a reflected scene: dark below, a bright band at the horizon, and blue above
vec3 surroundings(vec3 dir, float roughness)
{
    float blur = mix(0.12, 0.7, roughness);
    vec3 result = mix(vec3(0.03, 0.035, 0.05), vec3(0.20, 0.27, 0.40), smoothstep(-blur, blur, dir.y));
    float band = exp(-(dir.y - 0.12) * (dir.y - 0.12) / (blur * blur));
    return result + vec3(0.42, 0.44, 0.48) * band * (1.0 - 0.6 * roughness);
}

void main()
{
    vec3 n = normalize(v_normal);
    vec3 v = normalize(camera_pos - v_world_pos);
    vec3 sun = normalize(light_dir);
    float metallic = v_surface.x;
    float roughness = max(v_surface.y, 0.12);
    float openness = v_surface.w;
    vec3 f0 = mix(vec3(0.04), v_color, metallic);

    vec3 lit = shade(n, v, sun, vec3(3.6, 3.35, 3.0), v_color, f0, metallic, roughness) * mix(0.35, 1.0, openness);
    // Cool light from the far side, and a weak one from the camera so that the ship never turns into a black shape
    lit += shade(n, v, normalize(vec3(-sun.x, -0.25, -sun.z)), vec3(0.45, 0.62, 0.95), v_color, f0, metallic, roughness)
        * openness;
    lit += shade(n, v, v, vec3(0.55), v_color, f0, metallic, max(roughness, 0.5)) * openness;

    vec3 sky = mix(vec3(0.10, 0.11, 0.14), vec3(0.24, 0.29, 0.38), n.y * 0.5 + 0.5);
    vec3 fresnel = f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 5.0);
    lit += (v_color * (1.0 - metallic) * sky + fresnel * surroundings(reflect(-v, n), roughness)) * openness * openness;
    lit += v_color * v_surface.z;

    // Compress bright values, then encode for the display. The exposure keeps the markings saturated
    lit *= 0.6;
    lit = clamp(lit * (2.51 * lit + 0.03) / (lit * (2.43 * lit + 0.59) + 0.14), 0.0, 1.0);
    vec3 shown = pow(lit, vec3(1.0 / 2.2));
    shown = mix(shown, vec3(1.0, 0.93, 0.85), flash);

    float rim = pow(1.0 - min(abs(dot(n, v)), 1.0), 2.0);
    shown = mix(shown, vec3(0.62, 0.88, 1.0), ghost * 0.7);
    // Fade the gaps between the armour plates out, which would only clutter the see-through shape
    float alpha = mix(1.0, (0.14 + 0.22 * rim) * openness, ghost);

    float fog_factor = clamp((v_view_dist - fog_near) / max(fog_far - fog_near, 0.001), 0.0, 1.0);
    fog_factor = min(fog_factor * fog_factor, fog_max) * fog_enabled;
    frag_color = vec4(mix(shown, fog_color, fog_factor), alpha);
}
"""


@dataclass(frozen=True, slots=True)
class FlatMeshData:
    """CPU-side flat-shaded triangle mesh plus optional crisp edge line segments."""

    positions: tuple[float, ...]
    normals: tuple[float, ...]
    colors: tuple[float, ...]
    edge_positions: tuple[float, ...]
    edge_colors: tuple[float, ...]

    @property
    def vertex_count(self) -> int:
        return len(self.positions) // 3

    @property
    def edge_vertex_count(self) -> int:
        return len(self.edge_positions) // 3


@dataclass(frozen=True, slots=True)
class LineMeshData:
    """CPU-side line/point mesh buffers."""

    positions: tuple[float, ...]
    colors: tuple[float, ...]

    @property
    def vertex_count(self) -> int:
        return len(self.positions) // 3


def create_lit_fog_program() -> ShaderProgram:
    """Compile and link the flat-shaded + distance-fog 3D shader program."""
    return ShaderProgram(
        Shader(LIT_FOG_VERTEX_SHADER, "vertex"),
        Shader(LIT_FOG_FRAGMENT_SHADER, "fragment"),
    )


def create_unlit_fog_program() -> ShaderProgram:
    """Compile and link the unlit (edges / shadows / projectiles / stars) shader program."""
    return ShaderProgram(
        Shader(UNLIT_FOG_VERTEX_SHADER, "vertex"),
        Shader(UNLIT_FOG_FRAGMENT_SHADER, "fragment"),
    )


def create_solid_program() -> ShaderProgram:
    """Compile and link the shader program of the solid models with metallic surfaces and glowing parts."""
    return ShaderProgram(
        Shader(SOLID_VERTEX_SHADER, "vertex"),
        Shader(SOLID_FRAGMENT_SHADER, "fragment"),
    )


def build_basis_matrix(
    position: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    scale: Vec3 | None = None,
) -> Mat4:
    """Build a right-handed column-major Mat4 where -Z maps to forward."""
    sx, sy, sz = (scale.x, scale.y, scale.z) if scale is not None else (1.0, 1.0, 1.0)
    back = forward * -1.0
    return Mat4(
        right.x * sx,
        right.y * sx,
        right.z * sx,
        0.0,
        up.x * sy,
        up.y * sy,
        up.z * sy,
        0.0,
        back.x * sz,
        back.y * sz,
        back.z * sz,
        0.0,
        position.x,
        position.y,
        position.z,
        1.0,
    )


def build_surface_matrix(position: Vec3, normal: Vec3, scale: float = 1.0) -> Mat4:
    """Build a transform matrix aligned to a terrain surface normal (local +Y = normal)."""
    n = normal.normalize() if normal.length() > 1e-6 else Vec3(0.0, 1.0, 0.0)  # noqa: PLR2004
    ref = Vec3(0.0, 0.0, -1.0) if abs(n.z) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
    right = ref.cross(n).normalize()
    forward = n.cross(right).normalize()
    return build_basis_matrix(position, right, n, forward, Vec3(scale, scale, scale))


def _pack_flat_triangles(
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]],
    edge_color: tuple[float, float, float, float],
) -> FlatMeshData:
    positions: list[float] = []
    normals: list[float] = []
    colors: list[float] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    seen_edges: set[tuple[tuple[float, float, float], tuple[float, float, float]]] = set()

    for a, b, c, color in triangles:
        normal = compute_face_normal(a, b, c)
        for v in (a, b, c):
            positions.extend((v.x, v.y, v.z))
            normals.extend((normal.x, normal.y, normal.z))
            colors.extend(color)

        for p, q in ((a, b), (b, c), (c, a)):
            kp = (round(p.x, 4), round(p.y, 4), round(p.z, 4))
            kq = (round(q.x, 4), round(q.y, 4), round(q.z, 4))
            key_pair = (kp, kq) if kp <= kq else (kq, kp)
            if key_pair not in seen_edges:
                seen_edges.add(key_pair)
                edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
                edge_colors.extend(edge_color * 2)

    return FlatMeshData(
        positions=tuple(positions),
        normals=tuple(normals),
        colors=tuple(colors),
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_planet_mesh(planet: PlanetSurface) -> FlatMeshData:
    """Convert a PlanetSurface into flat-shaded triangles and edge-highlight lines."""
    positions: list[float] = []
    normals: list[float] = []
    colors: list[float] = []

    for tri in planet.triangles:
        for v in (tri.a, tri.b, tri.c):
            positions.extend((v.x, v.y, v.z))
            normals.extend((tri.normal.x, tri.normal.y, tri.normal.z))
            colors.extend(tri.color)

    edge_color = (0.45, 0.68, 0.92, 1.0)
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    for p, q in planet.edge_segments:
        edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
        edge_colors.extend(edge_color * 2)

    return FlatMeshData(
        positions=tuple(positions),
        normals=tuple(normals),
        colors=tuple(colors),
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_box_mesh() -> FlatMeshData:
    """Build a unit flat-shaded box ([-0.5, 0.5]^3) with clean 12-edge perimeter wireframe."""
    h = 0.5
    v000 = Vec3(-h, -h, -h)
    v100 = Vec3(h, -h, -h)
    v110 = Vec3(h, h, -h)
    v010 = Vec3(-h, h, -h)
    v001 = Vec3(-h, -h, h)
    v101 = Vec3(h, -h, h)
    v111 = Vec3(h, h, h)
    v011 = Vec3(-h, h, h)

    top_c = (0.96, 0.98, 1.0, 1.0)
    side_c = (0.82, 0.86, 0.92, 1.0)
    bot_c = (0.62, 0.66, 0.72, 1.0)

    triangles = [
        # +Y top
        (v011, v111, v110, top_c),
        (v011, v110, v010, top_c),
        # -Y bottom
        (v000, v100, v101, bot_c),
        (v000, v101, v001, bot_c),
        # +Z front
        (v001, v101, v111, side_c),
        (v001, v111, v011, side_c),
        # -Z back
        (v100, v000, v010, side_c),
        (v100, v010, v110, side_c),
        # +X right
        (v101, v100, v110, side_c),
        (v101, v110, v111, side_c),
        # -X left
        (v000, v001, v011, side_c),
        (v000, v011, v010, side_c),
    ]
    packed = _pack_flat_triangles(triangles, edge_color=(0.68, 0.86, 1.0, 1.0))

    # Replace triangulated edges with only the 12 clean cube perimeter edges
    perimeter = (
        (v000, v100),
        (v100, v110),
        (v110, v010),
        (v010, v000),
        (v001, v101),
        (v101, v111),
        (v111, v011),
        (v011, v001),
        (v000, v001),
        (v100, v101),
        (v110, v111),
        (v010, v011),
    )
    edge_col = (0.68, 0.86, 1.0, 1.0)
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    for p, q in perimeter:
        edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
        edge_colors.extend(edge_col * 2)

    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_mesh_voxels(mesh: FlatMeshData, size: float) -> list[tuple[Vec3, tuple[float, float, float, float]]]:
    """Return (center, color) of the voxels covering the surface of a mesh."""
    voxels: dict[tuple[int, int, int], tuple[float, float, float, float]] = {}
    steps = 14
    for tri in range(mesh.vertex_count // 3):
        a, b, c = (Vec3(*mesh.positions[(tri * 3 + k) * 3 : (tri * 3 + k) * 3 + 3]) for k in range(3))
        r, g, bl, alpha = mesh.colors[tri * 12 : tri * 12 + 4]
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                p = a + (b - a) * (i / steps) + (c - a) * (j / steps)
                voxels.setdefault((round(p.x / size), round(p.y / size), round(p.z / size)), (r, g, bl, alpha))
    return [(Vec3(x * size, y * size, z * size), color) for (x, y, z), color in voxels.items()]


def _pack_rock_triangles(
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]],
) -> FlatMeshData:
    """Pack rock facets with the guide lines of the pilot's display, in the tones of the lunar surface.

    Lines over sharp ridges and hollows are bright and those over nearly flat ground dim, so that they show the shape.
    """
    packed = _pack_flat_triangles(triangles, edge_color=(0.0, 0.0, 0.0, 1.0))
    normals: dict[frozenset[tuple[float, float, float]], list[Vec3]] = {}

    def key(p: Sequence[float]) -> tuple[float, float, float]:
        return (round(p[0], 4), round(p[1], 4), round(p[2], 4))

    for a, b, c, _color in triangles:
        normal = compute_face_normal(a, b, c)
        for p, q in ((a, b), (b, c), (c, a)):
            normals.setdefault(frozenset((key(p), key(q))), []).append(normal)

    edge_colors: list[float] = []
    points = packed.edge_positions
    for i in range(0, len(points), 6):
        sides = normals[frozenset((key(points[i : i + 3]), key(points[i + 3 : i + 6])))]
        t = min(1.0, (1.0 - sides[0].dot(sides[-1])) / 0.35)
        edge_colors.extend((0.34 + 0.36 * t, 0.38 + 0.38 * t, 0.45 + 0.40 * t, 1.0) * 2)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=packed.edge_positions,
        edge_colors=tuple(edge_colors),
    )


def build_rock_mesh() -> FlatMeshData:
    """Build a lumpy asteroid of flat facets, darker in its hollows."""
    triangles = []
    for idx, (i0, i1, i2) in enumerate(ROCK_FACES):
        a, b, c = ROCK_VERTICES[i0], ROCK_VERTICES[i1], ROCK_VERTICES[i2]
        depth = min(a.length(), b.length(), c.length())
        shade = (0.62 + 0.30 * max(0.0, min(1.0, (depth - 0.62) / 0.30))) * (0.94 + 0.03 * ((idx * 7 + 3) % 5))
        triangles.append((a, b, c, (shade, shade * 0.96, shade * 0.92, 1.0)))
    return _pack_rock_triangles(triangles)


def build_pillar_mesh() -> FlatMeshData:
    """Build a low-poly 6-sided structural column centered at origin."""
    sides = 6
    half_h = 0.5
    top_ring: list[Vec3] = []
    bot_ring: list[Vec3] = []
    for i in range(sides):
        angle = (2.0 * math.pi * i) / sides
        x = math.cos(angle) * 0.5
        z = math.sin(angle) * 0.5
        top_ring.append(Vec3(x, half_h, z))
        bot_ring.append(Vec3(x, -half_h, z))

    top_center = Vec3(0.0, half_h, 0.0)
    bot_center = Vec3(0.0, -half_h, 0.0)
    side_color = (0.84, 0.88, 0.94, 1.0)
    cap_color = (0.68, 0.74, 0.82, 1.0)

    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    for i in range(sides):
        j = (i + 1) % sides
        # Outward side quad (CCW from outside)
        triangles.append((bot_ring[i], top_ring[i], top_ring[j], side_color))
        triangles.append((bot_ring[i], top_ring[j], bot_ring[j], side_color))
        # Top cap (+Y)
        triangles.append((top_center, top_ring[j], top_ring[i], cap_color))
        # Bottom cap (-Y)
        triangles.append((bot_center, bot_ring[i], bot_ring[j], cap_color))

    return _pack_flat_triangles(triangles, edge_color=(0.64, 0.82, 0.98, 1.0))


def build_enemy_mesh() -> FlatMeshData:
    """Build an angular low-poly enemy interceptor."""
    front = Vec3(0.0, 0.0, 1.35)
    rear = Vec3(0.0, 0.0, -1.15)
    top = Vec3(0.0, 0.68, -0.15)
    bot = Vec3(0.0, -0.68, -0.15)
    left = Vec3(-1.35, 0.0, -0.25)
    right = Vec3(1.35, 0.0, -0.25)

    body = (0.95, 0.30, 0.24, 1.0)
    dark = (0.68, 0.18, 0.20, 1.0)

    triangles = [
        (front, right, top, body),
        (front, top, left, body),
        (front, bot, right, dark),
        (front, left, bot, dark),
        (rear, top, right, dark),
        (rear, left, top, dark),
        (rear, right, bot, body),
        (rear, bot, left, body),
    ]
    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.72, 0.45, 1.0))


def build_spiral_carrier_mesh() -> FlatMeshData:
    """Build a gleaming ringed power-up carrier pod facing +Z with a bright cyan-emerald core."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []

    # Central glowing crystal core (octahedron)
    core_hi = (0.38, 1.0, 0.86, 1.0)
    core_lo = (0.18, 0.82, 0.96, 1.0)
    cf = Vec3(0.0, 0.0, 1.05)
    cb = Vec3(0.0, 0.0, -1.05)
    ct = Vec3(0.0, 0.82, 0.0)
    cd = Vec3(0.0, -0.82, 0.0)
    cr = Vec3(0.82, 0.0, 0.0)
    cl = Vec3(-0.82, 0.0, 0.0)
    triangles.extend(
        (
            (cf, cr, ct, core_hi),
            (cf, ct, cl, core_lo),
            (cf, cd, cr, core_lo),
            (cf, cl, cd, core_hi),
            (cb, ct, cr, core_lo),
            (cb, cl, ct, core_hi),
            (cb, cr, cd, core_hi),
            (cb, cd, cl, core_lo),
        )
    )

    # Outer faceted golden-white carrier ring (8 segments in XY plane)
    segments = 8
    r_in = 1.28
    r_out = 1.82
    hz = 0.24
    ring_gold = (1.0, 0.82, 0.26, 1.0)
    ring_light = (0.96, 0.94, 0.84, 1.0)
    ring_side = (0.86, 0.64, 0.18, 1.0)

    cos_t = [math.cos((2.0 * math.pi * i) / segments) for i in range(segments)]
    sin_t = [math.sin((2.0 * math.pi * i) / segments) for i in range(segments)]

    for i in range(segments):
        inext = (i + 1) % segments
        c0, s0 = cos_t[i], sin_t[i]
        c1, s1 = cos_t[inext], sin_t[inext]
        fi0 = Vec3(r_in * c0, r_in * s0, hz)
        fi1 = Vec3(r_in * c1, r_in * s1, hz)
        fo0 = Vec3(r_out * c0, r_out * s0, hz)
        fo1 = Vec3(r_out * c1, r_out * s1, hz)
        bi0 = Vec3(r_in * c0, r_in * s0, -hz)
        bi1 = Vec3(r_in * c1, r_in * s1, -hz)
        bo0 = Vec3(r_out * c0, r_out * s0, -hz)
        bo1 = Vec3(r_out * c1, r_out * s1, -hz)

        face_col = ring_light if i % 2 == 0 else ring_gold
        # Front (+Z) annulus
        triangles.append((fi0, fo0, fo1, face_col))
        triangles.append((fi0, fo1, fi1, face_col))
        # Back (-Z) annulus
        triangles.append((bi0, bo1, bo0, face_col))
        triangles.append((bi0, bi1, bo1, face_col))
        # Outer rim (outward radial normal)
        triangles.append((fo0, bo0, bo1, ring_side))
        triangles.append((fo0, bo1, fo1, ring_side))
        # Inner rim (inward toward core)
        triangles.append((fi0, bi1, bi0, ring_side))
        triangles.append((fi0, fi1, bi1, ring_side))

    # 4 slim radial carrier struts linking core to outer ring
    strut_col = (0.94, 0.90, 0.72, 1.0)
    hw = 0.14
    for angle_deg in (0.0, 90.0, 180.0, 270.0):
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        tx, ty = -sa * hw, ca * hw
        p_in_a = Vec3(ca * 0.65 + tx, sa * 0.65 + ty, 0.14)
        p_in_b = Vec3(ca * 0.65 - tx, sa * 0.65 - ty, 0.14)
        p_out_a = Vec3(ca * r_in + tx, sa * r_in + ty, 0.14)
        p_out_b = Vec3(ca * r_in - tx, sa * r_in - ty, 0.14)
        p_in_ab = Vec3(ca * 0.65 + tx, sa * 0.65 + ty, -0.14)
        p_in_bb = Vec3(ca * 0.65 - tx, sa * 0.65 - ty, -0.14)
        p_out_ab = Vec3(ca * r_in + tx, sa * r_in + ty, -0.14)
        p_out_bb = Vec3(ca * r_in - tx, sa * r_in - ty, -0.14)
        triangles.extend(
            (
                (p_in_b, p_out_b, p_out_a, strut_col),
                (p_in_b, p_out_a, p_in_a, strut_col),
                (p_in_ab, p_out_ab, p_out_bb, strut_col),
                (p_in_ab, p_out_bb, p_in_bb, strut_col),
            )
        )

    return _pack_flat_triangles(triangles, edge_color=(0.94, 1.0, 0.72, 1.0))


def build_charger_mesh() -> FlatMeshData:
    """Build a sharp forward-swept lance hull facing +Z for high-speed kamikaze chargers."""
    nose = Vec3(0.0, 0.0, 2.20)
    top_mid = Vec3(0.0, 0.46, 0.15)
    bot_mid = Vec3(0.0, -0.36, 0.15)
    left_mid = Vec3(-0.52, 0.0, -0.35)
    right_mid = Vec3(0.52, 0.0, -0.35)
    rear_top = Vec3(0.0, 0.28, -1.35)
    rear_bot = Vec3(0.0, -0.24, -1.35)

    # Twin forward-swept blade prongs flanking the nose
    prong_l_tip = Vec3(-1.58, 0.06, 1.25)
    prong_r_tip = Vec3(1.58, 0.06, 1.25)
    prong_l_rear = Vec3(-1.05, -0.08, -1.05)
    prong_r_rear = Vec3(1.05, -0.08, -1.05)

    hull_hi = (0.92, 0.18, 0.22, 1.0)
    hull_dk = (0.42, 0.16, 0.22, 1.0)
    blade_c = (1.0, 0.54, 0.16, 1.0)
    core_c = (1.0, 0.86, 0.28, 1.0)

    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = [
        # Spearhead central fuselage
        (nose, right_mid, top_mid, hull_hi),
        (nose, top_mid, left_mid, hull_hi),
        (nose, bot_mid, right_mid, hull_dk),
        (nose, left_mid, bot_mid, hull_dk),
        (rear_top, top_mid, right_mid, hull_dk),
        (rear_top, left_mid, top_mid, hull_dk),
        (rear_bot, right_mid, bot_mid, hull_dk),
        (rear_bot, bot_mid, left_mid, hull_dk),
        # Glowing rear thruster transom
        (rear_top, right_mid, rear_bot, core_c),
        (rear_top, rear_bot, left_mid, core_c),
        # Left forward-swept blade prong
        (prong_l_tip, left_mid, top_mid, blade_c),
        (prong_l_tip, bot_mid, left_mid, hull_dk),
        (prong_l_tip, prong_l_rear, left_mid, blade_c),
        (prong_l_tip, left_mid, prong_l_rear, hull_hi),
        (left_mid, prong_l_rear, top_mid, hull_hi),
        (left_mid, bot_mid, prong_l_rear, hull_dk),
        # Right forward-swept blade prong
        (prong_r_tip, top_mid, right_mid, blade_c),
        (prong_r_tip, right_mid, bot_mid, hull_dk),
        (prong_r_tip, right_mid, prong_r_rear, blade_c),
        (prong_r_tip, prong_r_rear, right_mid, hull_hi),
        (right_mid, top_mid, prong_r_rear, hull_hi),
        (right_mid, prong_r_rear, bot_mid, hull_dk),
    ]
    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.72, 0.26, 1.0))


def build_chain_drone_mesh() -> FlatMeshData:
    """Build a nimble emerald-turquoise swallowtail dart facing +Z for Gaplus-style chain streams."""
    nose = Vec3(0.0, 0.0, 1.45)
    top = Vec3(0.0, 0.32, 0.05)
    bot = Vec3(0.0, -0.24, 0.05)
    tail_c = Vec3(0.0, 0.04, -0.75)
    wing_l = Vec3(-1.28, 0.02, -0.95)
    wing_r = Vec3(1.28, 0.02, -0.95)
    mid_l = Vec3(-0.42, 0.08, 0.10)
    mid_r = Vec3(0.42, 0.08, 0.10)

    body_hi = (0.28, 0.94, 0.74, 1.0)
    body_md = (0.16, 0.68, 0.78, 1.0)
    wing_accent = (0.98, 0.88, 0.32, 1.0)
    belly = (0.14, 0.42, 0.56, 1.0)

    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = [
        # Upper dart fuselage
        (nose, mid_r, top, body_hi),
        (nose, top, mid_l, body_hi),
        (top, mid_r, tail_c, body_md),
        (top, tail_c, mid_l, body_md),
        # Swept swallowtail wings (upper)
        (mid_r, wing_r, tail_c, wing_accent),
        (mid_l, tail_c, wing_l, wing_accent),
        # Lower hull & wings
        (nose, bot, mid_r, belly),
        (nose, mid_l, bot, belly),
        (bot, tail_c, mid_r, belly),
        (bot, mid_l, tail_c, belly),
        (mid_r, tail_c, wing_r, body_md),
        (mid_l, wing_l, tail_c, body_md),
    ]
    return _pack_flat_triangles(triangles, edge_color=(0.72, 1.0, 0.88, 1.0))


def _append_crab_body_and_legs(
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]],
    half_width: float,
    body_y: tuple[float, float],
    legs: Sequence[tuple[Vec3, Vec3, Vec3]],
    leg_radii: tuple[float, float, float],
) -> None:
    """Append a square block body and mirrored jointed legs, given as right-side (root, knee, foot) points."""
    top_c = (0.96, 0.34, 0.22, 1.0)
    side_c = (0.78, 0.22, 0.16, 1.0)
    bot_c = (0.48, 0.14, 0.14, 1.0)
    leg_c = (0.94, 0.56, 0.24, 1.0)

    def add_limb(
        p0: Vec3,
        p1: Vec3,
        r0: float,
        r1: float,
        col: tuple[float, float, float, float],
    ) -> None:
        delta = p1 - p0
        if delta.length() < 1e-5:  # noqa: PLR2004
            return
        axis = delta.normalize()
        ref = Vec3(0.0, 1.0, 0.0) if abs(axis.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
        side = axis.cross(ref).normalize()
        up_l = side.cross(axis).normalize()
        dirs = (side, up_l, side * -1.0, up_l * -1.0)
        b = [p0 + d * r0 for d in dirs]
        t = [p1 + d * r1 for d in dirs]
        for k in range(4):
            kn = (k + 1) % 4
            triangles.append((b[k], b[kn], t[kn], col))
            triangles.append((b[k], t[kn], t[k], col))
        triangles.append((t[0], t[1], t[2], col))
        triangles.append((t[0], t[2], t[3], col))
        triangles.append((b[0], b[2], b[1], col))
        triangles.append((b[0], b[3], b[2], col))

    h = half_width
    y0, y1 = body_y
    b0 = Vec3(-h, y0, -h)
    b1 = Vec3(h, y0, -h)
    b2 = Vec3(h, y0, h)
    b3 = Vec3(-h, y0, h)
    t0 = Vec3(-h, y1, -h)
    t1 = Vec3(h, y1, -h)
    t2 = Vec3(h, y1, h)
    t3 = Vec3(-h, y1, h)
    triangles.extend(
        (
            # +Y top
            (t3, t2, t1, top_c),
            (t3, t1, t0, top_c),
            # -Y bottom
            (b0, b1, b2, bot_c),
            (b0, b2, b3, bot_c),
            # +Z front
            (b3, b2, t2, side_c),
            (b3, t2, t3, side_c),
            # -Z back
            (b1, b0, t0, side_c),
            (b1, t0, t1, side_c),
            # +X right
            (b2, b1, t1, side_c),
            (b2, t1, t2, side_c),
            # -X left
            (b0, b3, t3, side_c),
            (b0, t3, t0, side_c),
        )
    )

    r_root, r_knee, r_foot = leg_radii
    for sign in (1.0, -1.0):
        for root, knee, foot in legs:
            p0, p1, p2 = (Vec3(sign * p.x, p.y, p.z) for p in (root, knee, foot))
            add_limb(p0, p1, r_root, r_knee, leg_c)
            add_limb(p1, p2, r_knee, r_foot, leg_c)


def build_crab_mesh() -> FlatMeshData:
    """Build a small geometric asteroid hopper: a thick square plate with 6 jointed legs (feet at y=0)."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    h = 0.42
    # 3 legs on each side of the square plate, gripping y=0
    legs = [
        (Vec3(h, 0.26, z_root), Vec3(0.74, 0.36, z_knee), Vec3(0.90, 0.0, z_foot))
        for z_root, z_knee, z_foot in ((0.28, 0.34, 0.40), (0.0, 0.0, 0.0), (-0.28, -0.34, -0.40))
    ]
    _append_crab_body_and_legs(triangles, h, (0.16, 0.40), legs, (0.052, 0.040, 0.022))
    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.82, 0.50, 1.0))


def build_shot_mesh() -> FlatMeshData:
    """Build a small low-poly diamond bolt for player and enemy projectiles."""
    tip = Vec3(0.0, 0.0, -1.0)
    tail = Vec3(0.0, 0.0, 1.0)
    w = 0.24
    r = Vec3(w, 0.0, 0.0)
    l_v = Vec3(-w, 0.0, 0.0)
    u = Vec3(0.0, w, 0.0)
    d = Vec3(0.0, -w, 0.0)
    white = (1.0, 1.0, 1.0, 1.0)

    triangles = [
        (tip, u, r, white),
        (tip, l_v, u, white),
        (tip, d, l_v, white),
        (tip, r, d, white),
        (tail, r, u, white),
        (tail, u, l_v, white),
        (tail, l_v, d, white),
        (tail, d, r, white),
    ]
    return _pack_flat_triangles(triangles, edge_color=white)


def build_missile_mesh(radius: float = 0.13, length: float = 1.25, segments: int = 10) -> FlatMeshData:
    """Build a compact white capped cylinder along local -Z for player homing missiles."""
    z_front = -length * 0.56
    z_rear = length * 0.44
    body_hi = (0.98, 0.99, 1.0, 1.0)
    body_lo = (0.90, 0.93, 0.97, 1.0)
    cap_col = (1.0, 1.0, 1.0, 1.0)

    front_ring = [
        Vec3(
            math.cos((2.0 * math.pi * i) / segments) * radius,
            math.sin((2.0 * math.pi * i) / segments) * radius,
            z_front,
        )
        for i in range(segments)
    ]
    rear_ring = [
        Vec3(
            math.cos((2.0 * math.pi * i) / segments) * radius, math.sin((2.0 * math.pi * i) / segments) * radius, z_rear
        )
        for i in range(segments)
    ]
    front_hub = Vec3(0.0, 0.0, z_front)
    rear_hub = Vec3(0.0, 0.0, z_rear)

    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    for i in range(segments):
        inext = (i + 1) % segments
        col = body_hi if i % 2 == 0 else body_lo
        # Outward cylindrical side quad
        triangles.append((rear_ring[i], front_ring[i], front_ring[inext], col))
        triangles.append((rear_ring[i], front_ring[inext], rear_ring[inext], col))
        # Front cap (-Z outward) and rear cap (+Z outward)
        triangles.append((front_hub, front_ring[inext], front_ring[i], cap_col))
        triangles.append((rear_hub, rear_ring[i], rear_ring[inext], body_lo))

    return _pack_flat_triangles(triangles, edge_color=(0.82, 0.90, 0.98, 1.0))


def build_sphere_mesh(radius: float = 1.0, rings: int = 5, segments: int = 10) -> FlatMeshData:
    """Build a compact low-poly sphere (used for translucent blue spherical missile tail flames)."""
    top = Vec3(0.0, radius, 0.0)
    bot = Vec3(0.0, -radius, 0.0)
    c_hi = (0.58, 0.88, 1.0, 1.0)
    c_lo = (0.16, 0.48, 1.0, 1.0)

    lat_rings: list[list[Vec3]] = []
    for r_idx in range(1, rings):
        phi = (math.pi * r_idx) / rings
        y = math.cos(phi) * radius
        r_xz = math.sin(phi) * radius
        ring = [
            Vec3(
                math.cos((2.0 * math.pi * s) / segments) * r_xz,
                y,
                math.sin((2.0 * math.pi * s) / segments) * r_xz,
            )
            for s in range(segments)
        ]
        lat_rings.append(ring)

    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    # Top cap
    for s in range(segments):
        sn = (s + 1) % segments
        triangles.append((top, lat_rings[0][sn], lat_rings[0][s], c_hi))
    # Middle bands
    for r_idx in range(len(lat_rings) - 1):
        upper = lat_rings[r_idx]
        lower = lat_rings[r_idx + 1]
        for s in range(segments):
            sn = (s + 1) % segments
            col = c_hi if (r_idx + s) % 2 == 0 else c_lo
            triangles.append((upper[s], upper[sn], lower[sn], col))
            triangles.append((upper[s], lower[sn], lower[s], col))
    # Bottom cap
    for s in range(segments):
        sn = (s + 1) % segments
        triangles.append((bot, lat_rings[-1][s], lat_rings[-1][sn], c_lo))

    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.90, 0.55, 1.0))


def build_shadow_disc_mesh(
    segments: int = 12,
    radius: float = 1.0,
    *,
    ring_dashes: int = 30,
    dash_ratio: float = 0.55,
) -> tuple[FlatMeshData, LineMeshData]:
    """Build a low-poly projected drop shadow disc and dashed outer ring on the XZ plane."""
    center = Vec3(0.0, 0.0, 0.0)
    ring_pts = [
        Vec3(math.cos(2.0 * math.pi * i / segments) * radius, 0.0, math.sin(2.0 * math.pi * i / segments) * radius)
        for i in range(segments)
    ]

    disc_color = (0.02, 0.04, 0.08, 0.65)
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    ring_positions: list[float] = []
    ring_colors: list[float] = []
    ring_col = (1.0, 1.0, 1.0, 0.85)

    for i in range(segments):
        j = (i + 1) % segments
        # +Y facing triangle
        triangles.append((center, ring_pts[j], ring_pts[i], disc_color))

    if ring_dashes > 0:
        sub_segs = 1 if ring_dashes >= 24 else 2  # noqa: PLR2004
        cycle = (2.0 * math.pi) / ring_dashes
        dash_arc = cycle * dash_ratio
        for d in range(ring_dashes):
            a_start = d * cycle
            for s in range(sub_segs):
                a0 = a_start + (dash_arc * s) / sub_segs
                a1 = a_start + (dash_arc * (s + 1)) / sub_segs
                ring_positions.extend(
                    (
                        math.cos(a0) * radius,
                        0.02,
                        math.sin(a0) * radius,
                        math.cos(a1) * radius,
                        0.02,
                        math.sin(a1) * radius,
                    )
                )
                ring_colors.extend(ring_col * 2)
    else:
        for i in range(segments):
            j = (i + 1) % segments
            ring_positions.extend(
                (
                    ring_pts[i].x,
                    0.02,
                    ring_pts[i].z,
                    ring_pts[j].x,
                    0.02,
                    ring_pts[j].z,
                )
            )
            ring_colors.extend(ring_col * 2)

    disc = _pack_flat_triangles(triangles, edge_color=(1.0, 1.0, 1.0, 0.6))
    ring = LineMeshData(positions=tuple(ring_positions), colors=tuple(ring_colors))
    return disc, ring


def build_starfield_mesh(count: int = 380, radius: float = 360.0) -> LineMeshData:
    """Build deterministic unfogged background star points centered at the origin (render at camera pos)."""
    positions: list[float] = []
    colors: list[float] = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))

    for i in range(count):
        y_unit = 1.0 - (2.0 * (i + 0.5)) / count
        r_xz = math.sqrt(max(0.0, 1.0 - y_unit * y_unit))
        theta = golden_angle * i
        dist = radius * (0.78 + 0.22 * ((i * 37) % 13) / 12.0)
        x = math.cos(theta) * r_xz * dist
        y = y_unit * dist
        z = math.sin(theta) * r_xz * dist
        positions.extend((x, y, z))

        bright = 0.55 + 0.45 * ((i * 19) % 7) / 6.0
        colors.extend((bright * 0.9, bright * 0.95, bright, 1.0))

    return LineMeshData(positions=tuple(positions), colors=tuple(colors))


def build_ring_guide_mesh(
    segments: int = 36,
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.40),
    *,
    dashes: int = 0,
    dash_ratio: float = 0.6,
) -> LineMeshData:
    """Build a unit-radius circle (solid or dashed) on the XY plane for formation visualization."""
    positions: list[float] = []
    colors: list[float] = []

    if dashes > 0:
        sub_segs = 1 if dashes >= 48 else max(2, segments // dashes)  # noqa: PLR2004
        cycle = (2.0 * math.pi) / dashes
        dash_arc = cycle * dash_ratio
        for d in range(dashes):
            a_start = d * cycle
            for s in range(sub_segs):
                a0 = a_start + (dash_arc * s) / sub_segs
                a1 = a_start + (dash_arc * (s + 1)) / sub_segs
                positions.extend((math.cos(a0), math.sin(a0), 0.0, math.cos(a1), math.sin(a1), 0.0))
                colors.extend(color * 2)
    else:
        for i in range(segments):
            a0 = (2.0 * math.pi * i) / segments
            a1 = (2.0 * math.pi * (i + 1)) / segments
            positions.extend((math.cos(a0), math.sin(a0), 0.0, math.cos(a1), math.sin(a1), 0.0))
            colors.extend(color * 2)

    return LineMeshData(positions=tuple(positions), colors=tuple(colors))


def build_dashed_segment_positions(
    start: Vec3,
    end: Vec3,
    *,
    dash_len: float = 0.44,
    gap_len: float = 0.30,
    max_dashes: int = 120,
) -> list[tuple[Vec3, Vec3, float, float]]:
    """Split a 3D segment into evenly spaced dashes returning (p0, p1, t0, t1)."""
    delta = end - start
    total_len = delta.length()
    if total_len <= 1e-4:  # noqa: PLR2004
        return []
    direction = delta * (1.0 / total_len)
    base_step = dash_len + gap_len
    duty = dash_len / base_step
    step = max(base_step, total_len / max(1, max_dashes))
    eff_dash = step * duty

    result: list[tuple[Vec3, Vec3, float, float]] = []
    dist = 0.0
    while dist < total_len and len(result) < max_dashes:
        d_end = min(total_len, dist + eff_dash)
        t0 = dist / total_len
        t1 = d_end / total_len
        result.append((start + direction * dist, start + direction * d_end, t0, t1))
        dist += step
    return result


def build_beam_cylinder_mesh(radius: float = 1.0, segments: int = 12) -> FlatMeshData:
    """Build an open unit-length cylinder along local -Z ([0, -1]) for 3D laser beams."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    white = (1.0, 1.0, 1.0, 1.0)
    cos_t = [math.cos((2.0 * math.pi * i) / segments) for i in range(segments)]
    sin_t = [math.sin((2.0 * math.pi * i) / segments) for i in range(segments)]

    for i in range(segments):
        i_next = (i + 1) % segments
        p00 = Vec3(radius * cos_t[i], radius * sin_t[i], 0.0)
        p10 = Vec3(radius * cos_t[i_next], radius * sin_t[i_next], 0.0)
        p01 = Vec3(radius * cos_t[i], radius * sin_t[i], -1.0)
        p11 = Vec3(radius * cos_t[i_next], radius * sin_t[i_next], -1.0)
        triangles.append((p00, p11, p10, white))
        triangles.append((p00, p01, p11, white))

    return _pack_flat_triangles(triangles, edge_color=white)


def build_lockon_rect_mesh() -> LineMeshData:
    """Build a unit [-1, 1] x [-1, 1] lock-on rectangle frame with corner brackets on the XY plane."""
    col = (1.0, 1.0, 1.0, 0.45)
    corner_col = (1.0, 1.0, 1.0, 0.62)
    positions: list[float] = []
    colors: list[float] = []

    # Outer rectangle perimeter
    corners = (
        (-1.0, -1.0, 0.0),
        (1.0, -1.0, 0.0),
        (1.0, 1.0, 0.0),
        (-1.0, 1.0, 0.0),
    )
    for i in range(4):
        p = corners[i]
        q = corners[(i + 1) % 4]
        positions.extend((*p, *q))
        colors.extend(col * 2)

    # Subtle short depth ticks extending slightly forward (-Z) from the 4 corners to suggest the 3D prism
    tick_z = -0.35
    for cx, cy, _ in corners:
        positions.extend((cx, cy, 0.0, cx, cy, tick_z))
        colors.extend((*corner_col, col[0], col[1], col[2], 0.10))

    return LineMeshData(positions=tuple(positions), colors=tuple(colors))


def build_beacon_mesh() -> FlatMeshData:
    """Build a low-poly enemy space beacon (core octahedron + 4 radial antenna fins)."""
    # Glowing core octahedron
    top = Vec3(0.0, 1.55, 0.0)
    bot = Vec3(0.0, -1.55, 0.0)
    px = Vec3(0.85, 0.0, 0.0)
    nx = Vec3(-0.85, 0.0, 0.0)
    pz = Vec3(0.0, 0.0, 0.85)
    nz = Vec3(0.0, 0.0, -0.85)

    core_hi = (1.0, 0.72, 0.22, 1.0)
    core_lo = (0.92, 0.36, 0.18, 1.0)
    fin_c = (0.62, 0.68, 0.78, 1.0)

    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = [
        (top, pz, px, core_hi),
        (top, px, nz, core_lo),
        (top, nz, nx, core_hi),
        (top, nx, pz, core_lo),
        (bot, px, pz, core_lo),
        (bot, nz, px, core_hi),
        (bot, nx, nz, core_lo),
        (bot, pz, nx, core_hi),
    ]

    # 4 protruding antenna blades around the equator (double-sided for clean silhouette)
    fin_dirs = (
        (Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0)),
        (Vec3(-1.0, 0.0, 0.0), Vec3(0.0, 0.0, -1.0)),
        (Vec3(0.0, 0.0, 1.0), Vec3(-1.0, 0.0, 0.0)),
        (Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0)),
    )
    for radial, _ in fin_dirs:
        tip = radial * 2.15
        root_t = radial * 0.75 + Vec3(0.0, 0.55, 0.0)
        root_b = radial * 0.75 + Vec3(0.0, -0.55, 0.0)
        triangles.append((root_t, root_b, tip, fin_c))
        triangles.append((root_b, root_t, tip, fin_c))

    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.86, 0.45, 1.0))


@dataclass(frozen=True, slots=True)
class WarshipGunPorts:
    """Layout of shallow round main gun ports sunk into a warship's front end cap."""

    count: int = 4
    mount_radius: float = 11.0
    port_radius: float = 3.0
    depth: float = 1.6


def _build_gun_port_cap(
    corners: list[Vec3],
    ports: WarshipGunPorts,
) -> tuple[list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]], list[tuple[Vec3, Vec3]]]:
    """Return triangles and rim edges of a front cap (z = 0, facing +Z) with a recess cut out per gun port."""
    cap_col = (0.20, 0.23, 0.29, 1.0)
    wall_col = (0.46, 0.27, 0.14, 1.0)
    floor_col = (0.62, 0.12, 0.10, 1.0)
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    rims: list[tuple[Vec3, Vec3]] = []
    per_port = len(corners) // ports.count
    rim_sides = 12

    for k in range(ports.count):
        # Each port owns one convex pie sector of the cap; stitch the sector outline to the round hole
        outline = [Vec3(0.0, 0.0, 0.0)]
        outline.extend(corners[(k * per_port + i) % len(corners)] for i in range(per_port + 1))
        mount = (k + 0.5) * math.tau / ports.count
        center = Vec3(ports.mount_radius * math.cos(mount), ports.mount_radius * math.sin(mount), 0.0)
        angles = sorted(
            {round(math.atan2(v.y - center.y, v.x - center.x) % math.tau, 6) for v in outline}
            | {round(math.tau * i / rim_sides, 6) for i in range(rim_sides)}
        )
        outer: list[Vec3] = []
        rim: list[Vec3] = []
        floor: list[Vec3] = []
        for ang in angles:
            d = Vec3(math.cos(ang), math.sin(ang), 0.0)
            reach = math.inf
            for v0, v1 in itertools.pairwise([*outline, outline[0]]):
                side = v1 - v0
                facing = d.x * side.y - d.y * side.x
                if facing > 1e-9:  # noqa: PLR2004
                    reach = min(reach, ((v0.x - center.x) * side.y - (v0.y - center.y) * side.x) / facing)
            outer.append(center + d * reach)
            rim.append(center + d * ports.port_radius)
            floor.append(center + d * (ports.port_radius * 0.8) + Vec3(0.0, 0.0, -ports.depth))
        floor_center = center + Vec3(0.0, 0.0, -ports.depth)
        for i in range(len(angles)):
            j = (i + 1) % len(angles)
            triangles.extend(
                (
                    (rim[i], outer[i], outer[j], cap_col),
                    (rim[i], outer[j], rim[j], cap_col),
                    (rim[i], rim[j], floor[j], wall_col),
                    (rim[i], floor[j], floor[i], wall_col),
                    (floor_center, floor[i], floor[j], floor_col),
                )
            )
            rims.extend(((rim[i], rim[j]), (floor[i], floor[j])))
    return triangles, rims


def _build_warship_sector_mesh(
    radius: float,
    length: float,
    first_facet: int,
    facet_count: int,
    angle_offset: float,
    gun_ports: WarshipGunPorts | None = None,
) -> FlatMeshData:
    """Build shingled armor facets, end caps, and (for partial sectors) the two flat cut faces along local -Z."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    edge_col = (0.42, 0.50, 0.62, 1.0)
    lip_edge_col = (0.80, 0.90, 1.0, 1.0)
    seam_edge_col = (0.92, 0.68, 0.34, 1.0)
    deck_edge_col = (0.56, 0.68, 0.84, 1.0)
    # Alternating light / dark facets keep the axial rotation readable
    plate_cols = (
        ((0.30, 0.33, 0.39, 1.0), (0.25, 0.28, 0.34, 1.0)),
        ((0.19, 0.22, 0.28, 1.0), (0.16, 0.18, 0.24, 1.0)),
    )
    lip_cols = ((0.72, 0.42, 0.18, 1.0), (0.22, 0.44, 0.52, 1.0))
    side_col = (0.12, 0.14, 0.19, 1.0)
    cap_cols = ((0.22, 0.25, 0.31, 1.0), (0.17, 0.20, 0.26, 1.0))

    step = 2.0 * math.pi / WARSHIP_FACETS
    is_closed = facet_count == WARSHIP_FACETS

    def pt(corner: int, scale: float, z: float) -> Vec3:
        ang = corner * step + angle_offset
        return Vec3(radius * scale * math.cos(ang), radius * scale * math.sin(ang), z)

    def edge(a: Vec3, b: Vec3, col: tuple[float, float, float, float]) -> None:
        edge_positions.extend((a.x, a.y, a.z, b.x, b.y, b.z))
        edge_colors.extend(col * 2)

    def quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3, col: tuple[float, float, float, float]) -> None:
        triangles.append((a, b, c, col))
        triangles.append((a, c, d, col))

    starts = (0.0, *(plate[0] for plate in WARSHIP_PLATES[:-1]))
    last = len(WARSHIP_PLATES) - 1
    for i, (start, (end, even, odd)) in enumerate(zip(starts, WARSHIP_PLATES, strict=True)):
        pair = (even, odd)
        z0, z1 = -length * start, -length * end
        for f in range(first_facet, first_facet + facet_count):
            parity = f % 2
            lead, trail = pair[parity]
            a0, b0 = pt(f, lead, z0), pt(f + 1, lead, z0)
            a1, b1 = pt(f, trail, z1), pt(f + 1, trail, z1)
            quad(a0, a1, b1, b0, plate_cols[parity][i % 2])
            edge(a0, b0, lip_edge_col)
            edge(a0, a1, edge_col)
            edge(b0, b1, edge_col)

            # Sharp raised lip facing the approaching player (+Z)
            if i > 0:
                _, prev_even, prev_odd = WARSHIP_PLATES[i - 1]
                prev = (prev_even, prev_odd)[parity][1]
                quad(pt(f, prev, z0), a0, b0, pt(f + 1, prev, z0), lip_cols[parity])
                edge(pt(f, prev, z0), pt(f + 1, prev, z0), edge_col)

            # Side wall down to the neighbouring facet, whose plate sits at another height
            if f + 1 < first_facet + facet_count or is_closed:
                n_lead, n_trail = pair[1 - parity]
                n0, n1 = pt(f + 1, n_lead, z0), pt(f + 1, n_trail, z1)
                if not (math.isclose(lead, n_lead) and math.isclose(trail, n_trail)):
                    quad(b0, b1, n1, n0, side_col)

            for is_present, z, scale, cap_sign in ((i == 0, z0, lead, 1), (i == last, z1, trail, -1)):
                if not is_present:
                    continue
                hub = Vec3(0.0, 0.0, z)
                a, b = pt(f, scale, z), pt(f + 1, scale, z)
                if gun_ports is None or cap_sign < 0:
                    triangles.append((hub, a, b, cap_cols[parity]) if cap_sign > 0 else (hub, b, a, cap_cols[parity]))
                edge(a, b, lip_edge_col)

        if is_closed:
            continue
        # Flat radial cut faces: warm core spine -> interior decks -> outer armor
        edge(Vec3(0.0, 0.0, z0), Vec3(0.0, 0.0, z1), seam_edge_col)
        for corner, facet, sign in (
            (first_facet, first_facet, -1),
            (first_facet + facet_count, first_facet + facet_count - 1, 1),
        ):
            lead, trail = pair[facet % 2]
            for band, (lo, hi) in enumerate(((0.0, 0.36), (0.36, 0.72), (0.72, 1.0))):
                in0, out0 = pt(corner, lead * lo, z0), pt(corner, lead * hi, z0)
                in1, out1 = pt(corner, trail * lo, z1), pt(corner, trail * hi, z1)
                base = ((0.40, 0.30, 0.22), (0.25, 0.29, 0.36), (0.32, 0.34, 0.39))[band]
                dim = 1.0 if i % 2 == 0 else 0.84
                col = (base[0] * dim, base[1] * dim, base[2] * dim, 1.0)
                if sign > 0:
                    quad(in0, out0, out1, in1, col)
                else:
                    quad(in0, in1, out1, out0, col)
                if band > 0:
                    edge(in0, in1, deck_edge_col)
            edge(Vec3(0.0, 0.0, z0), pt(corner, lead, z0), seam_edge_col if i == 0 else deck_edge_col)
            edge(pt(corner, lead, z0), pt(corner, trail, z1), seam_edge_col)
            if i == last:
                edge(Vec3(0.0, 0.0, z1), pt(corner, trail, z1), seam_edge_col)

    if gun_ports is not None:
        port_triangles, rims = _build_gun_port_cap([pt(f, 1.0, 0.0) for f in range(WARSHIP_FACETS)], gun_ports)
        triangles.extend(port_triangles)
        for a, b in rims:
            edge(a, b, lip_edge_col)

    packed = _pack_flat_triangles(
        [t for t in triangles if (t[1] - t[0]).cross(t[2] - t[0]).length() > 1e-6],  # noqa: PLR2004
        edge_color=edge_col,
    )
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_warship_hull_mesh(
    radius: float = 18.0,
    length: float = 155.0,
    gun_ports: WarshipGunPorts | None = None,
) -> FlatMeshData:
    """Build a closed cylindrical alien warship hull clad in sharp shingled armor along local -Z."""
    return _build_warship_sector_mesh(radius, length, 0, WARSHIP_FACETS, 0.0, gun_ports)


def build_warship_split_slice_mesh(
    radius: float = 18.0, length: float = 155.0, first_facet: int = 0, facet_count: int = 3
) -> FlatMeshData:
    """Build one solid axial wedge (centered on +X) of a split warship, with the plates of the given hull facets."""
    mid_angle = (first_facet + facet_count * 0.5) * 2.0 * math.pi / WARSHIP_FACETS
    return _build_warship_sector_mesh(radius, length, first_facet, facet_count, -mid_angle)


def build_repair_pillars_mesh(
    pillars: Sequence[tuple[float, float, float]],
    root_radius: float = 16.5,
    thickness: float = 0.42,
) -> FlatMeshData:
    """Build straight flat-ended round columns given (axial offset, angle, tip radius) in the ship's hull frame."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    edge_col = (0.70, 0.80, 0.90, 1.0)
    shaft_cols = ((0.44, 0.49, 0.56, 1.0), (0.34, 0.38, 0.45, 1.0))
    tip_col = (0.86, 0.58, 0.20, 1.0)
    sides = 8
    band_length = 1.2

    for s_local, angle, tip_radius in pillars:
        outward = Vec3(math.cos(angle), math.sin(angle), 0.0)
        tangent = Vec3(-math.sin(angle), math.cos(angle), 0.0)
        axial = Vec3(0.0, 0.0, 1.0)
        rings = [
            [
                Vec3(0.0, 0.0, -s_local)
                + outward * r
                + (tangent * math.cos(math.tau * i / sides) + axial * math.sin(math.tau * i / sides)) * thickness
                for i in range(sides)
            ]
            for r in (root_radius, tip_radius - band_length, tip_radius)
        ]
        cap_center = Vec3(0.0, 0.0, -s_local) + outward * tip_radius
        for i in range(sides):
            j = (i + 1) % sides
            for ring0, ring1, col in ((rings[0], rings[1], shaft_cols[i % 2]), (rings[1], rings[2], tip_col)):
                triangles.append((ring0[i], ring0[j], ring1[j], col))
                triangles.append((ring0[i], ring1[j], ring1[i], col))
            triangles.append((cap_center, rings[2][i], rings[2][j], tip_col))
            # Outline the end cap and band; two opposite shaft lines are enough on such thin columns
            outline = [(rings[1][i], rings[1][j]), (rings[2][i], rings[2][j])]
            if i % (sides // 2) == 0:
                outline.append((rings[0][i], rings[2][i]))
            for p, q in outline:
                edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
                edge_colors.extend(edge_col * 2)

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_repair_bot_mesh() -> FlatMeshData:
    """Build a boxy unarmed work robot clinging to y = 0, head toward +Z, with two tool arms reaching ahead."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    body = (0.92, 0.90, 0.84, 1.0)
    body_side = (0.70, 0.69, 0.66, 1.0)
    joint = (0.36, 0.40, 0.46, 1.0)
    lamp = (0.40, 0.92, 1.0, 1.0)
    torch = (1.0, 0.94, 0.70, 1.0)
    edge_col = (1.0, 1.0, 1.0, 1.0)
    # (center, half extents, top color, side color)
    parts: tuple[
        tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
        ],
        ...,
    ] = (
        ((0.0, 0.75, -0.25), (0.62, 0.40, 0.70), body, body_side),
        ((0.0, 0.95, 0.72), (0.34, 0.26, 0.24), body, body_side),
        ((0.0, 1.24, 0.72), (0.22, 0.05, 0.16), lamp, lamp),
        ((0.78, 0.55, 0.75), (0.12, 0.12, 0.72), joint, joint),
        ((-0.78, 0.55, 0.75), (0.12, 0.12, 0.72), joint, joint),
        ((0.62, 0.35, 1.52), (0.16, 0.16, 0.12), torch, torch),
        ((-0.62, 0.35, 1.52), (0.20, 0.10, 0.12), joint, joint),
        ((0.70, 0.22, -0.70), (0.14, 0.26, 0.14), joint, joint),
        ((-0.70, 0.22, -0.70), (0.14, 0.26, 0.14), joint, joint),
    )
    for (cx, cy, cz), (hx, hy, hz), top_col, side_col in parts:
        _append_axis_box(
            triangles,
            edge_positions,
            edge_colors,
            cx=cx,
            cy=cy,
            cz=cz,
            hx=hx,
            hy=hy,
            hz=hz,
            top_col=top_col,
            side_col=side_col,
            edge_col=edge_col,
        )
    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_station_hatch_bay_mesh(
    radius: float = 19.044,
    arc_span: float = math.radians(34.0),
    axial_len: float = 7.2,
    arc_segments: int = 6,
    *,
    rows: int = 2,
) -> FlatMeshData:
    """Build a curved recessed station launch bay elongated along the cylinder arc, hinged at phi=0 (x=0)."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    bay_floor_col = (0.08, 0.11, 0.17, 1.0)
    bay_strip_col = (0.98, 0.62, 0.18, 1.0)
    frame_col = (0.34, 0.42, 0.52, 1.0)
    hinge_col = (0.72, 0.80, 0.90, 1.0)
    edge_col = (0.58, 0.84, 1.0, 1.0)
    amber_edge = (1.0, 0.74, 0.28, 1.0)

    def arc_pt(phi: float, r: float, z: float) -> Vec3:
        return Vec3(r * math.sin(phi), r * math.cos(phi) - radius, z)

    phis = [(arc_span * i) / arc_segments for i in range(arc_segments + 1)]
    r_floor = radius - 0.14
    r_rim = radius + 0.18
    r_skirt = radius - 2.30  # Deep enough to seat into the lowest armor plate
    z_far = -axial_len * 0.5
    z_near = axial_len * 0.5
    if rows <= 1:
        floor_bands: tuple[tuple[float, float, tuple[float, float, float, float]], ...] = (
            (z_far, -axial_len * 0.10, bay_floor_col),
            (-axial_len * 0.10, axial_len * 0.10, bay_strip_col),
            (axial_len * 0.10, z_near, bay_floor_col),
        )
    else:
        s1_a, s1_b = -axial_len * 0.28, -axial_len * 0.18
        s2_a, s2_b = axial_len * 0.18, axial_len * 0.28
        floor_bands = (
            (z_far, s1_a, bay_floor_col),
            (s1_a, s1_b, bay_strip_col),
            (s1_b, s2_a, bay_floor_col),
            (s2_a, s2_b, bay_strip_col),
            (s2_b, z_near, bay_floor_col),
        )

    for i in range(arc_segments):
        p0, p1 = phis[i], phis[i + 1]
        for za, zb, col in floor_bands:
            a = arc_pt(p0, r_floor, za)
            b = arc_pt(p1, r_floor, za)
            c = arc_pt(p1, r_floor, zb)
            d = arc_pt(p0, r_floor, zb)
            triangles.append((a, d, c, col))
            triangles.append((a, c, b, col))

        # Near (+Z) and far (-Z) curved armored rim walls seating solidly into the hull
        n_in0, n_in1 = arc_pt(p0, r_skirt, z_near), arc_pt(p1, r_skirt, z_near)
        n_out0, n_out1 = arc_pt(p0, r_rim, z_near), arc_pt(p1, r_rim, z_near)
        triangles.append((n_in0, n_in1, n_out1, frame_col))
        triangles.append((n_in0, n_out1, n_out0, frame_col))

        f_in0, f_in1 = arc_pt(p0, r_skirt, z_far), arc_pt(p1, r_skirt, z_far)
        f_out0, f_out1 = arc_pt(p0, r_rim, z_far), arc_pt(p1, r_rim, z_far)
        triangles.append((f_in0, f_out1, f_in1, frame_col))
        triangles.append((f_in0, f_out0, f_out1, frame_col))

        for pa, pb in ((n_out0, n_out1), (f_out0, f_out1)):
            edge_positions.extend((pa.x, pa.y, pa.z, pb.x, pb.y, pb.z))
            edge_colors.extend(amber_edge * 2)

    # Free-end armored rim cap at phi = arc_span
    in_far = arc_pt(arc_span, r_skirt, z_far)
    in_near = arc_pt(arc_span, r_skirt, z_near)
    out_far = arc_pt(arc_span, r_rim, z_far)
    out_near = arc_pt(arc_span, r_rim, z_near)
    triangles.append((in_far, out_far, out_near, frame_col))
    triangles.append((in_far, out_near, in_near, frame_col))
    edge_positions.extend((out_far.x, out_far.y, out_far.z, out_near.x, out_near.y, out_near.z))
    edge_colors.extend(amber_edge * 2)

    # Prominent axial metallic hinge spine along phi = 0 (running parallel to Z / cylinder axis)
    h_x0, h_x1 = -0.58, 0.22
    h_y0, h_y1 = -0.35, 0.48
    hz0, hz1 = z_far - 0.15, z_near + 0.15
    c000 = Vec3(h_x0, h_y0, hz0)
    c100 = Vec3(h_x1, h_y0, hz0)
    c110 = Vec3(h_x1, h_y1, hz0)
    c010 = Vec3(h_x0, h_y1, hz0)
    c001 = Vec3(h_x0, h_y0, hz1)
    c101 = Vec3(h_x1, h_y0, hz1)
    c111 = Vec3(h_x1, h_y1, hz1)
    c011 = Vec3(h_x0, h_y1, hz1)
    triangles.extend(
        (
            # Top (+Y)
            (c010, c011, c111, hinge_col),
            (c010, c111, c110, hinge_col),
            # Outer side (-X)
            (c000, c001, c011, frame_col),
            (c000, c011, c010, frame_col),
            # Near (+Z) & Far (-Z) caps
            (c001, c101, c111, hinge_col),
            (c001, c111, c011, hinge_col),
            (c000, c110, c100, hinge_col),
            (c000, c010, c110, hinge_col),
        )
    )
    for pa, pb in ((c010, c011), (c110, c111), (c011, c111)):
        edge_positions.extend((pa.x, pa.y, pa.z, pb.x, pb.y, pb.z))
        edge_colors.extend(edge_col * 2)

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_station_hatch_door_mesh(
    radius: float = 19.044,
    arc_span: float = math.radians(34.0),
    axial_len: float = 7.2,
    thickness: float = 0.58,
    arc_segments: int = 6,
    *,
    rows: int = 2,
) -> FlatMeshData:
    """Build a curved armored station hatch door hinged at phi=0 (x=0, along Z) swinging open around +Z."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    outer_col = (0.48, 0.58, 0.70, 1.0)
    caution_col = (0.96, 0.68, 0.16, 1.0)
    inner_col = (0.24, 0.32, 0.42, 1.0)
    clamp_col = (0.86, 0.42, 0.16, 1.0)
    side_col = (0.34, 0.42, 0.54, 1.0)
    edge_col = (0.98, 0.78, 0.34, 1.0)

    def arc_pt(phi: float, r: float, z: float) -> Vec3:
        return Vec3(r * math.sin(phi), r * math.cos(phi) - radius, z)

    phis = [(arc_span * i) / arc_segments for i in range(arc_segments + 1)]
    r_in = radius
    r_out = radius + thickness
    z_far = -axial_len * 0.5
    z_near = axial_len * 0.5
    r1_a, r1_b = -axial_len * 0.32, -axial_len * 0.14
    r2_a, r2_b = axial_len * 0.14, axial_len * 0.32

    for i in range(arc_segments):
        p0, p1 = phis[i], phis[i + 1]
        # Outer armored skin (amber warning stripe on the free swinging tip segment)
        o_col = caution_col if i == arc_segments - 1 else outer_col
        a = arc_pt(p0, r_out, z_far)
        b = arc_pt(p1, r_out, z_far)
        c = arc_pt(p1, r_out, z_near)
        d = arc_pt(p0, r_out, z_near)
        triangles.append((a, d, c, o_col))
        triangles.append((a, c, b, o_col))

        # Inner bay-facing underside with 1 or 2 parallel clamp rails for waiting mini-fighters
        row_col = clamp_col if i % 2 == 0 else inner_col
        if rows <= 1:
            inner_bands: tuple[tuple[float, float, tuple[float, float, float, float]], ...] = (
                (z_far, -axial_len * 0.18, inner_col),
                (-axial_len * 0.18, axial_len * 0.18, row_col),
                (axial_len * 0.18, z_near, inner_col),
            )
        else:
            inner_bands = (
                (z_far, r1_a, inner_col),
                (r1_a, r1_b, row_col),
                (r1_b, r2_a, inner_col),
                (r2_a, r2_b, row_col),
                (r2_b, z_near, inner_col),
            )
        for za, zb, col in inner_bands:
            ia = arc_pt(p0, r_in, za)
            ib = arc_pt(p1, r_in, za)
            ic = arc_pt(p1, r_in, zb)
            id_ = arc_pt(p0, r_in, zb)
            triangles.append((ia, ic, id_, col))
            triangles.append((ia, ib, ic, col))

        # Near (+Z) and far (-Z) thickness edges
        n_in0, n_in1 = arc_pt(p0, r_in, z_near), arc_pt(p1, r_in, z_near)
        n_out0, n_out1 = arc_pt(p0, r_out, z_near), arc_pt(p1, r_out, z_near)
        triangles.append((n_in0, n_in1, n_out1, side_col))
        triangles.append((n_in0, n_out1, n_out0, side_col))

        f_in0, f_in1 = arc_pt(p0, r_in, z_far), arc_pt(p1, r_in, z_far)
        f_out0, f_out1 = arc_pt(p0, r_out, z_far), arc_pt(p1, r_out, z_far)
        triangles.append((f_in0, f_out1, f_in1, side_col))
        triangles.append((f_in0, f_out0, f_out1, side_col))

        for pa, pb in ((n_out0, n_out1), (n_in0, n_in1), (f_out0, f_out1)):
            edge_positions.extend((pa.x, pa.y, pa.z, pb.x, pb.y, pb.z))
            edge_colors.extend(edge_col * 2)

    # Hinge-end (phi=0) & free-tip (phi=arc_span) end caps
    for side_phi, sign in ((0.0, -1.0), (arc_span, 1.0)):
        in_far = arc_pt(side_phi, r_in, z_far)
        in_near = arc_pt(side_phi, r_in, z_near)
        out_far = arc_pt(side_phi, r_out, z_far)
        out_near = arc_pt(side_phi, r_out, z_near)
        if sign > 0.0:
            triangles.append((in_far, out_far, out_near, caution_col))
            triangles.append((in_far, out_near, in_near, caution_col))
        else:
            triangles.append((in_far, out_near, out_far, side_col))
            triangles.append((in_far, in_near, out_near, side_col))
        for pa, pb in ((out_far, out_near), (in_far, in_near)):
            edge_positions.extend((pa.x, pa.y, pa.z, pb.x, pb.y, pb.z))
            edge_colors.extend(edge_col * 2)

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_hatch_drone_mesh() -> FlatMeshData:
    """Build a compact delta mini-fighter (nose +Z, belly y=0, dorsal +Y) stowed on station hatch doors."""
    nose = Vec3(0.0, 0.14, 1.24)
    dorsal = Vec3(0.0, 0.44, -0.16)
    belly_f = Vec3(0.0, 0.0, 0.50)
    belly_r = Vec3(0.0, 0.0, -0.76)
    wing_l = Vec3(-0.82, 0.10, -0.62)
    wing_r = Vec3(0.82, 0.10, -0.62)
    tail_top = Vec3(0.0, 0.34, -0.80)

    hull_hi = (1.0, 0.42, 0.16, 1.0)
    hull_wing = (0.94, 0.88, 0.78, 1.0)
    hull_dk = (0.48, 0.20, 0.24, 1.0)
    thruster = (0.42, 0.94, 1.0, 1.0)

    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = [
        # Upper fuselage & crisp swept delta wings
        (nose, dorsal, wing_l, hull_wing),
        (nose, wing_r, dorsal, hull_wing),
        (dorsal, tail_top, wing_l, hull_hi),
        (dorsal, wing_r, tail_top, hull_hi),
        # Flat underside sitting cleanly against the hatch door
        (nose, wing_l, belly_f, hull_dk),
        (nose, belly_f, wing_r, hull_dk),
        (belly_f, wing_l, belly_r, hull_dk),
        (belly_f, belly_r, wing_r, hull_dk),
        # Glowing rear thruster transom
        (tail_top, belly_r, wing_l, thruster),
        (tail_top, wing_r, belly_r, thruster),
    ]
    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.90, 0.52, 1.0))


def build_turret_mesh() -> FlatMeshData:
    """Build a simple single-barrel low-poly turret extending along local +Y (outward normal)."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    edge_col = (1.0, 0.78, 0.38, 1.0)

    def add_clean_frustum(
        y0: float,
        y1: float,
        r0: float,
        r1: float,
        side_col: tuple[float, float, float, float],
        top_col: tuple[float, float, float, float],
    ) -> None:
        b = (
            Vec3(-r0, y0, r0),
            Vec3(r0, y0, r0),
            Vec3(r0, y0, -r0),
            Vec3(-r0, y0, -r0),
        )
        t = (
            Vec3(-r1, y1, r1),
            Vec3(r1, y1, r1),
            Vec3(r1, y1, -r1),
            Vec3(-r1, y1, -r1),
        )
        for k in range(4):
            kn = (k + 1) % 4
            triangles.append((b[k], b[kn], t[kn], side_col))
            triangles.append((b[k], t[kn], t[k], side_col))
            # Clean perimeter edges only (no diagonal face lines)
            for p, q in ((b[k], b[kn]), (t[k], t[kn]), (b[k], t[k])):
                edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
                edge_colors.extend(edge_col * 2)
        triangles.append((t[0], t[1], t[2], top_col))
        triangles.append((t[0], t[2], t[3], top_col))

    # Simple compact armored base
    add_clean_frustum(0.0, 0.62, 0.78, 0.52, (0.90, 0.36, 0.16, 1.0), (1.0, 0.60, 0.22, 1.0))
    # Single central barrel extending straight along +Y
    add_clean_frustum(0.62, 1.72, 0.17, 0.11, (1.0, 0.76, 0.30, 1.0), (1.0, 0.92, 0.58, 1.0))

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_small_turret_mesh() -> FlatMeshData:
    """Build a compact hexagonal low-profile pillbox turret for station cut faces along local +Y."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    edge_col = (1.0, 0.80, 0.48, 1.0)
    muzzle_edge_col = (1.0, 0.94, 0.72, 1.0)

    sides = 6
    cos_a = [math.cos((2.0 * math.pi * k) / sides) for k in range(sides)]
    sin_a = [math.sin((2.0 * math.pi * k) / sides) for k in range(sides)]

    def add_hex_frustum(
        y0: float,
        y1: float,
        r0: float,
        r1: float,
        side_col_a: tuple[float, float, float, float],
        side_col_b: tuple[float, float, float, float],
        top_col: tuple[float, float, float, float] | None,
        e_col: tuple[float, float, float, float],
    ) -> None:
        b = [Vec3(r0 * cos_a[k], y0, r0 * sin_a[k]) for k in range(sides)]
        t = [Vec3(r1 * cos_a[k], y1, r1 * sin_a[k]) for k in range(sides)]
        for k in range(sides):
            kn = (k + 1) % sides
            sc = side_col_a if (k % 2 == 0) else side_col_b
            # Outward-facing CCW around +Y (note +Z toward viewer: b[kn]-b[k] x t[k]-b[k] points outward)
            triangles.append((b[k], t[kn], b[kn], sc))
            triangles.append((b[k], t[k], t[kn], sc))
            for p, q in ((b[k], b[kn]), (t[k], t[kn]), (b[k], t[k])):
                edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
                edge_colors.extend(e_col * 2)
        if top_col is not None:
            hub = Vec3(0.0, y1, 0.0)
            for k in range(sides):
                kn = (k + 1) % sides
                triangles.append((hub, t[kn], t[k], top_col))

    # Compact octagonal-feel hexagonal mount collar flush on the cut bulkhead
    add_hex_frustum(
        0.0,
        0.28,
        0.64,
        0.52,
        (0.68, 0.20, 0.26, 1.0),
        (0.56, 0.16, 0.22, 1.0),
        None,
        edge_col,
    )
    # Sloped compact armored cupola dome
    add_hex_frustum(
        0.28,
        0.58,
        0.52,
        0.26,
        (0.96, 0.36, 0.24, 1.0),
        (0.84, 0.28, 0.20, 1.0),
        (1.0, 0.56, 0.28, 1.0),
        edge_col,
    )
    # Short central emitter nozzle pointing straight out of the cut face (+Y)
    add_hex_frustum(
        0.58,
        0.96,
        0.14,
        0.09,
        (1.0, 0.78, 0.36, 1.0),
        (0.94, 0.68, 0.28, 1.0),
        (1.0, 0.96, 0.72, 1.0),
        muzzle_edge_col,
    )

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_heavy_turret_mesh() -> FlatMeshData:
    """Build a reinforced triple-barrel heavy station turret extending along local +Y (outward normal)."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    edge_col = (1.0, 0.84, 0.36, 1.0)

    def add_box_frustum(
        cx: float,
        cz: float,
        y0: float,
        y1: float,
        rx0: float,
        rz0: float,
        rx1: float,
        rz1: float,
        side_col: tuple[float, float, float, float],
        top_col: tuple[float, float, float, float],
    ) -> None:
        b = (
            Vec3(cx - rx0, y0, cz + rz0),
            Vec3(cx + rx0, y0, cz + rz0),
            Vec3(cx + rx0, y0, cz - rz0),
            Vec3(cx - rx0, y0, cz - rz0),
        )
        t = (
            Vec3(cx - rx1, y1, cz + rz1),
            Vec3(cx + rx1, y1, cz + rz1),
            Vec3(cx + rx1, y1, cz - rz1),
            Vec3(cx - rx1, y1, cz - rz1),
        )
        for k in range(4):
            kn = (k + 1) % 4
            triangles.append((b[k], b[kn], t[kn], side_col))
            triangles.append((b[k], t[kn], t[k], side_col))
            for p, q in ((b[k], b[kn]), (t[k], t[kn]), (b[k], t[k])):
                edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
                edge_colors.extend(edge_col * 2)
        triangles.append((t[0], t[1], t[2], top_col))
        triangles.append((t[0], t[2], t[3], top_col))

    # Wide armored bastion plinth & heavy dark-crimson turret bunker
    add_box_frustum(0.0, 0.0, 0.0, 0.72, 1.55, 1.35, 1.25, 1.10, (0.44, 0.16, 0.22, 1.0), (0.64, 0.22, 0.28, 1.0))
    add_box_frustum(0.0, 0.0, 0.72, 1.48, 1.18, 0.96, 0.96, 0.76, (0.86, 0.24, 0.18, 1.0), (1.0, 0.56, 0.22, 1.0))
    # Triple cannon barrels lined up across the turret crown
    for bx, h_top in ((-0.54, 2.72), (0.0, 3.05), (0.54, 2.72)):
        add_box_frustum(bx, 0.0, 1.42, h_top, 0.19, 0.19, 0.13, 0.13, (0.98, 0.70, 0.26, 1.0), (1.0, 0.94, 0.62, 1.0))

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_hull_parasite_mesh() -> FlatMeshData:
    """Build the Stage 4 boss: a giant hull crab with a plain cube for a body (+Y outward, feet below y=0)."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    h = 1.8
    # The feet reach below the mounting point to follow the curve of the hull
    legs = [
        (Vec3(h, 1.5, z_root), Vec3(3.7, 2.4, z_knee), Vec3(5.2, -1.5, z_foot))
        for z_root, z_knee, z_foot in ((1.25, 1.75, 2.2), (0.0, 0.0, 0.0), (-1.25, -1.75, -2.2))
    ]
    _append_crab_body_and_legs(triangles, h, (0.3, 0.3 + 2.0 * h), legs, (0.32, 0.26, 0.14))
    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.82, 0.50, 1.0))


def _moon_facet_color(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    ridges: Sequence[CraterRidge],
    facet_seed: int,
) -> tuple[float, float, float, float]:
    """Compute natural lunar regolith facet shading from elevation, slope, and ridge lift."""
    mx = (a.x + b.x + c.x) / 3.0
    my = (a.y + b.y + c.y) / 3.0
    mz = (a.z + b.z + c.z) / 3.0
    normal = compute_face_normal(a, b, c)
    steepness = max(0.0, 1.0 - max(0.0, normal.y))
    ridge_lift = moon_ridges_elevation(mx, mz, ridges) if ridges else 0.0
    height_t = max(0.0, min(1.0, (my - 0.6) / 11.5))
    ridge_t = max(0.0, min(1.0, ridge_lift / 10.5))

    # Mare basin stays darker slate; crater slopes and crests catch silver-grey moonlight
    base_shade = 0.22 + 0.16 * height_t + 0.14 * ridge_t + 0.08 * steepness
    jitter = 0.94 + 0.12 * (((facet_seed * 7 + 3) % 5) / 4.0)
    shade = max(0.18, min(0.68, base_shade * jitter))
    cool_b = 1.08 - 0.04 * ridge_t
    return (shade, shade * 1.02, shade * cool_b, 1.0)


def _moon_edge_color(p: Vec3, q: Vec3, ridges: Sequence[CraterRidge]) -> tuple[float, float, float, float]:
    """Return subtle basin edge tone blending up to bright ridge-crest highlights on terrain walls."""
    mx = 0.5 * (p.x + q.x)
    my = 0.5 * (p.y + q.y)
    mz = 0.5 * (p.z + q.z)
    ridge_lift = moon_ridges_elevation(mx, mz, ridges) if ridges else 0.0
    t = max(0.0, min(1.0, max((my - 1.2) / 11.0, ridge_lift / 9.5)))
    r = 0.34 + 0.36 * t
    g = 0.38 + 0.38 * t
    b = 0.45 + 0.40 * t
    return (r, g, b, 1.0)


def build_moon_floor_mesh(
    z_start: float = 90.0,
    z_end: float = -1800.0,
    half_width: float = 170.0,
    cols: int = 46,
    rows: int = 280,
    ridges: Sequence[CraterRidge] = (),
) -> FlatMeshData:
    """Build a continuous low-poly lunar terrain where crater rims naturally rise as cover walls."""
    # Concentrate lateral vertex resolution near the flight corridor while spanning wide horizons
    xs: list[float] = []
    for c in range(cols + 1):
        u = -1.0 + (2.0 * c) / cols
        xs.append(half_width * (0.55 * u + 0.45 * (u**3)))
    zs = [z_start + (z_end - z_start) * r / rows for r in range(rows + 1)]
    dz_step = abs(z_end - z_start) / max(1, rows)

    grid: list[list[Vec3]] = []
    for r, z_base in enumerate(zs):
        row_pts: list[Vec3] = []
        for c, x_base in enumerate(xs):
            if 0 < r < rows and 0 < c < cols:
                # Subtle deterministic vertex jitter breaks up artificial grid lines while sampling exact height
                cell_w = 0.5 * (xs[c + 1] - xs[c - 1])
                jx = math.sin(r * 12.9898 + c * 78.233) * cell_w * 0.22
                jz = math.cos(r * 39.346 + c * 11.135) * dz_step * 0.22
                vx = x_base + jx
                vz = z_base + jz
            else:
                vx = x_base
                vz = z_base
            vy = moon_terrain_height(vx, vz, ridges)
            row_pts.append(Vec3(vx, vy, vz))
        grid.append(row_pts)

    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    for r in range(rows):
        for c in range(cols):
            p00 = grid[r][c]
            p10 = grid[r][c + 1]
            p01 = grid[r + 1][c]
            p11 = grid[r + 1][c + 1]
            seed = r * 17 + c * 31
            # Alternate quad diagonals for natural organic low-poly rock facets
            if (r + c) % 2 == 0:
                t1 = (p00, p10, p11)
                t2 = (p00, p11, p01)
                diag = (p00, p11)
            else:
                t1 = (p00, p10, p01)
                t2 = (p10, p11, p01)
                diag = (p10, p01)

            c1 = _moon_facet_color(t1[0], t1[1], t1[2], ridges, seed)
            c2 = _moon_facet_color(t2[0], t2[1], t2[2], ridges, seed + 1)
            triangles.append((t1[0], t1[1], t1[2], c1))
            triangles.append((t2[0], t2[1], t2[2], c2))

            for ep, eq in ((p00, p10), (p00, p01)):
                ec = _moon_edge_color(ep, eq, ridges)
                edge_positions.extend((ep.x, ep.y, ep.z, eq.x, eq.y, eq.z))
                edge_colors.extend(ec * 2)

            # Accentuate diagonal facet ridges on crater slopes and elevated walls
            dm_x = 0.5 * (diag[0].x + diag[1].x)
            dm_z = 0.5 * (diag[0].z + diag[1].z)
            if abs(diag[0].y - diag[1].y) > 0.65 or (ridges and moon_ridges_elevation(dm_x, dm_z, ridges) > 1.0):  # noqa: PLR2004
                ec = _moon_edge_color(diag[0], diag[1], ridges)
                edge_positions.extend((diag[0].x, diag[0].y, diag[0].z, diag[1].x, diag[1].y, diag[1].z))
                edge_colors.extend(ec * 2)

    packed = _pack_flat_triangles(triangles, edge_color=(0.42, 0.46, 0.54, 1.0))
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_crater_wall_mesh(
    width: float = 1.0,
    depth: float = 1.0,
    height: float = 1.0,
) -> FlatMeshData:
    """Build a simple, wide lunar crater wall with a gently raised center arch."""
    hz_base = depth * CRATER_WALL_BASE_Z_RATIO
    hz_top = depth * CRATER_WALL_TOP_Z_RATIO

    # 5 clean symmetric segments: slightly taller broad arch near center, sloping gently toward both edges
    profile = CRATER_WALL_PROFILE

    front_base = [Vec3(rx * width, 0.0, hz_base) for rx, _ in profile]
    front_top = [Vec3(rx * width, rh * height, hz_top) for rx, rh in profile]
    back_top = [Vec3(rx * width, rh * height, -hz_top) for rx, rh in profile]
    back_base = [Vec3(rx * width, 0.0, -hz_base) for rx, _ in profile]

    front_col = (0.44, 0.46, 0.52, 1.0)
    top_col = (0.62, 0.65, 0.70, 1.0)
    back_col = (0.34, 0.36, 0.42, 1.0)
    side_col = (0.38, 0.40, 0.46, 1.0)
    crest_edge = (0.82, 0.88, 0.96, 1.0)
    base_edge = (0.54, 0.58, 0.66, 1.0)

    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    seg_count = len(profile) - 1
    for i in range(seg_count):
        # Front slope (+Z / +Y)
        triangles.append((front_base[i], front_base[i + 1], front_top[i + 1], front_col))
        triangles.append((front_base[i], front_top[i + 1], front_top[i], front_col))
        # Sunlit crest (+Y)
        triangles.append((front_top[i], front_top[i + 1], back_top[i + 1], top_col))
        triangles.append((front_top[i], back_top[i + 1], back_top[i], top_col))
        # Back slope (-Z / +Y)
        triangles.append((back_top[i], back_top[i + 1], back_base[i + 1], back_col))
        triangles.append((back_top[i], back_base[i + 1], back_base[i], back_col))

        for p, q, col in (
            (front_top[i], front_top[i + 1], crest_edge),
            (back_top[i], back_top[i + 1], crest_edge),
            (front_base[i], front_base[i + 1], base_edge),
            (back_base[i], back_base[i + 1], base_edge),
        ):
            edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
            edge_colors.extend(col * 2)

    # Left & right end caps
    triangles.extend(
        (
            (back_base[0], front_base[0], front_top[0], side_col),
            (back_base[0], front_top[0], back_top[0], side_col),
            (front_base[-1], back_base[-1], back_top[-1], side_col),
            (front_base[-1], back_top[-1], front_top[-1], side_col),
        )
    )

    packed = _pack_flat_triangles(triangles, edge_color=base_edge)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_moon_tower_mesh() -> FlatMeshData:
    """Build the colossal lunar laser tower with an unfinished lower bay, internal pillar, and emitter crown."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    base_side = (0.28, 0.30, 0.34, 1.0)
    base_top = (0.36, 0.38, 0.42, 1.0)
    wall_side = (0.34, 0.36, 0.41, 1.0)
    wall_top = (0.44, 0.46, 0.52, 1.0)
    frame_c = (0.46, 0.48, 0.52, 1.0)
    scaffold_c = (0.76, 0.56, 0.24, 1.0)
    pillar_c = (0.62, 0.30, 0.22, 1.0)
    pillar_core = (0.98, 0.48, 0.22, 1.0)
    crown_c = (0.30, 0.32, 0.38, 1.0)
    socket_c = (0.20, 0.22, 0.27, 1.0)
    edge_col = (0.54, 0.60, 0.70, 1.0)
    pillar_edge = (1.0, 0.68, 0.38, 1.0)

    # 1. Heavy foundation plinth embedded into the lunar regolith
    _append_axis_box(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cy=-0.2,
        cz=0.0,
        hx=10.6,
        hy=1.8,
        hz=9.6,
        top_col=base_top,
        side_col=base_side,
        edge_col=edge_col,
    )

    # 2. Rear armored bulkhead and left/right outer structural walls (open on +Z front for panels & lower bay)
    _append_axis_box(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cy=20.0,
        cz=-6.8,
        hx=9.0,
        hy=18.4,
        hz=1.4,
        top_col=wall_top,
        side_col=wall_side,
        edge_col=edge_col,
    )
    for sign in (-1.0, 1.0):
        # Upper full side walls (y = 14.0..38.4)
        _append_axis_box(
            triangles,
            edge_positions,
            edge_colors,
            cx=sign * 8.1,
            cy=26.2,
            cz=0.2,
            hx=1.0,
            hy=12.2,
            hz=7.6,
            top_col=wall_top,
            side_col=wall_side,
            edge_col=edge_col,
        )
        # Lower unfinished corner columns (y = 1.6..14.0) framing the exposed pillar bay
        _append_axis_box(
            triangles,
            edge_positions,
            edge_colors,
            cx=sign * 8.1,
            cy=7.8,
            cz=6.6,
            hx=1.1,
            hy=6.2,
            hz=1.2,
            top_col=frame_c,
            side_col=wall_side,
            edge_col=edge_col,
        )
        _append_axis_box(
            triangles,
            edge_positions,
            edge_colors,
            cx=sign * 8.1,
            cy=7.8,
            cz=-1.6,
            hx=1.0,
            hy=6.2,
            hz=4.2,
            top_col=wall_top,
            side_col=wall_side,
            edge_col=edge_col,
        )
        # Unfinished lower girder stubs (amber construction ribs protruding partially across the bay)
        _append_axis_box(
            triangles,
            edge_positions,
            edge_colors,
            cx=sign * 6.0,
            cy=13.4,
            cz=6.9,
            hx=1.8,
            hy=0.45,
            hz=0.55,
            top_col=scaffold_c,
            side_col=scaffold_c,
            edge_col=edge_col,
        )
        _append_axis_box(
            triangles,
            edge_positions,
            edge_colors,
            cx=sign * 6.3,
            cy=5.2,
            cz=6.9,
            hx=1.4,
            hy=0.38,
            hz=0.45,
            top_col=scaffold_c,
            side_col=scaffold_c,
            edge_col=edge_col,
        )

    # 3. Internal horizontal deck ribs separating the panel bays (visible behind destroyed armor panels)
    for deck_y in (14.2, 22.2, 30.2, 38.2):
        _append_axis_box(
            triangles,
            edge_positions,
            edge_colors,
            cx=0.0,
            cy=deck_y,
            cz=2.0,
            hx=7.8,
            hy=0.45,
            hz=5.2,
            top_col=frame_c,
            side_col=base_side,
            edge_col=edge_col,
        )

    # 4. Internal central structural core pillar spanning from the lower exposed bay up through all panel decks
    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cz=2.6,
        y0=1.6,
        y1=38.4,
        radius=3.1,
        side_col=pillar_c,
        top_col=pillar_core,
        edge_col=pillar_edge,
        sides=8,
    )
    # Glowing energy rings along the internal pillar (exposed at the bottom and revealed when panels blow off)
    for band_y in (5.0, 9.6, 17.8, 26.0, 34.2):
        _append_hex_cylinder(
            triangles,
            edge_positions,
            edge_colors,
            cx=0.0,
            cz=2.6,
            y0=band_y - 0.85,
            y1=band_y + 0.85,
            radius=3.45,
            side_col=pillar_core,
            top_col=pillar_core,
            edge_col=pillar_edge,
            sides=8,
        )

    # 5. Upper laser emitter crown (y = 38.4..42.8) with recessed socket for the destructible top cannon
    _append_axis_box(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cy=40.6,
        cz=0.0,
        hx=9.4,
        hy=2.2,
        hz=8.4,
        top_col=wall_top,
        side_col=crown_c,
        edge_col=edge_col,
    )
    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cz=0.0,
        y0=42.8,
        y1=43.25,
        radius=3.9,
        side_col=crown_c,
        top_col=socket_c,
        edge_col=edge_col,
        sides=8,
    )

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_moon_laser_cannon_mesh() -> FlatMeshData:
    """Build a destructible octagonal lunar laser cannon used atop the tower and at NSEW ground emplacements."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    base_side = (0.28, 0.30, 0.36, 1.0)
    base_top = (0.38, 0.41, 0.48, 1.0)
    collar_c = (0.46, 0.48, 0.55, 1.0)
    emitter_c = (1.0, 0.26, 0.20, 1.0)
    emitter_top = (1.0, 0.46, 0.30, 1.0)
    edge_col = (0.60, 0.66, 0.78, 1.0)
    emitter_edge = (1.0, 0.74, 0.56, 1.0)

    # Heavy grounded octagonal armored pedestal (extends to y = -2.8 so ground emplacements sit flush on slopes)
    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cz=0.0,
        y0=-2.8,
        y1=-0.5,
        radius=3.5,
        side_col=base_side,
        top_col=base_top,
        edge_col=edge_col,
        sides=8,
    )
    # 4 cardinal stabilizer buttresses around the pedestal base
    for bx, bz, hx, hz in (
        (2.8, 0.0, 1.0, 0.72),
        (-2.8, 0.0, 1.0, 0.72),
        (0.0, 2.8, 0.72, 1.0),
        (0.0, -2.8, 0.72, 1.0),
    ):
        _append_axis_box(
            triangles,
            edge_positions,
            edge_colors,
            cx=bx,
            cy=-1.75,
            cz=bz,
            hx=hx,
            hy=1.05,
            hz=hz,
            top_col=collar_c,
            side_col=base_side,
            edge_col=edge_col,
        )
    # Raised octagonal emitter collar
    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cz=0.0,
        y0=-0.5,
        y1=0.45,
        radius=2.95,
        side_col=collar_c,
        top_col=base_top,
        edge_col=edge_col,
        sides=8,
    )
    # Prominent glowing crimson laser emitter core matching the tower's weapon signature
    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cz=0.0,
        y0=0.45,
        y1=2.45,
        radius=2.45,
        side_col=emitter_c,
        top_col=emitter_top,
        edge_col=emitter_edge,
        sides=8,
    )

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_moon_tower_panel_mesh() -> FlatMeshData:
    """Build one removable outer armor panel covering a section of the lunar tower's front facade."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    plate_side = (0.36, 0.40, 0.47, 1.0)
    plate_top = (0.48, 0.53, 0.62, 1.0)
    trim_c = (0.56, 0.62, 0.72, 1.0)
    edge_col = (0.72, 0.82, 0.96, 1.0)

    # Main heavy armor slab (8.1m wide x 7.2m tall x 1.0m thick)
    _append_axis_box(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cy=0.0,
        cz=0.0,
        hx=4.05,
        hy=3.60,
        hz=0.50,
        top_col=plate_top,
        side_col=plate_side,
        edge_col=edge_col,
    )
    # Raised outer bevel plate for clear segmented armor readability
    _append_axis_box(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cy=0.0,
        cz=0.55,
        hx=3.25,
        hy=2.75,
        hz=0.22,
        top_col=trim_c,
        side_col=plate_top,
        edge_col=edge_col,
    )

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_moon_tower_pillar_mesh() -> FlatMeshData:
    """Build a glowing exposed internal pillar target segment inside the lunar tower."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    core_hot = (1.0, 0.50, 0.18, 1.0)
    core_bright = (1.0, 0.82, 0.34, 1.0)
    rib_c = (0.54, 0.28, 0.24, 1.0)
    edge_col = (1.0, 0.88, 0.56, 1.0)

    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cz=0.0,
        y0=-2.6,
        y1=2.6,
        radius=1.75,
        side_col=core_hot,
        top_col=core_bright,
        edge_col=edge_col,
        sides=8,
    )
    for ry in (-1.5, 1.5):
        _append_hex_cylinder(
            triangles,
            edge_positions,
            edge_colors,
            cx=0.0,
            cz=0.0,
            y0=ry - 0.38,
            y1=ry + 0.38,
            radius=2.10,
            side_col=rib_c,
            top_col=core_bright,
            edge_col=edge_col,
            sides=8,
        )

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def _append_axis_box(
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]],
    edge_positions: list[float],
    edge_colors: list[float],
    *,
    cx: float,
    cy: float,
    cz: float,
    hx: float,
    hy: float,
    hz: float,
    top_col: tuple[float, float, float, float],
    side_col: tuple[float, float, float, float],
    edge_col: tuple[float, float, float, float],
) -> None:
    """Append an axis-aligned box and its 12 perimeter edges to mesh buffers."""
    b = (
        Vec3(cx - hx, cy - hy, cz + hz),
        Vec3(cx + hx, cy - hy, cz + hz),
        Vec3(cx + hx, cy - hy, cz - hz),
        Vec3(cx - hx, cy - hy, cz - hz),
    )
    t = (
        Vec3(cx - hx, cy + hy, cz + hz),
        Vec3(cx + hx, cy + hy, cz + hz),
        Vec3(cx + hx, cy + hy, cz - hz),
        Vec3(cx - hx, cy + hy, cz - hz),
    )
    for k in range(4):
        kn = (k + 1) % 4
        triangles.append((b[k], b[kn], t[kn], side_col))
        triangles.append((b[k], t[kn], t[k], side_col))
        for p, q in ((b[k], b[kn]), (t[k], t[kn]), (b[k], t[k])):
            edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
            edge_colors.extend(edge_col * 2)
    triangles.append((t[0], t[1], t[2], top_col))
    triangles.append((t[0], t[2], t[3], top_col))
    triangles.append((b[0], b[2], b[1], side_col))
    triangles.append((b[0], b[3], b[2], side_col))


def _append_hex_cylinder(
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]],
    edge_positions: list[float],
    edge_colors: list[float],
    *,
    cx: float,
    cz: float,
    y0: float,
    y1: float,
    radius: float,
    side_col: tuple[float, float, float, float],
    top_col: tuple[float, float, float, float],
    edge_col: tuple[float, float, float, float],
    sides: int = 6,
) -> None:
    """Append a vertical faceted cylinder/silo and its rim edges."""
    bot = [
        Vec3(cx + math.cos((math.tau * i) / sides) * radius, y0, cz + math.sin((math.tau * i) / sides) * radius)
        for i in range(sides)
    ]
    top = [
        Vec3(cx + math.cos((math.tau * i) / sides) * radius, y1, cz + math.sin((math.tau * i) / sides) * radius)
        for i in range(sides)
    ]
    top_c = Vec3(cx, y1, cz)
    for i in range(sides):
        j = (i + 1) % sides
        triangles.append((bot[i], top[i], top[j], side_col))
        triangles.append((bot[i], top[j], bot[j], side_col))
        triangles.append((top_c, top[j], top[i], top_col))
        for p, q in ((top[i], top[j]), (bot[i], bot[j]), (bot[i], top[i])):
            edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
            edge_colors.extend(edge_col * 2)


def build_moon_refinery_mesh() -> FlatMeshData:
    """Build a small unarmed lunar extraction plant (pad, housing, twin silos, duct, exhaust stack)."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    pad_side = (0.34, 0.37, 0.42, 1.0)
    pad_top = (0.44, 0.48, 0.54, 1.0)
    hull_side = (0.50, 0.56, 0.64, 1.0)
    hull_top = (0.64, 0.70, 0.78, 1.0)
    silo_side = (0.68, 0.71, 0.75, 1.0)
    silo_top = (0.82, 0.85, 0.88, 1.0)
    amber_c = (0.94, 0.68, 0.24, 1.0)
    pipe_c = (0.46, 0.52, 0.60, 1.0)
    edge_col = (0.72, 0.84, 0.96, 1.0)

    # Embedded foundation pad (extends down to y=-0.70 so slopes never leave floating corners)
    _append_axis_box(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cy=-0.18,
        cz=0.0,
        hx=2.20,
        hy=0.52,
        hz=1.65,
        top_col=pad_top,
        side_col=pad_side,
        edge_col=(0.56, 0.64, 0.74, 1.0),
    )
    # Main processing block (left half)
    _append_axis_box(
        triangles,
        edge_positions,
        edge_colors,
        cx=-0.78,
        cy=1.05,
        cz=0.05,
        hx=1.05,
        hy=0.72,
        hz=1.05,
        top_col=hull_top,
        side_col=hull_side,
        edge_col=edge_col,
    )
    # Twin cylindrical storage silos (right half) with amber industrial trim caps
    for sz in (-0.68, 0.68):
        _append_hex_cylinder(
            triangles,
            edge_positions,
            edge_colors,
            cx=1.05,
            cz=sz,
            y0=0.32,
            y1=2.05,
            radius=0.54,
            side_col=silo_side,
            top_col=silo_top,
            edge_col=edge_col,
        )
        _append_hex_cylinder(
            triangles,
            edge_positions,
            edge_colors,
            cx=1.05,
            cz=sz,
            y0=2.05,
            y1=2.24,
            radius=0.40,
            side_col=amber_c,
            top_col=amber_c,
            edge_col=(1.0, 0.84, 0.48, 1.0),
        )
    # Overhead transfer conduit linking processing block to the twin silos
    _append_axis_box(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.18,
        cy=1.42,
        cz=0.0,
        hx=0.88,
        hy=0.18,
        hz=0.22,
        top_col=pipe_c,
        side_col=pipe_c,
        edge_col=edge_col,
    )
    # Compact exhaust vent stack + warm beacon tip
    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=-1.30,
        cz=-0.45,
        y0=1.75,
        y1=2.82,
        radius=0.20,
        side_col=pad_top,
        top_col=amber_c,
        edge_col=edge_col,
    )

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_moon_collector_mesh() -> FlatMeshData:
    """Build a small unarmed lunar solar/thermal relay plant with angled collector wings."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    pad_side = (0.34, 0.37, 0.42, 1.0)
    pad_top = (0.45, 0.49, 0.55, 1.0)
    core_side = (0.56, 0.62, 0.70, 1.0)
    core_top = (0.74, 0.80, 0.86, 1.0)
    cyan_band = (0.32, 0.86, 0.94, 1.0)
    panel_top = (0.24, 0.42, 0.64, 1.0)
    panel_bot = (0.30, 0.35, 0.42, 1.0)
    edge_col = (0.70, 0.86, 1.0, 1.0)

    # Embedded hexagonal base pad
    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cz=0.0,
        y0=-0.70,
        y1=0.34,
        radius=1.95,
        side_col=pad_side,
        top_col=pad_top,
        edge_col=(0.56, 0.64, 0.74, 1.0),
    )
    # Central compact generator housing + cyan status band
    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cz=0.0,
        y0=0.34,
        y1=1.42,
        radius=0.92,
        side_col=core_side,
        top_col=core_top,
        edge_col=edge_col,
    )
    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cz=0.0,
        y0=1.42,
        y1=1.68,
        radius=0.76,
        side_col=cyan_band,
        top_col=core_top,
        edge_col=(0.68, 0.96, 1.0, 1.0),
    )
    # Twin low angled solar/thermal collector arrays flanking the core
    for sign in (-1.0, 1.0):
        _append_axis_box(
            triangles,
            edge_positions,
            edge_colors,
            cx=sign * 1.65,
            cy=0.78,
            cz=0.0,
            hx=0.16,
            hy=0.52,
            hz=0.16,
            top_col=pad_top,
            side_col=pad_side,
            edge_col=edge_col,
        )
        p0 = Vec3(sign * 0.92, 1.38, 1.10)
        p1 = Vec3(sign * 2.55, 1.85, 1.10)
        p2 = Vec3(sign * 2.55, 1.85, -1.10)
        p3 = Vec3(sign * 0.92, 1.38, -1.10)
        if sign > 0.0:
            triangles.append((p0, p1, p2, panel_top))
            triangles.append((p0, p2, p3, panel_top))
            triangles.append((p0, p2, p1, panel_bot))
            triangles.append((p0, p3, p2, panel_bot))
        else:
            triangles.append((p1, p0, p3, panel_top))
            triangles.append((p1, p3, p2, panel_top))
            triangles.append((p1, p3, p0, panel_bot))
            triangles.append((p1, p2, p3, panel_bot))
        for a, b in ((p0, p1), (p1, p2), (p2, p3), (p3, p0)):
            edge_positions.extend((a.x, a.y, a.z, b.x, b.y, b.z))
            edge_colors.extend(edge_col * 2)
    # Small telemetry mast on top
    _append_axis_box(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cy=2.12,
        cz=0.0,
        hx=0.12,
        hy=0.46,
        hz=0.12,
        top_col=cyan_band,
        side_col=core_top,
        edge_col=edge_col,
    )

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_moon_tank_mesh() -> FlatMeshData:
    """Build a tiny rounded 4-legged lunar patrol tank with a compact autocannon (feet at y=0)."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    hull_top = (0.78, 0.80, 0.68, 1.0)
    hull_mid = (0.64, 0.68, 0.56, 1.0)
    hull_bot = (0.46, 0.50, 0.44, 1.0)
    leg_c = (0.44, 0.48, 0.52, 1.0)
    joint_c = (0.92, 0.66, 0.24, 1.0)
    visor_c = (0.20, 0.34, 0.44, 1.0)
    gun_c = (0.34, 0.38, 0.44, 1.0)
    edge_col = (0.84, 0.90, 0.78, 1.0)

    def add_limb(
        p0: Vec3,
        p1: Vec3,
        r0: float,
        r1: float,
        col: tuple[float, float, float, float],
    ) -> None:
        delta = p1 - p0
        if delta.length() < 1e-5:  # noqa: PLR2004
            return
        axis = delta.normalize()
        ref = Vec3(0.0, 1.0, 0.0) if abs(axis.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
        side = axis.cross(ref).normalize()
        up_l = side.cross(axis).normalize()
        dirs = (side, up_l, side * -1.0, up_l * -1.0)
        b_pts = [p0 + d * r0 for d in dirs]
        t_pts = [p1 + d * r1 for d in dirs]
        for k in range(4):
            kn = (k + 1) % 4
            triangles.append((b_pts[k], b_pts[kn], t_pts[kn], col))
            triangles.append((b_pts[k], t_pts[kn], t_pts[k], col))
            edge_positions.extend((b_pts[k].x, b_pts[k].y, b_pts[k].z, t_pts[k].x, t_pts[k].y, t_pts[k].z))
            edge_colors.extend(edge_col * 2)
        triangles.append((t_pts[0], t_pts[1], t_pts[2], col))
        triangles.append((t_pts[0], t_pts[2], t_pts[3], col))
        triangles.append((b_pts[0], b_pts[2], b_pts[1], col))
        triangles.append((b_pts[0], b_pts[3], b_pts[2], col))

    # Rounded low-poly dome/ovoid body centered at y=0.62 (rx=0.62, ry=0.46, rz=0.66)
    cy = 0.62
    rx, ry, rz = 0.62, 0.46, 0.66
    rings = 4
    segs = 8
    ring_pts: list[list[Vec3]] = []
    for r_idx in range(1, rings):
        phi = (math.pi * r_idx) / rings
        sp = math.sin(phi)
        cp = math.cos(phi)
        row = [
            Vec3(
                math.sin((math.tau * s_idx) / segs) * sp * rx,
                cy + cp * ry,
                math.cos((math.tau * s_idx) / segs) * sp * rz,
            )
            for s_idx in range(segs)
        ]
        ring_pts.append(row)
    north = Vec3(0.0, cy + ry, 0.0)
    south = Vec3(0.0, cy - ry, 0.0)

    for s_idx in range(segs):
        sn = (s_idx + 1) % segs
        # Upper cap
        triangles.append((north, ring_pts[0][s_idx], ring_pts[0][sn], hull_top))
        edge_positions.extend(
            (
                ring_pts[0][s_idx].x,
                ring_pts[0][s_idx].y,
                ring_pts[0][s_idx].z,
                ring_pts[0][sn].x,
                ring_pts[0][sn].y,
                ring_pts[0][sn].z,
            )
        )
        edge_colors.extend(edge_col * 2)
        # Middle latitude bands
        for b_idx in range(len(ring_pts) - 1):
            p00 = ring_pts[b_idx][s_idx]
            p01 = ring_pts[b_idx][sn]
            p10 = ring_pts[b_idx + 1][s_idx]
            p11 = ring_pts[b_idx + 1][sn]
            band_col = hull_mid if b_idx == 0 else hull_bot
            triangles.append((p00, p10, p11, band_col))
            triangles.append((p00, p11, p01, band_col))
            edge_positions.extend((p10.x, p10.y, p10.z, p11.x, p11.y, p11.z))
            edge_colors.extend(edge_col * 2)
        # Lower cap
        triangles.append((south, ring_pts[-1][sn], ring_pts[-1][s_idx], hull_bot))

    # Small rounded top hatch cap
    _append_hex_cylinder(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cz=-0.04,
        y0=cy + ry - 0.04,
        y1=cy + ry + 0.10,
        radius=0.26,
        side_col=joint_c,
        top_col=hull_top,
        edge_col=edge_col,
    )
    # Front optical sensor visor (+Z)
    _append_axis_box(
        triangles,
        edge_positions,
        edge_colors,
        cx=0.0,
        cy=0.72,
        cz=0.58,
        hx=0.22,
        hy=0.09,
        hz=0.10,
        top_col=visor_c,
        side_col=visor_c,
        edge_col=(0.56, 0.88, 0.98, 1.0),
    )
    # Compact upward-angled autocannon barrel protruding forward (+Z, slightly +Y)
    add_limb(Vec3(0.0, 0.66, 0.56), Vec3(0.0, 0.84, 1.24), 0.085, 0.055, gun_c)
    add_limb(Vec3(0.0, 0.82, 1.16), Vec3(0.0, 0.86, 1.30), 0.075, 0.070, joint_c)

    # 4 articulated spider-like tank legs at diagonal corners gripping the lunar floor (y=0)
    for deg in (42.0, 138.0, -138.0, -42.0):
        rad = math.radians(deg)
        sx, sz = math.sin(rad), math.cos(rad)
        hip = Vec3(sx * 0.48, 0.50, sz * 0.52)
        knee = Vec3(sx * 0.88, 0.58, sz * 0.92)
        foot = Vec3(sx * 1.02, 0.0, sz * 1.06)
        add_limb(hip, knee, 0.085, 0.070, leg_c)
        add_limb(knee, foot, 0.070, 0.050, leg_c)
        # Small amber knee joint cap
        _append_axis_box(
            triangles,
            edge_positions,
            edge_colors,
            cx=knee.x,
            cy=knee.y,
            cz=knee.z,
            hx=0.08,
            hy=0.08,
            hz=0.08,
            top_col=joint_c,
            side_col=joint_c,
            edge_col=edge_col,
        )

    packed = _pack_flat_triangles(triangles, edge_color=edge_col)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_impact_marker_mesh(segments: int = 24) -> LineMeshData:
    """Build a unit-radius XY-plane warning target ring + crosshair for predicted laser impacts."""
    ring_col = (1.0, 0.28, 0.20, 0.95)
    tick_col = (1.0, 0.72, 0.30, 1.0)
    positions: list[float] = []
    colors: list[float] = []

    for i in range(segments):
        a0 = (2.0 * math.pi * i) / segments
        a1 = (2.0 * math.pi * (i + 1)) / segments
        positions.extend((math.cos(a0), math.sin(a0), 0.0, math.cos(a1), math.sin(a1), 0.0))
        colors.extend(ring_col * 2)

    # 4 crisp crosshair ticks extending inward & outward
    for dx, dy in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        positions.extend((dx * 0.45, dy * 0.45, 0.0, dx * 1.28, dy * 1.28, 0.0))
        colors.extend(tick_col * 2)

    return LineMeshData(positions=tuple(positions), colors=tuple(colors))


def build_dome_mesh(
    radius: float = 96.0,
    wall_height: float = 28.0,
    dome_height: float = 52.0,
    segments: int = 24,
    rings: int = 6,
    oculus_radius: float = 14.0,
) -> FlatMeshData:
    """Build an inward-facing subterranean drum/dome with vaulted ceiling ribs and central shaft opening."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []

    wall_col_a = (0.30, 0.28, 0.34, 1.0)
    wall_col_b = (0.24, 0.23, 0.28, 1.0)
    floor_col_a = (0.22, 0.22, 0.26, 1.0)
    floor_col_b = (0.18, 0.18, 0.22, 1.0)
    rib_edge = (0.82, 0.62, 0.56, 1.0)
    floor_edge = (0.56, 0.50, 0.54, 1.0)
    opening_edge = (1.0, 0.78, 0.56, 1.0)

    cos_t = [math.cos((2.0 * math.pi * s) / segments) for s in range(segments)]
    sin_t = [math.sin((2.0 * math.pi * s) / segments) for s in range(segments)]

    # Build drum elevation profile from floor outer rim (y=0) up vertical drum wall and arching to oculus_radius
    oculus_r = min(oculus_radius, radius * 0.45)
    profile: list[tuple[float, float]] = [
        (radius, 0.0),
        (radius, wall_height * 0.5),
        (radius, wall_height),
    ]
    for r_idx in range(1, rings + 1):
        phi = (math.pi * 0.5 * r_idx) / rings
        r_ring = oculus_r + (radius - oculus_r) * math.cos(phi)
        y_ring = wall_height + dome_height * math.sin(phi)
        profile.append((r_ring, y_ring))

    # Interior vaulted dome & cylindrical drum wall quads (inward-facing CCW normals toward origin)
    for lvl in range(len(profile) - 1):
        r0, y0 = profile[lvl]
        r1, y1 = profile[lvl + 1]
        for s in range(segments):
            sn = (s + 1) % segments
            p00 = Vec3(r0 * cos_t[s], y0, r0 * sin_t[s])
            p10 = Vec3(r0 * cos_t[sn], y0, r0 * sin_t[sn])
            p01 = Vec3(r1 * cos_t[s], y1, r1 * sin_t[s])
            p11 = Vec3(r1 * cos_t[sn], y1, r1 * sin_t[sn])
            col = wall_col_a if ((lvl + s) % 2 == 0) else wall_col_b
            # Facing inward: at a=0, (p10-p00)=+Z and (p01-p00)=+Y -> (+Z)x(+Y) = -X (inward toward origin)
            triangles.append((p00, p10, p11, col))
            triangles.append((p00, p11, p01, col))
            edge_positions.extend((p00.x, p00.y, p00.z, p10.x, p10.y, p10.z))
            edge_colors.extend(rib_edge * 2)
            edge_positions.extend((p00.x, p00.y, p00.z, p01.x, p01.y, p01.z))
            edge_colors.extend(rib_edge * 2)
            if lvl == len(profile) - 2:
                edge_positions.extend((p01.x, p01.y, p01.z, p11.x, p11.y, p11.z))
                edge_colors.extend(opening_edge * 2)

    # Annular cavern floor (y=0, upward +Y normals) with central descent shaft opening (inner_r = oculus_r)
    floor_bands = 4
    floor_radii = tuple(oculus_r + (radius - oculus_r) * (i / floor_bands) for i in range(floor_bands + 1))
    for fi in range(len(floor_radii) - 1):
        ri = floor_radii[fi]
        ro = floor_radii[fi + 1]
        inner_col = opening_edge if fi == 0 else floor_edge
        for s in range(segments):
            sn = (s + 1) % segments
            pi0 = Vec3(ri * cos_t[s], 0.0, ri * sin_t[s])
            pi1 = Vec3(ri * cos_t[sn], 0.0, ri * sin_t[sn])
            po0 = Vec3(ro * cos_t[s], 0.0, ro * sin_t[s])
            po1 = Vec3(ro * cos_t[sn], 0.0, ro * sin_t[sn])
            fcol = floor_col_a if ((fi + s) % 2 == 0) else floor_col_b
            # Upward +Y normal: radial_out x (+theta) points -Y in XZ(cos,sin), so (pi0, po1, po0) points +Y
            triangles.append((pi0, po1, po0, fcol))
            triangles.append((pi0, pi1, po1, fcol))
            edge_positions.extend((pi0.x, pi0.y, pi0.z, pi1.x, pi1.y, pi1.z))
            edge_colors.extend(inner_col * 2)
            edge_positions.extend((pi0.x, pi0.y, pi0.z, po0.x, po0.y, po0.z))
            edge_colors.extend(floor_edge * 2)

    packed = _pack_flat_triangles(triangles, edge_color=rib_edge)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_shaft_mesh(radius: float, height: float, opening_radius: float, rows: int, rail_depth: float) -> FlatMeshData:
    """Build a deep inward-facing cylinder with a round opening in its ceiling and upright gun rails on its wall."""
    triangles: list[Triangle] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    rib_edge = (0.82, 0.50, 0.46, 1.0)
    rail_edge = (1.0, 0.66, 0.40, 1.0)
    segments = rows * 4
    up = Vec3(0.0, 1.0, 0.0)

    def add_quad(
        corners: tuple[Vec3, Vec3, Vec3, Vec3], facing: Vec3, color: tuple[float, float, float, float]
    ) -> None:
        a, b, c, d = corners
        if (b - a).cross(c - a).dot(facing) < 0.0:
            b, d = d, b
        triangles.extend(((a, b, c, color), (a, c, d, color)))

    def add_edge(a: Vec3, b: Vec3, color: tuple[float, float, float, float]) -> None:
        edge_positions.extend((a.x, a.y, a.z, b.x, b.y, b.z))
        edge_colors.extend(color * 2)

    ring = [Vec3(math.cos(math.tau * k / segments), 0.0, math.sin(math.tau * k / segments)) for k in range(segments)]
    bands = max(2, round(height / 18.0))
    for band in range(bands):
        y0, y1 = height * band / bands, height * (band + 1) / bands
        glow = 0.25 + 0.75 * min(1.0, (band + 1) / (bands * 0.6))  # Fades into the dark toward the bottom
        for k in range(segments):
            p, q = ring[k] * radius, ring[(k + 1) % segments] * radius
            shade = glow * (1.0 if (band + k) % 2 else 0.82)
            add_quad(
                (p + up * y0, q + up * y0, q + up * y1, p + up * y1),
                (p + q) * -1.0,
                (0.30 * shade, 0.27 * shade, 0.33 * shade, 1.0),
            )
            dim = (rib_edge[0] * glow, rib_edge[1] * glow, rib_edge[2] * glow, 1.0)
            add_edge(p + up * y1, q + up * y1, dim)
            if k % 2:
                add_edge(p + up * y0, p + up * y1, dim)
        for row in range(rows):
            out = ring[row * 4]
            side = Vec3(-out.z, 0.0, out.x) * 1.7
            front = out * (radius - rail_depth)
            back = out * (radius + 0.5)
            color = (0.52 * glow, 0.32 * glow, 0.30 * glow, 1.0)
            add_quad(
                (front - side + up * y0, front + side + up * y0, front + side + up * y1, front - side + up * y1),
                out * -1.0,
                color,
            )
            for sign in (-1.0, 1.0):
                f, b = front + side * sign, back + side * sign
                add_quad((f + up * y0, b + up * y0, b + up * y1, f + up * y1), side * sign, color)
                add_edge(f + up * y0, f + up * y1, (rail_edge[0] * glow, rail_edge[1] * glow, rail_edge[2] * glow, 1.0))

    top = up * height
    for k in range(segments):
        p, q = ring[k], ring[(k + 1) % segments]
        add_quad(
            (p * opening_radius + top, q * opening_radius + top, q * radius + top, p * radius + top),
            up * -1.0,
            (0.24, 0.21, 0.26, 1.0),
        )
        add_edge(p * opening_radius + top, q * opening_radius + top, (1.0, 0.78, 0.56, 1.0))
        triangles.append((Vec3(0.0, 0.0, 0.0), q * radius, p * radius, (0.03, 0.015, 0.02, 1.0)))

    packed = _pack_flat_triangles(triangles, edge_color=rib_edge)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_square_room_mesh(
    half_width: float, height: float, opening_radius: float, roof_thickness: float = 2.0
) -> FlatMeshData:
    """Build an inward-facing square hall with round openings in the floor and ceiling, and its roof seen from above."""
    triangles: list[Triangle] = []
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    rib_edge = (0.82, 0.62, 0.56, 1.0)
    floor_edge = (0.56, 0.50, 0.54, 1.0)
    opening_edge = (1.0, 0.78, 0.56, 1.0)
    wall_colors = ((0.30, 0.28, 0.34, 1.0), (0.24, 0.23, 0.28, 1.0))
    floor_colors = ((0.22, 0.22, 0.26, 1.0), (0.18, 0.18, 0.22, 1.0))

    def add_quad(
        corners: tuple[Vec3, Vec3, Vec3, Vec3], inward: Vec3, color: tuple[float, float, float, float]
    ) -> None:
        a, b, c, d = corners
        if (b - a).cross(c - a).dot(inward) < 0.0:
            b, d = d, b
        triangles.extend(((a, b, c, color), (a, c, d, color)))

    def add_edge(a: Vec3, b: Vec3, color: tuple[float, float, float, float]) -> None:
        edge_positions.extend((a.x, a.y, a.z, b.x, b.y, b.z))
        edge_colors.extend(color * 2)

    cells = 10
    step = 2.0 * half_width / cells
    lines = [-half_width + step * i for i in range(cells + 1)]
    hub = step  # The four middle cells make way for the opening
    for y, inward, colors, edge in (
        (0.0, Vec3(0.0, 1.0, 0.0), floor_colors, floor_edge),
        (height, Vec3(0.0, -1.0, 0.0), wall_colors, rib_edge),
        (height + roof_thickness, Vec3(0.0, 1.0, 0.0), wall_colors, floor_edge),
    ):
        for i in range(cells):
            for j in range(cells):
                x0, x1, z0, z1 = lines[i], lines[i + 1], lines[j], lines[j + 1]
                if max(abs(x0 + x1), abs(z0 + z1)) * 0.5 < hub:
                    continue
                corners = (Vec3(x0, y, z0), Vec3(x1, y, z0), Vec3(x1, y, z1), Vec3(x0, y, z1))
                add_quad(corners, inward, colors[(i + j) % 2])
                for k in range(4):
                    add_edge(corners[k], corners[(k + 1) % 4], edge)
        sides = 32  # A multiple of 8, so that the corners of the hub are hit
        inner: list[Vec3] = []
        outer: list[Vec3] = []
        for k in range(sides):
            ca, sa = math.cos(math.tau * k / sides), math.sin(math.tau * k / sides)
            to_square = hub / max(abs(ca), abs(sa))
            inner.append(Vec3(ca * opening_radius, y, sa * opening_radius))
            outer.append(Vec3(ca * to_square, y, sa * to_square))
        for k in range(sides):
            n = (k + 1) % sides
            add_quad((inner[k], outer[k], outer[n], inner[n]), inward, colors[0])
            add_edge(inner[k], inner[n], opening_edge)
            if y == height:
                # Glowing rim through the thickness of the roof
                up = Vec3(0.0, roof_thickness, 0.0)
                add_quad((inner[k], inner[n], inner[n] + up, inner[k] + up), inner[k] * -1.0, (0.62, 0.36, 0.26, 1.0))

    for side in (-1.0, 1.0):
        for i in range(cells):
            for level in range(2):
                y0, y1 = height * 0.5 * level, height * 0.5 * (level + 1)
                a0, a1 = lines[i], lines[i + 1]
                w = side * half_width
                color = wall_colors[(i + level) % 2]
                for corners, inward in (
                    ((Vec3(w, y0, a0), Vec3(w, y0, a1), Vec3(w, y1, a1), Vec3(w, y1, a0)), Vec3(-side, 0.0, 0.0)),
                    ((Vec3(a0, y0, w), Vec3(a1, y0, w), Vec3(a1, y1, w), Vec3(a0, y1, w)), Vec3(0.0, 0.0, -side)),
                ):
                    add_quad(corners, inward, color)
                    for k in range(4):
                        add_edge(corners[k], corners[(k + 1) % 4], rib_edge)

    packed = _pack_flat_triangles(triangles, edge_color=rib_edge)
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_boss_core_mesh() -> FlatMeshData:
    """Build an imposing multi-faceted armored boss core with glowing inner vents."""
    # Central armored octahedral core + 4 heavy angular armor fins
    top = Vec3(0.0, 1.35, 0.0)
    bot = Vec3(0.0, -1.35, 0.0)
    px = Vec3(1.15, 0.0, 0.0)
    nx = Vec3(-1.15, 0.0, 0.0)
    pz = Vec3(0.0, 0.0, 1.15)
    nz = Vec3(0.0, 0.0, -1.15)

    core_hi = (1.0, 0.32, 0.22, 1.0)
    core_lo = (0.72, 0.16, 0.24, 1.0)
    armor_c = (0.38, 0.40, 0.48, 1.0)
    armor_hi = (0.54, 0.56, 0.66, 1.0)

    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = [
        (top, pz, px, core_hi),
        (top, px, nz, core_lo),
        (top, nz, nx, core_hi),
        (top, nx, pz, core_lo),
        (bot, px, pz, core_lo),
        (bot, nz, px, core_hi),
        (bot, nx, nz, core_lo),
        (bot, pz, nx, core_hi),
    ]

    # 4 heavy angled armored carapace blades around the equator
    for angle_deg in (45.0, 135.0, 225.0, 315.0):
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        tx, tz = -sa, ca
        outer = Vec3(ca * 1.95, 0.0, sa * 1.95)
        inner_t = Vec3(ca * 0.70, 0.85, sa * 0.70)
        inner_b = Vec3(ca * 0.70, -0.85, sa * 0.70)
        side_l = Vec3(ca * 1.25 + tx * 0.52, 0.0, sa * 1.25 + tz * 0.52)
        side_r = Vec3(ca * 1.25 - tx * 0.52, 0.0, sa * 1.25 - tz * 0.52)
        triangles.extend(
            (
                (inner_t, side_l, outer, armor_hi),
                (inner_t, outer, side_r, armor_c),
                (inner_b, outer, side_l, armor_c),
                (inner_b, side_r, outer, armor_hi),
            )
        )

    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.62, 0.32, 1.0))


def build_boss_pod_mesh() -> FlatMeshData:
    """Build a compact orbiting armored boss weapon pod."""
    top = Vec3(0.0, 1.0, 0.0)
    bot = Vec3(0.0, -1.0, 0.0)
    px = Vec3(0.9, 0.0, 0.0)
    nx = Vec3(-0.9, 0.0, 0.0)
    pz = Vec3(0.0, 0.0, 0.9)
    nz = Vec3(0.0, 0.0, -0.9)

    c1 = (1.0, 0.58, 0.18, 1.0)
    c2 = (0.82, 0.28, 0.22, 1.0)
    triangles = [
        (top, pz, px, c1),
        (top, px, nz, c2),
        (top, nz, nx, c1),
        (top, nx, pz, c2),
        (bot, px, pz, c2),
        (bot, nz, px, c1),
        (bot, nx, nz, c2),
        (bot, pz, nx, c1),
    ]
    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.85, 0.42, 1.0))


OCTAHEDRON_VERTICES: tuple[Vec3, ...] = (
    Vec3(1.0, 0.0, 0.0),  # 0: +X
    Vec3(-1.0, 0.0, 0.0),  # 1: -X
    Vec3(0.0, 1.0, 0.0),  # 2: +Y
    Vec3(0.0, -1.0, 0.0),  # 3: -Y
    Vec3(0.0, 0.0, 1.0),  # 4: +Z
    Vec3(0.0, 0.0, -1.0),  # 5: -Z
)
OCTAHEDRON_FACES: tuple[tuple[int, int, int], ...] = (
    (0, 2, 4),
    (2, 1, 4),
    (1, 3, 4),
    (3, 0, 4),
    (2, 0, 5),
    (1, 2, 5),
    (3, 1, 5),
    (0, 3, 5),
)
OCTAHEDRON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 2),
    (2, 1),
    (1, 3),
    (3, 0),
    (0, 4),
    (1, 4),
    (2, 4),
    (3, 4),
    (0, 5),
    (1, 5),
    (2, 5),
    (3, 5),
)


def build_beacon_carrier_mesh() -> FlatMeshData:
    """Build the Stage 1 Beacon-Layer Mothership hull with a glowing amber beacon launch bay."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []

    hull_hi = (0.44, 0.50, 0.62, 1.0)
    hull_md = (0.30, 0.35, 0.46, 1.0)
    hull_dk = (0.20, 0.24, 0.32, 1.0)
    bay_glow = (1.0, 0.68, 0.20, 1.0)
    bay_core = (1.0, 0.90, 0.48, 1.0)
    trim_c = (0.86, 0.48, 0.22, 1.0)

    # Octagonal armored mothership drum along Z (front +Z launch bay, rear -Z engine block)
    segments = 8
    r_front = 1.05
    r_mid = 1.48
    r_rear = 0.92
    z_front = 1.55
    z_mid_f = 0.55
    z_mid_b = -0.75
    z_rear = -1.65

    cos_t = [math.cos((2.0 * math.pi * i) / segments + math.pi / 8.0) for i in range(segments)]
    sin_t = [math.sin((2.0 * math.pi * i) / segments + math.pi / 8.0) for i in range(segments)]

    rings = [
        [Vec3(r_front * cos_t[i], r_front * sin_t[i], z_front) for i in range(segments)],
        [Vec3(r_mid * cos_t[i], r_mid * sin_t[i], z_mid_f) for i in range(segments)],
        [Vec3(r_mid * cos_t[i], r_mid * sin_t[i], z_mid_b) for i in range(segments)],
        [Vec3(r_rear * cos_t[i], r_rear * sin_t[i], z_rear) for i in range(segments)],
    ]

    for lvl in range(len(rings) - 1):
        r0 = rings[lvl]
        r1 = rings[lvl + 1]
        for i in range(segments):
            inext = (i + 1) % segments
            col = trim_c if (lvl == 1 and i % 2 == 0) else (hull_hi if (lvl + i) % 2 == 0 else hull_md)
            # Outward CCW winding as z decreases from r0 to r1
            triangles.append((r0[i], r1[i], r1[inext], col))
            triangles.append((r0[i], r1[inext], r0[inext], col))

    # Front glowing beacon dispenser chute (+Z)
    front_hub = Vec3(0.0, 0.0, z_front - 0.35)
    rear_hub = Vec3(0.0, 0.0, z_rear - 0.15)
    for i in range(segments):
        inext = (i + 1) % segments
        f_col = bay_core if i % 2 == 0 else bay_glow
        triangles.append((front_hub, rings[0][i], rings[0][inext], f_col))
        triangles.append((rear_hub, rings[-1][inext], rings[-1][i], hull_dk))

    # 4 heavy industrial stabilizer pylons around the mothership equator
    for angle_deg in (0.0, 90.0, 180.0, 270.0):
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        tx, ty = -sa * 0.24, ca * 0.24
        tip = Vec3(ca * 2.15, sa * 2.15, -0.15)
        root_f = Vec3(ca * 1.25, sa * 1.25, 0.55)
        root_b = Vec3(ca * 1.25, sa * 1.25, -0.85)
        side_a = Vec3(ca * 1.45 + tx, sa * 1.45 + ty, -0.15)
        side_b = Vec3(ca * 1.45 - tx, sa * 1.45 - ty, -0.15)
        triangles.extend(
            (
                (root_f, side_b, tip, hull_hi),
                (root_f, tip, side_a, trim_c),
                (root_b, tip, side_b, hull_dk),
                (root_b, side_a, tip, hull_md),
            )
        )

    return _pack_flat_triangles(triangles, edge_color=(0.76, 0.90, 1.0, 1.0))


def build_barrier_generator_mesh() -> FlatMeshData:
    """Build a glowing aqua-cyan barrier generator node mounted at each octahedron vertex."""
    top = Vec3(0.0, 1.15, 0.0)
    bot = Vec3(0.0, -1.15, 0.0)
    px = Vec3(1.05, 0.0, 0.0)
    nx = Vec3(-1.05, 0.0, 0.0)
    pz = Vec3(0.0, 0.0, 1.05)
    nz = Vec3(0.0, 0.0, -1.05)

    hi = (0.45, 0.98, 1.0, 1.0)
    lo = (0.18, 0.72, 0.95, 1.0)
    triangles = [
        (top, pz, px, hi),
        (top, px, nz, lo),
        (top, nz, nx, hi),
        (top, nx, pz, lo),
        (bot, px, pz, lo),
        (bot, nz, px, hi),
        (bot, nx, nz, lo),
        (bot, pz, nx, hi),
    ]
    return _pack_flat_triangles(triangles, edge_color=(0.82, 1.0, 1.0, 1.0))


PYRAMID_BARRIER_VERTICES: tuple[Vec3, ...] = (
    Vec3(0.0, 0.0, 1.0),  # 0: apex (+Z toward player)
    Vec3(-1.0, -1.0, -0.35),  # 1: bottom-left base
    Vec3(1.0, -1.0, -0.35),  # 2: bottom-right base
    Vec3(1.0, 1.0, -0.35),  # 3: top-right base
    Vec3(-1.0, 1.0, -0.35),  # 4: top-left base
)
PYRAMID_BARRIER_FACES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 3),
    (0, 3, 4),
    (0, 4, 1),
)
PYRAMID_BARRIER_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 1),
)


# Hollows of the boss asteroid: direction, angular radius, and depth relative to the size of the asteroid
_BOSS_ASTEROID_HOLLOWS: tuple[tuple[Vec3, float, float], ...] = (
    (Vec3(0.02, 0.42, 0.90), 0.34, 0.16),
    (Vec3(-0.55, -0.35, 0.75), 0.36, 0.17),
    (Vec3(0.62, 0.40, 0.68), 0.30, 0.15),
    (Vec3(0.12, -0.62, 0.78), 0.28, 0.14),
    (Vec3(-0.72, 0.45, 0.52), 0.32, 0.15),
    (Vec3(0.85, -0.30, 0.42), 0.34, 0.15),
    (Vec3(-0.98, -0.05, 0.15), 0.30, 0.12),
    (Vec3(0.35, 0.93, 0.05), 0.34, 0.12),
    (Vec3(-0.30, -0.95, 0.05), 0.34, 0.12),
)
# Level ground (x, y, z) under the mining robot and the mass driver
BOSS_ASTEROID_TERRACES: tuple[Vec3, ...] = (Vec3(-18.0, 4.0, 33.6), Vec3(18.0, -4.0, 31.24))


def build_boss_asteroid_mesh(
    half_width: float = 96.0,
    half_height: float = 64.0,
    half_depth: float = 36.0,
) -> FlatMeshData:
    """Build a screen-spanning asteroid like the smaller rocks, whose broad front faces +Z toward the player."""
    corners, faces = build_broken_sphere(3, 0.055)
    points: list[Vec3] = []
    shades: list[float] = []
    for d in corners:
        # A boxy ellipsoid keeps the front broad, and waves of two sizes make it lumpy
        size = (abs(d.x) ** 2.5 + abs(d.y) ** 2.5 + abs(d.z) ** 2.5) ** (-1.0 / 2.5)
        size *= 1.0 + 0.07 * math.sin(3.7 * d.x + 2.9 * d.y + 0.8) + 0.05 * math.cos(6.1 * d.y - 4.7 * d.x + d.z)
        size += 0.022 * math.sin(17.0 * d.x + 3.0 * d.z) * math.cos(15.0 * d.y + 5.0 * d.x)
        shade = 0.90
        for direction, radius, depth in _BOSS_ASTEROID_HOLLOWS:
            t = math.acos(max(-1.0, min(1.0, d.dot(direction.normalize())))) / radius
            if t < 1.0:
                size -= depth * (1.0 - t * t)
                shade -= 0.28 * (1.0 - t * t)
        point = Vec3(d.x * half_width * size, d.y * half_height * size, d.z * half_depth * size)
        if point.z > 0.0:
            for terrace in BOSS_ASTEROID_TERRACES:
                away = math.hypot(point.x - terrace.x, point.y - terrace.y)
                level = max(0.0, min(1.0, (30.0 - away) / 13.0))
                point = Vec3(point.x, point.y, point.z + (terrace.z - point.z) * level)
        points.append(point)
        shades.append(shade)

    triangles = []
    for idx, (i, j, k) in enumerate(faces):
        shade = min(shades[i], shades[j], shades[k]) * (0.46 + 0.02 * ((idx * 7 + 3) % 5))
        triangles.append((points[i], points[j], points[k], (shade, shade * 0.83, shade * 0.72, 1.0)))
    return _pack_rock_triangles(triangles)


def build_boss_pyramid_mesh() -> FlatMeshData:
    """Build the Stage 2 Boss Core Pyramid anchored on a corner of the giant asteroid (apex +Z)."""
    base = 4.2
    z_base = -1.6
    apex = Vec3(0.0, 0.0, 5.2)
    b0 = Vec3(-base, -base, z_base)
    b1 = Vec3(base, -base, z_base)
    b2 = Vec3(base, base, z_base)
    b3 = Vec3(-base, base, z_base)

    gold_hi = (1.0, 0.78, 0.26, 1.0)
    gold_lo = (0.82, 0.54, 0.18, 1.0)
    base_dk = (0.28, 0.30, 0.38, 1.0)

    triangles = [
        (apex, b0, b1, gold_hi),
        (apex, b1, b2, gold_lo),
        (apex, b2, b3, gold_hi),
        (apex, b3, b0, gold_lo),
        (b0, b3, b2, base_dk),
        (b0, b2, b1, base_dk),
    ]
    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.92, 0.56, 1.0))


def build_mining_robot_mesh() -> FlatMeshData:
    """Build a giant 6-legged square-plate crab mining robot anchored to the cliff face (dorsal +Z)."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []

    top_c = (0.98, 0.54, 0.18, 1.0)
    trim_c = (0.98, 0.78, 0.22, 1.0)
    side_c = (0.78, 0.30, 0.16, 1.0)
    bot_c = (0.36, 0.22, 0.20, 1.0)
    leg_c = (0.94, 0.62, 0.24, 1.0)
    joint_c = (0.38, 0.42, 0.50, 1.0)

    def add_box(
        cx: float,
        cy: float,
        cz: float,
        hx: float,
        hy: float,
        hz: float,
        front_col: tuple[float, float, float, float],
        side_col: tuple[float, float, float, float],
    ) -> None:
        x0, x1 = cx - hx, cx + hx
        y0, y1 = cy - hy, cy + hy
        z0, z1 = cz - hz, cz + hz
        v000 = Vec3(x0, y0, z0)
        v100 = Vec3(x1, y0, z0)
        v110 = Vec3(x1, y1, z0)
        v010 = Vec3(x0, y1, z0)
        v001 = Vec3(x0, y0, z1)
        v101 = Vec3(x1, y0, z1)
        v111 = Vec3(x1, y1, z1)
        v011 = Vec3(x0, y1, z1)
        triangles.extend(
            (
                # +Z dorsal top facing player
                (v001, v101, v111, front_col),
                (v001, v111, v011, front_col),
                # -Z ventral underside facing asteroid cliff
                (v100, v000, v010, bot_c),
                (v100, v010, v110, bot_c),
                # +Y
                (v011, v111, v110, side_col),
                (v011, v110, v010, side_col),
                # -Y
                (v000, v100, v101, side_col),
                (v000, v101, v001, side_col),
                # +X
                (v101, v100, v110, side_col),
                (v101, v110, v111, side_col),
                # -X
                (v000, v001, v011, side_col),
                (v000, v011, v010, side_col),
            )
        )

    def add_limb(
        p0: Vec3,
        p1: Vec3,
        r0: float,
        r1: float,
        col: tuple[float, float, float, float],
    ) -> None:
        delta = p1 - p0
        if delta.length() < 1e-5:  # noqa: PLR2004
            return
        axis = delta.normalize()
        ref = Vec3(0.0, 1.0, 0.0) if abs(axis.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
        side = axis.cross(ref).normalize()
        up_l = side.cross(axis).normalize()
        dirs = (side, up_l, side * -1.0, up_l * -1.0)
        b = [p0 + d * r0 for d in dirs]
        t = [p1 + d * r1 for d in dirs]
        for k in range(4):
            kn = (k + 1) % 4
            triangles.append((b[k], b[kn], t[kn], col))
            triangles.append((b[k], t[kn], t[k], col))
        triangles.append((t[0], t[1], t[2], col))
        triangles.append((t[0], t[2], t[3], col))
        triangles.append((b[0], b[2], b[1], col))
        triangles.append((b[0], b[3], b[2], col))

    # Giant thick square carapace plate (~4x scale of normal crab hopper) + raised central hatch
    h = 1.75
    add_box(0.0, 0.0, 0.15, h, h, 0.60, top_c, side_c)
    add_box(0.0, 0.0, 0.92, 0.95, 0.95, 0.22, trim_c, joint_c)

    # 6 heavy jointed mechanical legs (3 left, 3 right) arching outward (+Z) and gripping the cliff (-Z)
    leg_layouts = (
        (1.15, 1.45, 1.70),
        (0.0, 0.0, 0.0),
        (-1.15, -1.45, -1.70),
    )
    for sign in (1.0, -1.0):
        for y_root, y_knee, y_foot in leg_layouts:
            root = Vec3(sign * h, y_root, 0.12)
            knee = Vec3(sign * 3.10, y_knee, 0.95)
            foot = Vec3(sign * 3.75, y_foot, -1.65)
            add_limb(root, knee, 0.24, 0.19, leg_c)
            add_limb(knee, foot, 0.19, 0.10, joint_c)

    return _pack_flat_triangles(triangles, edge_color=(1.0, 0.86, 0.48, 1.0))


def build_mass_driver_mesh() -> FlatMeshData:
    """Build a long electromagnetic mass driver rail cannon anchored to the asteroid (barrel +Z)."""
    triangles: list[tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]] = []

    hull_hi = (0.44, 0.56, 0.72, 1.0)
    hull_md = (0.30, 0.40, 0.54, 1.0)
    hull_dk = (0.20, 0.26, 0.36, 1.0)
    coil_c = (0.36, 0.96, 1.0, 1.0)
    breech_c = (1.0, 0.58, 0.18, 1.0)

    def add_box(
        cx: float,
        cy: float,
        cz: float,
        hx: float,
        hy: float,
        hz: float,
        col_a: tuple[float, float, float, float],
        col_b: tuple[float, float, float, float],
    ) -> None:
        x0, x1 = cx - hx, cx + hx
        y0, y1 = cy - hy, cy + hy
        z0, z1 = cz - hz, cz + hz
        v000 = Vec3(x0, y0, z0)
        v100 = Vec3(x1, y0, z0)
        v110 = Vec3(x1, y1, z0)
        v010 = Vec3(x0, y1, z0)
        v001 = Vec3(x0, y0, z1)
        v101 = Vec3(x1, y0, z1)
        v111 = Vec3(x1, y1, z1)
        v011 = Vec3(x0, y1, z1)
        triangles.extend(
            (
                (v001, v101, v111, col_a),
                (v001, v111, v011, col_a),
                (v100, v000, v010, hull_dk),
                (v100, v010, v110, hull_dk),
                (v011, v111, v110, col_b),
                (v011, v110, v010, col_b),
                (v000, v100, v101, hull_dk),
                (v000, v101, v001, hull_dk),
                (v101, v100, v110, col_b),
                (v101, v110, v111, col_b),
                (v000, v001, v011, col_b),
                (v000, v011, v010, col_b),
            )
        )

    # Heavy breech block & glowing capacitor core anchored into the asteroid
    add_box(0.0, 0.0, -0.4, 2.2, 1.8, 1.8, hull_hi, hull_md)
    add_box(0.0, 0.0, 1.5, 1.2, 1.0, 0.6, breech_c, hull_hi)

    # Twin long parallel electromagnetic accelerator rails extending forward (+Z)
    for sign in (-1.0, 1.0):
        add_box(sign * 1.45, 0.0, 4.4, 0.42, 0.62, 4.2, hull_hi, hull_md)

    # 4 glowing cyan electromagnetic accelerator ring frames spaced along the rails
    for z_coil in (2.2, 4.2, 6.2, 8.0):
        add_box(0.0, 1.15, z_coil, 1.9, 0.24, 0.28, coil_c, hull_hi)
        add_box(0.0, -1.15, z_coil, 1.9, 0.24, 0.28, coil_c, hull_hi)

    return _pack_flat_triangles(triangles, edge_color=(0.68, 0.96, 1.0, 1.0))


def build_spacedust_mesh(rail_samples: tuple[Vec3, ...], count_per_sample: int = 4) -> LineMeshData:
    """Build subtle 3D parallax dust points scattered around a space rail for motion perception."""
    positions: list[float] = []
    colors: list[float] = []
    idx = 0
    for sample_idx, pt in enumerate(rail_samples):
        if sample_idx % 2 != 0:
            continue
        for k in range(count_per_sample):
            idx += 1
            angle = idx * 2.3999632
            radius = 8.0 + ((idx * 17) % 24)
            ox = math.cos(angle) * radius
            oy = math.sin(angle) * radius * 0.75
            oz = (((idx * 13) % 11) - 5.0) * 1.2
            positions.extend((pt.x + ox, pt.y + oy, pt.z + oz))
            bright = 0.40 + 0.35 * ((idx * 7 + k) % 5) / 4.0
            colors.extend((bright * 0.75, bright * 0.88, bright, 0.85))
    return LineMeshData(positions=tuple(positions), colors=tuple(colors))


Triangle = tuple[Vec3, Vec3, Vec3, tuple[float, float, float, float]]
COLUMN_SIDES = 16
COLUMN_FLAT_COS = 0.9  # Hides the lines between the sides of the plain columns, so that they look round


def _append_convex(
    triangles: list[Triangle], faces: list[tuple[Vec3, ...]], color: tuple[float, float, float, float]
) -> None:
    """Append the polygons of a convex solid, winding each so that its normal points outward."""
    corners = [v for face in faces for v in face]
    center = sum(corners[1:], corners[0]) * (1.0 / len(corners))
    for face in faces:
        for i in range(1, len(face) - 1):
            a, b, c = face[0], face[i], face[i + 1]
            shade = 1.0 if (b - a).cross(c - a).length() < 1e-9 else 0.86 + 0.14 * abs(compute_face_normal(a, b, c).y)  # noqa: PLR2004
            tinted = (color[0] * shade, color[1] * shade, color[2] * shade, color[3])
            if compute_face_normal(a, b, c).dot(a - center) < 0.0:
                b, c = c, b
            triangles.append((a, b, c, tinted))


def _append_frustum(
    triangles: list[Triangle],
    start: Vec3,
    end: Vec3,
    start_radius: float,
    end_radius: float,
    color: tuple[float, float, float, float],
    sides: int = 8,
) -> None:
    """Append a capped frustum between two points."""
    axis = (end - start).normalize()
    ref = Vec3(0.0, 0.0, 1.0) if abs(axis.y) > 0.9 else Vec3(0.0, 1.0, 0.0)  # noqa: PLR2004
    side_a = axis.cross(ref).normalize()
    side_b = axis.cross(side_a).normalize()
    dirs = [
        side_a * math.cos(math.tau * (i + 0.5) / sides) + side_b * math.sin(math.tau * (i + 0.5) / sides)
        for i in range(sides)
    ]
    lower = [start + d * start_radius for d in dirs]
    upper = [end + d * end_radius for d in dirs]
    faces: list[tuple[Vec3, ...]] = [
        (lower[i], lower[(i + 1) % sides], upper[(i + 1) % sides], upper[i]) for i in range(sides)
    ]
    faces.extend((tuple(lower), tuple(upper)))
    _append_convex(triangles, faces, color)


def _pack_convex_parts(
    triangles: list[Triangle], edge_color: tuple[float, float, float, float], flat_cos: float = 0.999
) -> FlatMeshData:
    """Pack triangles, drawing edge lines only where the surface bends and not across flat faces.

    Faces count as flat where the cosine of the angle between their normals is at least flat_cos.
    """
    packed = _pack_flat_triangles(triangles, edge_color=edge_color)
    normals_by_edge: dict[frozenset[tuple[float, float, float]], tuple[Vec3, Vec3, list[Vec3]]] = {}
    for a, b, c, _color in triangles:
        normal = compute_face_normal(a, b, c)
        for p, q in ((a, b), (b, c), (c, a)):
            key = frozenset(
                ((round(p.x, 4), round(p.y, 4), round(p.z, 4)), (round(q.x, 4), round(q.y, 4), round(q.z, 4)))
            )
            normals_by_edge.setdefault(key, (p, q, []))[2].append(normal)
    edge_positions: list[float] = []
    for p, q, normals in normals_by_edge.values():
        if len(normals) == 1 or any(n.dot(normals[0]) < flat_cos for n in normals[1:]):
            edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
    return FlatMeshData(
        positions=packed.positions,
        normals=packed.normals,
        colors=packed.colors,
        edge_positions=tuple(edge_positions),
        edge_colors=edge_color * (len(edge_positions) // 3),
    )


def build_column_mesh() -> FlatMeshData:
    """Build a plain round column of unit radius standing on y=0 with unit height."""
    triangles: list[Triangle] = []
    _append_frustum(
        triangles, Vec3(0.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), 1.0, 1.0, (0.80, 0.70, 0.70, 1.0), sides=COLUMN_SIDES
    )
    return _pack_convex_parts(triangles, edge_color=(0.92, 0.72, 0.60, 1.0), flat_cos=COLUMN_FLAT_COS)


def build_gun_column_mesh(radius: float, height: float, notch: tuple[float, float]) -> FlatMeshData:
    """Build a plain round column whose front half (+Z) is cut away between the notch heights."""
    triangles: list[Triangle] = []
    color = (0.80, 0.70, 0.70, 1.0)
    low, high = notch
    for y0, y1 in ((0.0, low), (high, height)):
        _append_frustum(triangles, Vec3(0.0, y0, 0.0), Vec3(0.0, y1, 0.0), radius, radius, color, sides=COLUMN_SIDES)
    half = [math.pi * (1.0 + 2.0 * i / COLUMN_SIDES) for i in range(COLUMN_SIDES // 2 + 1)]
    lower = [Vec3(math.cos(a) * radius, low, math.sin(a) * radius) for a in half]
    upper = [Vec3(p.x, high, p.z) for p in lower]
    count = len(half)
    faces: list[tuple[Vec3, ...]] = [
        (lower[i], lower[(i + 1) % count], upper[(i + 1) % count], upper[i]) for i in range(count)
    ]
    _append_convex(triangles, faces, (0.58, 0.44, 0.46, 1.0))
    return _pack_convex_parts(triangles, edge_color=(0.92, 0.72, 0.60, 1.0), flat_cos=COLUMN_FLAT_COS)


def build_bomber_mesh() -> FlatMeshData:
    """Build a broad flying-wing bomber with a bulging bomb bay, nose toward +Z."""
    triangles: list[Triangle] = []
    hull = (0.62, 0.36, 0.30, 1.0)
    dark = (0.36, 0.22, 0.26, 1.0)
    nose, tail = Vec3(0.0, 0.1, 2.6), Vec3(0.0, 0.2, -1.8)
    top, belly = Vec3(0.0, 0.9, -0.2), Vec3(0.0, -0.9, 0.0)
    for side in (-1.0, 1.0):
        tip_front, tip_rear = Vec3(4.6 * side, 0.35, -1.2), Vec3(4.4 * side, 0.35, -2.2)
        for apex in (top, belly):
            _append_convex(
                triangles,
                [(nose, tip_front, apex), (tip_front, tip_rear, apex), (tip_rear, tail, apex), (nose, tail, apex)],
                hull if apex is top else dark,
            )
    _append_frustum(triangles, Vec3(0.0, -0.7, 0.9), Vec3(0.0, -0.7, -1.3), 0.7, 0.55, (1.0, 0.66, 0.24, 1.0), sides=6)
    return _pack_convex_parts(triangles, edge_color=(1.0, 0.68, 0.46, 1.0))


def _append_mortar(triangles: list[Triangle], base_y: float, scale: float) -> None:
    """Append a turret whose thick barrel points steeply up toward +Z."""
    steel = (0.52, 0.46, 0.40, 1.0)
    _append_frustum(
        triangles, Vec3(0.0, base_y, 0.0), Vec3(0.0, base_y + 1.1 * scale, 0.0), 1.9 * scale, 1.5 * scale, steel
    )
    pivot = Vec3(0.0, base_y + 1.2 * scale, 0.0)
    aim = Vec3(0.0, 0.80, 0.60)
    _append_frustum(
        triangles, pivot - aim * (0.7 * scale), pivot + aim * (1.0 * scale), 0.95 * scale, 0.75 * scale, steel
    )
    _append_frustum(
        triangles,
        pivot + aim * (1.0 * scale),
        pivot + aim * (2.9 * scale),
        0.50 * scale,
        0.62 * scale,
        (0.90, 0.46, 0.22, 1.0),
    )


def build_howitzer_mesh() -> FlatMeshData:
    """Build a dug-in ground howitzer; its origin lies 1.4 above the ground."""
    triangles: list[Triangle] = []
    _append_frustum(triangles, Vec3(0.0, -2.4, 0.0), Vec3(0.0, -0.9, 0.0), 2.6, 2.2, (0.34, 0.36, 0.30, 1.0), sides=6)
    _append_mortar(triangles, base_y=-0.9, scale=1.0)
    return _pack_convex_parts(triangles, edge_color=(1.0, 0.76, 0.40, 1.0))


def build_siege_mortar_mesh(pedestal_height: float = 0.0) -> FlatMeshData:
    """Build one of the big mortars of the shaft fortress, centered on its hit sphere, optionally on a lift."""
    triangles: list[Triangle] = []
    if pedestal_height > 0.0:
        top = Vec3(0.0, -2.3, 0.0)
        _append_frustum(triangles, top - Vec3(0.0, pedestal_height, 0.0), top, 3.4, 3.4, (0.62, 0.42, 0.36, 1.0))
    _append_mortar(triangles, base_y=-2.4, scale=1.45)
    return _pack_convex_parts(triangles, edge_color=(1.0, 0.80, 0.42, 1.0))


def build_siege_fortress_mesh(
    core_height: float, mortar_offsets: tuple[tuple[float, float, float], ...]
) -> FlatMeshData:
    """Build the fortress plugging the shaft: armored deck, mortar pedestals, and central tower with its core."""
    triangles: list[Triangle] = []
    armor = (0.36, 0.33, 0.38, 1.0)
    plate = (0.48, 0.40, 0.42, 1.0)
    _append_frustum(triangles, Vec3(0.0, 1.0, 0.0), Vec3(0.0, 8.0, 0.0), 44.0, 35.0, armor, sides=12)
    _append_frustum(triangles, Vec3(0.0, 8.0, 0.0), Vec3(0.0, core_height - 3.6, 0.0), 13.0, 6.0, plate, sides=8)
    for right, up, back in mortar_offsets:
        _append_frustum(triangles, Vec3(right, 7.6, back), Vec3(right, up - 2.3, back), 4.2, 3.4, plate)
    core = Vec3(0.0, core_height, 0.0)
    _append_frustum(triangles, core - Vec3(0.0, 3.4, 0.0), core, 1.8, 3.9, (1.0, 0.44, 0.20, 1.0))
    _append_frustum(triangles, core, core + Vec3(0.0, 3.4, 0.0), 3.9, 1.6, (1.0, 0.60, 0.26, 1.0))
    return _pack_convex_parts(triangles, edge_color=(0.98, 0.70, 0.50, 1.0))
