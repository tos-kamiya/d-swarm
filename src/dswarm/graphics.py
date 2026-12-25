# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

from pyglet.graphics.shader import Shader, ShaderProgram
from pyglet.math import Mat4, Vec3

from dswarm.geometry import (
    CRATER_WALL_BASE_Z_RATIO,
    CRATER_WALL_PROFILE,
    CRATER_WALL_TOP_Z_RATIO,
    PLANET_RADII,
    PLANET_SECTORS,
    PLANET_SPHERE_CENTER,
    PLANET_SPHERE_RADIUS,
    ROCK_FACES,
    ROCK_VERTICES,
    build_broken_sphere,
    compute_face_normal,
    meadow_share,
    moon_ridges_elevation,
    moon_terrain_height,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dswarm.geometry import CraterRidge, PlanetSurface

GRASS_REACH = 75.0  # Distance from the route up to which tufts of grass stand
GRASS_AREA_PER_TUFT = 11.0  # Square meters
PLANET_CURVE_RINGS = 30
PLANET_CURVE_ANGLE = math.radians(32.0)  # Beyond the horizon of the highest point of the route
PLANET_CURVE_SPLIT = 4  # Sectors of the curve per sector of the ground
GRASS_FREE_RADIUS = 52.0  # Around the shaft of the base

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
uniform float fog_fade;  // 1 = the fog makes things see-through instead of coloring them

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

    alpha *= 1.0 - fog_factor * fog_fade;
    vec3 final_rgb = mix(base_rgb, fog_color, fog_factor * (1.0 - fog_fade));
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
out float v_plane_dist;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

uniform mat4 model;  // Rotation, translation, and uniform scale only
uniform vec3 plane_origin;
uniform vec3 plane_normal;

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
    v_plane_dist = dot(world_pos.xyz - plane_origin, plane_normal);
}
"""

SOLID_FRAGMENT_SHADER = """#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec3 v_color;
in vec4 v_surface;
in float v_view_dist;
in float v_plane_dist;

out vec4 frag_color;

uniform vec3 camera_pos;
uniform vec3 light_dir;
uniform vec3 sun_color;
uniform float flash;  // 0 = normal, 1 = white-hot (blinking after a hit)
uniform float ghost;  // 0 = solid, 1 = see-through with brighter rims
uniform vec3 tint;
uniform float lamp;  // Brightness of the glowing parts, 1 = normal
uniform vec3 fog_color;
uniform float fog_near;
uniform float fog_far;
uniform float fog_max;
uniform float fog_enabled;
uniform float clip_mode;   // 0 = full, +1 = far side only (opaque), -1 = near side only (translucent)
uniform float near_alpha;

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
    if (clip_mode * v_plane_dist < 0.0) {
        discard;
    }

    vec3 n = normalize(v_normal);
    vec3 v = normalize(camera_pos - v_world_pos);
    vec3 sun = normalize(light_dir);
    vec3 color = v_color * tint;
    float metallic = v_surface.x;
    float roughness = max(v_surface.y, 0.12);
    float openness = v_surface.w;
    vec3 f0 = mix(vec3(0.04), color, metallic);

    vec3 lit = shade(n, v, sun, sun_color, color, f0, metallic, roughness) * mix(0.35, 1.0, openness);
    // Cool light from the far side, and a weak one from the camera so that the ship never turns into a black shape
    lit += shade(n, v, normalize(vec3(-sun.x, -0.25, -sun.z)), vec3(0.45, 0.62, 0.95), color, f0, metallic, roughness)
        * openness;
    lit += shade(n, v, v, vec3(0.55), color, f0, metallic, max(roughness, 0.5)) * openness;

    vec3 sky = mix(vec3(0.10, 0.11, 0.14), vec3(0.24, 0.29, 0.38), n.y * 0.5 + 0.5);
    vec3 fresnel = f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 5.0);
    lit += (color * (1.0 - metallic) * sky + fresnel * surroundings(reflect(-v, n), roughness)) * openness * openness;
    lit += color * v_surface.z * lamp;

    // Compress bright values, then encode for the display. The exposure keeps the markings saturated
    lit *= 0.6;
    lit = clamp(lit * (2.51 * lit + 0.03) / (lit * (2.43 * lit + 0.59) + 0.14), 0.0, 1.0);
    vec3 shown = pow(lit, vec3(1.0 / 2.2));
    shown = mix(shown, vec3(1.0, 0.93, 0.85), flash);

    float rim = pow(1.0 - min(abs(dot(n, v)), 1.0), 2.0);
    shown = mix(shown, vec3(0.62, 0.88, 1.0), ghost * 0.7);
    // Fade the gaps between the armour plates out, which would only clutter the see-through shape
    float alpha = mix(1.0, (0.14 + 0.22 * rim) * openness, ghost);
    if (clip_mode > 0.5) {
        // Subtle glowing seam where the player's plane slices through a hull
        shown = mix(shown, vec3(1.0, 0.58, 0.22), (1.0 - smoothstep(0.0, 0.38, v_plane_dist)) * 0.65);
    } else if (clip_mode < -0.5) {
        shown = mix(shown, vec3(0.45, 0.62, 0.80), 0.25);
        alpha *= near_alpha;
    }

    float fog_factor = clamp((v_view_dist - fog_near) / max(fog_far - fog_near, 0.001), 0.0, 1.0);
    fog_factor = min(fog_factor * fog_factor, fog_max) * fog_enabled;
    frag_color = vec4(mix(shown, fog_color, fog_factor), alpha);
}
"""


NOISE_GLSL = """
float grain(vec2 p)
{
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float noise(vec2 p)
{
    vec2 i = floor(p);
    vec2 f = p - i;
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(grain(i), grain(i + vec2(1, 0)), f.x), mix(grain(i + vec2(0, 1)), grain(i + vec2(1, 1)), f.x), f.y);
}

float layered_noise(vec2 p)
{
    return noise(p) * 0.55 + noise(p * 2.3 + 7.0) * 0.30 + noise(p * 5.1 + 3.0) * 0.15;
}
"""

# Color of the dawn sky in a direction. The ground fades into the same color, so that no seam shows at the horizon
DAWN_GLSL = """
uniform vec3 sun_dir;
uniform float sunlight;  // 1 = the sun is well above the horizon, 0 = it has not risen yet
uniform float air;      // 0 = seen from orbit, 1 = inside the atmosphere
uniform vec3 veil_color;
uniform float veil;  // How far glowing or underground air hides the sky

// h is the height above the horizon
vec3 dawn(vec3 dir, float h)
{
    float side = dot(normalize(dir.xz + vec2(1e-5)), normalize(sun_dir.xz)) * 0.5 + 0.5;
    float depth = mix(0.07, 0.34, air);
    vec3 zenith = mix(vec3(0.012, 0.02, 0.05), mix(vec3(0.03, 0.055, 0.16), vec3(0.07, 0.11, 0.25), sunlight), air);
    vec3 violet = mix(vec3(0.10, 0.10, 0.24), mix(vec3(0.15, 0.15, 0.33), vec3(0.32, 0.25, 0.42), sunlight), air);
    vec3 color = mix(zenith, violet, exp(-h / depth));
    vec3 glow = mix(vec3(0.56, 0.36, 0.43), vec3(0.98, 0.58, 0.28), side * side * side);
    vec3 first_light = mix(vec3(0.21, 0.19, 0.35), vec3(0.88, 0.45, 0.27), pow(side, 6.0));
    glow = mix(first_light, glow, sunlight);
    return mix(color, glow, exp(-h / (depth * 0.32)) * mix(0.55, 0.95, side * side));
}
"""

SKY_VERTEX_SHADER = """#version 330 core
in vec3 position;
out vec3 v_dir;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

void main()
{
    v_dir = position;
    gl_Position = window.projection * vec4(mat3(window.view) * position * 100.0, 1.0);
}
"""

SKY_FRAGMENT_SHADER = (
    """#version 330 core
in vec3 v_dir;
out vec4 frag_color;

uniform vec3 zenith_dir;  // Away from the center of the planet
uniform float horizon;    // Height of the horizon in view directions; it sinks as the camera climbs
"""
    + DAWN_GLSL
    + NOISE_GLSL
    + """
void main()
{
    vec3 dir = normalize(v_dir);
    float h = dot(dir, zenith_dir) - horizon;
    vec3 color = dawn(dir, max(h, 0.0));
    float facing = max(dot(dir, normalize(sun_dir)), 0.0);

    // Long thin clouds, lit from below by the sun, and dark before it rises
    vec2 p = dir.xz / (max(h, 0.0) + 0.16);
    p = vec2(p.x * 0.55, p.y * 1.9);
    float cloud = layered_noise(p);
    cloud = smoothstep(0.52, 0.74, cloud) * smoothstep(0.02, 0.10, h) * (1.0 - smoothstep(0.35, 0.75, h)) * air;
    vec3 lit = mix(vec3(0.42, 0.30, 0.42), vec3(0.96, 0.56, 0.38), facing * facing);
    vec3 unlit = mix(vec3(0.10, 0.10, 0.23), vec3(0.50, 0.25, 0.28), facing * facing * facing);
    color = mix(color, mix(unlit, lit, sunlight), cloud * 0.55);

    // The sun shines on the squadron in orbit, and sinks behind the horizon during the descent
    color += vec3(0.55, 0.30, 0.12) * pow(facing, 60.0) * 0.6 * sunlight;
    float disc = smoothstep(0.99915, 0.99945, dot(dir, normalize(sun_dir))) * smoothstep(-0.002, 0.002, h);
    color = mix(color, vec3(1.0, 0.90, 0.70), disc);
    frag_color = vec4(mix(color, veil_color, veil), 1.0);
}
"""
)

GROUND_VERTEX_SHADER = """#version 330 core
in vec3 position;
in vec3 normal;
in vec4 color;

out vec3 v_world_pos;
out vec3 v_normal;
out vec4 v_color;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

void main()
{
    v_world_pos = position;
    v_normal = normal;
    v_color = color;
    gl_Position = window.projection * window.view * vec4(position, 1.0);
}
"""

GROUND_FRAGMENT_SHADER = (
    """#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec4 v_color;  // Alpha: 1 = built surface in this color, 0 = sand and grass
out vec4 frag_color;

uniform vec3 camera_pos;
uniform vec3 light_dir;
uniform float fog_near;
uniform float fog_far;
uniform float fog_max;
uniform float fog_enabled;
uniform vec3 planet_center;
uniform float orbit;  // 1 = seen from so high that only deserts, green plains, and clouds can be told apart
"""
    + DAWN_GLSL
    + NOISE_GLSL
    + """
const float FACET = 9.0;  // Size of the small facets in meters

// The same as meadow_share() in geometry.py
float meadow(vec2 p)
{
    return sin(0.021 * p.x + 0.9 * sin(0.013 * p.y) + 0.6) + 0.8 * sin(0.017 * p.y + 1.1 * sin(0.012 * p.x) + 2.0)
        + 0.9 * sin(0.0093 * p.x + 0.0071 * p.y + sin(0.0041 * p.y) + 1.0)
        + 0.8 * sin(0.0052 * p.x - 0.0083 * p.y + 4.0) + 0.6 * sin(0.0150 * p.y - 0.0130 * p.x + 2.7);
}

// Positive on the sea. Its coast runs along the left side of the route, and the rest of the planet has its own seas
float sea_depth(vec2 p)
{
    float ragged = layered_noise(p * 0.0021) - 0.5;
    float far = layered_noise(p * 0.000085 + 5.3) - 0.49 + ragged * 0.05;
    // Bays and capes, except beside the plains, which must stay dry
    float bays = (layered_noise(vec2(p.y * 0.00042 + 1.7, p.x * 0.00012)) - 0.5) * 7000.0;
    bays *= smoothstep(1300.0, 3200.0, abs(p.y));
    float near = (-640.0 - p.x + ragged * 700.0 + bays) * 0.0002;
    return mix(near, far, smoothstep(2500.0, 7000.0, length(p)));
}

vec2 hash(vec2 p)
{
    vec2 q = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
    return fract(sin(q) * 43758.5453);
}

void main()
{
    // Find the triangle of a skewed grid that the point lies in. The grid is bent, so that no two facets look the same
    vec2 p = v_world_pos.xz;
    vec2 bent = p + 2.6 * vec2(sin(p.y * 0.19 + sin(p.x * 0.07) * 2.0), sin(p.x * 0.17 + sin(p.y * 0.09) * 2.0));
    vec2 grid = vec2(bent.x - bent.y * 0.57735, bent.y * 1.1547) / FACET;
    vec2 cell = floor(grid);
    vec2 inside = grid - cell;
    float half_cell = step(1.0, inside.x + inside.y);
    vec2 middle = cell + mix(vec2(1.0 / 3.0), vec2(2.0 / 3.0), half_cell);
    vec2 center = vec2(middle.x + middle.y * 0.5, middle.y * 0.866) * FACET;
    vec2 random = hash(cell + half_cell * 0.37);
    // Facets smaller than a few pixels would flicker
    float detail = 1.0 - smoothstep(0.10, 0.45, max(length(dFdx(grid)), length(dFdy(grid))));

    float share = mix(meadow(p), meadow(center) + (random.x - 0.5) * 0.35, detail);
    float grass = mix(smoothstep(-0.12, 0.12, share), step(0.0, share), detail);
    float ragged = (layered_noise(p * 0.0045) - 0.5) * 0.30;
    float region = smoothstep(-0.03, 0.03, layered_noise(p * 0.00028 + 11.0) - 0.46 + ragged);
    grass = mix(grass, region, orbit);
    float depth = sea_depth(p);
    float edge = fwidth(depth) + 0.0004;
    float sea = smoothstep(-edge, edge, depth) * (1.0 - v_color.a);
    grass *= 1.0 - smoothstep(-0.012, -0.004, depth);  // Beach
    vec3 sand_color = vec3(0.84, 0.74, 0.55) * (1.0 + (random.y - 0.5) * 0.10 * detail);
    vec3 grass_color = mix(vec3(0.27, 0.40, 0.17), vec3(0.38, 0.45, 0.19), mix(0.5, random.y, detail));
    vec3 base = mix(mix(sand_color, grass_color, grass), v_color.rgb, v_color.a);

    // Sand lies in low dunes across the wind, and grass is rougher
    vec2 tilt = (random - 0.5) * mix(0.16, 0.24, grass);
    tilt.x += sin(center.x * 0.16 + sin(center.y * 0.05) * 2.0) * 0.16 * (1.0 - grass);
    vec3 n = normalize(v_normal + vec3(tilt.x, 0.0, tilt.y) * detail * (1.0 - v_color.a));

    // The gentle slopes of the plains would show up as a disk from orbit
    vec3 level = normalize(v_world_pos - planet_center);
    n = normalize(mix(n, level, orbit));

    float sun = max(dot(n, normalize(light_dir)), 0.0);
    vec3 color = base * mix(
        vec3(0.24, 0.27, 0.40) + vec3(0.32, 0.25, 0.27) * sun, vec3(0.29, 0.29, 0.37) + vec3(0.80, 0.63, 0.45) * sun, sunlight
    );

    vec3 view = v_world_pos - camera_pos;
    vec3 to_camera = normalize(-view);

    // The sea mirrors the sky, and the low sun glitters on its waves
    if (sea > 0.0) {
        vec2 wave = vec2(noise(p * 0.11), noise(p * 0.11 + 31.0)) - 0.5;
        vec3 surface = normalize(level + vec3(wave.x, 0.0, wave.y) * 0.10 * detail);
        vec3 mirrored = reflect(-to_camera, surface);
        float fresnel = 0.04 + 0.80 * pow(1.0 - max(dot(to_camera, surface), 0.0), 4.0);
        vec3 water = mix(vec3(0.12, 0.34, 0.38), vec3(0.045, 0.13, 0.25), smoothstep(0.0, 0.03, depth));
        water = mix(water, dawn(mirrored, max(dot(mirrored, level), 0.0)), fresnel);
        water += vec3(1.0, 0.62, 0.30) * pow(max(dot(mirrored, normalize(sun_dir)), 0.0), 40.0) * 0.55 * sunlight;
        color = mix(color, water, sea);
    }

    // Clouds far below, and the bright air at the edge of the planet
    float cloud = smoothstep(0.52, 0.68, layered_noise(p * vec2(0.00022, 0.00036) + 3.0) + ragged * 0.8) * orbit;
    color = mix(color, vec3(0.42, 0.38, 0.48) + vec3(0.62, 0.42, 0.32) * sun, cloud * 0.85);

    float grazing = 1.0 - max(dot(to_camera, level), 0.0);
    float fog = clamp((length(view) - fog_near) / max(fog_far - fog_near, 0.001), 0.0, 1.0);
    fog = max(fog * fog, orbit * pow(grazing, 5.0));
    fog = min(fog, fog_max) * fog_enabled;
    vec3 haze = mix(dawn(normalize(view), 0.0), veil_color, veil);
    frag_color = vec4(mix(color, haze, fog), 1.0);
}
"""
)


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


def create_sky_program() -> ShaderProgram:
    """Compile and link the shader program of the dawn sky, drawn on a cube around the camera."""
    return ShaderProgram(Shader(SKY_VERTEX_SHADER, "vertex"), Shader(SKY_FRAGMENT_SHADER, "fragment"))


def create_ground_program() -> ShaderProgram:
    """Compile and link the shader program of the sand and grass of the planet."""
    return ShaderProgram(Shader(GROUND_VERTEX_SHADER, "vertex"), Shader(GROUND_FRAGMENT_SHADER, "fragment"))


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


def _planet_curve_rings() -> list[tuple[float, float]]:
    """Return the radius and the height of the rings that continue the ground around the curve of the planet."""
    rim = PLANET_RADII[-1]
    rings = [(rim, 0.0)]
    top = PLANET_SPHERE_CENTER.y + PLANET_SPHERE_RADIUS
    first = math.asin(rim / PLANET_SPHERE_RADIUS)
    for i in range(1, PLANET_CURVE_RINGS + 1):
        angle = first + (PLANET_CURVE_ANGLE - first) * (i / PLANET_CURVE_RINGS) ** 1.8
        rings.append((PLANET_SPHERE_RADIUS * math.sin(angle), top - PLANET_SPHERE_RADIUS * (1.0 - math.cos(angle))))
    return rings


def _append_planet_curve(
    planet: PlanetSurface, positions: list[float], normals: list[float], colors: list[float]
) -> None:
    """Continue the ground around the planet. This part is only seen from afar, and nothing collides with it."""
    count = PLANET_SECTORS * PLANET_CURVE_SPLIT
    rows: list[list[tuple[Vec3, Vec3]]] = []
    for index, (radius, height) in enumerate(_planet_curve_rings()):
        row: list[tuple[Vec3, Vec3]] = []
        for i in range(count):
            angle = math.tau * i / count
            offset = Vec3(math.cos(angle) * radius, height, math.sin(angle) * radius)
            if index == 0:
                # Meet the straight outer edges of the ground without gaps
                sector, part = divmod(i, PLANET_CURVE_SPLIT)
                a, b = (math.tau * n / PLANET_SECTORS for n in (sector, sector + 1))
                start = Vec3(math.cos(a) * radius, 0.0, math.sin(a) * radius)
                end = Vec3(math.cos(b) * radius, 0.0, math.sin(b) * radius)
                low, high = (planet.height_at(planet.center_x + p.x, planet.center_z + p.z) for p in (start, end))
                t = part / PLANET_CURVE_SPLIT
                offset = start + (end - start) * t + Vec3(0.0, low + (high - low) * t, 0.0)
            corner = Vec3(planet.center_x, 0.0, planet.center_z) + offset
            row.append((corner, (corner - PLANET_SPHERE_CENTER).normalize()))
        rows.append(row)
    for inner, outer in pairwise(rows):
        for i in range(count):
            j = (i + 1) % count
            for corner, normal in (inner[i], inner[j], outer[j], inner[i], outer[j], outer[i]):
                positions.extend((corner.x, corner.y, corner.z))
                normals.extend((normal.x, normal.y, normal.z))
                colors.extend((0.56, 0.47, 0.34, 0.0))


def build_planet_mesh(planet: PlanetSurface) -> FlatMeshData:
    """Convert a PlanetSurface into flat-shaded triangles and edge-highlight lines, and add the rest of the planet."""
    positions: list[float] = []
    normals: list[float] = []
    colors: list[float] = []

    for tri in planet.triangles:
        for v in (tri.a, tri.b, tri.c):
            positions.extend((v.x, v.y, v.z))
            normals.extend((tri.normal.x, tri.normal.y, tri.normal.z))
            colors.extend(tri.color)
    _append_planet_curve(planet, positions, normals, colors)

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


def build_grass_mesh(planet: PlanetSurface, route: Sequence[Vec3]) -> FlatMeshData:
    """Scatter tufts of grass over the meadows on both sides of a route."""
    rng = random.Random(5)  # noqa: S311
    positions: list[float] = []
    colors: list[float] = []
    for start, end in pairwise(route):
        area = (end - start).length() * 2.0 * GRASS_REACH
        for _ in range(round(area / GRASS_AREA_PER_TUFT)):
            t = rng.random()
            x = start.x + (end.x - start.x) * t + rng.uniform(-GRASS_REACH, GRASS_REACH)
            z = start.z + (end.z - start.z) * t
            bare = math.hypot(x - planet.center_x, z - planet.center_z) < GRASS_FREE_RADIUS
            if bare or meadow_share(x, z) < rng.uniform(0.05, 0.35):
                continue
            y = planet.surface_y(x, z)
            size = rng.uniform(0.7, 1.5)
            shade = rng.uniform(0.85, 1.25)
            turn = rng.uniform(0.0, math.tau)
            for blade in range(3):
                angle = turn + blade * math.tau / 3.0
                ca, sa = math.cos(angle), math.sin(angle)
                lean, half = 0.45 * size, 0.16 * size
                positions += (x - sa * half, y - 0.1, z + ca * half, x + sa * half, y - 0.1, z - ca * half)
                positions += (x + ca * lean, y + size, z + sa * lean)
                colors += (0.20 * shade, 0.32 * shade, 0.12 * shade, 1.0) * 2
                colors += (0.52 * shade, 0.58 * shade, 0.24 * shade, 1.0)
    # Lit like the ground, so that the tufts do not flicker as the blades turn away from the sun
    return FlatMeshData(tuple(positions), (0.0, 1.0, 0.0) * (len(positions) // 3), tuple(colors), (), ())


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


def build_lockon_circle_mesh() -> LineMeshData:
    """Build the circular lock-on sight on the local XY plane."""
    return build_ring_guide_mesh(segments=128, color=(1.0, 1.0, 1.0, 0.45))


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
