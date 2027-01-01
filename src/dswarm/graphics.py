# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

from pyglet.graphics.shader import Shader, ShaderProgram
from pyglet.math import Mat4, Vec3

from dswarm.geometry import (
    PLANET_PIT_SPOKES,
    PLANET_RADII,
    PLANET_SECTORS,
    PLANET_SHAFT_RADIUS,
    PLANET_SPHERE_CENTER,
    PLANET_SPHERE_RADIUS,
    build_broken_sphere,
    build_detailed_rock_shape,
    compute_face_normal,
    meadow_share,
    moon_ridges_elevation,
    moon_terrain_height,
    rotate_euler_xy,
)
from dswarm.ruins import build_ruins, pavement_glsl

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dswarm.entities import StageId
    from dswarm.geometry import CraterRidge, PlanetSurface

RGB = tuple[float, float, float]

GRASS_REACH = 75.0  # Distance from the route up to which tufts of grass stand
GRASS_AREA_PER_TUFT = 11.0  # Square meters
PLANET_CURVE_RINGS = 30
PLANET_CURVE_ANGLE = math.radians(32.0)  # Beyond the horizon of the highest point of the route
PLANET_CURVE_SPLIT = 4  # Sectors of the curve per sector of the ground
GRASS_FREE_RADIUS = 52.0  # Around the shaft of the base
ROCK_TEX_SIZE = 512  # Seamless 2D regolith/crater normal+shade tile baked once at startup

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


BODY_VERTEX_SHADER = """#version 330 core
in vec3 position;
in vec3 normal;
in vec4 color;

out vec3 v_place;
out vec3 v_world_pos;
out vec3 v_normal;
out vec3 v_color;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

uniform mat4 model;  // Rotation, translation, and uniform scale only

void main()
{
    vec4 world_pos = model * vec4(position, 1.0);
    gl_Position = window.projection * window.view * world_pos;
    v_place = position;
    v_world_pos = world_pos.xyz;
    v_normal = mat3(model) * normal;
    v_color = color.rgb;
}
"""

# Mars and its moon in the sunlight, with dark night sides
BODY_FRAGMENT_SHADER = """#version 330 core
in vec3 v_place;
in vec3 v_world_pos;
in vec3 v_normal;
in vec3 v_color;

out vec4 frag_color;

uniform mat4 model;
uniform vec3 camera_pos;
uniform vec3 light_dir;
uniform vec3 shine_dir;    // Toward the planet, whose light falls on the night side of the moon
uniform vec3 shine_color;
uniform float planet;      // 1 = plains, polar caps, and air of Mars, 0 = bare rock

float hash(vec3 p)
{
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}

float noise(vec3 p)
{
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
        mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x),
            mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y),
        f.z);
}

float layers(vec3 p)
{
    float sum = 0.0;
    float share = 0.5;
    for (int i = 0; i < 6; i++) {
        sum += share * noise(p);
        p = p * 2.03 + vec3(17.0);
        share *= 0.5;
    }
    return sum;
}

// Small round pits scattered over cells of space, with raised rims
float pits(vec3 p)
{
    vec3 cell = floor(p);
    float height = 0.0;
    for (int x = -1; x <= 1; x++)
    for (int y = -1; y <= 1; y++)
    for (int z = -1; z <= 1; z++) {
        vec3 c = cell + vec3(x, y, z);
        vec3 middle = c + 0.2 + 0.6 * vec3(hash(c), hash(c + 31.7), hash(c + 67.3));
        float radius = 0.15 + 0.35 * hash(c + 11.9);
        float t = length(p - middle) / radius;
        height -= radius * (1.0 - smoothstep(0.0, 0.95, t));
        height += 0.22 * radius * max(0.0, 1.0 - abs(t - 1.0) / 0.35);
    }
    return height;
}

float relief(vec3 p)
{
    return 0.018 * layers(p * 11.0) + 0.030 * pits(p * 9.0) + 0.013 * pits(p * 23.0 + 5.0);
}

void main()
{
    vec3 n = normalize(v_normal);
    vec3 l = normalize(light_dir);
    vec3 to_eye = normalize(camera_pos - v_world_pos);
    vec3 base = v_color;
    if (planet < 0.5) {
        const float STEP = 0.0025;
        float here = relief(v_place);
        vec3 slope = vec3(
            relief(v_place + vec3(STEP, 0.0, 0.0)),
            relief(v_place + vec3(0.0, STEP, 0.0)),
            relief(v_place + vec3(0.0, 0.0, STEP))) - here;
        slope = mat3(model) * slope / (length(model[0].xyz) * STEP);
        n = normalize(n - (slope - n * dot(slope, n)));
        base *= 0.80 + 0.40 * layers(v_place * 5.0 + 9.0);
    }
    float sun = dot(n, l);
    float day = max(sun, 0.0);
    if (planet > 0.5) {
        vec3 p = normalize(v_place);
        float rough = layers(p * 9.0 + 40.0);
        float dark = smoothstep(0.47, 0.60, layers(p * vec3(2.2, 3.4, 2.2) + 20.0 + 0.5 * rough));
        base = mix(base, base * vec3(0.46, 0.42, 0.46), 0.8 * dark);
        base *= 0.72 + 0.56 * rough;
        float cap = smoothstep(0.925, 0.945, abs(p.y) + 0.07 * (rough - 0.5));
        base = mix(base, vec3(0.90, 0.88, 0.86), cap);
        day = smoothstep(-0.06, 1.0, sun);
    }
    vec3 rgb = base * (0.006 + 0.95 * day * sqrt(day));
    rgb += base * shine_color * max(dot(n, normalize(shine_dir)), 0.0);
    if (planet > 0.5) {
        // Dusty air shows against the rim
        float rim = pow(1.0 - max(dot(n, to_eye), 0.0), 4.0);
        rgb = mix(rgb, vec3(0.92, 0.66, 0.50) * smoothstep(-0.15, 0.6, sun), 0.75 * rim);
    }
    frag_color = vec4(rgb, 1.0);
}
"""

# Shared lookup for the startup-baked 2D rock/regolith slope+shade tile
ROCK_SURFACE_GLSL = """
uniform sampler2D rock_map;

// Sample the baked rock slope and shade from three axis-aligned planes in local space.
// Returns vec4(grad_x, grad_y, grad_z, shade_delta), each centered around 0.
vec4 rock_triplanar(vec3 p, vec3 local_n)
{
    vec3 w = max(abs(normalize(local_n)) - 0.2, 0.0);
    w /= max(w.x + w.y + w.z, 1e-4);
    vec3 sx = texture(rock_map, p.zy).rgb - 0.5;
    vec3 sy = texture(rock_map, p.xz).rgb - 0.5;
    vec3 sz = texture(rock_map, p.xy).rgb - 0.5;
    vec3 grad = w.x * vec3(0.0, sx.y, sx.x)
        + w.y * vec3(sy.x, 0.0, sy.y)
        + w.z * vec3(sz.x, sz.y, 0.0);
    float shade = w.x * sx.z + w.y * sy.z + w.z * sz.z;
    return vec4(grad * 2.0, shade * 2.0);
}
"""

ROCK_BAKE_VERTEX_SHADER = """#version 330 core
in vec2 position;
out vec2 v_uv;

void main()
{
    v_uv = position * 0.5 + 0.5;
    gl_Position = vec4(position, 0.0, 1.0);
}
"""

# Noise that repeats after a whole number of cells, for seamless tiles
PERIODIC_NOISE_GLSL = """
vec2 wrap(vec2 p, float period)
{
    return mod(mod(p, period) + period, period);
}

float hash2(vec2 p)
{
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float periodic_noise(vec2 uv, float period, vec2 shift)
{
    vec2 p = uv * period;
    vec2 i = floor(p);
    vec2 f = p - i;
    f = f * f * (3.0 - 2.0 * f);
    vec2 i00 = wrap(i, period) + shift;
    vec2 i10 = wrap(i + vec2(1.0, 0.0), period) + shift;
    vec2 i01 = wrap(i + vec2(0.0, 1.0), period) + shift;
    vec2 i11 = wrap(i + vec2(1.0, 1.0), period) + shift;
    return mix(
        mix(hash2(i00), hash2(i10), f.x),
        mix(hash2(i01), hash2(i11), f.x),
        f.y
    );
}
"""

# Bakes a seamless 2D regolith and crater tile once at startup: RG = height slope, B = shade
ROCK_BAKE_FRAGMENT_SHADER = (
    """#version 330 core
in vec2 v_uv;
out vec4 frag_color;

"""
    + PERIODIC_NOISE_GLSL
    + """
// Returns vec2(height, bowl_darkness) for periodic craters with raised rims
vec2 periodic_craters(vec2 uv, float period, vec2 shift, float chance)
{
    vec2 p = uv * period;
    vec2 cell = floor(p);
    float height = 0.0;
    float dark = 0.0;
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            vec2 c = cell + vec2(float(x), float(y));
            vec2 w = wrap(c, period) + shift;
            if (hash2(w + 73.1) > chance) {
                continue;
            }
            vec2 mid = c + 0.18 + 0.64 * vec2(hash2(w), hash2(w + 31.7));
            float radius = 0.18 + 0.34 * hash2(w + 11.9);
            float t = length(p - mid) / radius;
            float bowl = 1.0 - smoothstep(0.0, 0.96, t);
            float rim = max(0.0, 1.0 - abs(t - 1.0) / 0.34);
            height += (-bowl + 0.28 * rim) * radius;
            dark += bowl * (0.55 + 0.45 * radius) - 0.16 * rim;
        }
    }
    return vec2(height, dark);
}

float rock_fbm(vec2 uv)
{
    return 0.50 * periodic_noise(uv, 4.0, vec2(1.0, 3.0))
        + 0.25 * periodic_noise(uv, 8.0, vec2(11.0, 7.0))
        + 0.13 * periodic_noise(uv, 16.0, vec2(23.0, 17.0))
        + 0.07 * periodic_noise(uv, 32.0, vec2(41.0, 29.0))
        + 0.05 * periodic_noise(uv, 64.0, vec2(59.0, 47.0));
}

float rock_height(vec2 uv)
{
    vec2 c1 = periodic_craters(uv, 5.0, vec2(3.0, 9.0), 0.55);
    vec2 c2 = periodic_craters(uv, 11.0, vec2(19.0, 43.0), 0.50);
    vec2 c3 = periodic_craters(uv, 23.0, vec2(61.0, 13.0), 0.45);
    return 0.022 * rock_fbm(uv) + 0.044 * c1.x + 0.024 * c2.x + 0.011 * c3.x;
}

void main()
{
    const float STEP = 1.0 / 512.0;
    float sx = (rock_height(v_uv + vec2(STEP, 0.0)) - rock_height(v_uv - vec2(STEP, 0.0))) / (2.0 * STEP);
    float sy = (rock_height(v_uv + vec2(0.0, STEP)) - rock_height(v_uv - vec2(0.0, STEP))) / (2.0 * STEP);

    vec2 c1 = periodic_craters(v_uv, 5.0, vec2(3.0, 9.0), 0.55);
    vec2 c2 = periodic_craters(v_uv, 11.0, vec2(19.0, 43.0), 0.50);
    vec2 c3 = periodic_craters(v_uv, 23.0, vec2(61.0, 13.0), 0.45);
    float tone = 0.60 * periodic_noise(v_uv, 4.0, vec2(71.0, 29.0))
        + 0.40 * periodic_noise(v_uv, 8.0, vec2(17.0, 83.0)) - 0.5;
    float pit_dark = 0.40 * c1.y + 0.28 * c2.y + 0.16 * c3.y;
    float shade = clamp(0.5 + tone * 0.55 - (pit_dark - 0.045) * 0.55, 0.0, 1.0);
    vec2 slope = clamp(vec2(sx, sy) * 0.5 + 0.5, 0.0, 1.0);
    frag_color = vec4(slope, shade, 1.0);
}
"""
)

# Finds the place in the shadow map. This is done for each vertex, as the sun is so far away that nothing bends
SHADOW_PLACE_GLSL = """
out vec3 v_shadow_place;  // Each axis from 0 to 1

uniform vec3 light_dir;
uniform mat4 shadow_matrix;  // From the world to the shadow map, each axis from -1 to 1
uniform float shadow_texel;  // Size of a texel of the shadow map in the world

void find_shadow_place(vec3 world_pos, vec3 n)
{
    // Off the surface, or it would cast a shadow on itself
    vec3 shift = n * (1.0 + 2.5 * (1.0 - max(dot(n, normalize(light_dir)), 0.0)));
    v_shadow_place = (shadow_matrix * vec4(world_pos + shift * shadow_texel, 1.0)).xyz * 0.5 + 0.5;
}
"""

# Shadows that the sun casts, from maps of the depth as seen from it
SUN_SHADOW_GLSL = """
uniform float shadows;  // 0 = none, 1 = from shadow_map, 2 = also from the coarser shadow_map_far around it
uniform sampler2D shadow_map;
uniform sampler2D shadow_map_far;
uniform vec3 shadow_far_scale;  // From a place in shadow_map to that in shadow_map_far, which faces the same way
uniform vec3 shadow_far_shift;
in vec3 v_shadow_place;

const float SHADOW_BIAS = 0.00008;
const float SHADOW_FADE = 0.88;  // The shadows of the far map fade out from here to its sides

// Blend the four closest texels
float open_share(sampler2D depth_map, vec3 place)
{
    ivec2 last = textureSize(depth_map, 0) - 1;
    vec2 spot = place.xy * vec2(last + 1) - 0.5;
    vec2 corner = floor(spot);
    vec2 part = spot - corner;
#ifdef GL_ARB_texture_gather
    vec4 depths = textureGather(depth_map, (corner + 1.0) / vec2(last + 1)).wzxy;
#else
    ivec2 low = clamp(ivec2(corner), ivec2(0), last), high = clamp(ivec2(corner) + 1, ivec2(0), last);
    vec4 depths = vec4(
        texelFetch(depth_map, low, 0).r,
        texelFetch(depth_map, ivec2(high.x, low.y), 0).r,
        texelFetch(depth_map, ivec2(low.x, high.y), 0).r,
        texelFetch(depth_map, high, 0).r
    );
#endif
    vec4 open = step(vec4(place.z - SHADOW_BIAS), depths);
    return mix(mix(open.x, open.y, part.x), mix(open.z, open.w, part.x), part.y);
}

float open_share_alone(sampler2D depth_map, vec3 place);

bool is_on_map(vec3 place)
{
    return all(greaterThanEqual(place, vec3(0.0))) && all(lessThanEqual(place, vec3(1.0)));
}

// Share of the sunlight that reaches a place
float sun_visibility(vec3 n, vec3 l)
{
    if (shadows < 0.5 || dot(n, l) <= 0.0) {
        return 1.0;
    }
    if (shadows < 1.5) {
        return is_on_map(v_shadow_place) ? open_share_alone(shadow_map, v_shadow_place) : 1.0;
    }
    if (is_on_map(v_shadow_place)) {
        return open_share(shadow_map, v_shadow_place);
    }
    vec3 far_place = v_shadow_place * shadow_far_scale + shadow_far_shift;
    if (!is_on_map(far_place)) {
        return 1.0;
    }
    vec2 aside = abs(far_place.xy * 2.0 - 1.0);
    float faded = smoothstep(SHADOW_FADE, 1.0, max(aside.x, aside.y));
    return mix(open_share(shadow_map_far, far_place), 1.0, faded);
}
"""

# How the single map of the opening is read
SMOOTH_SHADOW_GLSL = """
// Average over three texels in each direction, and weigh the outer ones so that the edge is smooth
float open_share_alone(sampler2D depth_map, vec3 place)
{
    ivec2 last = textureSize(depth_map, 0) - 1;
    vec2 spot = place.xy * vec2(last + 1) - 0.5;
    ivec2 corner = ivec2(floor(spot));
    vec2 part = fract(spot);
    float open = 0.0;
    for (int x = -1; x <= 2; x++) {
        for (int y = -1; y <= 2; y++) {
            float weight = (x == -1 ? 1.0 - part.x : x == 2 ? part.x : 1.0)
                * (y == -1 ? 1.0 - part.y : y == 2 ? part.y : 1.0);
            float depth = texelFetch(depth_map, clamp(corner + ivec2(x, y), ivec2(0), last), 0).r;
            open += weight * step(place.z - SHADOW_BIAS, depth);
        }
    }
    return open / 9.0;
}
"""

# Draws nothing but the depth of the solid models and of the lunar ground as seen from the sun
SHADOW_VERTEX_SHADER = """#version 330 core
layout(location = 0) in vec3 position;

uniform mat4 model;
uniform mat4 shadow_matrix;

void main()
{
    gl_Position = shadow_matrix * model * vec4(position, 1.0);
}
"""

SHADOW_FRAGMENT_SHADER = """#version 330 core
void main()
{
}
"""

ROCK_VERTEX_SHADER = (
    """#version 330 core
layout(location = 0) in vec3 position;  // As in the shader of the shadow maps
in vec3 normal;
in vec4 color;

out vec3 v_place;
out vec3 v_local_normal;
out vec3 v_normal;
flat out vec3 v_axis_x;
flat out vec3 v_axis_y;
flat out vec3 v_axis_z;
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
"""
    + SHADOW_PLACE_GLSL
    + """
void main()
{
    vec4 world_pos = model * vec4(position, 1.0);
    vec4 view_pos = window.view * world_pos;
    gl_Position = window.projection * view_pos;

    mat3 normal_matrix = transpose(inverse(mat3(model)));
    v_place = position;
    v_local_normal = normal;
    v_normal = normalize(normal_matrix * normal);
    v_axis_x = normalize(model[0].xyz);
    v_axis_y = normalize(model[1].xyz);
    v_axis_z = normalize(model[2].xyz);
    v_color = color;
    v_view_dist = length(view_pos.xyz);
    v_plane_dist = dot(world_pos.xyz - plane_origin, plane_normal);
    find_shadow_place(world_pos.xyz, v_normal);
}
"""
)

ROCK_FRAGMENT_SHADER = (
    """#version 330 core
#extension GL_ARB_texture_gather : enable
in vec3 v_place;
in vec3 v_local_normal;
in vec3 v_normal;
flat in vec3 v_axis_x;
flat in vec3 v_axis_y;
flat in vec3 v_axis_z;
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
uniform vec3 tex_scale;
uniform float planar_mode;  // 1 = two rotated 2D XZ layers (moon terrain), 0 = 3D triplanar (asteroids)
uniform float bump_strength;
uniform float shade_strength;
"""
    + ROCK_SURFACE_GLSL
    + SUN_SHADOW_GLSL
    + """
float open_share_alone(sampler2D depth_map, vec3 place)
{
    return open_share(depth_map, place);
}
"""
    + """
// Two rotated 2D scales across XZ so the lunar plain never shows a repeating grid
vec4 rock_planar_xz(vec2 p)
{
    const mat2 TURN = mat2(0.8, -0.6, 0.6, 0.8);
    vec3 a = texture(rock_map, p).rgb - 0.5;
    vec3 b = texture(rock_map, TURN * p * 0.37 + vec2(0.31, 0.73)).rgb - 0.5;
    vec2 grad_b = (transpose(TURN) * b.xy) * 0.65;
    vec2 grad = a.xy * 0.85 + grad_b;
    float shade = a.z * 0.70 + b.z * 0.55;
    return vec4(grad.x * 2.0, 0.0, grad.y * 2.0, shade * 2.0);
}

void main()
{
    if (clip_mode > 0.5 && v_plane_dist < 0.0) {
        discard;
    }
    if (clip_mode < -0.5 && v_plane_dist >= 0.0) {
        discard;
    }

    vec3 n = normalize(v_normal);
    vec4 detail = planar_mode > 0.5
        ? rock_planar_xz(v_place.xz * tex_scale.x)
        : rock_triplanar(v_place * tex_scale, v_local_normal);
    vec3 world_grad = v_axis_x * detail.x + v_axis_y * detail.y + v_axis_z * detail.z;
    world_grad -= n * dot(world_grad, n);
    n = normalize(n - bump_strength * world_grad);

    vec3 l = normalize(light_dir);
    float diffuse = max(dot(n, l), 0.0) * sun_visibility(normalize(v_normal), l);
    float back_fill = max(dot(n, -l), 0.0) * 0.14;
    float ambient = 0.24;
    float lighting = min(ambient + diffuse * 0.76 + back_fill, 1.0);

    float surface_shade = clamp(1.0 + detail.w * shade_strength, 0.62, 1.38);
    vec3 base_rgb = v_color.rgb * tint_color.rgb * surface_shade * lighting;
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
)

SOLID_VERTEX_SHADER = (
    """#version 330 core
layout(location = 0) in vec3 position;  // As in the shader of the shadow maps
in vec3 normal;
in vec3 color;
in vec4 surface;  // Metallic, roughness, glow, openness

out vec3 v_place;
out vec3 v_local_normal;
out vec3 v_world_pos;
out vec3 v_normal;
flat out vec3 v_axis_x;
flat out vec3 v_axis_y;
flat out vec3 v_axis_z;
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
"""
    + SHADOW_PLACE_GLSL
    + """
void main()
{
    vec4 world_pos = model * vec4(position, 1.0);
    vec4 view_pos = window.view * world_pos;
    gl_Position = window.projection * view_pos;
    v_place = position;
    v_local_normal = normal;
    v_world_pos = world_pos.xyz;
    v_normal = mat3(model) * normal;
    v_axis_x = normalize(model[0].xyz);
    v_axis_y = normalize(model[1].xyz);
    v_axis_z = normalize(model[2].xyz);
    v_color = color;
    v_surface = surface;
    v_view_dist = length(view_pos.xyz);
    v_plane_dist = dot(world_pos.xyz - plane_origin, plane_normal);
    find_shadow_place(world_pos.xyz, normalize(v_normal));
}
"""
)

# Color of the dawn sky in a direction. The ground and solid models fade into the same color at the horizon
DAWN_GLSL = """
uniform vec3 sun_dir;
uniform float sunlight;  // 1 = the sun is well above the horizon, 0 = it has not risen yet
uniform float air;      // 0 = seen from orbit, 1 = inside the atmosphere
uniform vec3 veil_color;
uniform float veil;  // How far glowing or underground air hides the sky

// h is the height above the horizon
vec3 dawn(vec3 dir, float h)
{
    // Rounding could make it negative right across from the sun, for which pow() is undefined
    float side = max(dot(normalize(dir.xz + vec2(1e-5)), normalize(sun_dir.xz)) * 0.5 + 0.5, 0.0);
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

# Light of the channels of energy on the floor of the second stronghold room and on the ribs of its wall. Their paths are
# those of FLOOR_CHANNELS in assets/stronghold/build_rooms.py, as (distance from the center, offset to the side)
VAULT_LIGHT_GLSL = """
uniform vec3 vault_light;  // Color of the channels, black = none
uniform vec2 vault_range;  // Heights of the floor and of the top of the vault
uniform float room_time;
uniform float feed;  // 1 = the glowing parts of this model are channels, which surge

const float BAY = 0.52359878;  // Angle between the channels
const float CHANNEL_REACH = 3.2;
const vec2 MAIN_EVEN[8] = vec2[8](vec2(15.2, 0.0), vec2(27.0, 0.0), vec2(29.2, 2.2), vec2(43.0, 2.2),
    vec2(47.4, -2.2), vec2(60.0, -2.2), vec2(62.2, 0.0), vec2(86.0, 0.0));
const vec2 MAIN_ODD[8] = vec2[8](vec2(15.2, 0.0), vec2(34.0, 0.0), vec2(36.4, -2.4), vec2(52.0, -2.4),
    vec2(54.4, 0.0), vec2(62.0, 0.0), vec2(71.0, 0.0), vec2(86.0, 0.0));
const vec2 SIDE_EVEN[8] = vec2[8](vec2(29.0, -2.0), vec2(39.0, -2.0), vec2(42.5, -5.5), vec2(54.0, -5.5),
    vec2(65.0, 1.6), vec2(70.0, 1.6), vec2(73.0, 4.6), vec2(81.0, 4.6));
const vec2 SIDE_ODD[8] = vec2[8](vec2(38.0, 1.4), vec2(47.0, 1.4), vec2(50.6, 5.0), vec2(61.0, 5.0),
    vec2(58.0, -1.8), vec2(66.0, -1.8), vec2(69.4, -5.2), vec2(78.0, -5.2));

vec2 nearest(vec2 p, vec2 a, vec2 b)
{
    vec2 ab = b - a;
    return a + ab * clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0);
}

vec2 closer(vec2 p, vec2 a, vec2 b)
{
    return dot(p - a, p - a) < dot(p - b, p - b) ? a : b;
}

// Surges of energy run from the center over the floor and up the ribs. Those of neighboring channels alternate
float surge(float way, float odd)
{
    return 0.30 + 1.25 * pow(0.5 + 0.5 * cos(6.2831853 * (way / 64.0 - room_time / 5.0 + 0.5 * odd)), 4.0);
}

float glow_from(vec3 to_light, vec3 n)
{
    float d2 = dot(to_light, to_light);
    // The light wraps around, as the channels stand out a little and the air is hazy
    float facing = max(0.45 + 0.55 * dot(n, to_light) / sqrt(d2 + 0.01), 0.0);
    return facing / (1.0 + d2 / (CHANNEL_REACH * CHANNEL_REACH));
}

bool in_vault(vec3 place)
{
    return vault_light.r > 0.0 && place.y > vault_range.x - 1.5 && place.y < vault_range.y + 1.5;
}

// Turn a place into the bay around its closest channel: distance along it, height, and offset. w tells every other bay
vec4 bay_place(vec3 place)
{
    float bay = floor(atan(place.z, -place.x) / BAY + 0.5);
    float c = cos(bay * BAY);
    float s = sin(bay * BAY);
    vec2 p = vec2(-place.x, place.z);
    return vec4(p.x * c + p.y * s, place.y - vault_range.x, p.y * c - p.x * s, mod(bay, 2.0));
}

// Length of the way that the energy has come at a place on a channel
float channel_way(vec4 p)
{
    return p.x > 84.0 || p.y > 2.0 ? 86.0 + p.y + max(80.0 - p.x, 0.0) : p.x;
}

vec3 channel_light(vec3 place, vec3 normal)
{
    vec4 p = bay_place(place);
    vec4 turned = bay_place(place + normal);
    vec3 n = turned.xyz - p.xyz;
    if (abs(turned.w - p.w) > 0.5) {  // The normal crosses over to the next bay
        n = vec3(0.0, normal.y, 0.0);
    }
    bool odd = p.w > 0.5;
    vec2 on_main = vec2(1e4);
    vec2 on_side = vec2(1e4);
    for (int i = 0; i < 7; i++) {
        on_main = closer(p.xz, on_main, odd ? nearest(p.xz, MAIN_ODD[i], MAIN_ODD[i + 1])
            : nearest(p.xz, MAIN_EVEN[i], MAIN_EVEN[i + 1]));
        if (i != 3) {  // The gap between the two side channels
            on_side = closer(p.xz, on_side, odd ? nearest(p.xz, SIDE_ODD[i], SIDE_ODD[i + 1])
                : nearest(p.xz, SIDE_EVEN[i], SIDE_EVEN[i + 1]));
        }
    }
    float sum = glow_from(vec3(on_main.x, 0.3, on_main.y) - p.xyz, n) * surge(on_main.x, p.w);
    sum += 0.6 * glow_from(vec3(on_side.x, 0.3, on_side.y) - p.xyz, n) * surge(on_side.x, p.w);
    // The rib stands upright up to the vault, and then bends over to the opening in the middle
    float rise = clamp((p.y - 21.0) / 13.0, 0.0, 0.97);
    vec3 on_rib = vec3(14.0 + 71.6 * sqrt(1.0 - rise * rise), max(p.y, 0.3), 0.0);
    sum += 1.3 * glow_from(on_rib - p.xyz, n) * surge(channel_way(vec4(on_rib, 0.0)), p.w);
    // Dark at the border to the next bay, whose channels take other paths, or a seam would show
    float border = 1.0 - abs(p.z) / max(p.x * tan(BAY * 0.5), 0.001);
    return vault_light * sum * smoothstep(0.0, 0.5, border);
}
"""

# Light that shimmers like that in a pool of water above a reactor
POOL_LIGHT_GLSL = """
float pool_shimmer(vec3 place)
{
    // Webs of bright lines, which are where slowly swaying waves cross zero
    vec3 p = place * 0.11 + vec3(0.0, -room_time * 0.22, 0.0);
    float web = 0.0;
    for (int i = 0; i < 2; i++) {
        p += 0.9 * sin(p.yzx * 1.3 + vec3(0.0, 1.7, 3.1) + room_time * 0.31);
        web += pow(1.0 - abs(sin(p.x + p.z) * cos(p.y - 0.6 * p.z)), 5.0);
        p = p * 1.7 + 2.3;
    }
    return web;
}
"""

# What of the dark rooms of the stronghold is mirrored in the polished shells of their bosses
ROOM_MIRROR_GLSL = """
uniform float gloss;  // Strength of the mirror image of the room, 0 = none

// Way along a ray from inside an upright round room to its wall
float way_to_wall(vec3 place, vec3 ray, float radius)
{
    float a = max(dot(ray.xz, ray.xz), 0.0001);
    float b = dot(place.xz, ray.xz);
    float c = min(dot(place.xz, place.xz) - radius * radius, 0.0);
    return (sqrt(b * b - a * c) - b) / a;
}

// The image is so blurred that no single line shows, which would rush over the shells whenever a boss turns
vec3 mirrored_room(vec3 place, vec3 ray, float roughness)
{
    if (in_vault(place)) {
        // The glow of the channels, most of which are on the floor, and a little of the ribs around the room
        vec3 spot = place + ray * way_to_wall(place, ray, 85.0);
        float ribs = 0.5 + 0.5 * cos(atan(spot.z, -spot.x) / BAY * 6.2831853);
        float floor_share = smoothstep(0.5, -0.9, ray.y);
        return VAULT_MIRROR * vault_light * (floor_share + 0.12 * ribs * (1.0 - ray.y * ray.y));
    }
    if (deep_light.b > 0.0 && place.y < deep_range.y) {
        // The blue light at the bottom of the shaft, which sways slowly
        float sway = 0.5 + 0.5 * sin(dot(ray, vec3(1.7, 0.6, 1.3)) + room_time * 0.5);
        return SHAFT_MIRROR * deep_light * smoothstep(0.5, -1.0, ray.y) * (0.75 + 0.25 * sway);
    }
    return HALL_MIRROR * surroundings(ray, roughness * 0.5);
}
"""

# Lights close to the solid models, such as the exhaust of the ships in the opening. Each shines from a line
NEAR_LIGHTS = 8  # As in NEAR_LIGHT_GLSL
NEAR_LIGHT_GLSL = """
const int NEAR_LIGHTS = 8;
uniform int near_light_count;  // 0 = none, which costs nothing
uniform vec3 near_light_start[NEAR_LIGHTS];
uniform vec3 near_light_end[NEAR_LIGHTS];
uniform vec4 near_light_color[NEAR_LIGHTS];  // Color, and the distance at which it has faded to a quarter

vec3 near_light(vec3 place, vec3 n, vec3 v, vec3 base, vec3 f0, float metallic, float roughness)
{
    vec3 sum = vec3(0.0);
    for (int i = 0; i < near_light_count; i++) {
        vec3 line = near_light_end[i] - near_light_start[i];
        float along = clamp(dot(place - near_light_start[i], line) / max(dot(line, line), 1e-6), 0.0, 1.0);
        vec3 way = near_light_start[i] + line * along - place;
        float share = dot(way, way) / (near_light_color[i].w * near_light_color[i].w);
        if (share < 16.0) {
            float strength = (1.0 - share / 16.0) / ((1.0 + share) * (1.0 + share));
            sum += shade(n, v, normalize(way + n * 1e-4), near_light_color[i].rgb * strength, base, f0, metallic,
                max(roughness, 0.35));
        }
    }
    return sum;
}
"""

SOLID_FRAGMENT_SHADER = (
    """#version 330 core
#extension GL_ARB_texture_gather : enable
in vec3 v_place;
in vec3 v_local_normal;
in vec3 v_world_pos;
in vec3 v_normal;
flat in vec3 v_axis_x;
flat in vec3 v_axis_y;
flat in vec3 v_axis_z;
in vec3 v_color;
in vec4 v_surface;
in float v_view_dist;
in float v_plane_dist;

out vec4 frag_color;

uniform vec3 camera_pos;
uniform vec3 light_dir;
uniform vec3 sun_color;
uniform vec3 back_light;
uniform vec3 sky_low;
uniform vec3 sky_high;
uniform vec3 env_low;
uniform vec3 env_high;
uniform vec3 env_band;
uniform float fill;  // Strength of all light but that of the sun, 1 = normal
uniform float rock_detail;  // 1 = add baked crater/regolith detail on rock material (roughness > 0.9)
uniform float flash;  // 0 = normal, 1 = white-hot (blinking after a hit)
uniform float ghost;  // 0 = solid, 1 = see-through with brighter rims
uniform float opacity;  // Below 1 for wrecks that fade out
uniform vec3 tint;
uniform float lamp;  // Brightness of the glowing parts, 1 = normal
uniform vec3 deep_light;  // Light that shines up from the bottom of a shaft, black = none
uniform vec2 deep_range;  // Heights of the bottom and of the level that the light just reaches
uniform float shimmer;  // Share of the light from below that moves like that under water
uniform vec3 fog_color;
uniform float fog_near;
uniform float fog_far;
uniform float fog_max;
uniform float fog_enabled;
uniform float dawn_fog;  // 1 = fade toward the dawn horizon color behind each fragment
uniform float clip_mode;   // 0 = full, +1 = far side only (opaque), -1 = near side only (translucent)
uniform float near_alpha;
"""
    + DAWN_GLSL
    + ROCK_SURFACE_GLSL
    + SUN_SHADOW_GLSL
    + SMOOTH_SHADOW_GLSL
    + VAULT_LIGHT_GLSL
    + POOL_LIGHT_GLSL
    + """
const float PI = 3.14159265;
const float HALL_MIRROR = 3.0;  // The polish makes up for how little of the light a shell would throw back
const float VAULT_MIRROR = 0.8;
const float SHAFT_MIRROR = 3.0;
const float DEEP_HAZE = 0.09;  // Share of the light from below that the air scatters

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

"""
    + NEAR_LIGHT_GLSL
    + """
// Stand-in for a reflected scene: dark below, a bright band at the horizon, and the sky or ceiling above
vec3 surroundings(vec3 dir, float roughness)
{
    float blur = mix(0.12, 0.7, roughness);
    vec3 result = mix(env_low, env_high, smoothstep(-blur, blur, dir.y));
    float band = exp(-(dir.y - 0.12) * (dir.y - 0.12) / (blur * blur));
    return result + env_band * band * (1.0 - 0.6 * roughness);
}

"""
    + ROOM_MIRROR_GLSL
    + """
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
    if (roughness > 0.9 && rock_detail > 0.5) {
        vec4 detail = rock_triplanar(v_place * 0.42, v_local_normal);
        vec3 world_grad = v_axis_x * detail.x + v_axis_y * detail.y + v_axis_z * detail.z;
        world_grad -= n * dot(world_grad, n);
        n = normalize(n - 0.85 * world_grad);
        color *= clamp(1.0 + detail.w * 0.42, 0.55, 1.45);
    }
    vec3 f0 = mix(vec3(0.04), color, metallic);

    vec3 lit = shade(n, v, sun, sun_color, color, f0, metallic, roughness) * mix(0.35, 1.0, openness)
        * sun_visibility(n, sun);
    // Fill light from the far side, and a weak one from the camera so that the ship never turns into a black shape
    lit += shade(n, v, normalize(vec3(-sun.x, -0.25, -sun.z)), back_light, color, f0, metallic, roughness)
        * openness * fill;
    lit += shade(n, v, v, vec3(0.55), color, f0, metallic, max(roughness, 0.5)) * openness * fill;

    vec3 sky = mix(sky_low, sky_high, n.y * 0.5 + 0.5);
    vec3 fresnel = f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 5.0);
    lit += (color * (1.0 - metallic) * sky + fresnel * surroundings(reflect(-v, n), roughness)) * openness * openness
        * fill;
    float power = lamp;
    if (in_vault(v_world_pos)) {
        lit += mix(v_color, vec3(0.3), 0.3) * channel_light(v_world_pos, n) * openness;
        if (feed > 0.5) {
            vec4 spot = bay_place(v_world_pos);
            power *= surge(channel_way(spot), spot.w);
        }
    }
    lit += color * v_surface.z * power;
    lit += near_light(v_world_pos, n, v, color, f0, metallic, roughness) * mix(0.3, 1.0, openness);

    // The light from below brushes along upright walls too. It is not tinted, or red walls would swallow the blue
    float deep = 1.0 - clamp((v_world_pos.y - deep_range.x) / max(deep_range.y - deep_range.x, 0.001), 0.0, 1.0);
    deep *= sqrt(deep);
    float ripple = deep > 0.0 && shimmer > 0.0 ? mix(1.0, 0.35 + 1.5 * pool_shimmer(v_world_pos), shimmer) : 1.0;
    lit += mix(v_color, vec3(0.3), 0.4) * deep_light * deep * ripple * (0.55 - 0.45 * n.y) * openness;

    if (gloss > 0.0) {
        // A clear coat, which mirrors more at a flat angle. The glowing parts have none, as their color tells something
        float coat = mix(0.22, 1.0, pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 4.0)) * (1.0 - roughness)
            * (1.0 - min(v_surface.z, 1.0));
        lit += gloss * coat * mirrored_room(v_world_pos, reflect(-v, n), roughness) * openness;
    }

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
    vec3 haze = fog_color + deep_light * deep * DEEP_HAZE;
    if (dawn_fog > 0.5) {
        haze = mix(dawn(-v, 0.0), veil_color, veil);
    }
    frag_color = vec4(mix(shown, haze, fog_factor), alpha * opacity);
}
"""
)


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
    + """
void main()
{
    vec3 dir = normalize(v_dir);
    float h = dot(dir, zenith_dir) - horizon;
    vec3 color = dawn(dir, max(h, 0.0));
    float facing = max(dot(dir, normalize(sun_dir)), 0.0);

    // The sun shines on the squadron in orbit, and sinks behind the horizon during the descent
    color += vec3(0.55, 0.30, 0.12) * pow(facing, 60.0) * 0.6 * sunlight;
    float disc = smoothstep(0.99915, 0.99945, dot(dir, normalize(sun_dir))) * smoothstep(-0.002, 0.002, h);
    color = mix(color, vec3(1.0, 0.90, 0.70), disc);
    frag_color = vec4(mix(color, veil_color, veil), 1.0);
}
"""
)

# Bakes a seamless tile once at startup that tells where clouds are, as seen from above
CLOUD_TEX_SIZE = 512
CLOUD_BAKE_FRAGMENT_SHADER = (
    """#version 330 core
in vec2 v_uv;
out vec4 frag_color;
"""
    + PERIODIC_NOISE_GLSL
    + """
void main()
{
    vec2 bend = vec2(periodic_noise(v_uv, 6.0, vec2(5.0, 91.0)), periodic_noise(v_uv, 6.0, vec2(67.0, 13.0))) - 0.5;
    vec2 uv = v_uv + bend * 0.07;
    float broad = 0.62 * periodic_noise(uv, 4.0, vec2(3.0, 19.0)) + 0.38 * periodic_noise(uv, 9.0, vec2(37.0, 7.0));
    frag_color = vec4(vec3(broad), 1.0);
}
"""
)

# Bakes one slice of a seamless block of round puffs, which give the clouds their shape: R = 1 in the middle of a puff
PUFF_TEX_SIZE = 64
PUFF_BAKE_FRAGMENT_SHADER = """#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform float slice;  // From 0 to 1

vec3 random_place(vec3 cell)
{
    vec3 p = fract(cell * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

// 1 at the middle of the closest puff, and 0 between them
float puffs(vec3 place, float period, float seed)
{
    vec3 p = place * period;
    vec3 home = floor(p);
    float closest = 1.0;
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            for (int z = -1; z <= 1; z++) {
                vec3 cell = home + vec3(float(x), float(y), float(z));
                vec3 away = cell + random_place(mod(cell + period, period) + seed) - p;
                closest = min(closest, dot(away, away));
            }
        }
    }
    return 1.0 - sqrt(closest);
}

void main()
{
    vec3 place = vec3(v_uv, slice);
    float shape = 0.56 * puffs(place, 5.0, 3.0) + 0.29 * puffs(place, 10.0, 19.0) + 0.15 * puffs(place, 20.0, 41.0);
    frag_color = vec4(vec3(shape), 1.0);
}
"""

# The layer of clouds over the plains, as thick as it looks. The squadron sees it from above, falls through it, and then
# flies below the same clouds. It is drawn in a
# coarser image of its own, as it is soft and takes long
CLOUD_HEIGHTS = (1300.0, 2000.0)  # Of its bottom and top above the sphere of the planet
CLOUD_FRAGMENT_SHADER = """#version 330 core
in vec3 v_dir;
layout(location = 0) out vec4 frag_color;  // Color times opacity, and opacity
layout(location = 1) out float distance_share;  // Distance times opacity

uniform vec3 camera_pos;
uniform vec3 zenith_dir;  // Away from the center of the planet
uniform float horizon;  // Height of the horizon in view directions
uniform float camera_height;  // Above the sphere of the planet
uniform float planet_radius;
uniform vec2 cloud_heights;  // Bottom and top of the layer
uniform float pixel;  // Size of a pixel at a distance of 1
uniform sampler2D cloud_map;  // See CLOUD_BAKE_FRAGMENT_SHADER
uniform sampler3D puff_map;   // See PUFF_BAKE_FRAGMENT_SHADER
uniform float fineness;  // How much smaller puffs add to the large ones, for clouds seen from close by. 0 saves their time
uniform vec3 sun_dir;  // These four are as in DAWN_GLSL
uniform float sunlight;
uniform vec3 veil_color;
uniform float veil;

const int STEPS = 11;
const float REACH = 9000.0;  // Longest way through the layer that is looked at
const vec2 START = vec2(0.13);  // Puts a cloud in the way of the squadron, and gaps beside it
const float BROAD_TILE = 15000.0;
const float PUFF_TILE = 2900.0;
const vec2 OPACITY = vec2(0.60, 0.85);  // Before and after sunrise. Enemies must stand out against the clouds
const float MOST_PUFF = 0.17;  // That cloud_puffs() adds
const float SOLID = 1.0 / 9.0;  // Value from which a cloud is as dense as it can be
const float MOST_SMALL_PUFF = 0.10;  // That the two smaller kinds add together

// Distances at which a ray is at some height. It curves away from the planet, as seen from the ground. x < 0: never
vec2 crossings(float rise, float bend, float height)
{
    float c = camera_height - height;
    float d = rise * rise - 4.0 * bend * c;
    if (d < 0.0) {
        return vec2(-1.0);
    }
    float q = -0.5 * (rise + (rise < 0.0 ? -sqrt(d) : sqrt(d)));
    vec2 t = vec2(q / bend, c / q);
    return vec2(min(t.x, t.y), max(t.x, t.y));
}

// Share of a place above which clouds can be, as seen from above
float cloud_cover(vec2 p, float blur)
{
    const mat2 TURN = mat2(0.8, -0.6, 0.6, 0.8);
    return textureLod(cloud_map, p / BROAD_TILE + START, blur - log2(BROAD_TILE / 512.0)).r * 0.62
        + textureLod(cloud_map, TURN * p / 5300.0, blur - log2(5300.0 / 512.0)).r * 0.38;
}

// Place in units of the puff tile. level goes from 0 at the bottom of the layer to 1 at its top
vec3 puff_place(vec2 p, float level)
{
    return vec3(p.x, level * (cloud_heights.y - cloud_heights.x) * 1.15, p.y) / PUFF_TILE;
}

// How much the puffs add to it
float cloud_puffs(vec3 place, float detail)
{
    return (textureLod(puff_map, place, detail).r - 0.52) * 0.50;
}

// The same for the puffs on the large ones, and for the smallest ones
float small_puffs(vec3 place, float detail)
{
    return fineness > 0.0 ? cloud_puffs(place.zxy * 3.7 + 0.31, detail + log2(3.7)) * 0.42 * fineness : 0.0;
}

float tiny_puffs(vec3 place, float detail)
{
    return fineness > 0.0 ? cloud_puffs(place.yzx * 11.3 + 0.17, detail + log2(11.3)) * 0.18 * fineness : 0.0;
}

void main()
{
    vec3 dir = normalize(v_dir);
    float rise = dot(dir, zenith_dir);
    float bend = max((1.0 - rise * rise) * 0.5 / planet_radius, 1e-9);
    vec2 low = crossings(rise, bend, cloud_heights.x);
    vec2 high = crossings(rise, bend, cloud_heights.y);

    // Where the ray enters and leaves the layer
    float start = 0.0;
    float end = 0.0;
    if (camera_height < cloud_heights.x) {
        if (rise < 0.0 && crossings(rise, bend, 0.0).x > 0.0) {
            discard;  // The ground is in front of it
        }
        start = low.y;
        end = high.y;
    } else {
        if (camera_height > cloud_heights.y) {
            if (rise >= 0.0 || high.x < 0.0) {
                discard;
            }
            start = high.x;
        }
        end = rise < 0.0 && low.x > 0.0 ? low.x : high.y;
    }
    end = min(end, start + REACH);

    vec2 sunward = normalize(sun_dir.xz);
    float stride = (end - start) / float(STEPS);
    // Shifted from pixel to pixel, or the steps would show as sheets. Each block of 4 x 4 pixels has all shifts once, so
    // that their average in CLOUD_SMOOTH_FRAGMENT_SHADER is smooth
    ivec2 a = ivec2(gl_FragCoord.xy) & 1;
    ivec2 b = (ivec2(gl_FragCoord.xy) >> 1) & 1;
    float shift = (float(4 * ((a.x ^ a.y) * 2 + a.y) + (b.x ^ b.y) * 2 + b.y) + 0.5) / 16.0;
    float open = 1.0;
    float brightness = 0.0;
    float away = 0.0;
    float blur = log2(max((start + 0.3 * (end - start)) * pixel, 1e-3));  // Level of detail for texels of 1 m
    float detail = blur - log2(PUFF_TILE / 64.0);
    for (int i = 0; i < STEPS; i++) {
        float t = start + (float(i) + shift) * stride;
        float level = (camera_height + (rise + bend * t) * t - cloud_heights.x) / (cloud_heights.y - cloud_heights.x);
        vec2 p = camera_pos.xz + dir.xz * t;
        float body = cloud_cover(p, blur) - mix(0.475, 0.66, level * level);
        if (body <= -MOST_PUFF - MOST_SMALL_PUFF * fineness) {
            continue;
        }
        vec3 place = puff_place(p, level);
        float puffs = cloud_puffs(place, detail);
        if (body + puffs <= -MOST_SMALL_PUFF * fineness) {
            continue;
        }
        puffs += small_puffs(place, detail);
        body += puffs;
        if (body < SOLID) {  // The tiny puffs only shape the edges
            body += tiny_puffs(place, detail);
        }
        if (body <= 0.0) {
            continue;
        }
        float density = min(body / SOLID, 1.0) * smoothstep(0.0, 0.10, level);
        float share = open * (1.0 - exp(-density * stride / 130.0));
        // The heads and the sides toward the sun are bright, and the bottom is dark
        vec3 sunny = puff_place(p + sunward * 170.0, level + 0.12);
        float lit = 0.34 + 0.72 * level + (puffs - cloud_puffs(sunny, detail) - small_puffs(sunny, detail)) * 3.2;
        brightness += clamp(lit, 0.0, 1.0) * share;
        away += t * share;
        open -= share;
        if (open < 0.03) {
            break;
        }
    }
    float cover = 1.0 - open;
    if (cover < 0.004) {
        discard;
    }
    brightness /= cover;
    away /= cover;

    // Only the lit parts catch the color of the sun, dimly before it rises, as the orange shots must stand out
    float side = max(dot(normalize(dir.xz + vec2(1e-5)), sunward) * 0.5 + 0.5, 0.0);
    float glow = side * side * side;
    vec3 dark = mix(mix(vec3(0.085, 0.080, 0.185), vec3(0.17, 0.10, 0.19), glow), vec3(0.40, 0.33, 0.46), sunlight);
    vec3 bright = mix(
        mix(vec3(0.25, 0.22, 0.39), vec3(0.48, 0.28, 0.32), glow), mix(vec3(0.93, 0.76, 0.78), vec3(1.0, 0.80, 0.66), glow),
        sunlight
    );
    vec3 color = mix(dark, bright, brightness);
    float h = rise - horizon;
    color = mix(color, veil_color, veil * smoothstep(-0.10, 0.05, h));
    float haze = away / (15000.0 + 1.6 * max(camera_height, 0.0));
    cover *= exp(-haze * haze) * mix(OPACITY.x, OPACITY.y, sunlight);
    // From above, they thin out toward the horizon, where the glow of the air against space must stay in sight
    float above = smoothstep(cloud_heights.y, cloud_heights.y + 1000.0, camera_height);
    cover *= 1.0 - above * smoothstep(-0.13, -0.02, h);
    frag_color = vec4(color * cover, cover);
    distance_share = away * cover;
}
"""

# Takes the average of each 4 x 4 pixels of the image of the clouds, half a pixel off, where four of them meet
CLOUD_SMOOTH_FRAGMENT_SHADER = """#version 330 core
layout(location = 0) out vec4 frag_color;
layout(location = 1) out float distance_share;

uniform sampler2D cloud_image;  // The two outputs of CLOUD_FRAGMENT_SHADER
uniform sampler2D cloud_distance;

void main()
{
    vec2 texel = 1.0 / vec2(textureSize(cloud_image, 0));
    frag_color = vec4(0.0);
    distance_share = 0.0;
    for (int i = 0; i < 4; i++) {
        vec2 spot = (floor(gl_FragCoord.xy) + vec2(float(i & 1), float(i >> 1)) * 2.0 - 1.0) * texel;
        frag_color += texture(cloud_image, spot) * 0.25;
        distance_share += texture(cloud_distance, spot).r * 0.25;
    }
}
"""

# Lays the image of the clouds over the scene, which is sharper than it, and hides them behind what is closer
CLOUD_OVERLAY_FRAGMENT_SHADER = """#version 330 core
in vec3 v_dir;
out vec4 frag_color;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

uniform sampler2D cloud_image;  // The two outputs of CLOUD_SMOOTH_FRAGMENT_SHADER
uniform sampler2D cloud_distance;
uniform vec2 screen;  // Size in pixels
uniform float spread;  // Distance of the samples to average, in pixels of the image, or 0 for a single one

const float CLEARANCE = 260.0;  // Nothing closer than this is hidden, so that the rocks can be seen in the clouds

void main()
{
    vec2 texel = 1.0 / vec2(textureSize(cloud_image, 0));
    vec2 place = gl_FragCoord.xy / screen + 0.5 * texel;  // It is half a pixel off
    vec4 cloud = texture(cloud_image, place);
    if (spread > 0.0) {  // Small puffs leave traces of the steps, which show in an image that is enlarged unevenly
        vec2 side = spread * texel;
        cloud = (texture(cloud_image, place + side) + texture(cloud_image, place - side)
            + texture(cloud_image, place + vec2(side.x, -side.y)) + texture(cloud_image, place - vec2(side.x, -side.y))) * 0.25;
    }
    if (cloud.a < 0.004) {
        discard;
    }
    float away = max(texture(cloud_distance, place).r / cloud.a, CLEARANCE);
    vec4 clip = window.projection * vec4(mat3(window.view) * normalize(v_dir) * away, 1.0);
    gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);
    frag_color = cloud;
}
"""

# Bakes the noise of the backdrop into one face of a cube map: RG = dust of the asteroid belt, B = haze around the fleet
BACKDROP_BAKE_FRAGMENT_SHADER = (
    """#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform mat3 face;  // Directions to the right, up, and into the face of the cube
"""
    + NOISE_GLSL
    + """
// Noise around a direction without seams or poles: the three planes blend into each other
float around(vec3 dir, float scale)
{
    vec3 w = pow(abs(dir), vec3(4.0));
    w /= w.x + w.y + w.z;
    vec3 p = dir * scale + 31.0;
    return layered_noise(p.yz) * w.x + layered_noise(p.zx) * w.y + layered_noise(p.xy) * w.z;
}

void main()
{
    vec3 dir = normalize(face * vec3(v_uv * 2.0 - 1.0, 1.0));
    frag_color = vec4(around(dir, 2.2), around(dir, 5.0), around(dir * vec3(1.0, 2.2, 1.0), 2.4), 1.0);
}
"""
)
BACKDROP_MAP_SIZE = 512
# Right, up, and forward of the faces of a cube map, in the order of OpenGL
CUBE_MAP_FACES = (
    (0.0, 0.0, -1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0),
    (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0),
)

# Background of the stages in space that are not empty: the dust of the asteroid belt, or the haze around the alien fleet
BACKDROP_FRAGMENT_SHADER = (
    """#version 330 core
in vec3 v_dir;
out vec4 frag_color;

uniform vec3 base_color;  // What far objects fade into
uniform samplerCube noise_map;  // See BACKDROP_BAKE_FRAGMENT_SHADER
uniform float belt;   // Strength of the dust of the asteroid belt
uniform float grains;  // Of the dust, per radian
uniform float belt_turn;  // Angle by which the dust turns to the side along with the camera
uniform float fleet;  // Strength of the haze around the alien fleet
"""
    + NOISE_GLSL
    + """
const vec3 BELT_POLE = vec3(-0.309, 0.914, 0.263);  // The belt crosses the view aslant, a little above its center
const vec3 BELT_START = vec3(0.947, 0.321, 0.0);
const vec3 DUST_COLOR = vec3(0.115, 0.078, 0.048);
const vec3 HAZE_COLOR = vec3(0.036, 0.040, 0.045);

// Three random numbers for a cell (PCG3D). Those of grain() repeat a little, which shows as a weave in such fine cells
vec3 random_colors(ivec2 cell)
{
    uvec3 v = uvec3(ivec3(cell, 7)) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return vec3(v >> 8u) / 16777216.0;
}

vec3 belt_dust(vec3 dir)
{
    float height = dot(dir, BELT_POLE) + 0.45 * (texture(noise_map, dir).r - 0.5);
    float band = exp(-height * height / 0.085);
    if (band < 0.01) {
        return vec3(0.0);
    }
    float clumps = smoothstep(0.10, 0.95, texture(noise_map, dir).g);
    float along = atan(dot(dir, cross(BELT_POLE, BELT_START)), dot(dir, BELT_START));
    vec2 place = vec2(along, dot(dir, BELT_POLE));
    vec3 color = DUST_COLOR * band * (0.40 + 0.70 * clumps);

    // Each grain has its own brightness and shade of brown, gray, or ocher. They are as fine as the pixels and do not
    // depend on each other, as any larger pattern looks like a hide
    vec3 dice = random_colors(ivec2(floor(place * grains)));
    vec3 shade = 1.0 + vec3(0.35, 0.10, 0.60) * (dice - 0.5);
    float shine = fract(dot(dice, vec3(7.0, 13.0, 29.0)));
    return color * shade * (0.35 + 1.30 * shine);
}

void main()
{
    vec3 dir = normalize(v_dir);
    vec3 color = base_color;
    if (belt > 0.0) {
        float c = cos(belt_turn);
        float s = sin(belt_turn);
        color += belt_dust(vec3(dir.x * c + dir.z * s, dir.y, dir.z * c - dir.x * s)) * belt;
    }
    if (fleet > 0.0) {
        color += HAZE_COLOR * (texture(noise_map, dir).b - 0.35) * 1.3 * fleet;
    }
    // Break up the steps between the few dark shades that the display has
    color += (grain(gl_FragCoord.xy) - 0.5) / 255.0;
    frag_color = vec4(max(color, vec3(0.0)), 1.0);
}
"""
)

# Bake seamless tiles of the plains once at startup: RG = slope, B = shade, A = pebbles in the sand, or dry blades of grass
GROUND_TEX_SIZE = 1024
_GROUND_BAKE_START = (
    """#version 330 core
in vec2 v_uv;
out vec4 frag_color;
"""
    + PERIODIC_NOISE_GLSL
    + """
// Round bumps of different sizes in some of the cells: height, and a random number for each bump
vec2 bumps(vec2 uv, float period, vec2 shift, float chance)
{
    vec2 p = uv * period;
    vec2 home = floor(p);
    vec2 best = vec2(0.0);
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            vec2 c = home + vec2(float(x), float(y));
            vec2 w = wrap(c, period) + shift;
            if (hash2(w + 73.1) > chance) {
                continue;
            }
            vec2 off = p - c - 0.2 - 0.6 * vec2(hash2(w), hash2(w + 31.7));
            float radius = 0.25 + 0.40 * hash2(w + 11.9);
            float height = sqrt(max(1.0 - dot(off, off) / (radius * radius), 0.0)) * radius;
            if (height > best.x) {
                best = vec2(height, hash2(w + 5.3));
            }
        }
    }
    return best;
}
"""
)
_GROUND_BAKE_END = """
void main()
{
    const float STEP = 1.0 / 1024.0;
    float sx = height(v_uv + vec2(STEP, 0.0)) - height(v_uv - vec2(STEP, 0.0));
    float sy = height(v_uv + vec2(0.0, STEP)) - height(v_uv - vec2(0.0, STEP));
    frag_color = clamp(vec4(vec2(sx, sy) / (4.0 * STEP) + 0.5, look(v_uv)), 0.0, 1.0);
}
"""
SAND_BAKE_FRAGMENT_SHADER = (
    _GROUND_BAKE_START
    + """
// Ripples that the wind leaves. They join, part, and fade out in places
float ripples(vec2 uv)
{
    float bend = periodic_noise(uv, 3.0, vec2(7.0, 3.0)) * 1.6 + periodic_noise(uv, 9.0, vec2(31.0, 17.0)) * 0.55;
    float wave = sin(6.2831853 * (uv.x * 17.0 + uv.y * 3.0 + bend));
    return (wave + 0.25 * wave * wave) * (0.25 + 0.75 * periodic_noise(uv, 5.0, vec2(53.0, 11.0)));
}

float height(vec2 uv)
{
    return 0.0045 * ripples(uv) + 0.010 * periodic_noise(uv, 12.0, vec2(3.0, 61.0))
        + 0.030 * bumps(uv, 40.0, vec2(19.0, 5.0), 0.16).x + 0.016 * bumps(uv, 90.0, vec2(47.0, 23.0), 0.22).x;
}

vec2 look(vec2 uv)
{
    vec2 large = bumps(uv, 40.0, vec2(19.0, 5.0), 0.16);
    vec2 small = bumps(uv, 90.0, vec2(47.0, 23.0), 0.22);
    float pebble = max(smoothstep(0.02, 0.12, large.x), smoothstep(0.02, 0.12, small.x));
    float tone = 0.5 * periodic_noise(uv, 6.0, vec2(71.0, 29.0)) + 0.5 * periodic_noise(uv, 23.0, vec2(17.0, 83.0));
    float shade = 0.5 + (tone - 0.5) * 0.45 + 0.13 * ripples(uv) + 0.10 * (periodic_noise(uv, 256.0, vec2(5.0)) - 0.5);
    return vec2(shade + pebble * (0.35 * (large.y + small.y) - 0.30), pebble);
}
"""
    + _GROUND_BAKE_END
)
GRASS_BAKE_FRAGMENT_SHADER = (
    _GROUND_BAKE_START
    + """
float height(vec2 uv)
{
    return 0.050 * bumps(uv, 22.0, vec2(13.0, 37.0), 0.85).x + 0.030 * bumps(uv, 51.0, vec2(41.0, 3.0), 0.85).x
        + 0.008 * periodic_noise(uv, 180.0, vec2(9.0, 77.0));
}

vec2 look(vec2 uv)
{
    vec2 large = bumps(uv, 22.0, vec2(13.0, 37.0), 0.85);
    vec2 small = bumps(uv, 51.0, vec2(41.0, 3.0), 0.85);
    float blades = periodic_noise(uv, 180.0, vec2(9.0, 77.0)) * 0.6 + periodic_noise(uv, 330.0, vec2(23.0, 55.0)) * 0.4;
    float shade = 0.18 + 0.42 * large.x + 0.34 * small.x + 0.34 * blades;  // Dark between the tufts
    float dry = smoothstep(0.55, 0.95, large.y) * 0.6 + smoothstep(0.50, 0.80, blades) * 0.5;
    return vec2(shade, dry);
}
"""
    + _GROUND_BAKE_END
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
in vec4 v_color;  // Alpha: 2 = the dark of the shaft, 1 = built surface in this color, 0 = sand and grass
out vec4 frag_color;

uniform vec3 camera_pos;
uniform vec3 light_dir;
uniform float fog_near;
uniform float fog_far;
uniform float fog_max;
uniform float fog_enabled;
uniform vec3 planet_center;
uniform float orbit;  // 1 = seen from so high that only deserts and green plains can be told apart
uniform sampler2D sand_map;   // See SAND_BAKE_FRAGMENT_SHADER
uniform sampler2D grass_map;  // See GRASS_BAKE_FRAGMENT_SHADER
uniform sampler2D patch_map;  // See CLOUD_BAKE_FRAGMENT_SHADER. Its soft patches also tell where the soil changes
"""
    + DAWN_GLSL
    + NOISE_GLSL
    + pavement_glsl()
    + """
// The same as meadow_share() in geometry.py
float meadow(vec2 p)
{
    return sin(0.021 * p.x + 0.9 * sin(0.013 * p.y) + 0.6) + 0.8 * sin(0.017 * p.y + 1.1 * sin(0.012 * p.x) + 2.0)
        + 0.9 * sin(0.0093 * p.x + 0.0071 * p.y + sin(0.0041 * p.y) + 1.0)
        + 0.8 * sin(0.0052 * p.x - 0.0083 * p.y + 4.0) + 0.6 * sin(0.0150 * p.y - 0.0130 * p.x + 2.7);
}

const float DRY_SIDE = -230.0;  // No beach can be to the right of it beside the plains, as follows from sea_depth()

// Positive on the sea. Its coast runs along the left side of the route, and the rest of the planet has its own seas
float sea_depth(vec2 p)
{
    float ragged = layered_noise(p * 0.0021) - 0.5;
    float far = layered_noise(p * 0.000085 + 5.3) - 0.49 + ragged * 0.05;
    // Bays and capes, except beside the plains, which must stay dry
    float bays = (layered_noise(vec2(p.y * 0.00042 + 1.7, p.x * 0.00012)) - 0.5) * 7000.0;
    bays *= smoothstep(1300.0, 3200.0, abs(p.y));
    float near = -640.0 - p.x + ragged * 700.0 + bays;
    near = mix(HARBOR.x - 12.0 - p.x, near, smoothstep(HARBOR_REACH.x, HARBOR_REACH.y, distance(p, HARBOR))) * 0.0002;
    return mix(near, far, smoothstep(2500.0, 7000.0, length(p)));
}

const float GROUND_TILE = 26.0;

// Slope, shade, and pebbles or dry blades, each around 0 but the last one. A coarser layer that is turned hides that the
// tile repeats
vec4 surface(sampler2D map, vec2 p)
{
    const mat2 TURN = mat2(0.8, -0.6, 0.6, 0.8);
    vec4 near = texture(map, p / GROUND_TILE) - vec4(0.5, 0.5, 0.5, 0.0);
    vec4 wide = texture(map, TURN * p / (GROUND_TILE * 3.7) + 0.37) - vec4(0.5, 0.5, 0.5, 0.0);
    return vec4(near.xy + transpose(TURN) * wide.xy * 0.7, near.z + wide.z * 0.8, max(near.w, wide.w * 0.6));
}

// How much of the ground is under the old roads and yards
float pavement(vec2 p, float pixel)
{
    if (any(lessThan(p, PAVEMENT_BOUNDS.xy)) || any(greaterThan(p, PAVEMENT_BOUNDS.zw))) {
        return 0.0;
    }
    float outside = 1000.0;
    for (int i = 0; i < PAVEMENTS; i++) {
        vec2 q = p - PAVEMENT_PLACES[i].xy;
        vec2 course = PAVEMENT_PLACES[i].zw;
        vec2 over = abs(vec2(dot(q, course), q.x * course.y - q.y * course.x)) - PAVEMENT_SIZES[i];
        outside = min(outside, max(over.x, over.y));
    }
    return 1.0 - smoothstep(-0.5 * pixel - 0.6, 0.5 * pixel + 0.6, outside);
}

// Smooth noise and its slope
vec3 bumps(vec2 p)
{
    vec2 i = floor(p);
    vec2 f = p - i;
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = grain(i);
    float b = grain(i + vec2(1, 0)) - a;
    float c = grain(i + vec2(0, 1)) - a;
    float d = grain(i + vec2(1, 1)) - a - b - c;
    return vec3(a + b * u.x + c * u.y + d * u.x * u.y, 6.0 * f * (1.0 - f) * (vec2(b, c) + d * u.yx));
}

void main()
{
    if (v_color.a > 1.5) {
        frag_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec2 p = v_world_pos.xz;
    // Details smaller than a few pixels would flicker
    float pixel = max(length(dFdx(p)), length(dFdy(p)));
    float detail = 1.0 - smoothstep(1.5, 6.0, pixel);
    vec3 patches = vec3(0.5, 0.0, 0.0);  // Some 13 m wide
    if (detail > 0.0) {
        patches = mix(patches, bumps(mat2(0.8, 0.6, -0.6, 0.8) * p * 0.075), detail);
        patches.yz = mat2(0.8, -0.6, 0.6, 0.8) * patches.yz;
    }
    vec4 sand = surface(sand_map, p);
    vec4 tufts = surface(grass_map, p);

    // The grass thins out into the sand in ragged tongues and clumps
    float share = meadow(p) + (patches.x - 0.5) * 0.9 + tufts.z * 0.9;
    float grass = smoothstep(-0.16, 0.16, share);
    float ragged = 0.0;
    if (orbit > 0.0) {
        ragged = (layered_noise(p * 0.0045) - 0.5) * 0.30;
        grass = mix(grass, smoothstep(-0.03, 0.03, layered_noise(p * 0.00028 + 11.0) - 0.46 + ragged), orbit);
    }
    // Around the route, the sea is too far away to matter, whatever its noise is. This saves half of the time
    bool dry = p.x > DRY_SIDE + 15.0 * pixel && abs(p.y) < 1300.0 && length(p) < 2500.0;
    float depth = dry ? -1.0 : sea_depth(p);
    // Where only some of four neighbors are dry, their difference means nothing, and none of them is on the coast
    float edge = (fwidth(float(dry)) > 0.0 ? 0.0 : fwidth(depth)) + 0.0004;
    float sea = smoothstep(-edge, edge, depth) * (1.0 - v_color.a);
    grass *= 1.0 - smoothstep(-0.012, -0.004, depth);  // Beach
    float mottle = patches.x - 0.5;
    vec3 sand_color = vec3(0.84, 0.74, 0.55) * (1.0 + mottle * 0.14 + sand.z * 0.55);
    sand_color = mix(sand_color, sand_color * vec3(0.78, 0.80, 0.88), sand.w);
    vec3 grass_color = mix(vec3(0.27, 0.40, 0.17), vec3(0.38, 0.45, 0.19), clamp(0.5 + mottle * 1.1, 0.0, 1.0));
    grass_color = mix(grass_color, vec3(0.50, 0.47, 0.25), tufts.w * 0.45);

    // Soil of different kinds, in patches of some 200 m and 50 m: straw and bare spots in the grass, rock in the sand,
    // and dry earth with gravel between both
    const mat2 TURN = mat2(0.8, -0.6, 0.6, 0.8);
    float region = texture(patch_map, p / 1100.0 + 0.21).r - 0.5;
    float spot = texture(patch_map, TURN * p / 370.0 + 0.63).r - 0.5;
    float near_ground = 1.0 - orbit;
    float straw = smoothstep(-0.02, 0.14, region + spot * 0.5 + tufts.z * 0.15) * near_ground;
    grass_color = mix(grass_color, vec3(0.47, 0.43, 0.23), straw * 0.60) * (1.0 + tufts.z * 0.95);
    vec3 earth_color = vec3(0.50, 0.40, 0.29) * (1.0 + sand.z * 0.8 + tufts.z * 0.25);
    earth_color = mix(earth_color, vec3(0.53, 0.50, 0.47) * (1.0 + sand.z), sand.w * 0.7);
    float bare = smoothstep(0.13, 0.19, spot - region * 0.3 + tufts.z * 0.20) * near_ground;
    grass_color = mix(grass_color, earth_color, bare * 0.85);
    // Rock comes through the sand in lumps, which have the shape of the tufts
    float rock = smoothstep(0.05, 0.13, spot + region * 0.5 + tufts.z * 0.22 + sand.z * 0.10) * near_ground;
    sand_color = mix(sand_color, vec3(0.53, 0.46, 0.39) * (1.0 + tufts.z * 0.75 + sand.z * 0.4), rock * 0.85);
    float border = (1.0 - smoothstep(0.10, 0.55, abs(share + 0.10))) * near_ground;
    sand_color = mix(sand_color, earth_color, border * 0.75);
    grass_color = mix(grass_color, earth_color, border * 0.35);
    float tone = 1.0 + (region * 0.9 + spot * 0.5) * near_ground;
    sand_color *= tone;
    grass_color *= tone;
    vec3 soil = mix(sand_color, grass_color, grass);
    // Sand and grass have taken back most of the roads
    float paved = smoothstep(-0.20, 0.06, spot + region * 0.4 + tufts.z * 0.25 + mottle * 0.15);
    if (paved > 0.0) {
        paved *= pavement(p, pixel);
    }
    soil = mix(soil, vec3(0.50, 0.48, 0.48) * (1.0 + sand.z * 0.5), paved * 0.72);
    vec3 base = mix(soil, v_color.rgb, v_color.a);

    // Sand lies in low dunes across the wind, and grass is rougher
    vec2 tilt = -(patches.yz * 0.10 + mix(sand.xy * 0.9, tufts.xy * 0.8, max(grass, rock)));
    tilt.x += sin(p.x * 0.16 + sin(p.y * 0.05) * 2.0 + patches.x * 2.4) * 0.16 * (1.0 - grass) * (1.0 - rock) * detail;
    vec3 n = normalize(v_normal + vec3(tilt.x, 0.0, tilt.y) * (1.0 - v_color.a));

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

    // The bright air at the edge of the planet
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


def build_holed_square(half_width: float, hole_radius: float, sides: int = 32) -> list[float]:
    """Return the triangles of a level square, seen from above, with a round hole in its middle."""
    positions: list[float] = []

    def corner(side: int, *, outer: bool) -> tuple[float, float, float]:
        angle = math.tau * side / sides
        c, s = math.cos(angle), math.sin(angle)
        reach = half_width / max(abs(c), abs(s)) if outer else hole_radius
        return (c * reach, 0.0, s * reach)

    for side in range(sides):
        a, b = corner(side, outer=False), corner(side + 1, outer=False)
        c, d = corner(side + 1, outer=True), corner(side, outer=True)
        for point in (a, b, c, a, c, d):
            positions.extend(point)
    return positions


def build_jet() -> tuple[list[float], list[float]]:
    """Build an irregular, layered plasma plume tapering aft from the engine plane."""
    positions: list[float] = []
    colors: list[float] = []
    sides = 16
    layers = (
        (1.85, (0.10, 0.38, 1.0), 0.20),
        (1.18, (0.10, 0.72, 1.0), 0.48),
        (0.56, (0.72, 0.96, 1.0), 0.95),
    )
    rings = ((0.0, 0.48, 0.82), (0.09, 0.78, 1.0), (0.30, 0.62, 0.76), (0.67, 0.34, 0.42), (1.0, 0.0, 0.0))
    for width, color, brightness in layers:
        for a, b in pairwise(rings):
            for i in range(sides):
                for j, (z, r, intensity) in ((i, a), (i + 1, a), (i, b), (i, b), (i + 1, a), (i + 1, b)):
                    theta = j * math.tau / sides
                    ripple = 1.0 + 0.075 * math.sin(3.0 * theta + 8.0 * z) + 0.035 * math.sin(5.0 * theta - 5.0 * z)
                    radius = width * r * ripple
                    positions.extend((radius * math.cos(theta), radius * math.sin(theta), z))
                    colors.extend((*color, brightness * intensity))
    return positions, colors


def build_glow_disc(sides: int = 48, rings: int = 10) -> tuple[list[float], list[float]]:
    """Return the positions and colors of a level disc of radius 1 whose light fades out toward its rim."""
    positions: list[float] = []
    colors: list[float] = []

    def add(ring: int, side: int) -> None:
        r, angle = ring / rings, math.tau * side / sides
        positions.extend((r * math.cos(angle), 0.0, r * math.sin(angle)))
        colors.extend((1.0, 1.0, 1.0, (1.0 - r * r) ** 2))

    for ring in range(rings):
        for side in range(sides):
            for corner in ((ring, side), (ring + 1, side + 1), (ring + 1, side)):
                add(*corner)
            if ring:
                for corner in ((ring, side), (ring, side + 1), (ring + 1, side + 1)):
                    add(*corner)
    return positions, colors


@dataclass(frozen=True, slots=True)
class SolidEnvironment:
    """Ambient fill and reflection colors for the solid-model PBR shader."""

    back_light: RGB
    sky_low: RGB
    sky_high: RGB
    env_low: RGB
    env_high: RGB
    env_band: RGB

    def lerp(self, other: SolidEnvironment, t: float) -> SolidEnvironment:
        """Blend smoothly toward another environment (clamped to [0, 1])."""
        u = max(0.0, min(1.0, t))

        def mix3(a: RGB, b: RGB) -> RGB:
            return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u)

        return SolidEnvironment(
            back_light=mix3(self.back_light, other.back_light),
            sky_low=mix3(self.sky_low, other.sky_low),
            sky_high=mix3(self.sky_high, other.sky_high),
            env_low=mix3(self.env_low, other.env_low),
            env_high=mix3(self.env_high, other.env_high),
            env_band=mix3(self.env_band, other.env_band),
        )


SPACE_ENVIRONMENT = SolidEnvironment(
    back_light=(0.45, 0.62, 0.95),
    sky_low=(0.10, 0.11, 0.14),
    sky_high=(0.24, 0.29, 0.38),
    env_low=(0.03, 0.035, 0.05),
    env_high=(0.20, 0.27, 0.40),
    env_band=(0.42, 0.44, 0.48),
)
MOON_ENVIRONMENT = SolidEnvironment(
    back_light=(0.50, 0.56, 0.68),
    sky_low=(0.17, 0.17, 0.18),
    sky_high=(0.20, 0.24, 0.32),
    env_low=(0.10, 0.10, 0.11),
    env_high=(0.16, 0.22, 0.34),
    env_band=(0.40, 0.41, 0.43),
)
PLANET_TWILIGHT_ENVIRONMENT = SolidEnvironment(
    back_light=(0.48, 0.42, 0.68),
    sky_low=(0.14, 0.12, 0.11),
    sky_high=(0.22, 0.19, 0.34),
    env_low=(0.06, 0.05, 0.05),
    env_high=(0.18, 0.16, 0.32),
    env_band=(0.58, 0.36, 0.28),
)
PLANET_DAWN_ENVIRONMENT = SolidEnvironment(
    back_light=(0.52, 0.48, 0.72),
    sky_low=(0.18, 0.15, 0.12),
    sky_high=(0.28, 0.23, 0.36),
    env_low=(0.08, 0.07, 0.05),
    env_high=(0.24, 0.20, 0.36),
    env_band=(0.72, 0.46, 0.28),
)
STRONGHOLD_ENVIRONMENT = SolidEnvironment(
    back_light=(0.56, 0.50, 0.48),
    sky_low=(0.11, 0.10, 0.11),
    sky_high=(0.24, 0.23, 0.26),
    env_low=(0.04, 0.035, 0.04),
    env_high=(0.16, 0.16, 0.19),
    env_band=(0.44, 0.38, 0.34),
)


def solid_environment(
    stage: StageId,
    *,
    air: float = 0.0,
    sunlight: float = 1.0,
    underground: float = 0.0,
) -> SolidEnvironment:
    """Return the PBR ambient and reflection palette matching the current stage."""
    if stage == "moon":
        return MOON_ENVIRONMENT
    if stage == "stronghold":
        return STRONGHOLD_ENVIRONMENT
    if stage == "planet":
        atmo = PLANET_TWILIGHT_ENVIRONMENT.lerp(PLANET_DAWN_ENVIRONMENT, sunlight)
        return SPACE_ENVIRONMENT.lerp(atmo, air).lerp(STRONGHOLD_ENVIRONMENT, underground)
    return SPACE_ENVIRONMENT


def create_rock_bake_program() -> ShaderProgram:
    """Compile and link the shader program that bakes the seamless 2D rock/regolith tile once at startup."""
    return ShaderProgram(
        Shader(ROCK_BAKE_VERTEX_SHADER, "vertex"),
        Shader(ROCK_BAKE_FRAGMENT_SHADER, "fragment"),
    )


def create_rock_program() -> ShaderProgram:
    """Compile and link the lightweight 2D-textured shader program for asteroids and the lunar terrain."""
    return ShaderProgram(
        Shader(ROCK_VERTEX_SHADER, "vertex"),
        Shader(ROCK_FRAGMENT_SHADER, "fragment"),
    )


def create_solid_program() -> ShaderProgram:
    """Compile and link the shader program of the solid models with metallic surfaces and glowing parts."""
    return ShaderProgram(
        Shader(SOLID_VERTEX_SHADER, "vertex"),
        Shader(SOLID_FRAGMENT_SHADER, "fragment"),
    )


def create_shadow_program() -> ShaderProgram:
    """Compile and link the shader program that draws what the solid and the rock program draw into a shadow map."""
    return ShaderProgram(Shader(SHADOW_VERTEX_SHADER, "vertex"), Shader(SHADOW_FRAGMENT_SHADER, "fragment"))


def create_body_program() -> ShaderProgram:
    """Compile and link the shader program of Mars and Phobos."""
    return ShaderProgram(Shader(BODY_VERTEX_SHADER, "vertex"), Shader(BODY_FRAGMENT_SHADER, "fragment"))


def create_sky_program() -> ShaderProgram:
    """Compile and link the shader program of the dawn sky, drawn on a cube around the camera."""
    return ShaderProgram(Shader(SKY_VERTEX_SHADER, "vertex"), Shader(SKY_FRAGMENT_SHADER, "fragment"))


def create_sand_bake_program() -> ShaderProgram:
    """Compile and link the shader program that bakes the seamless tile of sand once at startup."""
    return ShaderProgram(Shader(ROCK_BAKE_VERTEX_SHADER, "vertex"), Shader(SAND_BAKE_FRAGMENT_SHADER, "fragment"))


def create_grass_bake_program() -> ShaderProgram:
    """Compile and link the shader program that bakes the seamless tile of grass once at startup."""
    return ShaderProgram(Shader(ROCK_BAKE_VERTEX_SHADER, "vertex"), Shader(GRASS_BAKE_FRAGMENT_SHADER, "fragment"))


def create_cloud_bake_program() -> ShaderProgram:
    """Compile and link the shader program that bakes the seamless tile of cloud once at startup."""
    return ShaderProgram(Shader(ROCK_BAKE_VERTEX_SHADER, "vertex"), Shader(CLOUD_BAKE_FRAGMENT_SHADER, "fragment"))


def create_puff_bake_program() -> ShaderProgram:
    """Compile and link the shader program that bakes the puffs of the clouds once at startup."""
    return ShaderProgram(Shader(ROCK_BAKE_VERTEX_SHADER, "vertex"), Shader(PUFF_BAKE_FRAGMENT_SHADER, "fragment"))


def create_cloud_program() -> ShaderProgram:
    """Compile and link the shader program of the clouds over the plains, drawn on a cube around the camera."""
    return ShaderProgram(Shader(SKY_VERTEX_SHADER, "vertex"), Shader(CLOUD_FRAGMENT_SHADER, "fragment"))


def create_cloud_smooth_program() -> ShaderProgram:
    """Compile and link the shader program that smooths the image of the clouds."""
    return ShaderProgram(Shader(ROCK_BAKE_VERTEX_SHADER, "vertex"), Shader(CLOUD_SMOOTH_FRAGMENT_SHADER, "fragment"))


def create_cloud_overlay_program() -> ShaderProgram:
    """Compile and link the shader program that lays the image of the clouds over the scene."""
    return ShaderProgram(Shader(SKY_VERTEX_SHADER, "vertex"), Shader(CLOUD_OVERLAY_FRAGMENT_SHADER, "fragment"))


def create_backdrop_bake_program() -> ShaderProgram:
    """Compile and link the shader program that bakes the noise of the backdrop once at startup."""
    return ShaderProgram(Shader(ROCK_BAKE_VERTEX_SHADER, "vertex"), Shader(BACKDROP_BAKE_FRAGMENT_SHADER, "fragment"))


def create_backdrop_program() -> ShaderProgram:
    """Compile and link the shader program of the dust and haze in space, drawn on a cube around the camera."""
    return ShaderProgram(Shader(SKY_VERTEX_SHADER, "vertex"), Shader(BACKDROP_FRAGMENT_SHADER, "fragment"))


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


PLANET_GUIDE_COLOR = (0.45, 0.68, 0.92)
PLANET_SHAFT_RIM_COLOR = (1.0, 0.50, 0.16)
PLANET_SHAFT_BOTTOM = -60.0  # Height of its black bottom, some 33 m below the mouth
# Depth and visibility of the guide lines around the shaft. They end close to its mouth, or it would look very deep
PLANET_SHAFT_RINGS = ((0.0, 0.70), (4.5, 0.28), (10.0, 0.0))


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


def _append_planet_shaft(planet: PlanetSurface, positions: list[float], normals: list[float]) -> list[Vec3]:
    """Sink a dark shaft into the pit in place of its floor, and return the corners of its mouth."""
    mouth: list[Vec3] = []
    for i in range(PLANET_SECTORS):
        angle = math.tau * i / PLANET_SECTORS
        x = planet.center_x + math.cos(angle) * PLANET_SHAFT_RADIUS
        z = planet.center_z + math.sin(angle) * PLANET_SHAFT_RADIUS
        mouth.append(Vec3(x, planet.height_at(x, z), z))
    bottom = Vec3(planet.center_x, PLANET_SHAFT_BOTTOM, planet.center_z)
    for i, a in enumerate(mouth):
        b = mouth[(i + 1) % PLANET_SECTORS]
        a_low, b_low = Vec3(a.x, bottom.y, a.z), Vec3(b.x, bottom.y, b.z)
        inward = Vec3(bottom.x - a.x, 0.0, bottom.z - a.z).normalize()
        for corner in (a, b_low, b, a, a_low, b_low):
            positions.extend((corner.x, corner.y, corner.z))
            normals.extend((inward.x, inward.y, inward.z))
        for corner in (bottom, b_low, a_low):
            positions.extend((corner.x, corner.y, corner.z))
            normals.extend((0.0, 1.0, 0.0))
    return mouth


def _planet_shaft_lines(mouth: Sequence[Vec3]) -> tuple[list[float], list[float]]:
    """Return guide lines of the shaft: a rim lit like the hatch of the stronghold, and lines that fade into the dark."""
    positions: list[float] = []
    colors: list[float] = []

    def add(p: Vec3, q: Vec3, color: tuple[float, float, float], start: float, end: float) -> None:
        positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
        colors.extend((*color, start, *color, end))

    level = sum(p.y for p in mouth) / len(mouth)
    axis = Vec3(sum(p.x for p in mouth) / len(mouth), 0.0, sum(p.z for p in mouth) / len(mouth))
    # Just inside the wall, which would hide them otherwise
    wall = [axis + (Vec3(p.x, 0.0, p.z) - axis) * 0.99 for p in mouth]
    for p, q in pairwise((*mouth, mouth[0])):
        lift = Vec3(0.0, 0.1, 0.0)
        add(p + lift, q + lift, PLANET_SHAFT_RIM_COLOR, 1.0, 1.0)
    for depth, alpha in PLANET_SHAFT_RINGS[1:-1]:
        down = Vec3(0.0, level - depth, 0.0)
        for p, q in pairwise((*wall, wall[0])):
            add(p + down, q + down, PLANET_GUIDE_COLOR, alpha, alpha)
    for i in range(0, len(wall), len(wall) // PLANET_PIT_SPOKES):
        for (d0, a0), (d1, a1) in pairwise(PLANET_SHAFT_RINGS):
            top = mouth[i].y if d0 == 0.0 else level - d0
            add(wall[i] + Vec3(0.0, top, 0.0), wall[i] + Vec3(0.0, level - d1, 0.0), PLANET_GUIDE_COLOR, a0, a1)
    return positions, colors


def build_planet_mesh(planet: PlanetSurface) -> FlatMeshData:
    """Convert a PlanetSurface into flat-shaded triangles and edge-highlight lines, and add the rest of the planet."""
    positions: list[float] = []
    normals: list[float] = []
    colors: list[float] = []

    for tri in planet.triangles[PLANET_SECTORS:]:  # The first ones are the floor of the pit
        for v in (tri.a, tri.b, tri.c):
            positions.extend((v.x, v.y, v.z))
            normals.extend((tri.normal.x, tri.normal.y, tri.normal.z))
            colors.extend(tri.color)
    _append_planet_curve(planet, positions, normals, colors)
    ruins = build_ruins(planet.surface_y)
    positions.extend(ruins.positions)
    normals.extend(ruins.normals)
    colors.extend(ruins.colors)
    mouth = _append_planet_shaft(planet, positions, normals)
    colors.extend((0.0, 0.0, 0.0, 2.0) * (len(positions) // 3 - len(colors) // 4))

    edge_positions, edge_colors = _planet_shaft_lines(mouth)
    for p, q in planet.edge_segments[PLANET_SECTORS:]:  # The first ones are the mouth of the shaft
        edge_positions.extend((p.x, p.y, p.z, q.x, q.y, q.z))
        edge_colors.extend((*PLANET_GUIDE_COLOR, 1.0) * 2)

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


def _wrap_in_net(
    points: Sequence[Vec3], directions: Sequence[Vec3], net_faces: Sequence[tuple[int, int, int]]
) -> list[Vec3]:
    """Return the corners of a coarse net pulled tight around the points, of which none sticks out of it."""
    # For each corner, the shares of the points in the direction of its faces: its own, and those of the others
    limits: list[list[tuple[float, tuple[tuple[int, float], ...]]]] = [[] for _ in directions]
    widest = 0.0
    for face in net_faces:
        a, b, c = (directions[i] for i in face)
        bc, ca, ab = b.cross(c), c.cross(a), a.cross(b)
        inv_vol = 1.0 / a.dot(bc)
        for p in points:
            s0 = p.dot(bc) * inv_vol
            if s0 < -1e-6:  # noqa: PLR2004
                continue
            s1 = p.dot(ca) * inv_vol
            if s1 < -1e-6:  # noqa: PLR2004
                continue
            s2 = p.dot(ab) * inv_vol
            if s2 < -1e-6:  # noqa: PLR2004
                continue
            shares = (s0, s1, s2)
            widest = max(widest, s0 + s1 + s2)
            for n, corner in enumerate(face):
                limits[corner].append((shares[n], tuple((face[m], shares[m]) for m in range(3) if m != n)))
    # Pull in one corner after the other, only half of the way at a time so that all of them get their part
    stretch = [widest] * len(directions)
    for _ in range(GUIDE_NET_PULLS):
        for corner, corner_limits in enumerate(limits):
            needed = max(own / (1.0 - sum(share / stretch[i] for i, share in rest)) for own, rest in corner_limits)
            stretch[corner] = 0.5 * (stretch[corner] + needed)
    return [d * (t * GUIDE_NET_MARGIN) for d, t in zip(directions, stretch, strict=True)]


def _smooth_vertex_normals(points: Sequence[Vec3], faces: Sequence[tuple[int, int, int]]) -> list[Vec3]:
    """Return unit area-weighted smooth vertex normals for a triangle mesh."""
    sums = [Vec3(0.0, 0.0, 0.0)] * len(points)
    for i, j, k in faces:
        normal = (points[j] - points[i]).cross(points[k] - points[i])
        sums[i] += normal
        sums[j] += normal
        sums[k] += normal
    return [n.normalize() if n.length() > 1e-6 else Vec3(0.0, 1.0, 0.0) for n in sums]  # noqa: PLR2004


def _pack_smooth_rock_mesh(
    points: Sequence[Vec3],
    faces: Sequence[tuple[int, int, int]],
    colors: Sequence[tuple[float, float, float, float]],
    net_corners: Sequence[Vec3],
    net_faces: Sequence[tuple[int, int, int]],
) -> FlatMeshData:
    """Pack a smooth-shaded rock mesh with the coarse guide net of the pilot's display.

    The lines are those of a coarse net around the rock, as the display does not know its exact shape. Lines over
    sharp ridges and hollows are bright and those over nearly flat ground dim, so that they show the shape.
    """
    v_normals = _smooth_vertex_normals(points, faces)
    order = [i for face in faces for i in face]
    net_normals: dict[tuple[int, int], list[Vec3]] = {}
    for i, j, k in net_faces:
        normal = compute_face_normal(net_corners[i], net_corners[j], net_corners[k])
        for p, q in ((i, j), (j, k), (k, i)):
            net_normals.setdefault((min(p, q), max(p, q)), []).append(normal)

    edge_positions: list[float] = []
    edge_colors: list[float] = []
    for (p, q), sides in net_normals.items():
        edge_positions.extend((*net_corners[p], *net_corners[q]))
        t = min(1.0, (1.0 - sides[0].dot(sides[-1])) / 0.35)
        edge_colors.extend((0.34 + 0.36 * t, 0.38 + 0.38 * t, 0.45 + 0.40 * t, 1.0) * 2)
    return FlatMeshData(
        positions=tuple(value for i in order for value in points[i]),
        normals=tuple(value for i in order for value in v_normals[i]),
        colors=tuple(value for i in order for value in colors[i]),
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


def build_rock_mesh() -> FlatMeshData:
    """Build a finely subdivided smooth-shaded asteroid, darker in its hollows."""
    points, faces = build_detailed_rock_shape(3)
    colors: list[tuple[float, float, float, float]] = []
    for p in points:
        shade = 0.62 + 0.30 * max(0.0, min(1.0, (p.length() - 0.62) / 0.30))
        colors.append((shade, shade * 0.96, shade * 0.92, 1.0))
    corners, net_faces = build_broken_sphere(1, 0.0)
    # Turned so that no corner stands out far from the rock
    corners = [rotate_euler_xy(d, *ROCK_NET_TURN) for d in corners]
    return _pack_smooth_rock_mesh(points, faces, colors, _wrap_in_net(points, corners, net_faces), net_faces)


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
    rng = random.Random(42)  # noqa: S311

    for _ in range(count):
        y_unit = rng.uniform(-1.0, 1.0)
        r_xz = math.sqrt(max(0.0, 1.0 - y_unit * y_unit))
        theta = rng.uniform(0.0, math.tau)
        dist = radius * rng.uniform(0.78, 1.0)
        x = math.cos(theta) * r_xz * dist
        y = y_unit * dist
        z = math.sin(theta) * r_xz * dist
        positions.extend((x, y, z))

        bright = rng.uniform(0.55, 1.0)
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


GUIDE_NET_MARGIN = 1.01  # Of the net around a rock, beyond what its shape needs
GUIDE_NET_PULLS = 40
ROCK_NET_TURN = (0.2, 0.0)  # Around X and Y
MOON_NET_STEPS = (2, 2)  # Cells of the lunar ground per cell of the guide lines above it, along and across
MOON_NET_PULLS = 12
MOON_NET_FADE = 80.0  # Width of the border in which the lines fade out
MOON_NET_LIFT = 0.15  # Of the lines over the highest points of the ground


def _spread_net_over_ground(grid: Sequence[Sequence[Vec3]]) -> list[list[Vec3]]:
    """Return a coarse net pulled tight over the points of the ground, of which none sticks out of it."""
    rows = [*range(0, len(grid) - 1, MOON_NET_STEPS[0]), len(grid) - 1]
    cols = [*range(0, len(grid[0]) - 1, MOON_NET_STEPS[1]), len(grid[0]) - 1]
    # For each corner of the net, the points under its triangles: how far they stick out, and the shares of the corners
    limits: dict[tuple[int, int], list[tuple[float, dict[tuple[int, int], float]]]] = {}
    for r, c in itertools.product(range(len(rows) - 1), range(len(cols) - 1)):
        for triangle in _net_cell_triangles(r, c):
            corners = [grid[rows[i]][cols[j]] for i, j in triangle]
            for i, j in itertools.product(
                range(max(0, rows[r] - 1), min(len(grid), rows[r + 1] + 2)),
                range(max(0, cols[c] - 1), min(len(grid[0]), cols[c + 1] + 2)),
            ):
                shares = _shares_of_triangle(grid[i][j], corners)
                if min(shares) < 0.0:
                    continue
                gap = grid[i][j].y - sum(share * corner.y for share, corner in zip(shares, corners, strict=True))
                for corner, share in zip(triangle, shares, strict=True):
                    if share > 1e-6:  # noqa: PLR2004
                        limits.setdefault(corner, []).append((gap, dict(zip(triangle, shares, strict=True))))
    highest = max(gap for corner_limits in limits.values() for gap, _ in corner_limits)
    lift = dict.fromkeys(limits, highest)
    for _ in range(MOON_NET_PULLS):
        for corner, corner_limits in limits.items():
            needed = max(
                (gap - sum(share * lift[i] for i, share in shares.items() if i != corner)) / shares[corner]
                for gap, shares in corner_limits
            )
            lift[corner] = 0.5 * (lift[corner] + max(0.0, needed))
    return [
        [grid[row][col] + Vec3(0.0, lift[i, j] + MOON_NET_LIFT, 0.0) for j, col in enumerate(cols)]
        for i, row in enumerate(rows)
    ]


def _net_cell_triangles(row: int, col: int) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Return the rows and columns of both triangles of a cell, whose diagonals alternate for an organic look."""
    p00, p10, p01, p11 = (row, col), (row, col + 1), (row + 1, col), (row + 1, col + 1)
    return ((p00, p10, p11), (p00, p11, p01)) if (row + col) % 2 == 0 else ((p10, p01, p00), (p10, p11, p01))


def _shares_of_triangle(point: Vec3, corners: Sequence[Vec3]) -> tuple[float, float, float]:
    """Return the weights of the corners at a point over or under a triangle. One is negative if it is beside it."""
    a, b, c = corners
    area = (b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z)
    share_b = ((point.x - a.x) * (c.z - a.z) - (c.x - a.x) * (point.z - a.z)) / area
    share_c = ((b.x - a.x) * (point.z - a.z) - (point.x - a.x) * (b.z - a.z)) / area
    return 1.0 - share_b - share_c, share_b, share_c


def _moon_vertex_color(
    point: Vec3,
    normal: Vec3,
    ridges: Sequence[CraterRidge],
) -> tuple[float, float, float, float]:
    """Compute smooth lunar regolith vertex shading from elevation, slope, and ridge lift."""
    steepness = max(0.0, 1.0 - max(0.0, normal.y))
    ridge_lift = moon_ridges_elevation(point.x, point.z, ridges) if ridges else 0.0
    height_t = max(0.0, min(1.0, (point.y - 0.6) / 11.5))
    ridge_t = max(0.0, min(1.0, ridge_lift / 10.5))

    # Mare basin stays darker slate; crater slopes and crests catch silver-grey moonlight
    base_shade = 0.22 + 0.16 * height_t + 0.14 * ridge_t + 0.08 * steepness
    shade = max(0.18, min(0.68, base_shade))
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


def _triangulate_moon_grid(
    grid: Sequence[Sequence[Vec3]],
    ridges: Sequence[CraterRidge],
) -> tuple[list[Vec3], list[tuple[int, int, int]]]:
    """Triangulate the lunar grid, adaptively subdividing crater walls and steep slopes without T-junctions."""
    rows = len(grid) - 1
    cols = len(grid[0]) - 1
    stride = cols + 1
    points = [p for row in grid for p in row]

    # Mark cells that sit on crater ridges or steep slopes for 2x2 refinement; flat basins stay coarse
    ridge_at = [[moon_ridges_elevation(p.x, p.z, ridges) if ridges else 0.0 for p in row] for row in grid]
    refined = [[False] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            p00, p10 = grid[r][c], grid[r][c + 1]
            p01, p11 = grid[r + 1][c], grid[r + 1][c + 1]
            ys = (p00.y, p10.y, p01.y, p11.y)
            lifts = (ridge_at[r][c], ridge_at[r][c + 1], ridge_at[r + 1][c], ridge_at[r + 1][c + 1])
            span = max(abs(p10.x - p00.x), abs(p01.z - p00.z), 1.0)
            mid_x = abs(0.5 * (p00.x + p10.x))
            if (max(lifts) > 1.0 and mid_x < 110.0) or ((max(ys) - min(ys)) / span > 0.32 and mid_x < 90.0):  # noqa: PLR2004
                refined[r][c] = True

    def add_midpoint(a: Vec3, b: Vec3) -> int:
        mx, mz = 0.5 * (a.x + b.x), 0.5 * (a.z + b.z)
        points.append(Vec3(mx, moon_terrain_height(mx, mz, ridges), mz))
        return len(points) - 1

    # Shared edge midpoints so refined walls meet coarse basins seamlessly with zero cracks
    h_mid: dict[tuple[int, int], int] = {}
    for r in range(rows + 1):
        for c in range(cols):
            if (r < rows and refined[r][c]) or (r > 0 and refined[r - 1][c]):
                h_mid[(r, c)] = add_midpoint(grid[r][c], grid[r][c + 1])

    v_mid: dict[tuple[int, int], int] = {}
    for r in range(rows):
        for c in range(cols + 1):
            if (c < cols and refined[r][c]) or (c > 0 and refined[r][c - 1]):
                v_mid[(r, c)] = add_midpoint(grid[r][c], grid[r + 1][c])

    faces: list[tuple[int, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            i00 = r * stride + c
            i10 = i00 + 1
            i01 = i00 + stride
            i11 = i01 + 1
            top = h_mid.get((r, c))
            bot = h_mid.get((r + 1, c))
            left = v_mid.get((r, c))
            right = v_mid.get((r, c + 1))

            if refined[r][c]:
                top_i, bot_i = h_mid[r, c], h_mid[r + 1, c]
                left_i, right_i = v_mid[r, c], v_mid[r, c + 1]
                cx = 0.25 * (grid[r][c].x + grid[r][c + 1].x + grid[r + 1][c].x + grid[r + 1][c + 1].x)
                cz = 0.25 * (grid[r][c].z + grid[r][c + 1].z + grid[r + 1][c].z + grid[r + 1][c + 1].z)
                mid = len(points)
                points.append(Vec3(cx, moon_terrain_height(cx, cz, ridges), cz))
                faces += [
                    (i00, top_i, mid),
                    (i00, mid, left_i),
                    (top_i, i10, right_i),
                    (top_i, right_i, mid),
                    (mid, right_i, i11),
                    (mid, i11, bot_i),
                    (left_i, mid, bot_i),
                    (left_i, bot_i, i01),
                ]
            elif top is None and bot is None and left is None and right is None:
                if (r + c) % 2 == 0:
                    faces += [(i00, i10, i11), (i00, i11, i01)]
                else:
                    faces += [(i00, i10, i01), (i10, i11, i01)]
            else:
                # Transition cell bordering a refined ridge: fan from cell center to every perimeter vertex
                cx = 0.25 * (grid[r][c].x + grid[r][c + 1].x + grid[r + 1][c].x + grid[r + 1][c + 1].x)
                cz = 0.25 * (grid[r][c].z + grid[r][c + 1].z + grid[r + 1][c].z + grid[r + 1][c + 1].z)
                mid = len(points)
                points.append(Vec3(cx, moon_terrain_height(cx, cz, ridges), cz))
                ring = [idx for idx in (i00, top, i10, right, i11, bot, i01, left) if idx is not None]
                count = len(ring)
                for k in range(count):
                    faces.append((mid, ring[k], ring[(k + 1) % count]))

    return points, faces


MOON_PLAIN_SLOPE = 300.0  # Over which the high edges of the lunar terrain run out into the plain
MOON_PLAIN_STEPS = (45.0, 100.0, 160.0, 225.0, MOON_PLAIN_SLOPE, 700.0, 1400.0, 2500.0)


def _surround_with_plain(points: list[Vec3], faces: list[tuple[int, int, int]], rows: int, cols: int) -> None:
    """Add a coarse slope around the lunar terrain and a flat plain up to the horizon, so that it has no edge."""
    stride = cols + 1
    # Once around the terrain, sharing its vertices: down the left side, along the far end, and back
    border = [r * stride for r in range(rows)]
    border += [rows * stride + c for c in range(cols)]
    border += [r * stride + cols for r in range(rows, 0, -1)]
    border += list(range(cols, 0, -1))
    first, last = points[0], points[rows * stride + cols]
    middle = (first + last) * 0.5
    half_x, half_z = abs(last.x - first.x) * 0.5, abs(last.z - first.z) * 0.5
    edge = [points[i] for i in border]
    inner = border
    for step in MOON_PLAIN_STEPS:
        t = min(1.0, step / MOON_PLAIN_SLOPE)
        left = 1.0 - t * t * (3.0 - 2.0 * t)
        outer = list(range(len(points), len(points) + len(border)))
        points += [
            Vec3(
                middle.x + (p.x - middle.x) * (half_x + step) / half_x,
                p.y * left,
                middle.z + (p.z - middle.z) * (half_z + step) / half_z,
            )
            for p in edge
        ]
        for i in range(len(border)):
            faces += [(inner[i - 1], inner[i], outer[i]), (inner[i - 1], outer[i], outer[i - 1])]
        inner = outer


def build_moon_floor_mesh(
    z_start: float = 90.0,
    z_end: float = -1800.0,
    half_width: float = 170.0,
    cols: int = 46,
    rows: int = 280,
    ridges: Sequence[CraterRidge] = (),
) -> FlatMeshData:
    """Build a continuous lunar terrain with smooth-shaded, adaptively refined crater walls and a plain around it."""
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

    points, faces = _triangulate_moon_grid(grid, ridges)
    _surround_with_plain(points, faces, rows, cols)
    v_normals = _smooth_vertex_normals(points, faces)
    v_colors = [_moon_vertex_color(p, n, ridges) for p, n in zip(points, v_normals, strict=True)]
    order = [i for face in faces for i in face]

    # The guide lines of the pilot's display only follow the ground roughly
    edge_positions: list[float] = []
    edge_colors: list[float] = []
    net = _spread_net_over_ground(grid)
    for r, c in itertools.product(range(len(net) - 1), range(len(net[0]) - 1)):
        p, q = (net[r][c], net[r + 1][c + 1]) if (r + c) % 2 == 0 else (net[r][c + 1], net[r + 1][c])
        lines = [(net[r][c], net[r][c + 1]), (net[r][c], net[r + 1][c])]
        # Accentuate the slopes and elevated walls of the craters
        if abs(p.y - q.y) > 0.65 or moon_ridges_elevation(0.5 * (p.x + q.x), 0.5 * (p.z + q.z), ridges) > 1.0:  # noqa: PLR2004
            lines.append((p, q))
        for start, end in lines:
            edge_positions.extend((*start, *end))
            red, green, blue, _ = _moon_edge_color(start, end, ridges)
            for point in (start, end):
                # Fade out toward the plain, which has no lines
                inside = min(half_width - abs(point.x), z_start - point.z, point.z - z_end)
                edge_colors.extend((red, green, blue, max(0.0, min(1.0, inside / MOON_NET_FADE))))

    return FlatMeshData(
        positions=tuple(value for i in order for value in points[i]),
        normals=tuple(value for i in order for value in v_normals[i]),
        colors=tuple(value for i in order for value in v_colors[i]),
        edge_positions=tuple(edge_positions),
        edge_colors=tuple(edge_colors),
    )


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
    """Build a finely subdivided smooth-shaded screen-spanning asteroid whose broad front faces +Z."""
    corners, faces = build_broken_sphere(4, 0.032)
    points: list[Vec3] = []
    colors: list[tuple[float, float, float, float]] = []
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
        tone = shade * 0.34
        colors.append((tone, tone * 0.85, tone * 0.78, 1.0))

    net_corners, net_faces = build_broken_sphere(2, 0.0)
    return _pack_smooth_rock_mesh(
        points, faces, colors, _wrap_in_net(points, points[: len(net_corners)], net_faces), net_faces
    )


def build_mars_mesh() -> FlatMeshData:
    """Build a smooth unit sphere. Its shader paints the surface."""
    corners, faces = build_broken_sphere(4, 0.0)
    points = tuple(value for face in faces for i in face for value in corners[i])
    return FlatMeshData(points, points, (0.72, 0.42, 0.26, 1.0) * (3 * len(faces)), (), ())


# Direction, radius as an angle, and depth of the craters of Phobos that stand out. Stickney is the first
_PHOBOS_CRATERS: tuple[tuple[Vec3, float, float], ...] = (
    (Vec3(-0.42, 0.12, 0.90), 0.46, 0.17),
    (Vec3(-0.60, 0.22, 0.78), 0.12, 0.05),
    (Vec3(0.42, 0.55, 0.72), 0.24, 0.07),
    (Vec3(0.62, -0.22, 0.75), 0.20, 0.06),
    (Vec3(0.10, -0.55, 0.83), 0.22, 0.06),
    (Vec3(-0.35, 0.85, 0.40), 0.26, 0.07),
    (Vec3(-0.75, -0.50, 0.42), 0.24, 0.07),
)


def build_phobos_mesh() -> FlatMeshData:
    """Build the lumpy, cratered moon with a longest radius of 1, whose crater Stickney faces +Z."""
    craters = list(_PHOBOS_CRATERS)
    for i in range(70):
        y = 1.0 - (2 * i + 1) / 70
        turn = i * 2.3999632
        ring = math.sqrt(1.0 - y * y)
        radius = 0.07 + 0.07 * ((i * 37) % 11) / 10
        craters.append((Vec3(ring * math.cos(turn), y, ring * math.sin(turn)), radius, radius * 0.22))
    pits = [(direction.normalize(), radius, depth) for direction, radius, depth in craters]
    corners, faces = build_broken_sphere(5, 0.006)
    points: list[Vec3] = []
    shades: list[float] = []
    for d in corners:
        size = 1.0 + 0.035 * math.sin(3.1 * d.x + 2.3 * d.y + 0.6) + 0.03 * math.cos(4.7 * d.y - 3.9 * d.z)
        shade = 1.0
        for direction, radius, depth in pits:
            cos_angle = d.dot(direction)
            if cos_angle < math.cos(1.4 * radius):
                continue
            t = math.acos(min(1.0, cos_angle)) / radius
            if t < 1.0:
                size -= depth * (1.0 - t * t)
                shade -= 0.12 * (1.0 - t * t)
            # A raised rim around the hollow
            size += 0.22 * depth * max(0.0, 1.0 - abs(t - 1.0) / 0.4)
        # Shallow grooves run away from Stickney
        size -= 0.004 * max(0.0, math.sin(34.0 * d.y + 5.0 * d.x))
        points.append(Vec3(d.x * size, d.y * 0.84 * size, d.z * 0.80 * size))
        shades.append(shade)
    # Smooth normals, as the shader adds the finer relief
    sums = [Vec3(0.0, 0.0, 0.0)] * len(points)
    for i, j, k in faces:
        normal = (points[j] - points[i]).cross(points[k] - points[i])
        for corner in (i, j, k):
            sums[corner] += normal
    normals = [n.normalize() for n in sums]
    colors = [(0.50 * shade, 0.445 * shade, 0.40 * shade, 1.0) for shade in shades]
    order = [i for face in faces for i in face]
    return FlatMeshData(
        positions=tuple(value for i in order for value in points[i]),
        normals=tuple(value for i in order for value in normals[i]),
        colors=tuple(value for i in order for value in colors[i]),
        edge_positions=(),
        edge_colors=(),
    )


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
