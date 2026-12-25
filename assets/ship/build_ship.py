# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001, PLR2004  (Blender script full of coordinates, not a package)
"""Model the player ship and its unmanned wingman, and render previews or export them for the game.

Previews: blender -b --factory-startup -P assets/ship/build_ship.py -- preview OUTPUT_DIR
Export:   blender -b --factory-startup -P assets/ship/build_ship.py -- export src/dswarm/assets

Axes: +Y is forward and +Z is up. The export turns them into the game's -Z forward and +Y up.
dswarm.models reads the exported files and describes their format.
"""

from __future__ import annotations

import json
import math
import re
import struct
import sys
import zlib
from array import array
from itertools import pairwise
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MODE, OUT_NAME = sys.argv[sys.argv.index("--") + 1 :]
OUT = Path(OUT_NAME)
OUT.mkdir(parents=True, exist_ok=True)

WING_RAILS = (0.58, 0.78)  # Two missiles hang under each wing and one pair under the hull: six like the lock-on limit


# --- Materials ---


def make_material(name, color, *, metallic=0.25, rough=0.42, glow=0.0, coat=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Emission Color"].default_value = (*color, 1)
    bsdf.inputs["Emission Strength"].default_value = glow
    return mat


def make_palette():
    return {
        "white": make_material("white", (0.70, 0.73, 0.78), coat=0.2),
        "grey": make_material("grey", (0.20, 0.22, 0.26), metallic=0.4),
        "dark": make_material("dark", (0.035, 0.038, 0.045), metallic=0.6, rough=0.5),
        "metal": make_material("metal", (0.30, 0.30, 0.32), metallic=1.0, rough=0.35),
        "accent": make_material("accent", (0.07, 0.50, 0.88), rough=0.4, coat=0.2),
        "glass": make_material("glass", (0.01, 0.015, 0.02), metallic=0.5, rough=0.08, coat=1.0),
        "engine": make_material("engine", (0.35, 0.65, 1.0), glow=5),
        "lamp": make_material("lamp", (0.10, 0.65, 1.0), glow=4),
    }


# --- Mesh helpers (few, large, flat faces and straight edges only) ---

PAINT = {"w": "white", "g": "grey", "d": "dark", "m": "metal", "a": "accent", "k": "glass", "e": "engine", "l": "lamp"}


def make_object(name, verts, faces, paint, *, collection, mirror=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], [], faces)
    letters = sorted(set(paint))
    for letter in letters:
        mesh.materials.append(M[PAINT[letter]])
    for poly, letter in zip(mesh.polygons, paint, strict=True):
        poly.material_index = letters.index(letter)
    mesh.validate()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.select_set(False)
    if mirror:
        obj.modifiers.new("mirror", "MIRROR")
    return obj


def skin(name, rings, paint, caps="dd", **kw):
    """Join rings of corners with flat faces and cap both ends.

    paint has one entry per gap between the rings: a single letter of PAINT, or one letter per side.
    """
    k = len(rings[0])
    verts = [v for ring in rings for v in ring]
    faces, letters = [], []
    for i, colors in enumerate(paint):
        for j in range(k):
            j2 = (j + 1) % k
            faces.append((i * k + j, i * k + j2, (i + 1) * k + j2, (i + 1) * k + j))
            letters.append(colors[j % len(colors)])
    faces += [tuple(range(k)), tuple(range((len(rings) - 1) * k, len(rings) * k))]
    return make_object(name, verts, faces, letters + list(caps), **kw)


def octagon(y, top_w, top_z, mid_w, upper_z, lower_z, bottom_w, bottom_z, x=0.0):
    """Return the eight corners of a hull section, from the upper right one clockwise."""
    half = [(top_w, top_z), (mid_w, upper_z), (mid_w, lower_z), (bottom_w, bottom_z)]
    return [Vector((x + w, y, z)) for w, z in half] + [Vector((x - w, y, z)) for w, z in reversed(half)]


def painted_hull(name, sections, bands, **kw):
    """Skin octagon sections and paint the hull in bands.

    bands lists (y, letters) from the front: from there on, the letters color the top, upper slopes, sides, lower
    slopes, and bottom.
    """
    stations = sorted({s[0] for s in sections} | {y for y, _ in bands}, reverse=True)
    rings, paint = [], []
    for y in stations:
        a, b = next((a, b) for a, b in pairwise(sections) if a[0] >= y >= b[0])
        share = (a[0] - y) / (a[0] - b[0])
        rings.append(octagon(*(p + (q - p) * share for p, q in zip(a, b, strict=True))))
        top, slope, side, low, bottom = next(letters for start, letters in reversed(bands) if start >= y)
        paint.append(slope + side + low + bottom + low + side + slope + top)
    return skin(name, rings, paint[:-1], **kw)


def offset_outline(points, distance):
    """Move the edges of a flat outline inward by a distance."""
    area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(points, points[1:] + points[:1], strict=True))
    sign = 1 if area > 0 else -1
    result = []
    for i, (px, py) in enumerate(points):
        ax, ay = points[i - 1]
        bx, by = points[(i + 1) % len(points)]
        d1 = Vector((px - ax, py - ay)).normalized()
        d2 = Vector((bx - px, by - py)).normalized()
        n1, n2 = Vector((-d1.y, d1.x)) * sign, Vector((-d2.y, d2.x)) * sign
        shift = (n1 + n2) * (distance / (1 + n1.dot(n2)))
        result.append((px + shift.x, py + shift.y))
    return result


def box(name, center, size, letter, **kw):
    cx, cy, cz = center
    sx, sy, sz = (s / 2 for s in size)
    rings = [
        [(cx + a * sx, cy + e * sy, cz + c * sz) for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for e in (-1, 1)
    ]
    return skin(name, rings, [letter], letter * 2, **kw)


# --- Shared parts ---


def wing_z(x):
    return 0.01 + 0.05 * (x - 0.3)


def leading_edge(x):
    return -0.02 + 0.535 * (x - 0.15)


def trailing_edge(x):
    return -0.80 + 0.896 * (x - 0.15)


def add_wings(col, *, drone):
    """Forward-swept wings with one marking and a block of attitude thrusters at each tip."""

    def section(x):
        front, chord, z = leading_edge(x), trailing_edge(x) - leading_edge(x), wing_z(x)
        outline = ((0, 0), (0.08, 0.042), (0.62, 0.042), (0.94, 0.030), (1, 0), (0.94, -0.036), (0.08, -0.036))
        return [Vector((x, front + chord * c, z + h)) for c, h in outline]

    main = "g" if drone else "w"
    skin(
        "wing",
        [section(x) for x in (0.15, 0.70, 0.79, 0.95)],
        ["dwgddgd", "daaddad", f"d{main}gddgd"],
        collection=col,
        mirror=True,
    )
    add_attitude_pod(col)


def add_attitude_pod(col):
    """Short block at the wing tip with small, normally unlit thrusters above, below, and outside."""
    kw = {"collection": col, "mirror": True}
    x, z = 1.0, wing_z(1.0)
    painted_hull(
        "pod",
        [
            (0.48, 0.035, z + 0.045, 0.060, z + 0.025, z - 0.025, 0.035, z - 0.045, x),
            (0.37, 0.055, z + 0.080, 0.092, z + 0.046, z - 0.046, 0.055, z - 0.080, x),
            (-0.03, 0.055, z + 0.080, 0.092, z + 0.046, z - 0.046, 0.055, z - 0.080, x),
            (-0.14, 0.035, z + 0.045, 0.060, z + 0.025, z - 0.025, 0.035, z - 0.045, x),
        ],
        [(0.48, "ggggg"), (0.37, "wwwww"), (-0.03, "ggggg")],
        **kw,
    )
    for sign, name in ((1, "up"), (-1, "down")):
        box(f"attitude_{name}", (x, 0.17, z + sign * 0.082), (0.075, 0.12, 0.024), "d", **kw)
    box("attitude_side", (x + 0.094, 0.17, z), (0.024, 0.12, 0.065), "d", **kw)


def add_canards(col, *, drone):
    """Foreplanes that taper on both edges: a flat diamond on the player ship, upright ears on the wingman."""
    # Front of the root, its place on the hull, angle above the horizon, length, root chord, sweep, and marking
    if drone:
        front, root_x, root_z, angle, length, chord, sweep, marking = 0.64, 0.085, 0.130, 55, 0.27, 0.40, 0.62, 0.08
    else:
        front, root_x, root_z, angle, length, chord, sweep, marking = 1.28, 0.150, 0.060, 22, 0.46, 0.56, 0.507, 0.10
    along = Vector((math.cos(math.radians(angle)), 0, math.sin(math.radians(angle))))
    across = Vector((-along.z, 0, along.x))

    def section(t):
        root = Vector((root_x, 0, root_z)) + along * t
        lead, trail = front - sweep * t, front - chord + sweep * t
        middle = lead + (trail - lead) * 0.35
        return [
            root + Vector((0, y, 0)) + across * h for y, h in ((lead, 0), (middle, 0.028), (trail, 0), (middle, -0.028))
        ]

    skin(
        "canard",
        [section(t) for t in (-0.06, length - marking, length)],
        ["gggg" if drone else "wwgg", "a"],
        "da",
        collection=col,
        mirror=True,
    )


def add_engines(col, *, drone):
    """Twin engine blocks at the shoulders: a slanted air intake, a plain tube, and a rectangular nozzle."""
    kw = {"collection": col, "mirror": True}
    x = 0.285
    front_section = (0.095, 0.232, 0.146, 0.172, -0.032, 0.104, -0.086, x)
    rear_section = (0.090, 0.205, 0.140, 0.154, -0.038, 0.100, -0.090, x)
    if not drone:
        # Narrow chamfers leave broad flat panels around the rectangular exhausts.
        front_section = (0.125, 0.222, 0.146, 0.201, -0.065, 0.125, -0.086, x)
        rear_section = (0.120, 0.205, 0.140, 0.185, -0.070, 0.120, -0.090, x)
    painted_hull(
        "engine",
        [(0.0, *front_section), (-0.90, *rear_section)],
        [(0.0, "wwwgg"), (-0.26, "dwwgg"), (-0.46, "wwwgg"), (-0.74, "aawgg"), (-0.82, "wwwgg")],
        **kw,
    )
    # The wingman has little more than the slanted opening itself
    front, rake = (0.115, 0.55) if drone else (0.235, 0.70)
    center = Vector((x, 0, 0.0725))

    def ring(y, scale, slant=0.0):
        points = [center + (p - center) * scale for p in octagon(0, *front_section)]
        return [p + Vector((0, y + slant * (p.z - center.z), 0)) for p in points]

    skin(
        "intake",
        [ring(0.005, 0.84), ring(front, 0.88, rake), ring(front, 1.0, rake), ring(0.0, 1.0)],
        ["d", "g", "wwggggww"],
        **kw,
    )

    def exhaust(y, scale):
        points = [center + (p - center) * scale for p in octagon(0, *front_section)]
        return [p + Vector((0, y, -0.010)) for p in points]

    skin(
        "nozzle",
        [exhaust(-0.88, 0.90), exhaust(-1.07, 0.84), exhaust(-1.07, 0.70), exhaust(-0.97, 0.62)],
        ["g", "m", "d"],
        "de",
        **kw,
    )


def add_guns(col, y0, y1):
    """Rail guns slung low beside the hull, so that they fire below the canards."""
    x, z = 0.31, -0.170
    kw = {"collection": col, "mirror": True}
    box("gun_breech", (x, y0, z), (0.095, 0.26, 0.095), "g", **kw)
    for dz in (-0.028, 0.028):
        box("gun_bar", (x, (y0 + y1) / 2, z + dz), (0.044, y1 - y0, 0.028), "d", **kw)
    box("gun_glow", (x, y0 + 0.15, z), (0.024, 0.06, 0.026), "l", **kw)


# --- Player ship ---


def add_cockpit(col):
    """Armoured cockpit cover: the pilot sees through cameras, so that only a narrow slit runs around its front."""
    outline = [(0.055, 1.17), (0.100, 0.93), (0.106, 0.50), (-0.106, 0.50), (-0.100, 0.93), (-0.055, 1.17)]

    def level(inset, height):
        """Shrink the outline and lift it above the sloping top of the hull."""
        return [Vector((x, y, 0.215 - 0.118 * (y - 0.46) + height)) for x, y in offset_outline(outline, inset)]

    low, high, top = level(0.010, 0.026), level(0.018, 0.056), level(0.038, 0.082)
    skin("cockpit", [level(0, -0.02), low, high, top], ["w", "k", "w"], "dw", collection=col)

    # A dark line continues the slit from the front up and over the top
    def across(point, lift):
        return [
            Vector((sx * 0.013, point.y, point.z + dz)) for sx, dz in ((-1, -0.01), (1, -0.01), (1, lift), (-1, lift))
        ]

    rear = Vector((0, 0.70, top[0].z + 0.118 * (top[0].y - 0.70)))
    skin(
        "cockpit_line",
        [across(high[0] + Vector((0, 0.003, 0)), 0.0), across(top[0], 0.003), across(rear, 0.003)],
        ["k", "k"],
        "kk",
        collection=col,
    )
    skin(
        "cockpit_back",
        [
            octagon(0.62, 0.074, 0.277, 0.114, 0.240, 0.150, 0.110, 0.140),
            octagon(0.54, 0.078, 0.289, 0.118, 0.248, 0.150, 0.110, 0.140),
            octagon(0.08, 0.055, 0.232, 0.100, 0.205, 0.190, 0.095, 0.180),
        ],
        ["w", "w"],
        "ww",
        collection=col,
    )


def build_player(col):
    painted_hull(
        "hull",
        [
            (1.94, 0.046, 0.035, 0.072, 0.005, -0.050, 0.085, -0.072),
            (1.22, 0.152, 0.137, 0.204, 0.085, -0.076, 0.138, -0.135),
            (0.46, 0.115, 0.227, 0.142, 0.055, -0.086, 0.120, -0.170),
            (-0.32, 0.120, 0.235, 0.148, 0.065, -0.086, 0.125, -0.180),
            (-0.84, 0.128, 0.170, 0.150, 0.148, -0.118, 0.128, -0.140),
        ],
        [
            (1.94, "aagwg"),
            (1.80, "wwgwg"),
            (1.25, "ddddd"),
            (1.22, "waggg"),
            (1.10, "wwggg"),
            (0.08, "dwggg"),
            (-0.34, "awgwg"),
            (-0.50, "wwgwg"),
        ],
        collection=col,
    )
    add_cockpit(col)
    add_engines(col, drone=False)
    add_wings(col, drone=False)
    add_canards(col, drone=False)
    add_guns(col, 0.20, 0.88)
    # Magazines under the wing roots, and their doors that slide open for the next missile
    kw = {"collection": col, "mirror": True}
    skin(
        "magazine",
        [
            octagon(0.10, 0.080, -0.080, 0.105, -0.110, -0.185, 0.075, -0.215, 0.31),
            octagon(-0.62, 0.090, -0.075, 0.120, -0.100, -0.180, 0.080, -0.215, 0.31),
            octagon(-0.76, 0.060, -0.060, 0.080, -0.090, -0.120, 0.060, -0.140, 0.31),
        ],
        ["g", "g"],
        "gg",
        **kw,
    )
    box("magazine_door", (0.430, -0.30, -0.140), (0.024, 0.58, 0.070), "a", **kw)
    # Place, missile tail, and height of the rails. Only the tails under the wings reach a little past the edge
    rails = [(0.07, -0.62, -0.200)]
    rails += [(x, trailing_edge(x) - 0.06, wing_z(x) - 0.070) for x in WING_RAILS]
    for i, (x, tail, z) in enumerate(rails):
        box(f"rail_{i}", (x, tail + 0.30, z), (0.034, 0.34, 0.050), "d", **kw)
        box(f"rail_lamp_{i}", (x, tail + 0.122, z + 0.004), (0.036, 0.016, 0.026), "l", **kw)
        add_missile(col, x, tail, z - 0.064, f"missile_{i}")


def add_missile(col, x, y, z, name):
    """Hang one hexagonal missile with its tail at y."""
    kw = {"collection": col, "mirror": True}

    def ring(dy, r):
        return [(x + r * math.cos(math.tau * k / 6), y + dy, z + r * math.sin(math.tau * k / 6)) for k in range(6)]

    profile = [(0.0, 0.036), (0.12, 0.046), (0.20, 0.046), (0.46, 0.046), (0.56, 0.018)]
    skin(name, [ring(*p) for p in profile], ["w", "a", "w", "d"], "dd", **kw)
    for sign in (1, -1):
        d = Vector((math.sqrt(0.5), 0, sign * math.sqrt(0.5))) * 0.09
        side = Vector((-d.z, 0, d.x)) * 0.05
        rings = [
            [Vector((x, y + dy, z)) + s * d + t * side for s, t in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            for dy in (0.02, 0.10)
        ]
        skin(f"{name}_fins_{sign}", rings, ["g"], "gg", **kw)


# --- Unmanned wingman ---


def build_drone(col):
    """Share the wings, engines, guns, and hull shape of the player ship, but keep the hull short and without a cockpit."""
    painted_hull(
        "hull",
        [
            (1.02, 0.085, 0.056, 0.155, 0.012, -0.052, 0.100, -0.080),
            (0.36, 0.115, 0.217, 0.142, 0.050, -0.086, 0.120, -0.165),
            (-0.32, 0.120, 0.235, 0.148, 0.065, -0.086, 0.125, -0.180),
            (-0.84, 0.128, 0.170, 0.150, 0.148, -0.118, 0.128, -0.140),
        ],
        [
            (1.02, "wagwg"),
            (0.88, "wwgwg"),
            (0.36, "gwggg"),
            (-0.34, "awgwg"),
            (-0.50, "wwgwg"),
        ],
        collection=col,
    )
    # A sensor slit across the blunt nose and a lit data spine take the place of the cockpit
    box("sensor_frame", (0, 1.025, -0.012), (0.27, 0.06, 0.070), "d", collection=col)
    box("sensor_slit", (0, 1.056, -0.012), (0.22, 0.012, 0.028), "l", collection=col)
    box("spine", (0, 0.06, 0.232), (0.080, 0.62, 0.044), "d", collection=col)
    box("spine_lamp", (0, 0.06, 0.255), (0.024, 0.48, 0.010), "l", collection=col)
    add_engines(col, drone=True)
    add_wings(col, drone=True)
    add_canards(col, drone=True)
    add_guns(col, 0.14, 0.62)
    skin(
        "gun_housing",
        [
            octagon(0.06, 0.050, -0.080, 0.070, -0.110, -0.190, 0.050, -0.215, 0.31),
            octagon(-0.46, 0.030, -0.070, 0.045, -0.085, -0.110, 0.030, -0.125, 0.31),
        ],
        ["g"],
        "gg",
        collection=col,
        mirror=True,
    )


# --- Preview renders ---


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def setup_scene():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except TypeError:
            continue
        if any(d.type == kind for d in prefs.devices):
            for device in prefs.devices:
                device.use = device.type == kind
            scene.cycles.device = "GPU"
            break
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.028, 0.045, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    for pos, energy, color, size in (
        ((-4, 3, 6), 700, (1, 0.93, 0.82), 2.5),
        ((5, -4, 3), 330, (0.45, 0.65, 1), 4),
        ((-2, 6, -3), 260, (0.6, 0.75, 1), 4),
        ((-2, -6, 3), 200, (1, 0.95, 0.9), 3),
    ):
        light = bpy.data.lights.new("l", "AREA")
        light.energy, light.color, light.size = energy, color, size
        obj = bpy.data.objects.new("l", light)
        scene.collection.objects.link(obj)
        obj.location = pos
        aim(obj, (0, 0, 0))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    return scene, cam


VIEWS = {
    "hero": ((-3.0, 4.0, 1.9), (0, 0.35, 0), 46, (640, 400)),
    "chase": ((0.0, -4.3, 2.5), (0, 0.15, 0), 46, (640, 400)),
    "rear_low": ((2.2, -3.9, 0.9), (0.0, -0.2, 0), 42, (640, 400)),
    "top": ((0, 0.45, 6.5), (0, 0.45, 0), 42, (640, 400)),
    "intake": ((-1.9, 2.6, 0.75), (-0.25, 0.25, 0), 80, (640, 400)),
    "cockpit": ((-1.3, 3.2, 1.5), (0, 0.85, 0.18), 105, (640, 400)),
    "front": ((0, 6.0, 0.25), (0, 0, 0.03), 62, (640, 400)),
    "front_low": ((-2.3, 4.6, -1.0), (0, 0.35, 0), 46, (640, 400)),
    "under": ((-2.4, 1.6, -3.2), (0, 0.1, 0), 42, (640, 400)),
}


def render_previews(ships, scene, cam):
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "ship.blend"))
    for ship_name, collection in ships.items():
        for other in ships.values():
            other.hide_render = other is not collection
        for view, (location, target, lens, size) in VIEWS.items():
            cam.location = location
            cam.data.lens = lens
            aim(cam, target)
            if view == "top":
                cam.rotation_euler = (0, 0, 0)
            scene.render.resolution_x, scene.render.resolution_y = size
            scene.render.filepath = str(OUT / f"{ship_name}_{view}.png")
            bpy.ops.render.render(write_still=True)


# --- Export for the game ---

AO_RAYS = 32
AO_DISTANCE = 0.45  # Surfaces further away than this do not darken a spot
MOVING_PARTS = re.compile(r"(missile_\d|rail_lamp_\d|magazine_door)")  # Kept apart for the game to animate


def part_name(object_name, center_x):
    match = MOVING_PARTS.match(object_name)
    return f"{match.group(1)}_{'right' if center_x > 0 else 'left'}" if match else "hull"


def collect_triangles(collection):
    """Return (part, material, corners, normal) of all triangles with their modifiers applied."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    triangles = []
    for obj in collection.objects:
        mesh = obj.evaluated_get(depsgraph).to_mesh()
        mesh.calc_loop_triangles()
        for tri in mesh.loop_triangles:
            if tri.area > 1e-9:
                corners = [mesh.vertices[v].co.copy() for v in tri.vertices]
                part = part_name(obj.name, sum(c.x for c in corners))
                triangles.append((part, mesh.materials[tri.material_index].name, corners, tri.normal.copy()))
    return triangles


def bake_openness(tree, point, normal):
    """Return (share of the sky not blocked nearby, whether any ray leaves the ship)."""
    side = normal.orthogonal().normalized()
    other = normal.cross(side)
    origin = point + normal * 0.0015
    blocked, escaped = 0.0, False
    for i in range(AO_RAYS):
        radius = math.sqrt((i + 0.5) / AO_RAYS)
        angle = i * 2.3999632
        up = math.sqrt(1 - radius * radius)
        hit = tree.ray_cast(
            origin, side * (radius * math.cos(angle)) + other * (radius * math.sin(angle)) + normal * up
        )
        if hit[0] is None:
            escaped = True
        elif hit[3] < AO_DISTANCE:
            blocked += 1 - hit[3] / AO_DISTANCE
    return 1 - blocked / AO_RAYS, escaped


def export_ship(name, collection):
    """Write one ship as indexed triangles that are grouped by part."""
    triangles = collect_triangles(collection)
    tree = BVHTree.FromPolygons(
        [c for t in triangles for c in t[2]], [(i * 3, i * 3 + 1, i * 3 + 2) for i in range(len(triangles))]
    )
    slots = list(M)
    baked = {}
    parts = {}
    for part, material, corners, normal in triangles:
        center = sum(corners, Vector()) / 3
        openness, visible = [], False
        for corner in corners:
            key = (*(round(c, 3) for c in corner), *(round(c, 2) for c in normal))
            if key not in baked:
                baked[key] = bake_openness(tree, corner.lerp(center, 0.06), normal)
            openness.append(baked[key][0])
            visible = visible or baked[key][1]
        if visible or bake_openness(tree, center, normal)[1]:
            parts.setdefault(part, []).append((slots.index(material), corners, normal, openness))

    positions, normals = array("f"), array("h")
    materials, occlusion, indices = array("B"), array("B"), array("H")
    known = {}
    ranges = []
    for part, faces in sorted(parts.items()):
        first = len(indices)
        for slot, corners, normal, openness in faces:
            for corner, light in zip(corners, openness, strict=True):
                position = tuple(round(c, 5) for c in (corner.x, corner.z, -corner.y))
                direction = tuple(round(c * 32767) for c in (normal.x, normal.z, -normal.y))
                shade = round(light * 255)
                key = (part, position, direction, slot, shade)
                if key not in known:
                    known[key] = len(known)
                    positions.extend(position)
                    normals.extend(direction)
                    materials.append(slot)
                    occlusion.append(shade)
                indices.append(known[key])
        ranges.append({"name": part, "first": first, "count": len(indices) - first})

    palette = []
    for material in M.values():
        inputs = material.node_tree.nodes["Principled BSDF"].inputs
        palette.append(
            {
                "name": material.name,
                "color": [round(c, 4) for c in inputs["Base Color"].default_value[:3]],
                "metallic": round(inputs["Metallic"].default_value, 3),
                "roughness": round(inputs["Roughness"].default_value, 3),
                "glow": inputs["Emission Strength"].default_value,
            }
        )
    header = json.dumps({"vertices": len(known), "indices": len(indices), "palette": palette, "parts": ranges}).encode()
    buffers = (positions, normals, materials, occlusion, indices)
    if sys.byteorder == "big":
        for buffer in buffers:
            buffer.byteswap()
    payload = struct.pack("<I", len(header)) + header + b"".join(b.tobytes() for b in buffers)
    (OUT / f"{name}.model").write_bytes(b"DSWARM1\n" + zlib.compress(payload, 9))
    sys.stdout.write(f"EXPORT {name}: {len(indices) // 3} of {len(triangles)} triangles, {len(known)} vertices\n")


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.addons.get("cycles") or bpy.ops.preferences.addon_enable(module="cycles")
M = make_palette()
SCENE, CAM = setup_scene()
SHIPS = {}
for ship_name, build in (("player", build_player), ("wingman", build_drone)):
    ship_collection = bpy.data.collections.new(ship_name)
    SCENE.collection.children.link(ship_collection)
    build(ship_collection)
    SHIPS[ship_name] = ship_collection
if MODE == "export":
    for ship_name, ship_collection in SHIPS.items():
        export_ship(ship_name, ship_collection)
else:
    render_previews(SHIPS, SCENE, CAM)
