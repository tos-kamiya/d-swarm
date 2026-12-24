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

TWIST_STEPS = 6  # Pieces along the hull for facets that are not flat
RAIL_X = (0.56, 0.78, 1.00)  # Three missile rails under each wing, six in all like the lock-on limit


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
        "orange": make_material("orange", (0.95, 0.20, 0.01), rough=0.4, coat=0.2),
        "glass": make_material("glass", (0.01, 0.015, 0.02), metallic=0.5, rough=0.08, coat=1.0),
        "engine": make_material("engine", (0.35, 0.65, 1.0), glow=5),
        "lamp": make_material("lamp", (1.0, 0.30, 0.03), glow=6),
    }


# --- Mesh helpers (flat faces and straight edges only) ---


def make_object(name, verts, faces, slots, face_slots, *, collection, mirror=False, bevel=0.005):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], [], faces)
    for slot in slots:
        mesh.materials.append(M[slot])
    for poly, index in zip(mesh.polygons, face_slots, strict=True):
        poly.material_index = index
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
    if bevel:
        mod = obj.modifiers.new("bevel", "BEVEL")
        mod.width, mod.segments, mod.angle_limit = bevel, 1, math.radians(25)
    if mirror:
        obj.modifiers.new("mirror", "MIRROR")
    return obj


def skin(name, rings, slots, picks, **kw):
    """Join rings of corners with flat faces and cap both ends. Give one slot index per gap between the rings."""
    k = len(rings[0])
    verts = [v for ring in rings for v in ring]
    faces, face_slots = [], []
    for i in range(len(rings) - 1):
        for j in range(k):
            j2 = (j + 1) % k
            faces.append((i * k + j, i * k + j2, (i + 1) * k + j2, (i + 1) * k + j))
            face_slots.append(picks[i])
    faces += [tuple(range(k)), tuple(range((len(rings) - 1) * k, len(rings) * k))]
    face_slots += [picks[0], picks[-1]]
    return make_object(name, verts, faces, slots, face_slots, **kw)


def octagon(y, top_w, top_z, mid_w, upper_z, lower_z, bottom_w, bottom_z, x=0.0):
    """Return the eight corners of a hull section, from the upper right one clockwise."""
    half = [(top_w, top_z), (mid_w, upper_z), (mid_w, lower_z), (bottom_w, bottom_z)]
    return [Vector((x + w, y, z)) for w, z in half] + [Vector((x - w, y, z)) for w, z in reversed(half)]


def armour(name, quad, area, slot, height=0.014, **kw):
    """Raise a plate over part of a quad: area is (u0, u1, v0, v1) along its first and second sides."""
    a, b, c, d = quad
    u0, u1, v0, v1 = area

    def at(u, v):
        return a.lerp(b, u).lerp(d.lerp(c, u), v)

    base = [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)]
    normal = (c - a).cross(d - b).normalized()
    outward = sum(base, Vector()) / 4 - Vector((kw.pop("axis_x", 0.0), base[0].y, 0.0))
    outward.y = 0
    if normal.dot(outward) < 0:
        normal.negate()
    if abs((c - a).dot(normal)) < 0.002 and abs((b - a).dot(normal)) < 0.002:
        rings = [[p - normal * 0.02 for p in base], [p + normal * height for p in base]]
        return skin(name, rings, [slot], [0], bevel=0.004, **kw)
    # Follow a twisted facet in short steps, so that the hull below does not poke through
    rings = []
    for step in range(TWIST_STEPS + 1):
        u = u0 + (u1 - u0) * step / TWIST_STEPS
        p, q = at(u, v0), at(u, v1)
        rings.append([p - normal * 0.02, q - normal * 0.02, q + normal * height, p + normal * height])
    return skin(name, rings, [slot], [0] * TWIST_STEPS, bevel=0.004, **kw)


def plated_hull(name, sections, plan, *, collection, mirror=False, axis_x=0.0):
    """Build a dark frame and cover its facets with armour that leaves straight gaps.

    plan maps (section gap, facet) to plates given as (area, slot). Facet 7 is the top, 0 the upper right slope,
    1 the right side, 2 the lower right slope, and 3 the bottom. Slopes and sides are repeated on the left.
    """
    rings = [octagon(*s) for s in sections]
    fine = [
        [p.lerp(q, step / TWIST_STEPS) for p, q in zip(a, b, strict=True)]
        for a, b in pairwise(rings)
        for step in range(TWIST_STEPS)
    ] + [rings[-1]]
    skin(name, fine, ["dark"], [0] * (len(fine) - 1), collection=collection, mirror=mirror)
    for (gap, facet), plates in plan.items():
        for side in {facet, 6 - facet if facet < 3 else facet}:
            a, b = rings[gap], rings[gap + 1]
            j2 = (side + 1) % 8
            quad = (a[side], b[side], b[j2], a[j2])
            for n, ((u0, u1, v0, v1), slot) in enumerate(plates):
                area = (u0, u1, v0, v1) if side == facet else (u0, u1, 1 - v1, 1 - v0)
                armour(
                    f"{name}_plate_{gap}_{side}_{n}",
                    quad,
                    area,
                    slot,
                    collection=collection,
                    mirror=mirror,
                    axis_x=axis_x,
                )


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


def slab(name, outline, place, thickness, chamfer, slot, **kw):
    """Extrude a flat outline into a plate with chamfered rims. place maps (a, b, height) to a position."""
    inner = offset_outline(outline, chamfer)
    half = thickness / 2
    rings = [
        [place(a, b, h) for a, b in points]
        for points, h in ((inner, -half), (outline, -half * 0.3), (outline, half * 0.3), (inner, half))
    ]
    return skin(name, rings, [slot], [0, 0, 0], **kw)


def box(name, center, size, slot, **kw):
    cx, cy, cz = center
    sx, sy, sz = (s / 2 for s in size)
    rings = [
        [(cx + a * sx, cy + e * sy, cz + c * sz) for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for e in (-1, 1)
    ]
    return skin(name, rings, [slot], [0], **kw)


def nozzle(name, x, y, z, half_w, half_h, **kw):
    """Build a chamfered rectangular exhaust with horizontal vanes in front of the glow."""

    def ring(dy, scale):
        w, h, c = half_w * scale, half_h * scale, min(half_w, half_h) * 0.35 * scale
        corners = [(w, h - c), (w - c, h), (c - w, h), (-w, h - c), (-w, c - h), (c - w, -h), (w - c, -h), (w, c - h)]
        return [(x + a, y + dy, z + b) for a, b in corners]

    rings = [ring(0, 0.92), ring(-0.05, 1.0), ring(-0.19, 0.9), ring(-0.19, 0.78), ring(-0.08, 0.70), ring(-0.075, 0.5)]
    skin(name, rings, ["metal", "dark", "engine"], [1, 0, 0, 1, 2], **kw)
    for i in (-1, 0, 1):
        box(
            f"{name}_vane_{i}",
            (x, y - 0.14, z + i * half_h * 0.4),
            (half_w * 1.5, 0.05, 0.010),
            "dark",
            **{**kw, "bevel": 0},
        )


# --- Shared parts ---


def wing_z(x):
    return 0.01 + 0.05 * (x - 0.3)


def on_wing(lift=0.0):
    return lambda x, y, h: Vector((x, y, wing_z(x) + lift + h))


def leading_edge(x):
    return -0.02 + 0.40 * (x - 0.15)


def trailing_edge(x):
    return -0.80 + 0.67 * (x - 0.15)


def add_wings(col, *, drone):
    """Forward-swept slab wings with armour plates and a thruster pod at each tip."""
    kw = {"collection": col, "mirror": True}

    def strip(x0, x1, front, rear):
        """Outline a plate between two spans and two fractions of the chord."""
        corners = ((x0, front), (x1, front), (x1, rear), (x0, rear))
        return [(x, leading_edge(x) + (trailing_edge(x) - leading_edge(x)) * f) for x, f in corners]

    slab("wing", strip(0.15, 1.24, 0.0, 1.0), on_wing(), 0.075, 0.035, "dark", **kw)
    for lift, side in ((0.040, "top"), (-0.040, "bottom")):
        plates = {
            "root_front": (strip(0.44, 0.62, 0.07, 0.50), "grey" if drone else "white"),
            "root_rear": (strip(0.44, 0.62, 0.54, 0.94), "white" if drone else "grey"),
            "front": (strip(0.64, 0.92, 0.07, 0.64), "white"),
            "rear": (strip(0.64, 0.92, 0.68, 0.94), "grey"),
            "stripe": (strip(0.94, 1.03, 0.07, 0.94), "orange"),
            "tip": (strip(1.05, 1.18, 0.07, 0.94), "grey" if drone else "white"),
        }
        for name, (outline, slot) in plates.items():
            slab(f"wing_{name}_{side}", outline, on_wing(lift), 0.024, 0.008, slot, bevel=0, **kw)

    add_attitude_pod(col)


def add_attitude_pod(col):
    """Short block at the wing tip with small, normally unlit thrusters that point in every direction."""
    kw = {"collection": col, "mirror": True}
    x, z = 1.27, wing_z(1.27)
    plated_hull(
        "pod",
        [
            (0.46, 0.035, z + 0.045, 0.060, z + 0.025, z - 0.025, 0.035, z - 0.045, x),
            (0.37, 0.050, z + 0.072, 0.085, z + 0.042, z - 0.042, 0.050, z - 0.072, x),
            (-0.03, 0.050, z + 0.072, 0.085, z + 0.042, z - 0.042, 0.050, z - 0.072, x),
            (-0.12, 0.035, z + 0.045, 0.060, z + 0.025, z - 0.025, 0.035, z - 0.045, x),
        ],
        {(1, f): [((0.05, 0.36, 0.06, 0.94), "white"), ((0.64, 0.95, 0.06, 0.94), "grey")] for f in (7, 0, 1, 2, 3)},
        collection=col,
        mirror=True,
        axis_x=x,
    )
    y = 0.17
    for name, origin, direction in (
        ("fore", (x, 0.45, z), (0, 1, 0)),
        ("aft", (x, -0.11, z), (0, -1, 0)),
        ("up", (x, y, z + 0.065), (0, 0, 1)),
        ("down", (x, y, z - 0.065), (0, 0, -1)),
        ("side", (x + 0.078, y, z), (1, 0, 0)),
    ):
        attitude_thruster(f"attitude_{name}", Vector(origin), Vector(direction), **kw)


def attitude_thruster(name, origin, direction, **kw):
    """Build a small square bell that flares along a direction."""
    side = Vector((0, 0, 1)) if abs(direction.z) < 0.5 else Vector((0, 1, 0))
    other = direction.cross(side)

    def ring(along, r):
        return [
            origin + direction * along + side * (a * r) + other * (b * r)
            for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))
        ]

    rings = [ring(0, 0.022), ring(0.045, 0.036), ring(0.045, 0.028), ring(0.012, 0.014)]
    skin(name, rings, ["metal", "dark"], [0, 0, 1], bevel=0, **kw)


def add_canards(col, front, *, drone):
    """Foreplanes that together form a diamond with clipped tips, placed from the front of their roots."""
    kw = {"collection": col, "mirror": True}
    # Tip, root chord, sweep of both edges, inner end of the plates, and width of the tip marking
    span, chord, sweep, inner, marking = (0.36, 0.44, 0.84, 0.165, 0.055) if drone else (0.594, 0.56, 0.525, 0.21, 0.08)
    dihedral = math.tan(math.radians(15))

    def place(x, y, h):
        return Vector((x, front + y, 0.060 + dihedral * (x - 0.15) + h))

    def lead(x):
        return -sweep * (x - 0.15)

    def trail(x):
        return -chord + sweep * (x - 0.15)

    def strip(x0, x1, margin):
        return [(x0, lead(x0) - margin), (x1, lead(x1) - margin), (x1, trail(x1) + margin), (x0, trail(x0) + margin)]

    slab("canard", strip(0.09, span, 0), place, 0.050, 0.022, "dark", **kw)
    for sign in (1, -1):

        def on_face(x, y, h, sign=sign):
            return place(x, y, h + sign * 0.026)

        edge = span - 0.02 - marking
        slab(
            "canard_plate",
            strip(inner, edge - 0.015, 0.025),
            on_face,
            0.018,
            0.006,
            "grey" if drone else "white",
            bevel=0,
            **kw,
        )
        slab("canard_stripe", strip(edge, span - 0.02, 0.025), on_face, 0.018, 0.006, "orange", bevel=0, **kw)


def add_intake(col, engine_x, *, drone):
    """Extend the engine block forward as a plain tube of the same section, cut off at a slant for the air intake."""
    # The wingman has little more than the slanted opening itself
    front, rake = (0.115, 0.55) if drone else (0.235, 0.70)
    center = Vector((engine_x, 0, 0.0725))

    def ring(y, scale, slant=0.0):
        corners = octagon(0, 0.085, 0.220, 0.135, 0.165, -0.025, 0.095, -0.075, engine_x)
        points = [center + (p - center) * scale for p in corners]
        return [p + Vector((0, y + slant * (p.z - center.z), 0)) for p in points]

    skin(
        "intake",
        [ring(0.021, 0.88), ring(front, 0.94, rake), ring(front, 1.08, rake), ring(0.012, 1.08)],
        ["dark", "grey", "white"],
        [0, 1, 2],
        bevel=0.003,
        collection=col,
        mirror=True,
    )


def add_engines(col, *, drone):
    """Twin engine blocks at the shoulders with rectangular nozzles."""
    x = 0.285
    plated_hull(
        "engine",
        [
            (0.02, 0.085, 0.220, 0.135, 0.165, -0.025, 0.095, -0.075, x),
            (-0.90, 0.085, 0.200, 0.135, 0.150, -0.035, 0.095, -0.085, x),
        ],
        {
            (0, 7): [
                ((0.02, 0.28, 0.04, 0.96), "white"),
                ((0.52, 0.80, 0.04, 0.96), "white"),
                ((0.83, 0.90, 0.04, 0.96), "orange"),
            ],
            (0, 0): [((0.02, 0.50, 0.05, 0.95), "white"), ((0.53, 0.97, 0.05, 0.95), "grey")],
            (0, 1): [((0.02, 0.97, 0.05, 0.40), "white")],
        },
        collection=col,
        mirror=True,
        axis_x=x,
    )
    for i in range(4):
        box(
            f"vent_{i}",
            (x, -0.29 - i * 0.045, 0.213),
            (0.15, 0.016, 0.02),
            "metal",
            collection=col,
            mirror=True,
            bevel=0,
        )
    add_intake(col, x, drone=drone)
    nozzle("nozzle", x, -0.88, 0.060, 0.135, 0.125, collection=col, mirror=True, bevel=0.004)


def add_guns(col, y0, y1):
    """Rail guns slung low beside the hull, so that they fire below the canards."""
    x, z = 0.31, -0.170
    kw = {"collection": col, "mirror": True}
    box("gun_breech", (x, y0, z), (0.095, 0.26, 0.095), "grey", **kw)
    for dz in (-0.026, 0.026):
        box("gun_bar", (x, (y0 + y1) / 2, z + dz), (0.040, y1 - y0, 0.024), "dark", bevel=0.003, **kw)
    box("gun_glow", (x, y0 + 0.15, z), (0.024, 0.06, 0.022), "lamp", bevel=0, **kw)


# --- Player ship ---

GAPS = (0.03, 0.97)


def add_cockpit(col):
    """Armoured cockpit cover: the pilot sees through cameras, so that only a narrow slit runs around its front."""
    outline = [(0.055, 1.17), (0.100, 0.93), (0.106, 0.50), (-0.106, 0.50), (-0.100, 0.93), (-0.055, 1.17)]

    def level(inset, height):
        """Shrink the outline and lift it above the sloping top of the hull."""
        return [Vector((x, y, 0.215 - 0.118 * (y - 0.46) + height)) for x, y in offset_outline(outline, inset)]

    slit = (0.026, 0.056)  # Heights of the lower and upper rim
    skin(
        "cockpit",
        [
            level(0, -0.02),
            level(0.010, slit[0]),
            level(0.020, slit[0]),
            level(0.022, slit[1]),
            level(0.046, slit[1] + 0.017),
        ],
        ["white", "dark", "glass"],
        [0, 1, 2, 2],
        bevel=0.002,
        collection=col,
    )

    def roof(inset, height, inner, rear):
        """Take the right half of the outline, but leave a groove along the middle back to the rear."""
        front, side, back = level(inset, height)[:3]
        at_rear = Vector((inner, rear, 0.215 - 0.118 * (rear - 0.46) + height))
        return [
            Vector((inner, front.y, front.z)),
            front,
            side,
            back,
            Vector((0, back.y, back.z)),
            at_rear - Vector((inner, 0, 0)),
            at_rear,
        ]

    # Two roof halves: the groove between them continues the slit from the front up and over the top
    skin(
        "cockpit_roof",
        [roof(0.012, slit[1], 0.013, 0.70), roof(0.036, slit[1] + 0.026, 0.013, 0.70)],
        ["white"],
        [0],
        bevel=0,
        collection=col,
        mirror=True,
    )
    skin(
        "cockpit_back",
        [
            octagon(0.62, 0.074, 0.277, 0.114, 0.240, 0.150, 0.110, 0.140),
            octagon(0.54, 0.078, 0.289, 0.118, 0.248, 0.150, 0.110, 0.140),
            octagon(0.08, 0.055, 0.232, 0.100, 0.205, 0.190, 0.095, 0.180),
        ],
        ["white"],
        [0, 0],
        collection=col,
    )


def build_player(col):
    full = (*GAPS, 0.04, 0.96)
    plated_hull(
        "hull",
        [
            (1.94, 0.065, 0.025, 0.120, -0.005, -0.045, 0.075, -0.065),
            (1.22, 0.110, 0.125, 0.210, 0.020, -0.070, 0.130, -0.125),
            (0.46, 0.110, 0.215, 0.136, 0.050, -0.080, 0.115, -0.160),
            (-0.32, 0.115, 0.225, 0.145, 0.060, -0.080, 0.120, -0.170),
            (-0.84, 0.110, 0.160, 0.150, 0.050, -0.060, 0.120, -0.130),
        ],
        {
            (0, 7): [((0.07, 0.17, 0.06, 0.94), "orange"), ((0.21, 0.97, 0.06, 0.94), "white")],
            (0, 0): [
                ((0.07, 0.17, 0.05, 0.95), "orange"),
                ((0.21, 0.60, 0.05, 0.95), "white"),
                ((0.63, 0.97, 0.05, 0.95), "white"),
            ],
            (0, 1): [((0.10, 0.97, 0.05, 0.95), "grey")],
            (0, 2): [(full, "white")],
            (0, 3): [(full, "grey")],
            (1, 7): [((0.03, 0.97, 0.05, 0.95), "white")],
            (1, 0): [((0.03, 0.14, 0.05, 0.95), "orange"), ((0.17, 0.97, 0.05, 0.95), "white")],
            (1, 1): [((0.03, 0.55, 0.05, 0.95), "white"), ((0.58, 0.97, 0.05, 0.95), "grey")],
            (1, 2): [(full, "white")],
            (1, 3): [(full, "grey")],
            (2, 7): [
                ((0.03, 0.42, 0.04, 0.96), "white"),
                ((0.47, 0.97, 0.04, 0.30), "white"),
                ((0.47, 0.97, 0.70, 0.96), "white"),
            ],
            (2, 0): [((0.03, 0.60, 0.05, 0.95), "white"), ((0.64, 0.97, 0.05, 0.95), "grey")],
            (2, 3): [((0.03, 0.48, 0.04, 0.96), "white"), ((0.52, 0.97, 0.04, 0.96), "grey")],
            (3, 7): [((0.03, 0.30, 0.04, 0.96), "orange"), ((0.36, 0.95, 0.04, 0.96), "white")],
            (3, 3): [(full, "white")],
        },
        collection=col,
    )
    add_cockpit(col)
    add_engines(col, drone=False)
    add_wings(col, drone=False)
    add_canards(col, 1.20, drone=False)
    add_guns(col, 0.20, 0.88)
    # Magazines under the wing roots, and their doors that slide open for the next missile
    skin(
        "magazine",
        [
            octagon(0.12, 0.070, -0.110, 0.095, -0.130, -0.190, 0.070, -0.215, 0.31),
            octagon(0.02, 0.090, -0.075, 0.120, -0.100, -0.180, 0.080, -0.215, 0.31),
            octagon(-0.62, 0.090, -0.075, 0.120, -0.100, -0.180, 0.080, -0.215, 0.31),
            octagon(-0.76, 0.060, -0.060, 0.080, -0.090, -0.120, 0.060, -0.140, 0.31),
        ],
        ["grey"],
        [0, 0, 0],
        collection=col,
        mirror=True,
    )
    box(
        "magazine_door",
        (0.434, -0.30, -0.140),
        (0.014, 0.58, 0.070),
        "orange",
        collection=col,
        mirror=True,
        bevel=0.003,
    )
    for i, rail_x in enumerate(RAIL_X):
        y0, y1 = leading_edge(rail_x) - 0.08, trailing_edge(rail_x) - 0.06
        z = wing_z(rail_x) - 0.070
        kw = {"collection": col, "mirror": True}
        box(f"rail_{i}", (rail_x, (y0 + y1) / 2, z), (0.034, y0 - y1, 0.045), "dark", bevel=0.003, **kw)
        box(f"rail_lamp_{i}", (rail_x, y1 - 0.008, z + 0.004), (0.036, 0.016, 0.026), "lamp", bevel=0, **kw)
        add_missile(col, rail_x, y1 - 0.26, z - 0.064, f"missile_{i}")


def add_missile(col, x, y, z, name):
    """Hang one hexagonal missile whose tail reaches past the wing, so that the chase camera sees it."""
    kw = {"collection": col, "mirror": True, "bevel": 0}

    def ring(dy, r):
        return [(x + r * math.cos(math.tau * k / 6), y + dy, z + r * math.sin(math.tau * k / 6)) for k in range(6)]

    profile = [(0.03, 0.024), (0.0, 0.032), (0.04, 0.044), (0.13, 0.044), (0.17, 0.044), (0.46, 0.044), (0.56, 0.018)]
    skin(name, [ring(*p) for p in profile], ["white", "orange", "dark"], [2, 2, 0, 1, 0, 2], **kw)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        d, side = Vector((math.cos(a), 0, math.sin(a))), Vector((-math.sin(a), 0, math.cos(a)))
        origin = Vector((x, y, z))

        def on_fin(along, out, h, origin=origin, d=d, side=side):
            return origin + Vector((0, along, 0)) + d * out + side * h

        slab(
            f"{name}_fin_{k}",
            [(0.13, 0.03), (0.09, 0.085), (0.02, 0.085), (0.02, 0.03)],
            on_fin,
            0.010,
            0.002,
            "grey",
            **kw,
        )


# --- Unmanned wingman ---


def build_drone(col):
    """Share the wings, engines, guns, and hull shape of the player ship, but keep the hull short and without a cockpit."""
    full = (*GAPS, 0.04, 0.96)
    plated_hull(
        "hull",
        [
            (1.02, 0.080, 0.045, 0.145, 0.005, -0.045, 0.090, -0.070),
            (0.36, 0.110, 0.205, 0.136, 0.045, -0.080, 0.115, -0.155),
            (-0.32, 0.115, 0.225, 0.145, 0.060, -0.080, 0.120, -0.170),
            (-0.84, 0.110, 0.160, 0.150, 0.050, -0.060, 0.120, -0.130),
        ],
        {
            (0, 7): [((0.07, 0.97, 0.05, 0.95), "white")],
            (0, 0): [
                ((0.07, 0.20, 0.05, 0.95), "orange"),
                ((0.24, 0.62, 0.05, 0.95), "white"),
                ((0.66, 0.97, 0.05, 0.95), "grey"),
            ],
            (0, 1): [((0.07, 0.97, 0.05, 0.95), "grey")],
            (0, 2): [(full, "white")],
            (0, 3): [(full, "grey")],
            (1, 7): [((0.03, 0.97, 0.04, 0.30), "grey"), ((0.03, 0.97, 0.70, 0.96), "grey")],
            (1, 0): [((0.03, 0.60, 0.05, 0.95), "white"), ((0.64, 0.97, 0.05, 0.95), "grey")],
            (1, 3): [(full, "white")],
            (2, 7): [((0.03, 0.30, 0.04, 0.96), "orange"), ((0.36, 0.95, 0.04, 0.96), "white")],
            (2, 3): [(full, "grey")],
        },
        collection=col,
    )
    # A sensor slit across the blunt nose and a lit data spine take the place of the cockpit
    box("sensor_frame", (0, 1.025, -0.012), (0.27, 0.06, 0.070), "dark", collection=col)
    box("sensor_slit", (0, 1.056, -0.012), (0.22, 0.012, 0.022), "lamp", collection=col, bevel=0)
    box("spine", (0, 0.06, 0.222), (0.080, 0.62, 0.050), "dark", collection=col)
    box("spine_lamp", (0, 0.06, 0.249), (0.018, 0.48, 0.008), "lamp", collection=col, bevel=0)
    add_engines(col, drone=True)
    add_wings(col, drone=True)
    add_canards(col, 0.94, drone=True)
    add_guns(col, 0.14, 0.62)
    skin(
        "gun_housing",
        [
            octagon(0.06, 0.050, -0.090, 0.070, -0.110, -0.190, 0.050, -0.215, 0.31),
            octagon(-0.26, 0.050, -0.090, 0.070, -0.110, -0.190, 0.050, -0.215, 0.31),
            octagon(-0.46, 0.030, -0.070, 0.045, -0.085, -0.110, 0.030, -0.125, 0.31),
        ],
        ["grey"],
        [0, 0],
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
