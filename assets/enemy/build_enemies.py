# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001  (Blender script full of coordinates, not a package)
"""Model the enemies of the deep space, asteroid, and moon stages, and render previews or export them for the game.

PYTHONPATH must name the directory of pyglet, because the rocks come from dswarm.geometry:

PYTHONPATH=$(hatch run python -c "import pathlib, pyglet; print(pathlib.Path(pyglet.__file__).parents[1])") \
    blender -b --factory-startup -P assets/enemy/build_enemies.py -- preview OUTPUT_DIR [NAME ...]

Export: the same with -- export src/dswarm/assets

Axes: +Y is forward (toward the player in most scenes) and +Z is up. The export turns them into the game's +Z forward
and +Y up. Sizes are those of the current game meshes.
Every machine is a dark grey core with white ceramic shells around it, and the gaps between the shells show the core.
The unarmed plants of the moon have no shells: they are thin, bare metal.
"""

from __future__ import annotations

import math
import os
import sys
from itertools import pairwise
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2] / "src"),
    *os.environ.get("PYTHONPATH", "").split(os.pathsep),
]
from export_model import AO_DISTANCE, export_model, toward_plus_z  # noqa: E402

from dswarm.geometry import ROCK_FACES, ROCK_VERTICES  # noqa: E402

MODE, OUT_NAME, *ONLY = sys.argv[sys.argv.index("--") + 1 :]
OUT = Path(OUT_NAME).resolve()
OUT.mkdir(parents=True, exist_ok=True)

ONE = (Matrix(),)
MIRROR = (Matrix(), Matrix.Scale(-1, 4, (1, 0, 0)))
FLIP = (Matrix(), Matrix.Scale(-1, 4, (0, 0, 1)))
QUAD = tuple(a @ b for a in MIRROR for b in FLIP)


def around(count, start=0.0):
    """Return turns around the forward axis."""
    return tuple(Matrix.Rotation(math.radians(start) + math.tau * i / count, 4, "Y") for i in range(count))


def around_up(count, start=0.0):
    """Return turns around the vertical axis."""
    return tuple(Matrix.Rotation(math.radians(start) + math.tau * i / count, 4, "Z") for i in range(count))


# --- Materials ---


def make_material(name, color, *, metallic=0.0, rough=0.5, glow=0.0, coat=0.0):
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
        "ceramic": make_material("ceramic", (0.80, 0.79, 0.76), rough=0.32, coat=0.4),
        "machine": make_material("machine", (0.075, 0.080, 0.090), metallic=0.5, rough=0.45),
        "black": make_material("black", (0.018, 0.019, 0.022), metallic=0.4, rough=0.55),
        "rock": make_material("rock", (0.27, 0.25, 0.23), rough=0.95),
        "steel": make_material("steel", (0.50, 0.52, 0.54), metallic=0.40, rough=0.42),
        "tarnish": make_material("tarnish", (0.21, 0.20, 0.19), metallic=0.35, rough=0.6),
        "lamp": make_material("lamp", (1.0, 0.09, 0.004), glow=1.7),
    }


# --- Shapes: convex blocks with flat faces ---


def link(name, bm, material):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(M[material])
    obj = bpy.data.objects.new(name, mesh)
    COLLECTION.objects.link(obj)


def block(material, points, copies=ONE):
    """Add the convex hull of some points once per copy."""
    for matrix in copies:
        bm = bmesh.new()
        for p in points:
            bm.verts.new(matrix @ Vector(p))
        found = bmesh.ops.convex_hull(bm, input=bm.verts)
        loose = {e for e in found["geom_interior"] + found["geom_unused"] if isinstance(e, bmesh.types.BMVert)}
        bmesh.ops.delete(bm, geom=list(loose), context="VERTS")
        bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(1), verts=bm.verts, edges=bm.edges)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        link(material, bm, material)


def box(material, center, size, copies=ONE):
    c, h = Vector(center), Vector(size) / 2
    corners = [c + Vector((x * h.x, y * h.y, z * h.z)) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    block(material, corners, copies)


def tube(material, start, end, r0, r1=None, *, sides=8, copies=ONE):
    a, b = Vector(start), Vector(end)
    turn = (b - a).to_track_quat("Z", "Y")
    points = []
    for center, radius in ((a, r0), (b, r0 if r1 is None else r1)):
        for i in range(sides):
            t = math.tau * (i + 0.5) / sides
            points.append(center + turn @ Vector((radius * math.cos(t), radius * math.sin(t), 0)))
    block(material, points, copies)


def cage(points, copies=ONE):
    """Add the edges of a convex hull to the guide lines: a coarse frame around a part, not its outline in detail."""
    for matrix in copies:
        bm = bmesh.new()
        for p in points:
            bm.verts.new(matrix @ Vector(p))
        bmesh.ops.convex_hull(bm, input=bm.verts)
        bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(1), verts=bm.verts, edges=bm.edges)
        LINES.extend(tuple(v.co.copy() for v in e.verts) for e in bm.edges)
        bm.free()


def strokes(points, copies=ONE, *, closed=False):
    """Add a chain of guide lines."""
    path = [*points, points[0]] if closed else points
    LINES.extend((m @ Vector(a), m @ Vector(b)) for m in copies for a, b in pairwise(path))


def octahedron(center, radius):
    c = Vector(center)
    return [c + Vector(d) * radius * s for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)) for s in (-1, 1)]


def polar(radius, degrees, y):
    t = math.radians(degrees)
    return (radius * math.cos(t), y, radius * math.sin(t))


def rock(center, radius, turn=0.0):
    """Add an asteroid of the game."""
    bm = bmesh.new()
    spin = Matrix.Rotation(turn, 3, Vector((0.4, 0.3, 1)).normalized())
    verts = [bm.verts.new(Vector(center) + spin @ Vector((v.x, -v.z, v.y)) * radius) for v in ROCK_VERTICES]
    for face in ROCK_FACES:
        bm.faces.new([verts[i] for i in face])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    link("rock", bm, "rock")


# --- Enemies ---


def build_fighter():
    """Four ceramic shells closed around a flat dark core, with a lamp for an eye and two guns in the seam."""
    upper = [
        *((0.15, 1.24, 0.10), (0.30, 1.34, 0.10), (0.85, 0.30, 0.10), (1.35, -0.62, 0.10)),
        *((1.18, -0.80, 0.10), (0.15, -0.22, 0.10)),
        *((0.15, 0.10, 0.56), (0.34, 0.02, 0.52), (0.15, -0.22, 0.52), (0.34, -0.28, 0.46)),
    ]
    block("ceramic", upper, QUAD)
    core = [(0.22, 1.10), (0.78, 0.22), (1.22, -0.45), (1.08, -0.66), (0.30, -0.80)]
    block("machine", [(s * x, y, z) for x, y in core for s in (-1, 1) for z in (-0.105, 0.105)])
    tube("machine", (0.36, -0.05, 0), (0.36, -0.75, 0), 0.36, 0.30, copies=MIRROR)
    block(
        "machine",
        [(x, y, z) for x in (-0.16, 0.16) for y, h in ((1.0, 0.1), (0, 0.42), (-0.90, 0.34)) for z in (-h, h)],
    )
    box("black", (0, 1.13, 0), (0.30, 0.20, 0.20))
    box("lamp", (0, 1.24, 0), (0.17, 0.05, 0.075))
    tube("black", (0.66, 0.2, 0), (0.66, 1.12, 0), 0.055, sides=6, copies=MIRROR)
    box("machine", (0.66, 0.42, 0), (0.17, 0.34, 0.15), MIRROR)
    tube("machine", (0.38, -0.70, 0), (0.38, -1.08, 0), 0.24, 0.19, copies=MIRROR)
    tube("lamp", (0.38, -1.05, 0), (0.38, -1.09, 0), 0.12, copies=MIRROR)
    # Guide lines
    cage(
        [
            *((x, 1.40, 0) for x in (-0.3, 0.3)),
            *((x, -0.68, 0) for x in (-1.45, 1.45)),
            (0, 0.05, 0.70),
            (0, 0.05, -0.70),
            (0, -1.0, 0),
        ]
    )


def build_chain():
    """The smallest and cheapest one: a split ceramic beak, a bare spine, and two swept tail blades."""
    beak = [
        *((0, 1.45, 0.035), (-0.30, 0.10, 0.035), (0.30, 0.10, 0.035), (-0.20, -0.16, 0.035), (0.20, -0.16, 0.035)),
        *((-0.09, 0.12, 0.30), (0.09, 0.12, 0.30), (-0.07, -0.16, 0.25), (0.07, -0.16, 0.25)),
    ]
    block("ceramic", beak, FLIP)
    block(
        "machine",
        [(x, y, z) for y, x0 in ((1.10, 0.05), (0.1, 0.24), (-0.3, 0.16)) for x in (-x0, x0) for z in (-0.04, 0.04)],
    )
    tube("machine", (0, 0.0, 0), (0, -0.70, 0), 0.17, 0.12)
    tube("black", (0, -0.70, 0), (0, -0.84, 0), 0.15, 0.13)
    tube("lamp", (0, -0.82, 0), (0, -0.855, 0), 0.085)
    box("lamp", (0.215, 0.42, 0), (0.05, 0.30, 0.042), MIRROR)
    box("machine", (0.20, -0.34, 0), (0.26, 0.26, 0.10), MIRROR)
    blade = [(0.29, -0.12), (0.29, -0.55), (1.20, -1.02), (1.28, -0.92)]
    block("ceramic", [(x, y, z * (1.3 - x * 0.8)) for x, y in blade for z in (-0.06, 0.06)], MIRROR)
    # Guide lines
    cage([(0, 1.52, 0), (-0.36, 0.0, 0), (0.36, 0.0, 0), (0, 0.05, 0.37), (0, 0.05, -0.37)])
    strokes([(0.3, -0.06, 0), (1.36, -0.98, 0), (0.3, -0.62, 0)], MIRROR)


def build_charger():
    """A lance split into two jaws, two blades swept forward, and an oversized engine."""
    jaw = [
        *((0, 2.20, 0.05), (-0.16, 1.55, 0.05), (0.16, 1.55, 0.05), (-0.40, -0.30, 0.05), (0.40, -0.30, 0.05)),
        *((-0.10, 0.25, 0.44), (0.10, 0.25, 0.44), (-0.18, -0.34, 0.42), (0.18, -0.34, 0.42)),
    ]
    block("ceramic", jaw, FLIP)
    block("machine", [(x, y, z) for y, w in ((1.75, 0.07), (-0.3, 0.34)) for x in (-w, w) for z in (-0.06, 0.06)])
    block(
        "lamp",
        [(x, y, z) for y, x0 in ((1.15, 0.225), (0.15, 0.355)) for x in (x0 - 0.1, x0) for z in (-0.045, 0.045)],
        MIRROR,
    )
    tube("machine", (0, -0.25, 0), (0, -0.72, 0), 0.46, 0.50)
    tube("black", (0, -0.70, 0), (0, -0.80, 0), 0.42)
    for spin in (90, 210, 330):
        x, _, z = polar(0.27, spin, 0)
        tube("machine", (x, -0.72, z), (x, -1.35, z), 0.20, 0.25)
        tube("lamp", (x, -1.32, z), (x, -1.36, z), 0.16)
    block(
        "machine",
        [(x, y, z) for x, y in ((0.3, 0.0), (0.3, -0.62), (0.98, -0.16), (0.98, -0.62)) for z in (-0.07, 0.07)],
        MIRROR,
    )
    blade = [
        *((1.56, 1.25, 0.0), (0.90, -0.02, 0.10), (0.90, -0.02, -0.10), (1.24, -0.10, 0.13), (1.24, -0.10, -0.13)),
        *((1.42, -0.20, 0.0), (0.94, -0.74, 0.10), (0.94, -0.74, -0.10), (1.12, -1.05, 0.0)),
    ]
    block("ceramic", blade, MIRROR)
    # Guide lines
    cage([(0, 2.28, 0), (-0.47, -0.34, 0), (0.47, -0.34, 0), (0, 0.05, 0.56), (0, 0.05, -0.56)])
    strokes([(0.86, 0.0, 0), (1.58, 1.33, 0), (1.49, -0.22, 0), (1.12, -1.13, 0)], MIRROR, closed=True)


def build_spiral():
    """The unarmed carrier: eight ceramic segments on a dark ring around a capped drum."""
    for turn in around(8):
        block(
            "machine",
            [turn @ Vector(polar(r, a, y)) for r in (1.36, 1.70) for a in (-22.5, 22.5) for y in (-0.15, 0.15)],
        )
        block(
            "ceramic",
            [
                turn @ Vector(polar(r, a, y))
                for a in (-17, 17)
                for r, y in (
                    (1.27, 0.12),
                    (1.27, -0.12),
                    (1.38, 0.26),
                    (1.38, -0.26),
                    (1.72, 0.20),
                    (1.72, -0.20),
                    (1.84, 0.0),
                )
            ],
        )
    for turn in around(4, 22.5):
        block("machine", [turn @ Vector((x, y, z)) for x in (0.4, 1.40) for y in (-0.10, 0.10) for z in (-0.08, 0.08)])
        box("lamp", turn @ Vector((1.03, 0.10, 0)), (0.10, 0.04, 0.10))
    tube("machine", (0, -0.42, 0), (0, 0.42, 0), 0.60)
    tube("lamp", (0, -0.05, 0), (0, 0.05, 0), 0.625)
    for sign in (1, -1):
        for turn in around(4, 45):
            block(
                "ceramic",
                [
                    turn @ Vector(p)
                    for p in (
                        *(polar(0.70, a, sign * 0.13) for a in (-38, 0, 38)),
                        *(polar(0.62, a, sign * 0.52) for a in (-36, 0, 36)),
                        *(polar(0.26, a, sign * 0.86) for a in (-30, 30)),
                    )
                ],
            )
        tube("black", (0, sign * 0.5, 0), (0, sign * 0.90, 0), 0.20)
    tube("lamp", (0, 0.89, 0), (0, 0.93, 0), 0.11)
    # Guide lines
    for radius in (1.24, 1.99):
        strokes([polar(radius, 22.5 + 45 * i, 0) for i in range(8)], closed=True)
    cage([polar(0.80, 90 * i, 0) for i in range(4)] + [(0, 1.0, 0), (0, -1.0, 0)])


def build_beacon():
    """A small asteroid as it is, with a mast, a dish, and a thruster bolted on."""
    rock((0, 0, 0), 1.45)
    # Mast on top
    tube("machine", (0, 0, 0.95), (0, 0, 1.38), 0.46, 0.36)
    box("machine", (0.34, 0.05, 1.30), (0.34, 0.34, 0.34))
    tube("machine", (0, 0, 1.3), (0, 0, 2.55), 0.085, 0.055, sides=6)
    for z, w in ((1.85, 0.95), (2.10, 0.70), (2.32, 0.45)):
        box("machine", (0, 0, z), (w * 1.25, 0.075, 0.075))
    tube("lamp", (0, 0, 2.52), (0, 0, 2.68), 0.085)
    # Dish toward the front
    foot, head = Vector((-0.72, 0.85, 0.42)), Vector((-1.10, 1.45, 0.72))
    aim = (head - foot).normalized()
    tube("machine", foot - aim * 0.1, foot + aim * 0.32, 0.30, 0.22)
    tube("machine", foot, head, 0.08, sides=6)
    tube("ceramic", head, head + aim * 0.20, 0.20, 0.62, sides=10)
    tube("black", head + aim * 0.20, head + aim * 0.205, 0.54, sides=10)
    tube("machine", head + aim * 0.15, head + aim * 0.55, 0.035, sides=6)
    tube("lamp", head + aim * 0.52, head + aim * 0.60, 0.06, sides=6)
    # Equipment box with whip antennas on the other side
    box("machine", (1.12, 0.52, -0.12), (0.50, 0.62, 0.50))
    box("black", (1.38, 0.52, -0.12), (0.04, 0.40, 0.30))
    box("lamp", (1.12, 0.835, -0.02), (0.26, 0.03, 0.07))
    for z, tip in ((0.05, 0.75), (-0.28, -0.85)):
        tube("machine", (1.25, 0.52, z), (2.15, 0.62, tip), 0.045, 0.028, sides=5)
    # Thruster below
    tube("machine", (0.1, -0.1, -0.95), (0.1, -0.1, -1.45), 0.42, 0.34)
    tube("black", (0.1, -0.1, -1.42), (0.1, -0.1, -1.62), 0.20, 0.28)
    # Guide lines
    golden = (1 + math.sqrt(5)) / 2
    corners = [(0, a, b * golden) for a in (-1, 1) for b in (-1, 1)]
    cage([Vector(p[i:] + p[:i]).normalized() * 1.60 for p in corners for i in range(3)])


def build_generator():
    """Eight ceramic plates of an octahedron floating around a lit core."""
    tips = [Vector(p) for p in ((1.05, 0, 0), (-1.05, 0, 0), (0, 1.05, 0), (0, -1.05, 0), (0, 0, 1.15), (0, 0, -1.15))]
    for x in tips[:2]:
        for y in tips[2:4]:
            for z in tips[4:]:
                middle = (x + y + z) / 3
                outer = [middle + (p - middle) * 0.76 for p in (x, y, z)]
                inner = [p * 0.78 for p in outer]
                block("ceramic", [middle * 0.10 + p for p in outer + inner])
    for tip in tips:
        tube("machine", tip * 0.3, tip * 1.0, 0.16, 0.10, sides=4)
        tube("black", tip * 1.0, tip * 1.12, 0.05, sides=4)
    tube("machine", (0, 0, -0.42), (0, 0, 0.42), 0.40)
    tube("lamp", (0, 0, -0.16), (0, 0, 0.16), 0.46)
    # Guide lines
    cage([tip * 1.12 for tip in tips])


def build_boss():
    """The beacon carrier: four ceramic hulls with a gun horn each, and beacons in the racks between them."""
    tube("machine", (0, -1.45, 0), (0, 0.98, 0), 0.92)
    # Launch bay with the next beacon in it
    for turn in around(8, 22.5):
        points = [
            polar(r, a, y) for a in (-22.5, 22.5) for r, y in ((0.98, 0.9), (0.74, 0.9), (0.70, 1.52), (0.86, 1.52))
        ]
        block("machine", [turn @ Vector(p) for p in points])
        block("lamp", [turn @ Vector(polar(r, a, y)) for a in (-7, 7) for r in (0.75, 0.81) for y in (1.5, 1.535)])
    tube("black", (0, 0.9, 0), (0, 1.0, 0), 0.76)
    rock((0, 1.18, 0), 0.46, 0.6)
    for turn in around(4):
        # Hull: a front and a rear shell with a gap between them
        for profile in (
            ((1.40, 0.92, 1.06), (0.62, 0.98, 1.50), (0.06, 0.98, 1.54)),
            ((-0.06, 0.98, 1.54), (-0.85, 0.98, 1.48), (-1.60, 0.80, 1.02)),
        ):
            points = [
                polar(r, a, y)
                for y, inner, outer in profile
                for r, half in ((inner, 30), (outer, 22))
                for a in (-half, half)
            ]
            block("ceramic", [turn @ Vector(p) for p in points])
        # Horn
        block(
            "machine",
            [
                turn @ Vector((x, y, z))
                for x, y0, y1 in ((1.2, -0.62, 0.42), (2.0, -0.42, 0.10))
                for y in (y0, y1)
                for z in (-0.13, 0.13)
            ],
        )
        block(
            "ceramic",
            [
                turn @ Vector((x, y, z))
                for y, x0, x1, w in ((0.42, 1.88, 2.10, 0.10), (0.05, 1.80, 2.20, 0.18), (-0.85, 1.90, 2.10, 0.07))
                for x in (x0, x1)
                for z in (-w, w)
            ],
        )
        tube("black", turn @ Vector((1.99, 0.3, 0)), turn @ Vector((1.99, 1.15, 0)), 0.07, sides=6)
        tube("lamp", turn @ Vector((1.99, 1.13, 0)), turn @ Vector((1.99, 1.17, 0)), 0.045, sides=6)
    for index, turn in enumerate(around(4, 45)):
        # Racks
        for y in (0.88, 0.0, -0.95):
            block(
                "machine",
                [
                    turn @ Vector((x, y + d, z))
                    for x, w in ((0.85, 0.42), (1.42, 0.30))
                    for d in (-0.06, 0.06)
                    for z in (-w, w)
                ],
            )
        for slot, y in enumerate((0.44, -0.48)):
            rock(turn @ Vector((1.22, y, 0)), 0.40, index * 1.7 + slot * 2.3)
        x, _, z = turn @ Vector((0.50, 0, 0))
        tube("machine", (x, -1.4, z), (x, -1.85, z), 0.27, 0.35)
        tube("lamp", (x, -1.82, z), (x, -1.86, z), 0.24)
    # Guide lines
    cage([polar(r, 22.5 + 45 * i, y) for y, r in ((0.62, 1.72), (-0.85, 1.72)) for i in range(8)])
    for y, r in ((1.55, 1.10), (-1.66, 1.15)):
        strokes([polar(r, 22.5 + 45 * i, y) for i in range(8)], closed=True)
    strokes([(1.99, 0.50, 0), (2.26, 0.0, 0), (1.99, -0.92, 0), (1.76, 0.0, 0)], around(4), closed=True)


def add_leg(root, knee, foot, radius):
    """Add a mirrored pair of legs: a bare thigh, a joint, and a shin in ceramic with a dark spike below."""
    root, knee, foot = Vector(root), Vector(knee), Vector(foot)
    ankle = knee.lerp(foot, 0.72)
    along = (knee - root).normalized() * radius
    tube("machine", root, knee, radius, radius * 0.8, sides=6, copies=MIRROR)
    tube("black", knee - along * 0.9, knee + along * 0.9, radius * 1.25, sides=6, copies=MIRROR)
    tube("ceramic", knee.lerp(foot, 0.10), ankle, radius * 1.35, radius * 0.8, sides=4, copies=MIRROR)
    tube("machine", ankle, foot, radius * 0.6, radius * 0.2, sides=4, copies=MIRROR)


def build_crab():
    """A flat hopper with its feet at the origin's height: two ceramic shells over a dark body and six legs."""
    block("machine", [(x, y, z) for x, y in ((0.34, 0.36), (0.34, -0.36)) for x in (-x, x) for z in (0.13, 0.28)])
    shell = [
        *((0.05, 0.46, 0.25), (0.26, 0.46, 0.25), (0.45, 0.24, 0.25), (0.45, -0.24, 0.25), (0.26, -0.44, 0.25)),
        *((0.05, -0.44, 0.25), (0.05, 0.24, 0.45), (0.22, 0.20, 0.43), (0.22, -0.24, 0.43), (0.05, -0.28, 0.45)),
    ]
    block("ceramic", shell, MIRROR)
    box("black", (0, 0, 0.32), (0.12, 0.74, 0.16))
    box("lamp", (0.17, 0.37, 0.20), (0.15, 0.05, 0.06), MIRROR)
    tube("lamp", (0, -0.36, 0.21), (0, -0.40, 0.21), 0.07)
    for y in (0.28, 0.0, -0.28):
        add_leg((0.32, y, 0.22), (0.72, y * 1.25, 0.38), (0.92, y * 1.45, 0.0), 0.05)
    # Guide lines
    hexagon = [(-0.28, 0.50), (0.28, 0.50), (0.52, 0.0), (0.28, -0.48), (-0.28, -0.48), (-0.52, 0.0)]
    cage([*((x, y, 0.24) for x, y in hexagon), (0, 0, 0.56)])
    for y in (0.28, 0.0, -0.28):
        strokes([(0.80, y * 1.25, 0.42), (1.0, y * 1.45, 0.0)], MIRROR)


def build_robot():
    """The giant crab, with its back to the front: claws hold the next rock, and four crabs sit in its shell."""
    slab = [(1.62, 1.0), (1.0, 1.62)]
    block("machine", [(a * x, y, b * z) for x, z in slab for a in (-1, 1) for b in (-1, 1) for y in (-0.45, 0.45)])
    plate = [
        *((0.20, 0.25, 0.20), (1.90, 0.25, 0.20), (1.90, 0.25, 1.25), (1.25, 0.25, 1.90), (0.20, 0.25, 1.90)),
        *((0.20, 0.88, 0.20), (1.50, 0.80, 0.20), (1.50, 0.80, 1.05), (1.05, 0.80, 1.50), (0.20, 0.80, 1.50)),
    ]
    block("ceramic", plate, QUAD)
    # Bays with the crabs that jump out when the robot breaks
    tube("black", (1.0, 0.72, 1.0), (1.0, 0.90, 1.0), 0.44, copies=QUAD)
    tube("ceramic", (1.0, 0.88, 1.0), (1.0, 1.04, 1.0), 0.33, 0.20, sides=6, copies=QUAD)
    box("lamp", (1.0, 1.04, 1.0), (0.22, 0.03, 0.07), QUAD)
    box("lamp", (1.35, 0.46, 0), (0.55, 0.10, 0.14), MIRROR)
    # Claws around the next rock
    tube("machine", (0, 0.4, 0), (0, 1.15, 0), 0.80, 0.66)
    tube("black", (0, 1.1, 0), (0, 1.22, 0), 0.50)
    rock((0, 1.95, 0), 0.80, 0.9)
    for turn in around(3, 90):
        arm = [(0.45, 0.95), (0.70, 0.85), (1.30, 1.75), (1.05, 1.85)]
        block("machine", [turn @ Vector((x, y, z)) for x, y in arm for z in (-0.15, 0.15)])
        finger = [(0.98, 1.70, 0.20), (1.38, 1.65, 0.20), (1.22, 2.35, 0.14), (0.62, 2.78, 0.06), (0.92, 2.15, 0.14)]
        block("ceramic", [turn @ Vector((x, y, z)) for x, y, w in finger for z in (-w, w)])
    for z in (1.15, 0.0, -1.15):
        add_leg((1.5, 0.05, z), (3.05, 0.95, z * 1.26), (3.75, -1.65, z * 1.48), 0.24)
    # Guide lines
    cage(
        [*((a * x, 0.2, b * z) for x, z in ((1.97, 1.28), (1.28, 1.97)) for a in (-1, 1) for b in (-1, 1))]
        + [(a * 1.35, 0.98, b * 1.35) for a in (-1, 1) for b in (-1, 1)]
    )
    cage(octahedron((0, 1.95, 0), 1.05))
    for z in (1.15, 0.0, -1.15):
        strokes([(3.38, 1.0, z * 1.26), (4.0, -1.5, z * 1.48)], MIRROR)


def add_pipe(points, radius):
    """Run a dark pipe through some points, with a flange at every bend."""
    for a, b in pairwise(points):
        tube("machine", a, b, radius, sides=6)
    for p in points[1:-1]:
        box("black", p, (radius * 2.6,) * 3)


def build_mass_driver():
    """An ore plant on the ground at the rear, with tanks, stacks, and a hopper around the rails that point forward."""
    ground = -2.0
    pad = [(3.5, 1.7), (2.3, 2.9)]
    block("machine", [(a * x, y, b * z) for x, z in pad for a in (-1, 1) for b in (-1, 1) for y in (-2.7, ground)])
    # Breech house between two shells
    box("machine", (0, -0.3, 0), (2.1, 3.4, 1.5))
    shell = [(x, y, z) for x, y in ((1.15, -1.9), (1.15, 0.9), (0.8, 1.6)) for x in (-x, x) for z in (0.55,)]
    block("ceramic", [*shell, *((x, y, 1.15) for y in (-1.7, 0.6) for x in (-0.8, 0.8))], FLIP)
    box("lamp", (1.06, 0.1, 0), (0.06, 1.8, 0.22), MIRROR)
    rock((0, 1.75, 0), 0.55, 0.4)
    # Rails, coil frames, and their scaffold
    box("machine", (0.92, 4.9, 0), (0.30, 7.2, 0.55), MIRROR)
    for y0, y1 in ((1.7, 3.0), (3.5, 4.8), (5.3, 6.6), (7.1, 8.5)):
        rail = [(1.02, y, z) for y in (y0, y1) for z in (-0.42, 0.42)]
        block("ceramic", [*rail, *((1.36, y, z) for y in (y0 + 0.15, y1 - 0.15) for z in (-0.24, 0.24))], MIRROR)
    for y in (3.25, 5.05, 6.85):
        box("machine", (0, y, 0.92), (2.7, 0.34, 0.26), FLIP)
        box("machine", (1.34, y, 0), (0.24, 0.34, 1.9), MIRROR)
        box("lamp", (0, y + 0.18, 0.92), (1.3, 0.03, 0.12), FLIP)
    for y0, y1, w0, w1 in ((ground, 3.25, 2.3, 1.34), (3.25, 5.05, 1.34, 1.34), (5.05, 6.85, 1.34, 1.34)):
        tube("machine", (w0, y0, w0 * 0.70), (w1, y1, 0.92), 0.08, sides=4, copies=QUAD)
    # Storage tanks
    for z, top in ((1.35, 0.9), (0.05, 0.4), (-1.25, 0.9)):
        tube("ceramic", (-2.45, ground + 0.2, z), (-2.45, top, z), 0.58, sides=10)
        tube("ceramic", (-2.45, top, z), (-2.45, top + 0.28, z), 0.58, 0.26, sides=10)
        tube("machine", (-2.45, ground, z), (-2.45, ground + 0.3, z), 0.66, sides=10)
        tube("machine", (-2.45, top - 0.75, z), (-2.45, top - 0.55, z), 0.62, sides=10)
        tube("black", (-2.45, top + 0.2, z), (-2.45, top + 0.42, z), 0.14, sides=6)
    add_pipe([(-2.45, 1.2, 1.35), (-2.45, 1.65, 1.35), (-2.45, 1.65, -1.25), (-2.45, 1.2, -1.25)], 0.09)
    add_pipe([(-2.45, 1.65, 0.05), (-1.6, 1.65, 0.05), (-1.6, 0.4, 0.05), (-1.0, 0.4, 0.05)], 0.09)
    # Exhaust stacks and a gas sphere
    for x, z, top in ((1.75, 2.0, 3.3), (2.55, 1.75, 2.6)):
        tube("machine", (x, ground, z), (x, top, z), 0.30, 0.20)
        tube("ceramic", (x, top - 1.3, z), (x, top - 0.5, z), 0.33, 0.29)
        tube("lamp", (x, top - 0.02, z), (x, top + 0.03, z), 0.13)
    for a, b, r0, r1 in ((-0.62, -0.25, 0.36, 0.62), (-0.25, 0.25, 0.62, 0.62), (0.25, 0.62, 0.62, 0.36)):
        tube("ceramic", (2.65, -0.9 + a, 0.35), (2.65, -0.9 + b, 0.35), r0, r1, sides=8)
    tube("machine", (2.65, ground, 0.35), (2.65, -1.4, 0.35), 0.44, 0.40)
    tube("machine", (2.65, -0.98, 0.35), (2.65, -0.82, 0.35), 0.66)
    add_pipe([(2.65, -0.3, 0.35), (2.65, 0.55, 0.35), (1.0, 0.55, 0.35)], 0.09)
    # Pipe rack from the stacks to the tanks, with a valve house
    for i, z in enumerate((2.5, 2.22, 1.94)):
        add_pipe([(1.75, -1.55, z), (-1.5 - 0.3 * i, -1.55, z), (-1.5 - 0.3 * i, -1.55, 1.2)], 0.10)
    for x in (-0.9, 1.0):
        box("black", (x, -1.72, 2.22), (0.16, 0.56, 1.0))
    box("ceramic", (0.05, -1.35, 2.22), (0.9, 0.7, 0.95))
    box("lamp", (0.05, -0.98, 2.22), (0.5, 0.03, 0.12))
    # Hopper with ore, and the conveyor into the breech
    tube("machine", (2.2, ground, -1.6), (2.2, -0.6, -1.6), 0.45, 0.50, sides=4)
    tube("ceramic", (2.2, -0.7, -1.6), (2.2, 0.15, -1.6), 0.55, 1.15, sides=4)
    tube("black", (2.2, 0.15, -1.6), (2.2, 0.17, -1.6), 1.0, sides=4)
    for x, y, z, r in ((2.0, 0.22, -1.75, 0.40), (2.5, 0.20, -1.4, 0.34), (2.35, 0.18, -1.95, 0.28)):
        rock((x, y, z), r, x * 3)
    belt = [(1.9, -0.9), (1.9, -0.55), (0.7, 0.55), (0.7, 0.9)]
    block("machine", [(x, y, -1.15 + d + (1.9 - x) * 0.4) for x, y in belt for d in (-0.2, 0.2)])
    # Control hut
    box("machine", (0, -1.4, -2.05), (1.5, 1.2, 0.9))
    box("ceramic", (0, -0.72, -2.05), (1.6, 0.18, 1.0))
    box("lamp", (0, -0.62, -2.05), (0.9, 0.03, 0.12))
    # Guide lines
    strokes(
        [
            (a * x, ground + 0.03, b * z)
            for a, b, corner in ((1, 1, pad), (-1, 1, pad[::-1]), (-1, -1, pad), (1, -1, pad[::-1]))
            for x, z in corner
        ],
        closed=True,
    )
    cage([(a * x, y, b * z) for x, y, z in ((1.52, 1.6, 1.10), (1.45, 8.55, 0.62)) for a in (-1, 1) for b in (-1, 1)])
    cage([(x, y, z) for x in (-3.1, -1.85) for y in (-1.8, 1.25) for z in (-1.9, 2.0)])
    cage([(x, y, z) for x in (2.0, 3.35) for y in (-1.6, -0.2) for z in (-0.35, 1.05)])
    strokes([(x, 0.2, z) for x, z in ((1.35, -0.75), (3.05, -0.75), (3.05, -2.45), (1.35, -2.45))], closed=True)


def build_tank():
    """A small walker with its feet at the origin's height: two tall shells, one eye, and a cannon on its back."""
    block(
        "machine",
        [(x, y, z) for z, a, b in ((0.34, 0.26, 0.32), (0.62, 0.40, 0.48)) for x in (-a, a) for y in (-b, b)],
    )
    shell = [
        *((0.05, 0.60, 0.56), (0.30, 0.56, 0.56), (0.56, 0.26, 0.56), (0.56, -0.30, 0.56), (0.32, -0.60, 0.56)),
        *((0.05, -0.60, 0.56), (0.05, 0.26, 1.00), (0.24, 0.22, 0.97), (0.26, -0.34, 0.97), (0.05, -0.38, 1.00)),
    ]
    block("ceramic", shell, MIRROR)
    box("black", (0, 0.46, 0.52), (0.40, 0.18, 0.17))
    box("lamp", (0, 0.55, 0.52), (0.22, 0.04, 0.08))
    # Cannon in the seam between the shells
    box("machine", (0, -0.02, 1.02), (0.24, 0.50, 0.20))
    tube("machine", (0, 0.15, 1.02), (0, 0.72, 1.10), 0.085, sides=6)
    tube("black", (0, 0.70, 1.10), (0, 1.22, 1.17), 0.055, sides=6)
    tube("lamp", (0, 1.20, 1.168), (0, 1.235, 1.172), 0.038, sides=6)
    for y in (1, -1):
        add_leg((0.34, y * 0.34, 0.50), (0.66, y * 0.70, 0.74), (0.80, y * 0.92, 0.0), 0.075)
    # Guide lines
    hexagon = [(-0.34, 0.66), (0.34, 0.66), (0.64, 0.0), (0.34, -0.66), (-0.34, -0.66), (-0.64, 0.0)]
    cage([*((x, y, 0.55) for x, y in hexagon), (0, 0, 1.24)])
    for y in (1, -1):
        strokes([(0.75, y * 0.78, 0.80), (0.89, y * 1.0, 0.0)], MIRROR)


def build_laser_cannon():
    """A cannon that fires to all sides: a lit emitter inside four ceramic petals on a dark pedestal."""
    tube("machine", (0, 0, -2.8), (0, 0, -0.7), 3.3, 2.9)
    tube("black", (0, 0, -0.7), (0, 0, 0.4), 2.2)
    petal = [
        *((3.75, -0.95, -2.8), (3.75, 0.95, -2.8), (2.6, -1.25, -2.8), (2.6, 1.25, -2.8)),
        *((3.45, -1.15, -0.6), (3.45, 1.15, -0.6), (2.35, -1.05, -0.4), (2.35, 1.05, -0.4)),
        *((2.75, -0.55, 0.95), (2.75, 0.55, 0.95), (2.45, -0.5, 0.95), (2.45, 0.5, 0.95)),
    ]
    block("ceramic", petal, around_up(4, 45))
    tube("lamp", (0, 0, 0.3), (0, 0, 1.75), 1.75, 1.45)
    for turn in around_up(4):
        block(
            "machine",
            [
                turn @ Vector((x, y, z))
                for z, r in ((0.2, 2.05), (1.9, 1.65))
                for x in (r - 0.5, r)
                for y in (-0.2, 0.2)
            ],
        )
    tube("machine", (0, 0, 1.75), (0, 0, 2.05), 1.75, 1.55)
    tube("ceramic", (0, 0, 2.05), (0, 0, 2.45), 1.45, 0.75)
    # Guide lines
    ring = [(math.cos(math.tau * i / 8), math.sin(math.tau * i / 8)) for i in range(8)]
    cage([(x * r, y * r, z) for x, y in ring[1::2] for r, z in ((4.1, -2.7), (3.2, 1.0))])
    strokes([(x * 2.1, y * 2.1, 2.1) for x, y in ring], closed=True)


# Bottom, top, and widths there of the shells beside the three rows of panels
TOWER_TIERS = ((14.4, 21.9, 11.4, 10.5), (22.5, 29.9, 10.4, 9.6), (30.5, 37.9, 9.5, 8.8))


def build_moon_tower():
    """The laser tower without its removable parts: an open frame around the lit pillar, in shells at three sides."""
    pad = [(13.6, 5.0), (8.2, 9.6), (13.6, -11.2)]
    block("machine", [(a * x, y, z) for x, y in pad for a in (-1, 1) for z in (-2.0, 1.6)])
    # Pillar with its lit rings
    tube("machine", (0, 2.6, 1.6), (0, 2.6, 14.0), 2.9)
    tube("machine", (0, 2.6, 14.0), (0, 2.6, 38.4), 1.1)  # The weak points stand in front of this part
    for z in (4.4, 7.8, 11.2):
        tube("lamp", (0, 2.6, z - 0.7), (0, 2.6, z + 0.7), 3.15)
    # Frame: back wall, corner posts, and decks
    box("machine", (0, -5.6, 20.0), (14.6, 2.4, 36.8))
    for y in (-5.4, 6.2):
        box("machine", (7.7, y, 20.0), (1.3, 1.5, 36.8), MIRROR)
    for z in (14.0, 22.2, 30.2, 38.2):
        box("machine", (0, 1.0, z), (15.6, 12.4, 0.8))
    tube("machine", (7.7, 6.2, 1.8), (7.7, -4.6, 13.6), 0.42, sides=4, copies=MIRROR)
    tube("machine", (7.7, -4.6, 1.8), (7.7, 6.2, 13.6), 0.42, sides=4, copies=MIRROR)
    # Shells at the sides and at the back
    for low, high, wide, narrow in TOWER_TIERS:
        side = [
            *((7.9, y, z) for y in (-7.0, 7.3) for z in (low, high)),
            *((x, y, z) for x, z in ((wide, low + 0.8), (narrow, high - 1.1)) for y in (-5.0, 4.6)),
        ]
        block("ceramic", side, MIRROR)
        back = [
            *((x, -6.7, z) for x in (0.3, 7.4) for z in (low, high)),
            *((x, -8.0, z) for x in (0.3, 6.3) for z in (low + 1.1, high - 1.1)),
        ]
        block("ceramic", back, MIRROR)
    # Buttresses at the feet of the back and of the front posts
    block(
        "ceramic",
        [(x, y, z) for z, x1, y0 in ((1.6, 13.0, -10.6), (13.6, 10.4, -7.4)) for x in (7.0, x1) for y in (y0, -2.6)],
        MIRROR,
    )
    block(
        "ceramic",
        [(x, y, z) for z, x1, y1 in ((1.6, 8.3, 7.3), (6.0, 8.2, 7.1)) for x in (6.8, x1) for y in (4.8, y1)],
        MIRROR,
    )
    # Crown: four corner shells that flare around the socket of the cannon
    box("machine", (0, 0, 40.6), (15.6, 13.6, 4.2))
    corner = [
        *((x, y, 38.9) for x, y in ((1.2, 7.4), (8.3, 7.4), (8.3, 1.0), (1.2, 1.0))),
        *((x, y, 41.6) for x, y in ((1.2, 9.0), (8.2, 9.0), (10.0, 7.2), (10.0, 1.0))),
        *((x, y, 43.4) for x, y in ((3.6, 8.2), (7.8, 8.2), (9.2, 6.8), (9.2, 3.2))),
    ]
    block("ceramic", corner, tuple(a @ b for a in MIRROR for b in (Matrix(), Matrix.Scale(-1, 4, (0, 1, 0)))))
    tube("black", (0, 0, 42.6), (0, 0, 43.5), 4.4)
    # Guide lines
    cage([(a * x, y, z) for x, z in ((11.8, 14.0), (9.3, 38.4)) for a in (-1, 1) for y in (-8.4, 8.9)])
    cage([(x * r, y * r, z) for z, r in ((38.8, 0.9), (43.6, 1.06)) for x in (-9.8, 9.8) for y in (-8.8, 8.8)])
    strokes([(11.8, 8.9, 14.0), (13.6, 5.0, 1.8), (13.6, -11.2, 1.8), (11.8, -8.4, 14.0)], MIRROR)


def build_tower_panel():
    """One armor plate of the tower: a ceramic slab on a dark backing."""
    box("machine", (0, -0.2, 0), (7.9, 0.7, 7.0))
    slab = [(4.05, 0.10, 3.6), (2.9, 1.10, 2.3)]
    block("ceramic", [(a * x, y, b * z) for x, y, z in slab for a in (-1, 1) for b in (-1, 1)])
    # Guide lines
    strokes([(4.0, 0.95, 3.55), (-4.0, 0.95, 3.55), (-4.0, 0.95, -3.55), (4.0, 0.95, -3.55)], closed=True)


def build_tower_pillar():
    """The open part of the pillar, the weak point of the tower."""
    tube("lamp", (0, 0, -2.5), (0, 0, 2.5), 1.65)
    for z in (-2.3, 0, 2.3):
        tube("machine", (0, 0, z - 0.35), (0, 0, z + 0.35), 2.05)
    for turn in around_up(4):
        block("machine", [turn @ Vector((x, y, z)) for x in (1.3, 1.95) for y in (-0.16, 0.16) for z in (-2.5, 2.5)])
    # Guide lines
    cage([(x, y, z) for x in (-1.8, 1.8) for y in (-1.8, 1.8) for z in (-2.7, 2.7)])


def place(build, position, scale=1.0):
    """Add another model at some position, for previews only."""
    known, first = set(COLLECTION.objects), len(LINES)
    build()
    move = Matrix.Translation(position) @ Matrix.Scale(scale, 4)
    for obj in set(COLLECTION.objects) - known:
        obj.matrix_world = move
    LINES[first:] = [(move @ a, move @ b) for a, b in LINES[first:]]


def build_tower_assembled():
    """The tower as the boss fight starts, but with one panel gone."""
    build_moon_tower()
    for z in (18.2, 26.2, 34.2):
        for x in (-4.2, 4.2):
            if (x, z) == (4.2, 26.2):
                place(build_tower_pillar, (x * 0.48, 3.6, z))
            else:
                place(build_tower_panel, (x, 7.7, z))
    place(build_laser_cannon, (0, 0, 44.8), 1.08)
    for x, y, z in ((0, 22, 8.3), (-9.6, 8.4, 1.8), (9.6, 8.4, 1.8), (9.6, 8.4, 14.8), (-9.6, 8.4, 14.8)):
        place(build_generator, (x, y, z), 1.29)


def build_refinery():
    """An ore refinery without armor: thin tanks on legs, a ribbed sheet metal shed, and a stack held by a frame."""
    pad = [(2.25, 1.15), (1.70, 1.70)]
    block("machine", [(a * x, b * y, z) for x, y in pad for a in (-1, 1) for b in (-1, 1) for z in (-0.7, 0.12)])
    # Tanks on legs
    for y in (-0.74, 0.74):
        for dx, dy in ((-0.36, -0.36), (0.36, -0.36), (-0.36, 0.36), (0.36, 0.36)):
            tube("machine", (1.15 + dx * 1.2, y + dy * 1.2, 0.1), (1.15 + dx, y + dy, 0.8), 0.05, sides=4)
        tube("tarnish", (1.15, y, 0.42), (1.15, y, 0.72), 0.20, 0.56, sides=10)
        tube("steel", (1.15, y, 0.72), (1.15, y, 1.95), 0.56, sides=10)
        tube("steel", (1.15, y, 1.95), (1.15, y, 2.14), 0.56, 0.18, sides=10)
        tube("tarnish", (1.15, y, 1.28), (1.15, y, 1.40), 0.585, sides=10)
        tube("black", (1.15, y, 2.1), (1.15, y, 2.3), 0.10, sides=6)
    add_pipe([(1.15, -0.74, 2.25), (1.15, -0.74, 2.55), (1.15, 0.74, 2.55), (1.15, 0.74, 2.25)], 0.06)
    add_pipe([(1.15, 0.0, 2.55), (-0.35, 0.0, 2.55), (-0.35, 0.0, 1.4)], 0.06)
    # Barrel-roofed shed of thin sheet metal over ribs
    arch = [(math.cos(math.pi * i / 6), math.sin(math.pi * i / 6)) for i in range(7)]
    block("steel", [(x, y * 1.02, 0.1 + z * 1.40) for x in (-1.62, -0.08) for y, z in arch])
    for x in (-1.62, -1.11, -0.59, -0.08):
        block("tarnish", [(x + d, y * 1.08, 0.1 + z * 1.46) for d in (-0.05, 0.05) for y, z in arch])
    box("black", (-0.06, 0, 0.50), (0.08, 0.70, 0.75))
    box("lamp", (-0.04, 0, 1.02), (0.06, 0.60, 0.09))
    box("lamp", (-1.66, 0, 0.75), (0.06, 0.60, 0.09))
    tube("tarnish", (-1.35, 0, 1.4), (-1.35, 0, 1.78), 0.13, sides=6)
    # Stack
    tube("tarnish", (-1.85, -1.15, 0.1), (-1.85, -1.15, 3.0), 0.13, 0.11)
    for dx, dy in ((0.36, 0), (-0.2, 0.36), (-0.2, -0.3)):
        tube("machine", (-1.85 + dx, -1.15 + dy, 0.1), (-1.85, -1.15, 2.1), 0.03, sides=4)
    tube("lamp", (-1.85, -1.15, 2.98), (-1.85, -1.15, 3.03), 0.08)
    # Guide lines
    cage([(x, y, z) for x in (0.45, 1.85) for y in (-1.42, 1.42) for z in (0.15, 2.45)])
    cage([(x, y, z) for x in (-1.78, 0.08) for y, z in ((-1.2, 0.15), (1.2, 0.15), (-0.75, 1.65), (0.75, 1.65))])


def build_collector():
    """A power relay without armor: a bare finned generator and thin collector panels on struts."""
    tube("machine", (0, 0, -0.7), (0, 0, 0.12), 2.0)
    tube("tarnish", (0, 0, 0.1), (0, 0, 0.42), 0.80, 0.70)
    tube("steel", (0, 0, 0.4), (0, 0, 1.45), 0.50)
    for z in (0.58, 0.78, 0.98, 1.18):
        tube("tarnish", (0, 0, z), (0, 0, z + 0.06), 0.72)
    tube("lamp", (0, 0, 1.36), (0, 0, 1.44), 0.52)
    tube("steel", (0, 0, 1.45), (0, 0, 1.68), 0.50, 0.24)
    for sign in (-1, 1):
        root, top = Vector((sign * 0.95, 0, 1.30)), Vector((sign * 2.65, 0, 2.05))
        along = (top - root).normalized()
        up = Vector((-along.z * sign, 0, abs(along.x)))
        for y in (-0.62, 0.62):
            for near, far in ((0.0, 0.90), (0.96, 1.86)):
                plate = [root + along * d + Vector((0, y + w, 0)) for d in (near, far) for w in (-0.59, 0.59)]
                block("steel", [q + up * h for q in plate for h in (0.0, 0.03)])
                middle = sum(plate, Vector()) / 4
                block("black", [middle + (q - middle) * 0.92 + up * h for q in plate for h in (0.02, 0.045)])
            for foot_x, d in ((1.05, 0.25), (1.65, 1.5)):
                tube("tarnish", (sign * foot_x, y, 0.1), root + along * d + Vector((0, y, 0)), 0.045, sides=4)
            tube("tarnish", (sign * 1.65, y, 0.1), root + along * 0.25 + Vector((0, y, 0)), 0.03, sides=4)
        tube(
            "tarnish",
            root + along * 1.5 + Vector((0, -1.1, -0.05)),
            root + along * 1.5 + Vector((0, 1.1, -0.05)),
            0.05,
            sides=4,
        )
        add_pipe([(sign * 0.5, 0, 0.3), (sign * 1.2, 0, 0.3), (sign * 1.2, 0, 1.38)], 0.05)
    tube("steel", (0, 0, 1.65), (0, 0, 2.75), 0.05, 0.035, sides=6)
    box("steel", (0, 0, 2.35), (0.05, 0.8, 0.05))
    box("steel", (0, 0, 2.55), (0.05, 0.5, 0.05))
    tube("lamp", (0, 0, 2.73), (0, 0, 2.82), 0.06, sides=6)
    # Guide lines
    hexagon = [(math.cos(math.tau * i / 6), math.sin(math.tau * i / 6)) for i in range(6)]
    cage([*((0.95 * x, 0.95 * y, 0.15) for x, y in hexagon), (0, 0, 2.2)])
    strokes([(0.92, -1.28, 1.40), (2.72, -1.28, 2.20), (2.72, 1.28, 2.20), (0.92, 1.28, 1.40)], MIRROR, closed=True)


# Builder, radius that the preview has to show, and color of the guide lines as displayed
ENEMIES = {
    "fighter": (build_fighter, 1.25, (0.95, 0.30, 0.24)),
    "chain": (build_chain, 1.20, (0.28, 0.94, 0.74)),
    "charger": (build_charger, 1.75, (1.0, 0.54, 0.16)),
    "spiral": (build_spiral, 1.90, (0.50, 0.95, 0.35)),
    "beacon": (build_beacon, 2.55, (1.0, 0.72, 0.22)),
    "generator": (build_generator, 1.30, (0.32, 0.85, 0.98)),
    "boss": (build_boss, 2.40, (0.44, 0.50, 0.62)),
    "crab": (build_crab, 0.82, (0.94, 0.56, 0.24)),
    "mining_robot": (build_robot, 3.40, (0.98, 0.78, 0.22)),
    "mass_driver": (build_mass_driver, 5.0, (0.36, 0.56, 1.0)),
    "tank": (build_tank, 1.25, (0.84, 0.88, 0.50)),
    "refinery": (build_refinery, 2.7, (0.72, 0.82, 0.92)),
    "collector": (build_collector, 2.7, (0.72, 0.82, 0.92)),
    "laser_cannon": (build_laser_cannon, 4.0, (1.0, 0.36, 0.30)),
    "moon_tower": (build_moon_tower, 30.0, (0.54, 0.64, 0.82)),
    "tower_panel": (build_tower_panel, 5.0, (0.54, 0.64, 0.82)),
    "tower_pillar": (build_tower_pillar, 3.2, (1.0, 0.68, 0.38)),
    "tower_assembled": (build_tower_assembled, 30.0, (0.54, 0.64, 0.82)),
}
PREVIEW_ONLY = ("tower_assembled",)
CENTERS = {  # Where the previews look
    "beacon": (0, 0, 0.25),
    "crab": (0, 0, 0.2),
    "mass_driver": (0, 2.6, 0),
    "tank": (0, 0, 0.55),
    "refinery": (0, 0, 1.1),
    "collector": (0, 0, 1.0),
    "moon_tower": (0, 0, 23.0),
    "tower_assembled": (0, 0, 22.0),
}


# --- Export for the game ---

# Distance at which surfaces darken each other, where the default is too small for the size of the model
OCCLUSION_REACH = {"laser_cannon": 1.0, "moon_tower": 4.0, "tower_panel": 1.0, "tower_pillar": 1.0}

EXPORTED = ("ceramic", "machine", "black", "rock", "steel", "tarnish", "lamp")


# --- Preview renders ---


def add_guides(lines, radius, color):
    """Overlay the lines of the pilot's display."""
    guides = bpy.data.collections.new("guides")
    paint = make_material("guide", [c**2.2 for c in color], glow=1.2)
    bpy.context.scene.collection.children.link(guides)
    for a, b in lines:
        curve = bpy.data.curves.new("guide", "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = radius * 0.007
        curve.materials.append(paint)
        spline = curve.splines.new("POLY")
        spline.points.add(1)
        for point, corner in zip(spline.points, (a, b), strict=True):
            point.co = (*corner, 1)
        guides.objects.link(bpy.data.objects.new("guide", curve))
    return guides


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def setup_scene():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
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
    scene.render.resolution_x, scene.render.resolution_y = 480, 320
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.028, 0.045, 1)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    lights = []
    for pos, energy, color, size in (
        ((-3, 4, 5), 520, (1, 0.95, 0.88), 2.0),
        ((5, 2, 1), 120, (0.55, 0.70, 1), 4),
        ((1, 3, -5), 70, (0.6, 0.75, 1), 4),
        ((2, -6, 3), 300, (1, 0.95, 0.9), 3),
    ):
        obj = bpy.data.objects.new("l", bpy.data.lights.new("l", "AREA"))
        obj.data.color = color
        scene.collection.objects.link(obj)
        lights.append((obj, Vector(pos), energy, size))
    return scene, cam, lights


VIEWS = {"hero": (-0.62, 0.95, 0.45), "front": (0, 1, 0.10), "side": (-1, 0.02, 0.06), "rear": (0.55, -0.95, 0.45)}

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.addons.get("cycles") or bpy.ops.preferences.addon_enable(module="cycles")
M = make_palette()
SCENE, CAM, LIGHTS = setup_scene()
MODELS = {}
for enemy_name, (build, size, tone) in ENEMIES.items():
    if (ONLY and enemy_name not in ONLY) or (MODE == "export" and enemy_name in PREVIEW_ONLY):
        continue
    COLLECTION = bpy.data.collections.new(enemy_name)
    SCENE.collection.children.link(COLLECTION)
    LINES = []
    build()
    count = sum(len(p.vertices) - 2 for o in COLLECTION.objects for p in o.data.polygons)
    sys.stdout.write(f"MODEL {enemy_name}: {count} triangles, {len(LINES)} lines\n")
    MODELS[enemy_name] = (COLLECTION, size, add_guides(LINES, size, tone), [(a, b, tone) for a, b in LINES])


def render_previews():
    for enemy_name, (_, size, _, _) in MODELS.items():
        for other, (model, _, lines, _) in MODELS.items():
            model.hide_render = other != enemy_name
            lines.hide_render = True
        center = Vector(CENTERS.get(enemy_name, (0, 0, 0)))
        for lamp, place, power, width in LIGHTS:
            lamp.location = center + place * size / 1.8
            lamp.data.energy = power * (size / 1.8) ** 2
            lamp.data.size = width * size / 1.8
            aim(lamp, center)
        CAM.data.lens = 60
        CAM.data.clip_end = size * 12
        for view, direction in VIEWS.items():
            CAM.location = center + Vector(direction).normalized() * size * 5.0
            aim(CAM, center)
            SCENE.render.filepath = str(OUT / f"{enemy_name}_{view}.png")
            bpy.ops.render.render(write_still=True)
            if view == "hero":
                MODELS[enemy_name][2].hide_render = False
                SCENE.render.filepath = str(OUT / f"{enemy_name}_guide.png")
                bpy.ops.render.render(write_still=True)
                MODELS[enemy_name][2].hide_render = True


if MODE == "export":
    for enemy_name, (model, _, _, lines) in MODELS.items():
        export_model(
            OUT / f"{enemy_name}.model",
            model,
            [M[n] for n in EXPORTED],
            axes=toward_plus_z,
            lines=lines,
            reach=OCCLUSION_REACH.get(enemy_name, AO_DISTANCE),
        )
else:
    render_previews()
