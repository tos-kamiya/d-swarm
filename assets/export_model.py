# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001, PLR2004  (Shared by Blender scripts, not a package)
"""Export a Blender collection as a .model file of the game.

dswarm.models reads the exported files and describes their format.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import zlib
from array import array

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

AO_RAYS = 32
# Distance between the points at which large triangles are checked for being seen, and the most steps along an edge
GRID_SPACING, MAX_GRID_STEPS = 1.0, 24
AO_DISTANCE = (
    0.45  # Surfaces further away than this do not darken a spot, unless a model is exported with another reach
)
SMOOTH_MATERIALS = frozenset({"rock"})
SMOOTH_CREASE_COS = 0.35  # Faces meeting at a steeper angle (e.g. broken rock cuts) stay flat


def toward_minus_z(v):
    """Turn +Y forward and +Z up into the -Z forward and +Y up of the ships."""
    return (v.x, v.z, -v.y)


def toward_plus_z(v):
    """Turn +Y forward and +Z up into the +Z forward and +Y up of the enemies."""
    return (-v.x, v.z, v.y)


def collect_triangles(collection, part_of):
    """Return (part, material, corners, face_normal, corner_normals) of all triangles, with modifiers and placement applied."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    triangles = []
    for obj in collection.objects:
        mesh = obj.evaluated_get(depsgraph).to_mesh()
        place = obj.matrix_world
        turn = place.to_3x3().inverted().transposed()
        mesh.calc_loop_triangles()
        face_lists = {}
        for tri in mesh.loop_triangles:
            if tri.area > 1e-9 and mesh.materials[tri.material_index].name in SMOOTH_MATERIALS:
                entry = ((turn @ tri.normal).normalized(), tri.area)
                for v in tri.vertices:
                    face_lists.setdefault(v, []).append(entry)
        for tri in mesh.loop_triangles:
            if tri.area > 1e-9:
                corners = [place @ mesh.vertices[v].co for v in tri.vertices]
                part = part_of(obj.name, sum(c.x for c in corners))
                material = mesh.materials[tri.material_index].name
                face_normal = (turn @ tri.normal).normalized()
                if material in SMOOTH_MATERIALS:
                    corner_normals = []
                    for v in tri.vertices:
                        total = Vector()
                        for other_normal, area in face_lists.get(v, ()):
                            if other_normal.dot(face_normal) > SMOOTH_CREASE_COS:
                                total += other_normal * area
                        corner_normals.append(total.normalized() if total.length > 1e-9 else face_normal)
                else:
                    corner_normals = [face_normal, face_normal, face_normal]
                triangles.append((part, material, corners, face_normal, corner_normals))
    return triangles


def bake_openness(tree, point, normal, reach):
    """Return (share of the sky not blocked nearby, whether any ray leaves the model)."""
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
        elif hit[3] < reach:
            blocked += 1 - hit[3] / reach
    return 1 - blocked / AO_RAYS, escaped


def is_seen_inside(tree, corners, normal, reach):
    """Return whether any ray leaves the model from the center of a triangle or, if it is large, from a grid on it.

    A wall behind an opening may show only its middle, while its corners and its center are covered.
    """
    a, b, c = corners
    if bake_openness(tree, (a + b + c) / 3, normal, reach)[1]:
        return True
    longest = max((b - a).length, (c - b).length, (a - c).length)
    steps = min(MAX_GRID_STEPS, math.ceil(longest / GRID_SPACING))
    return any(
        bake_openness(tree, a + (b - a) * (i / steps) + (c - a) * (j / steps), normal, reach)[1]
        for i in range(1, steps)
        for j in range(1, steps - i)
    )


def export_model(
    path,
    collection,
    palette,
    *,
    part_of=lambda _name, _x: "hull",
    axes=toward_minus_z,
    lines=(),
    reach=AO_DISTANCE,
    is_room=False,
    keep=(),
):
    """Write a collection as indexed triangles that are grouped by part, and optionally its guide lines.

    lines holds the start, the end, and the color of each guide line. Surfaces within reach darken each other.
    Hidden triangles are left out, except for a room, whose corners would count as hidden too, and for the parts
    whose names start with one of keep, such as a box that opens in the game.
    """
    triangles = collect_triangles(collection, part_of)
    tree = BVHTree.FromPolygons(
        [c for t in triangles for c in t[2]], [(i * 3, i * 3 + 1, i * 3 + 2) for i in range(len(triangles))]
    )
    slots = [material.name for material in palette]
    baked = {}
    parts = {}
    for part, material, corners, normal, corner_normals in triangles:
        center = sum(corners, Vector()) / 3
        openness, visible = [], False
        for corner in corners:
            key = (*(round(c, 3) for c in corner), *(round(c, 2) for c in normal))
            if key not in baked:
                baked[key] = bake_openness(tree, corner.lerp(center, 0.06), normal, reach)
            openness.append(baked[key][0])
            visible = visible or baked[key][1]
        if is_room or part.startswith(tuple(keep)) or visible or is_seen_inside(tree, corners, normal, reach):
            parts.setdefault(part, []).append((slots.index(material), corners, corner_normals, openness))

    positions, normals = array("f"), array("h")
    materials, occlusion, indices = array("B"), array("B"), array("H")
    known = {}
    ranges = []
    for part, faces in sorted(parts.items()):
        first = len(indices)
        for slot, corners, corner_normals, openness in faces:
            for corner, shade_normal, light in zip(corners, corner_normals, openness, strict=True):
                position = tuple(round(c, 5) for c in axes(corner))
                direction = tuple(round(c * 32767) for c in axes(shade_normal))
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

    entries = []
    for material in palette:
        inputs = material.node_tree.nodes["Principled BSDF"].inputs
        entries.append(
            {
                "name": material.name,
                "color": [round(c, 4) for c in inputs["Base Color"].default_value[:3]],
                "metallic": round(inputs["Metallic"].default_value, 3),
                "roughness": round(inputs["Roughness"].default_value, 3),
                "glow": inputs["Emission Strength"].default_value,
            }
        )
    fields = {"vertices": len(known), "indices": len(indices), "palette": entries, "parts": ranges}
    buffers = [positions, normals, materials, occlusion, indices]
    if lines:
        fields["lines"] = len(lines)
        buffers.append(array("f", [round(c, 5) for start, end, _ in lines for p in (start, end) for c in axes(p)]))
        buffers.append(array("B", [round(c * 255) for _, _, color in lines for c in color]))
    header = json.dumps(fields).encode()
    if sys.byteorder == "big":
        for buffer in buffers:
            buffer.byteswap()
    payload = struct.pack("<I", len(header)) + header + b"".join(b.tobytes() for b in buffers)
    path.write_bytes(b"DSWARM1\n" + zlib.compress(payload, 9))
    sys.stdout.write(
        f"EXPORT {path.stem}: {len(indices) // 3} of {len(triangles)} triangles, {len(known)} vertices, "
        f"{len(lines)} lines\n"
    )
