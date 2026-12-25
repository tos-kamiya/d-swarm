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

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

AO_RAYS = 32
AO_DISTANCE = 0.45  # Surfaces further away than this do not darken a spot


def toward_minus_z(v):
    """Turn +Y forward and +Z up into the -Z forward and +Y up of the ships."""
    return (v.x, v.z, -v.y)


def toward_plus_z(v):
    """Turn +Y forward and +Z up into the +Z forward and +Y up of the enemies."""
    return (-v.x, v.z, v.y)


def collect_triangles(collection, part_of):
    """Return (part, material, corners, normal) of all triangles with their modifiers applied."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    triangles = []
    for obj in collection.objects:
        mesh = obj.evaluated_get(depsgraph).to_mesh()
        mesh.calc_loop_triangles()
        for tri in mesh.loop_triangles:
            if tri.area > 1e-9:
                corners = [mesh.vertices[v].co.copy() for v in tri.vertices]
                part = part_of(obj.name, sum(c.x for c in corners))
                triangles.append((part, mesh.materials[tri.material_index].name, corners, tri.normal.copy()))
    return triangles


def bake_openness(tree, point, normal):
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
        elif hit[3] < AO_DISTANCE:
            blocked += 1 - hit[3] / AO_DISTANCE
    return 1 - blocked / AO_RAYS, escaped


def collect_lines(collection, tree, line_color):
    """Return (start, end, color) of the visible edges that line_color gives a color."""
    lines = []
    for obj in collection.objects:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.normal_update()
        for edge in bm.edges:
            a, b = (face.normal for face in edge.link_faces)
            color = line_color(obj.data.materials[0].name, a.dot(b))
            if color is None:
                continue
            start, end = (v.co.copy() for v in edge.verts)
            if any(bake_openness(tree, start.lerp(end, t), (a + b).normalized())[1] for t in (0.1, 0.5, 0.9)):
                lines.append((start, end, color))
        bm.free()
    return lines


def export_model(path, collection, palette, *, part_of=lambda _name, _x: "hull", axes=toward_minus_z, line_color=None):
    """Write a collection as indexed triangles that are grouped by part, and optionally its guide lines.

    line_color takes the material of an edge and the cosine between its faces, and returns a color or None.
    """
    triangles = collect_triangles(collection, part_of)
    tree = BVHTree.FromPolygons(
        [c for t in triangles for c in t[2]], [(i * 3, i * 3 + 1, i * 3 + 2) for i in range(len(triangles))]
    )
    slots = [material.name for material in palette]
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
                position = tuple(round(c, 5) for c in axes(corner))
                direction = tuple(round(c * 32767) for c in axes(normal))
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
    lines = collect_lines(collection, tree, line_color) if line_color else []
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
