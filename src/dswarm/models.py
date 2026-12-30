# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Loader of the solid models that assets/ship and assets/enemy export from Blender.

A .model file is the magic line followed by zlib-compressed data: the length of a JSON header, the header with the
palette and the parts, and the arrays of positions, normals, palette slots, openness, and triangle indices. Enemies also
have guide lines: arrays of their end points and colors.
Ships face -Z and enemies +Z, both with +Y up. Openness tells how little the nearby surfaces block the light at a vertex.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import zlib
from array import array
from dataclasses import dataclass, replace
from importlib.resources import files
from typing import TYPE_CHECKING

from pyglet.math import Vec3

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dswarm.geometry import FieldTower

MODEL_MAGIC = b"DSWARM1\n"
NORMAL_SCALE = 32767.0
DISPLAY_GAMMA = 2.2


@dataclass(frozen=True, slots=True)
class Material:
    """Surface properties of a palette entry. The color is linear, not display-encoded."""

    name: str
    color: tuple[float, float, float]
    metallic: float
    roughness: float
    glow: float

    @property
    def display_color(self) -> tuple[float, float, float, float]:
        r, g, b = (c ** (1.0 / DISPLAY_GAMMA) for c in self.color)
        return (r, g, b, 1.0)


@dataclass(frozen=True, slots=True)
class SolidModel:
    """CPU-side indexed triangle mesh whose vertices carry a material."""

    positions: tuple[float, ...]
    normals: tuple[float, ...]
    slots: tuple[int, ...]
    openness: tuple[float, ...]
    indices: tuple[int, ...]
    palette: tuple[Material, ...]
    parts: dict[str, tuple[int, int]]  # First index and number of indices
    line_positions: tuple[float, ...] = ()
    line_colors: tuple[float, ...] = ()  # RGB of every end point, display-encoded

    @property
    def vertex_count(self) -> int:
        return len(self.slots)

    def vertex_colors(self) -> list[float]:
        """Return the linear RGB color of every vertex."""
        return [c for slot in self.slots for c in self.palette[slot].color]

    def vertex_surfaces(self) -> list[float]:
        """Return metallic, roughness, glow, and openness of every vertex."""
        return [
            value
            for slot, light in zip(self.slots, self.openness, strict=True)
            for value in (self.palette[slot].metallic, self.palette[slot].roughness, self.palette[slot].glow, light)
        ]


def _read_array(typecode: str, data: bytes, offset: int, count: int) -> tuple[array[int] | array[float], int]:
    values: array[int] | array[float] = array(typecode)
    end = offset + count * values.itemsize
    values.frombytes(data[offset:end])
    if sys.byteorder == "big":
        values.byteswap()
    return values, end


def parse_model(content: bytes) -> SolidModel:
    """Decode the content of a .model file."""
    if not content.startswith(MODEL_MAGIC):
        message = "not a dswarm model file"
        raise ValueError(message)
    data = zlib.decompress(content[len(MODEL_MAGIC) :])
    (header_size,) = struct.unpack_from("<I", data)
    offset = 4 + header_size
    header = json.loads(data[4:offset])
    vertices, indices = header["vertices"], header["indices"]
    positions, offset = _read_array("f", data, offset, vertices * 3)
    normals, offset = _read_array("h", data, offset, vertices * 3)
    slots, offset = _read_array("B", data, offset, vertices)
    openness, offset = _read_array("B", data, offset, vertices)
    triangles, offset = _read_array("H", data, offset, indices)
    lines = header.get("lines", 0)
    line_positions, offset = _read_array("f", data, offset, lines * 6)
    line_colors, offset = _read_array("B", data, offset, lines * 3)
    return SolidModel(
        positions=tuple(positions),
        normals=tuple(n / NORMAL_SCALE for n in normals),
        slots=tuple(int(slot) for slot in slots),
        openness=tuple(light / 255.0 for light in openness),
        indices=tuple(int(i) for i in triangles),
        palette=tuple(
            Material(m["name"], (m["color"][0], m["color"][1], m["color"][2]), m["metallic"], m["roughness"], m["glow"])
            for m in header["palette"]
        ),
        parts={part["name"]: (part["first"], part["count"]) for part in header["parts"]},
        line_positions=tuple(line_positions),
        line_colors=tuple(c / 255.0 for i in range(0, lines * 3, 3) for c in (*line_colors[i : i + 3],) * 2),
    )


def load_model(name: str) -> SolidModel:
    """Load a model that is shipped with the game."""
    if name in ("infantry", "infantry_wreck"):
        return build_infantry(load_model("repair_bot"), wreck=name == "infantry_wreck")
    return parse_model((files("dswarm") / "assets" / f"{name}.model").read_bytes())


def build_pillar_rows(
    pillar: SolidModel, pillars: Sequence[tuple[float, float, float]], root_radius: float
) -> SolidModel:
    """Join copies of a pillar into one model, given (axial offset, angle, tip radius) of each in the ship's hull frame.

    The outer half of a copy moves along its axis, which stretches or shortens the shaft but not its fittings.
    """
    length = max(pillar.positions[1::3])
    positions: list[float] = []
    normals: list[float] = []
    lines: list[float] = []
    for s_local, angle, tip_radius in pillars:
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        shift = tip_radius - root_radius - length
        for source, target in ((pillar.positions, positions), (pillar.line_positions, lines)):
            for i in range(0, len(source), 3):
                x, y, z = source[i : i + 3]
                r = root_radius + y + (shift if y > length * 0.5 else 0.0)
                target.extend((r * cos_a + x * sin_a, r * sin_a - x * cos_a, z - s_local))
        for i in range(0, len(pillar.normals), 3):
            x, y, z = pillar.normals[i : i + 3]
            normals.extend((y * cos_a + x * sin_a, y * sin_a - x * cos_a, z))
    count = len(pillars)
    indices = tuple(i + k * pillar.vertex_count for k in range(count) for i in pillar.indices)
    return SolidModel(
        positions=tuple(positions),
        normals=tuple(normals),
        slots=pillar.slots * count,
        openness=pillar.openness * count,
        indices=indices,
        palette=pillar.palette,
        parts={"hull": (0, len(indices))},
        line_positions=tuple(lines),
        line_colors=pillar.line_colors * count,
    )


def build_model_voxels(model: SolidModel, size: float) -> list[tuple[Vec3, tuple[float, float, float, float]]]:
    """Return (center, display color) of the voxels covering a model, colored by the material that fills most of each."""
    areas: dict[tuple[int, int, int], dict[int, float]] = {}
    for tri in range(0, len(model.indices), 3):
        corners = model.indices[tri : tri + 3]
        a, b, c = (Vec3(*model.positions[i * 3 : i * 3 + 3]) for i in corners)
        ab, ac = b - a, c - a
        steps = math.ceil(max(ab.length(), ac.length(), (c - b).length()) / (size * 0.5))
        weight = ab.cross(ac).length() / ((steps + 1) * (steps + 2))
        slot = model.slots[corners[0]]
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                p = a + ab * (i / steps) + ac * (j / steps)
                filled = areas.setdefault((round(p.x / size), round(p.y / size), round(p.z / size)), {})
                filled[slot] = filled.get(slot, 0.0) + weight
    return [
        (Vec3(x * size, y * size, z * size), model.palette[max(filled, key=lambda s: filled[s])].display_color)
        for (x, y, z), filled in areas.items()
    ]


def pick_triangles(model: SolidModel, indices: list[int]) -> SolidModel:
    """Pack a subset of triangles from a model without copying unrelated vertices."""
    used = sorted(set(indices))
    place = {old: new for new, old in enumerate(used)}
    return replace(
        model,
        positions=tuple(c for i in used for c in model.positions[i * 3 : i * 3 + 3]),
        normals=tuple(c for i in used for c in model.normals[i * 3 : i * 3 + 3]),
        slots=tuple(model.slots[i] for i in used),
        openness=tuple(model.openness[i] for i in used),
        indices=tuple(place[i] for i in indices),
        parts={"hull": (0, len(indices))},
    )


class BlockModel:
    """Batch oriented panels into a single indexed solid, including the exposed ends."""

    def __init__(self, palette: tuple[Material, ...]) -> None:
        self.palette = palette
        self.slots = {m.name: i for i, m in enumerate(palette)}
        self.positions: list[float] = []
        self.normals: list[float] = []
        self.materials: list[int] = []
        self.indices: list[int] = []

    def triangle(self, material: str, a: Vec3, b: Vec3, c: Vec3) -> None:
        """Add a flat-shaded face for an irregular surface."""
        normal = (b - a).cross(c - a).normalize()
        for point in (a, b, c):
            self.indices.append(len(self.materials))
            self.positions.extend(point)
            self.normals.extend(normal)
            self.materials.append(self.slots[material])

    def box(
        self, material: str, center: tuple[float, float, float], size: tuple[float, float, float], roll: float = 0.0
    ) -> None:
        """Place a box tilted about its local Z axis."""
        c, s = math.cos(roll), math.sin(roll)
        axes = (Vec3(c, s, 0), Vec3(-s, c, 0), Vec3(0, 0, 1))
        half = [axis * (length / 2) for axis, length in zip(axes, size, strict=True)]
        for i, axis in enumerate(axes):
            for sign in (-1, 1):
                face = Vec3(*center) + half[i] * sign
                u, v = half[i - 2] * sign, half[i - 1]
                first = len(self.materials)
                for point in (face - u - v, face + u - v, face + u + v, face - u + v):
                    self.positions.extend(point)
                    self.normals.extend(axis * sign)
                    self.materials.append(self.slots[material])
                self.indices.extend(first + j for j in (0, 1, 2, 0, 2, 3))

    def build(self) -> SolidModel:
        return SolidModel(
            tuple(self.positions),
            tuple(self.normals),
            tuple(self.materials),
            (1.0,) * len(self.materials),
            tuple(self.indices),
            self.palette,
            {"hull": (0, len(self.indices))},
        )


def build_tower_field_model(towers: Sequence[FieldTower], detailed: SolidModel, foot: float) -> SolidModel:
    """Join plain boxes into one model, in the colors of the detailed tower, which is too small to see from high above.

    Two upright guide lines on each keep them as visible from afar as the detailed ones.
    """
    material = next(m for m in detailed.palette if m.name == "black")
    body = BlockModel((material,))
    lines: list[float] = []
    for tower in towers:
        width = tower.half_width * 2.0
        center = (tower.x, (tower.top + foot) / 2.0, tower.z)
        body.box(material.name, center, (width, tower.top - foot, width))
        for side in (-tower.half_width, tower.half_width):
            x, z = tower.x + side, tower.z + tower.half_width
            lines.extend((x, foot, z, x, tower.top, z))
    colors = detailed.line_colors[:3] * (len(lines) // 3)
    return replace(body.build(), line_positions=tuple(lines), line_colors=colors)


def build_infantry(worker: SolidModel, *, wreck: bool) -> SolidModel:
    """Keep the repair robot's steel chassis, bands and visor. Replace its tool arms and wheelbase."""
    body = BlockModel(worker.palette)
    box = body.box
    box("steel", (0, 1.53, 0), (1.2, 0.86, 0.72))
    for x in (-0.4, 0.4):
        box("tarnish", (x, 1.53, 0), (0.16, 0.92, 0.79))
    box("machine", (0, 1.02, 0), (0.88, 0.28, 0.58))
    box("black", (0, 2, 0), (0.4, 0.24, 0.4))
    box("steel", (0, 2.27, 0.08), (0.65, 0.46, 0.55))
    box("black", (0, 2.26, 0.36), (0.6, 0.24, 0.07))
    box("lamp", (0, 2.26, 0.41), (0.48, 0.12, 0.06))
    for side in (-1, 1):
        x = side * 0.52
        z = side * 0.16
        box("machine", (x * 0.78, 0.76, z), (0.32, 0.58, 0.34), side * 0.42)
        box("tarnish", (x, 0.39, z), (0.4, 0.54, 0.42))
        box("steel", (x, 0.59, z + 0.21), (0.35, 0.3, 0.15))
        box("machine", (x, 0.1, z + 0.09), (0.5, 0.2, 0.72))
        box("machine", (side * 0.8, 1.55, 0), (0.34, 0.75, 0.43), side * 0.2)
        box("steel", (side * 0.77, 1.87, 0), (0.5, 0.45, 0.72), side * -0.24)
        box("tarnish", (side * 0.67, 1.28, 0.45), (0.4, 0.42, 0.95))
    box("machine", (0, 1.5, 0.77), (1.15, 0.52, 0.55))
    box("black", (0, 1.5, 1.23), (0.4, 0.4, 0.55))
    box("lamp", (0, 1.5, 1.51), (0.24, 0.24, 0.03))
    if wreck:
        # Each box comes off as a separate part (six faces of two triangles).
        stride = 6 * 2 * 3
        parts = {str(i): (i, stride) for i in range(0, len(body.indices), stride)}
        return replace(body.build(), parts=parts)
    return replace(
        body.build(),
        line_positions=tuple(
            value * scale
            for value, scale in zip(
                worker.line_positions, (1.45, 2.0, 1.1) * (len(worker.line_positions) // 3), strict=True
            )
        ),
        line_colors=worker.line_colors,
    )
