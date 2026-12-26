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
