# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

from dataclasses import dataclass

from pyglet.graphics.shader import Shader, ShaderProgram

LIT_VERTEX_SHADER = """#version 330 core
in vec3 position;
in vec3 normal;
in vec4 color;

out vec3 v_normal;
out vec4 v_color;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

uniform mat4 model;

void main()
{
    gl_Position = window.projection * window.view * model * vec4(position, 1.0);
    mat3 normal_matrix = transpose(inverse(mat3(model)));
    v_normal = normalize(normal_matrix * normal);
    v_color = color;
}
"""

LIT_FRAGMENT_SHADER = """#version 330 core
in vec3 v_normal;
in vec4 v_color;

out vec4 frag_color;

uniform vec3 light_dir;

void main()
{
    vec3 n = normalize(v_normal);
    vec3 l = normalize(light_dir);
    float diffuse = max(dot(n, l), 0.0);
    float ambient = 0.28;
    float lighting = min(ambient + diffuse * 0.72, 1.0);
    frag_color = vec4(v_color.rgb * lighting, v_color.a);
}
"""

UNLIT_VERTEX_SHADER = """#version 330 core
in vec3 position;
in vec4 color;

out vec4 v_color;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

uniform mat4 model;

void main()
{
    gl_Position = window.projection * window.view * model * vec4(position, 1.0);
    v_color = color;
}
"""

UNLIT_FRAGMENT_SHADER = """#version 330 core
in vec4 v_color;

out vec4 frag_color;

void main()
{
    frag_color = v_color;
}
"""


@dataclass(frozen=True, slots=True)
class IndexedMeshData:
    """CPU-side indexed mesh buffers ready for OpenGL upload."""

    positions: tuple[float, ...]
    normals: tuple[float, ...]
    colors: tuple[float, ...]
    indices: tuple[int, ...]

    @property
    def vertex_count(self) -> int:
        return len(self.positions) // 3


@dataclass(frozen=True, slots=True)
class LineMeshData:
    """CPU-side line mesh buffers for GL_LINES rendering."""

    positions: tuple[float, ...]
    colors: tuple[float, ...]

    @property
    def vertex_count(self) -> int:
        return len(self.positions) // 3


def create_lit_program() -> ShaderProgram:
    """Compile and link the directional-lit 3D shader program."""
    return ShaderProgram(
        Shader(LIT_VERTEX_SHADER, "vertex"),
        Shader(LIT_FRAGMENT_SHADER, "fragment"),
    )


def create_unlit_program() -> ShaderProgram:
    """Compile and link the unlit 3D shader program (for grids/wireframes)."""
    return ShaderProgram(
        Shader(UNLIT_VERTEX_SHADER, "vertex"),
        Shader(UNLIT_FRAGMENT_SHADER, "fragment"),
    )


def build_cube_mesh(size: float = 1.0) -> IndexedMeshData:
    """Build a unit-normal colored cube centered at the origin (CCW outward winding)."""
    h = size * 0.5
    faces: list[
        tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float], tuple[float, float, float, float]]
    ] = [
        # +Z (front)
        (((-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)), (0.0, 0.0, 1.0), (0.25, 0.70, 0.95, 1.0)),
        # -Z (back)
        (((h, -h, -h), (-h, -h, -h), (-h, h, -h), (h, h, -h)), (0.0, 0.0, -1.0), (0.18, 0.52, 0.80, 1.0)),
        # +X (right)
        (((h, -h, h), (h, -h, -h), (h, h, -h), (h, h, h)), (1.0, 0.0, 0.0), (0.95, 0.45, 0.28, 1.0)),
        # -X (left)
        (((-h, -h, -h), (-h, -h, h), (-h, h, h), (-h, h, -h)), (-1.0, 0.0, 0.0), (0.85, 0.35, 0.25, 1.0)),
        # +Y (top)
        (((-h, h, h), (h, h, h), (h, h, -h), (-h, h, -h)), (0.0, 1.0, 0.0), (0.35, 0.85, 0.55, 1.0)),
        # -Y (bottom)
        (((-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h)), (0.0, -1.0, 0.0), (0.25, 0.55, 0.40, 1.0)),
    ]

    positions: list[float] = []
    normals: list[float] = []
    colors: list[float] = []
    indices: list[int] = []

    for face_idx, (verts, normal, color) in enumerate(faces):
        base = face_idx * 4
        for vx, vy, vz in verts:
            positions.extend((vx, vy, vz))
            normals.extend(normal)
            colors.extend(color)
        indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    return IndexedMeshData(
        positions=tuple(positions),
        normals=tuple(normals),
        colors=tuple(colors),
        indices=tuple(indices),
    )


def build_grid_mesh(half_extent: int = 12, step: float = 1.0) -> LineMeshData:
    """Build a ground reference grid on the XZ plane (y = 0)."""
    positions: list[float] = []
    colors: list[float] = []
    max_coord = half_extent * step

    for i in range(-half_extent, half_extent + 1):
        coord = i * step
        if i == 0:
            z_color = (0.25, 0.45, 0.85, 1.0)
            x_color = (0.85, 0.30, 0.30, 1.0)
        else:
            z_color = (0.32, 0.36, 0.42, 1.0)
            x_color = (0.32, 0.36, 0.42, 1.0)

        # Line parallel to Z axis
        positions.extend((coord, 0.0, -max_coord, coord, 0.0, max_coord))
        colors.extend(z_color * 2)

        # Line parallel to X axis
        positions.extend((-max_coord, 0.0, coord, max_coord, 0.0, coord))
        colors.extend(x_color * 2)

    return LineMeshData(positions=tuple(positions), colors=tuple(colors))
