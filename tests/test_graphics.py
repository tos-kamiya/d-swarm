# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

import dswarm
from dswarm.graphics import build_cube_mesh, build_grid_mesh


def test_package_version() -> None:
    assert isinstance(dswarm.__version__, str)
    assert dswarm.__version__


def test_build_cube_mesh() -> None:
    mesh = build_cube_mesh(size=2.0)
    assert mesh.vertex_count == 24
    assert len(mesh.positions) == 24 * 3
    assert len(mesh.normals) == 24 * 3
    assert len(mesh.colors) == 24 * 4
    assert len(mesh.indices) == 36
    assert max(mesh.indices) == 23
    assert min(mesh.indices) == 0

    for i in range(0, len(mesh.normals), 3):
        nx, ny, nz = mesh.normals[i : i + 3]
        assert math.isclose(math.sqrt(nx * nx + ny * ny + nz * nz), 1.0)


def test_build_grid_mesh() -> None:
    grid = build_grid_mesh(half_extent=4, step=1.0)
    # 9 lines along Z + 9 lines along X = 18 lines = 36 vertices
    assert grid.vertex_count == 36
    assert len(grid.positions) == 36 * 3
    assert len(grid.colors) == 36 * 4
