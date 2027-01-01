# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Tests of the ruins around the shaft of the planet stage."""

from __future__ import annotations

import math

from pyglet.math import Vec3

from dswarm.geometry import PlanetSurface
from dswarm.graphics import GROUND_FRAGMENT_SHADER
from dswarm.rail import build_prototype_rail
from dswarm.ruins import HARBOR, PAVEMENTS, RuinMesh, build_ruins, pavement_glsl


def test_ruins_stay_low_and_away_from_the_route() -> None:
    planet = PlanetSurface()
    mesh = build_ruins(planet.surface_y)
    corners = [Vec3(*mesh.positions[i : i + 3]) for i in range(0, len(mesh.positions), 3)]
    assert len(mesh.normals) == len(mesh.positions)
    assert len(mesh.colors) == len(corners) * 4
    assert len(corners) < 2500  # Only a hint of the factory
    route = [f.position for f in build_prototype_rail().sample_frames if f.position.y < 300.0]
    for corner in corners:
        assert min(math.hypot(corner.x - p.x, corner.z - p.z) for p in route) > 80.0
        assert -4.0 < corner.y - planet.surface_y(corner.x, corner.z) < 36.0


def test_faces_of_a_beam_look_outward() -> None:
    for end in (Vec3(0.0, 0.0, 9.0), Vec3(0.0, 9.0, 0.0), Vec3(-5.0, 4.0, 2.0)):
        mesh = RuinMesh()
        mesh.beam(Vec3(0.0, 0.0, 0.0), end, 2.0, 1.0, (0.5, 0.5, 0.5))
        for i in range(0, len(mesh.positions), 9):
            a, b, c = (Vec3(*mesh.positions[i + j : i + j + 3]) for j in (0, 3, 6))
            outward = (a + b + c) * (1.0 / 3.0) - end * 0.5
            assert (b - a).cross(c - a).dot(outward) > 0.0
            assert Vec3(*mesh.normals[i : i + 3]).dot(outward) > 0.0


def test_roads_lead_from_the_shaft_to_the_harbor() -> None:
    planet = PlanetSurface()
    spots = [spot for start, end, _ in PAVEMENTS for spot in (start, end)]
    assert HARBOR in spots
    assert min(math.hypot(x - planet.center_x, z - planet.center_z) for x, z in spots) < 50.0
    assert pavement_glsl() in GROUND_FRAGMENT_SHADER
