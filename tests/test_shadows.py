# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

import pytest
from pyglet.math import Vec3, Vec4

from dswarm.graphics import ROCK_VERTEX_SHADER, SHADOW_VERTEX_SHADER, SOLID_VERTEX_SHADER
from dswarm.main import LIGHT_DIR
from dswarm.shadows import MOON_FAR, MOON_NEAR, map_to_map, moon_shadow_focuses


@pytest.mark.parametrize("height", [2.0, 10.6, 120.0])
def test_the_near_map_holds_a_ship_and_its_shadow_ahead_to_the_left(height: float) -> None:
    ship = Vec3(3.0, height, -400.0)
    shadow = ship - Vec3(*LIGHT_DIR) * (height / LIGHT_DIR[1])
    assert shadow.y == pytest.approx(0.0, abs=1e-6)
    assert shadow.x < ship.x
    assert shadow.z < ship.z
    near, _ = moon_shadow_focuses(ship, Vec3(0.0, -0.4, -1.0))
    projection, view = MOON_NEAR.view(LIGHT_DIR, near)
    places = [projection @ view @ Vec4(*p, 1.0) for p in (ship, shadow)]
    assert all(max(abs(p.x), abs(p.y), abs(p.z)) < 1.0 for p in places)
    assert places[0].x == pytest.approx(places[1].x, abs=1e-4)
    assert places[0].y == pytest.approx(places[1].y, abs=1e-4)
    assert places[0].z < places[1].z  # The ship is closer to the sun


def test_the_far_map_reaches_well_ahead_and_moves_by_whole_texels() -> None:
    for step in range(20):
        ship = Vec3(0.3 * step, 12.0, -7.7 * step)
        _, far = moon_shadow_focuses(ship, Vec3(0.0, 0.0, -1.0))
        projection, view = MOON_FAR.view(LIGHT_DIR, far)
        for ahead in (0.0, 200.0, 400.0):
            place = projection @ view @ Vec4(ship.x, 0.0, ship.z - ahead, 1.0)
            assert max(abs(place.x), abs(place.y), abs(place.z)) < 0.88  # Where the shadows start to fade out
        origin = projection @ view @ Vec4(0.0, 0.0, 0.0, 1.0)
        for value in (origin.x, origin.y):
            texels = value * MOON_FAR.size / 2
            assert math.isclose(texels, round(texels), abs_tol=0.01)


def test_places_of_the_near_map_lead_to_those_of_the_far_one() -> None:
    focuses = moon_shadow_focuses(Vec3(5.0, 30.0, -90.0), Vec3(0.0, 0.0, -1.0))
    near, far = (p @ v for p, v in (a.view(LIGHT_DIR, f) for a, f in zip((MOON_NEAR, MOON_FAR), focuses, strict=True)))
    scale, shift = map_to_map(near, far)
    for point in (Vec3(0.0, 0.0, 0.0), Vec3(-80.0, 14.0, -300.0)):
        a, b = near @ Vec4(*point, 1.0), far @ Vec4(*point, 1.0)
        for axis in range(3):
            assert (a[axis] * 0.5 + 0.5) * scale[axis] + shift[axis] == pytest.approx(b[axis] * 0.5 + 0.5, abs=1e-4)


def test_shadow_program_reads_the_vertices_of_the_other_programs() -> None:
    for shader in (ROCK_VERTEX_SHADER, SOLID_VERTEX_SHADER, SHADOW_VERTEX_SHADER):
        assert "layout(location = 0) in vec3 position;" in shader
