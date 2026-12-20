# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

from pyglet.math import Vec3

from dswarm.geometry import (
    PlanetSurface,
    TerrainTriangle,
    build_prototype_obstacles,
    compute_face_normal,
    point_hits_obstacle,
    ray_aabb_intersect,
    ray_sphere_intersect,
    ray_triangle_intersect,
)
from dswarm.rail import build_prototype_rail


def test_ray_triangle_intersect_hit_and_miss() -> None:
    a = Vec3(-2.0, 0.0, -2.0)
    b = Vec3(2.0, 0.0, -2.0)
    c = Vec3(0.0, 0.0, 2.0)
    tri = TerrainTriangle(a, b, c, compute_face_normal(a, b, c), (1.0, 1.0, 1.0, 1.0), (0.0, 0.0))

    hit = ray_triangle_intersect(Vec3(0.0, 5.0, 0.0), Vec3(0.0, -1.0, 0.0), tri)
    assert hit is not None
    assert math.isclose(hit.distance, 5.0, abs_tol=1e-5)

    miss = ray_triangle_intersect(Vec3(10.0, 5.0, 0.0), Vec3(0.0, -1.0, 0.0), tri)
    assert miss is None


def test_ray_sphere_and_aabb_intersect() -> None:
    s_hit = ray_sphere_intersect(Vec3(0.0, 10.0, 0.0), Vec3(0.0, -1.0, 0.0), Vec3(0.0, 0.0, 0.0), 2.0)
    assert s_hit is not None
    assert s_hit.is_obstacle is True
    assert math.isclose(s_hit.distance, 8.0, abs_tol=1e-5)

    b_hit = ray_aabb_intersect(Vec3(0.0, 10.0, 0.0), Vec3(0.0, -1.0, 0.0), Vec3(0.0, 0.0, 0.0), Vec3(3.0, 1.5, 3.0))
    assert b_hit is not None
    assert b_hit.is_obstacle is True
    assert math.isclose(b_hit.distance, 8.5, abs_tol=1e-5)
    assert b_hit.normal == Vec3(0.0, 1.0, 0.0)

    b_miss = ray_aabb_intersect(Vec3(8.0, 10.0, 0.0), Vec3(0.0, -1.0, 0.0), Vec3(0.0, 0.0, 0.0), Vec3(3.0, 1.5, 3.0))
    assert b_miss is None


def test_planet_surface_raycast_from_above() -> None:
    planet = PlanetSurface()
    assert len(planet.triangles) > 200
    assert len(planet.edge_segments) > 200

    # Casting straight down above the planet center and crater rim should hit the planet surface
    for x, z in ((0.0, -380.0), (24.0, -380.0), (-40.0, -300.0)):
        hit = planet.raycast(Vec3(x, 120.0, z), Vec3(0.0, -1.0, 0.0), max_distance=220.0)
        assert hit is not None
        assert hit.is_obstacle is False
        assert hit.distance > 50.0


def test_prototype_obstacles_cover_rocks_and_towers() -> None:
    rail = build_prototype_rail()
    obstacles = build_prototype_obstacles(rail)
    kinds = {obs.kind for obs in obstacles}
    assert kinds == {"rock", "tower"}
    assert point_hits_obstacle(obstacles[0].position, 0.5, obstacles[0]) is True
