# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

from pyglet.math import Vec3

from dswarm.geometry import (
    CraterRidge,
    PlanetSurface,
    TerrainTriangle,
    build_prototype_obstacles,
    compute_face_normal,
    moon_floor_height,
    point_hits_obstacle,
    ray_aabb_intersect,
    ray_crater_ridge_intersect,
    ray_moon_floor_intersect,
    ray_sphere_intersect,
    ray_triangle_intersect,
    raycast_moon_terrain,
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
    assert len(planet.triangles) > 500
    assert len(planet.edge_segments) > 500

    # Vast near-flat plains span hundreds of meters around the approach corridor with tiny elevation drop
    hits: list[float] = []
    for x, z in ((0.0, -380.0), (24.0, -380.0), (-40.0, -300.0), (0.0, -560.0), (0.0, -760.0)):
        hit = planet.raycast(Vec3(x, 120.0, z), Vec3(0.0, -1.0, 0.0), max_distance=220.0)
        assert hit is not None
        assert hit.is_obstacle is False
        assert hit.distance > 50.0
        hits.append(hit.point.y)
    # Plains between z=-300 and z=-560 remain nearly flat while the underground shaft at z=-760 drops deep
    assert abs(hits[0] - hits[3]) < 10.0
    assert hits[4] < -20.0


def test_prototype_obstacles_cover_rocks_and_towers() -> None:
    rail = build_prototype_rail()
    obstacles = build_prototype_obstacles(rail)
    kinds = {obs.kind for obs in obstacles}
    assert kinds == {"rock", "tower"}
    assert point_hits_obstacle(obstacles[0].position, 0.5, obstacles[0]) is True


def test_moon_terrain_raycast_stops_at_crater_wall_and_floor() -> None:
    ridge = CraterRidge(ridge_id=1, s=112.0, position=Vec3(0.0, 0.0, -72.0), width=350.0, depth=14.0, height=11.0)
    origin = Vec3(0.0, 44.0, -578.0)

    # Ray aimed low into the crater wall stops on the back slope of the wall
    low_dir = (Vec3(0.0, 5.0, -72.0) - origin).normalize()
    wall_hit = ray_crater_ridge_intersect(origin, low_dir, ridge)
    assert wall_hit is not None
    assert wall_hit.point.z < -72.0  # Hits the back (-Z) slope facing the tower
    assert 0.0 < wall_hit.point.y < ridge.height * 1.08

    # Ray aimed over the crater wall clears the wall and terminates on the lunar ground
    high_dir = (Vec3(0.0, 14.0, -72.0) - origin).normalize()
    assert ray_crater_ridge_intersect(origin, high_dir, ridge) is None
    floor_hit = ray_moon_floor_intersect(origin, high_dir, max_distance=900.0)
    assert floor_hit is not None
    assert math.isclose(floor_hit.point.y, moon_floor_height(floor_hit.point.x, floor_hit.point.z), abs_tol=0.05)

    # Combined terrain raycast selects the nearest hit (wall when low, floor when high)
    t_low = raycast_moon_terrain(origin, low_dir, [ridge])
    assert t_low is not None
    assert t_low.is_obstacle is True
    t_high = raycast_moon_terrain(origin, high_dir, [ridge])
    assert t_high is not None
    assert t_high.is_obstacle is False
