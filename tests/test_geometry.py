# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools
import math
import random

from pyglet.math import Vec3

from dswarm.geometry import (
    CraterRidge,
    PlanetSurface,
    TerrainTriangle,
    build_moon_crater_ridges,
    build_moon_plants,
    build_prototype_obstacles,
    closest_point_on_annular_sector_2d,
    compute_face_normal,
    moon_floor_height,
    moon_ridge_center_z,
    moon_ridges_elevation,
    moon_terrain_ceiling,
    moon_terrain_height,
    point_hits_obstacle,
    ray_aabb_intersect,
    ray_annular_sector_prism_intersect,
    ray_moon_floor_intersect,
    ray_sphere_intersect,
    ray_triangle_intersect,
    raycast_moon_terrain,
    warship_hull_radius,
)
from dswarm.rail import build_moon_rail, build_prototype_rail
from dswarm.tuning import MOON_TERRAIN_SEED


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
    wall_hit = raycast_moon_terrain(origin, low_dir, [ridge])
    assert wall_hit is not None
    assert wall_hit.point.z < -72.0  # Hits the back (-Z) slope facing the tower
    assert 0.0 < wall_hit.point.y < ridge.height * 1.08
    assert wall_hit.is_obstacle is True

    # Ray aimed over the crater wall clears the wall and terminates on the lunar ground
    high_dir = (Vec3(0.0, 14.0, -72.0) - origin).normalize()
    floor_hit = ray_moon_floor_intersect(origin, high_dir, max_distance=900.0)
    assert floor_hit is not None
    assert math.isclose(floor_hit.point.y, moon_floor_height(floor_hit.point.x, floor_hit.point.z), abs_tol=0.05)

    # The combined terrain raycast finds the ground too when the ray clears the wall
    t_high = raycast_moon_terrain(origin, high_dir, [ridge])
    assert t_high is not None
    assert t_high.is_obstacle is False

    # Built moon ridges form Wave 1 (3 ridges) + quiet mare pause + Wave 2 (5 ridges)
    moon_rail = build_moon_rail()
    rng = random.Random(MOON_TERRAIN_SEED)
    ridges = build_moon_crater_ridges(moon_rail, rng)
    assert len(ridges) == 8
    for r0, r1 in itertools.pairwise(ridges):
        assert r1.s - r0.s >= 150.0
    # Wide inter-wave pause between Wave 1 (ridges[2]) and Wave 2 (ridges[3])
    assert ridges[3].s - ridges[2].s >= 250.0
    first = ridges[0]
    crest_z = moon_ridge_center_z(first.position.x, first)
    far_z = moon_ridge_center_z(first.position.x + 80.0, first)
    # Natural crater rim curves along Z rather than forming a straight artificial wall
    assert abs(far_z - crest_z) > 6.0
    assert moon_terrain_height(first.position.x, crest_z, ridges) > moon_floor_height(first.position.x, crest_z) + 8.0
    basin_z = 0.5 * (ridges[0].position.z + ridges[1].position.z)
    assert math.isclose(moon_terrain_height(0.0, basin_z, ridges), moon_floor_height(0.0, basin_z), abs_tol=1e-4)

    # Small unarmed mechanical plants rest squarely on the valley floors between crater ridges (excluding quiet pause)
    plants = build_moon_plants(moon_rail, ridges, rng)
    assert len(plants) >= 16
    assert {p.kind for p in plants} == {"refinery", "collector"}
    assert not any(ridges[2].s < p.s < ridges[3].s for p in plants)
    for plant in plants:
        expected_y = moon_terrain_height(plant.position.x, plant.position.z, ridges)
        assert math.isclose(plant.position.y, expected_y, abs_tol=1e-4)
        assert moon_ridges_elevation(plant.position.x, plant.position.z, ridges) < 0.8


def test_annular_sector_2d_and_prism_raycast() -> None:
    half_arc = math.pi / 6.0
    # Outside outer arc along +X
    dist, qx, qy, nx, ny = closest_point_on_annular_sector_2d(22.0, 0.0, 12.0, 18.0, half_arc)
    assert math.isclose(dist, 4.0, abs_tol=1e-5)
    assert math.isclose(qx, 18.0, abs_tol=1e-5)
    assert math.isclose(qy, 0.0, abs_tol=1e-5)
    assert math.isclose(nx, 1.0, abs_tol=1e-5)
    assert math.isclose(ny, 0.0, abs_tol=1e-5)

    # Inside hollow bore along +X -> normal points inward (-X)
    dist_in, qx_in, _qy_in, nx_in, _ny_in = closest_point_on_annular_sector_2d(9.0, 0.0, 12.0, 18.0, half_arc)
    assert math.isclose(dist_in, 3.0, abs_tol=1e-5)
    assert math.isclose(qx_in, 12.0, abs_tol=1e-5)
    assert math.isclose(nx_in, -1.0, abs_tol=1e-5)

    # Strictly inside solid wall -> negative signed distance
    dist_solid, _qxs, _qys, nxs, _nys = closest_point_on_annular_sector_2d(17.0, 0.0, 12.0, 18.0, half_arc)
    assert math.isclose(dist_solid, -1.0, abs_tol=1e-5)
    assert math.isclose(nxs, 1.0, abs_tol=1e-5)

    # Solid pie-wedge (r_in = 0.0): interior near center pushes out through nearest radial cut wall
    dist_wedge_in, _qwx, _qwy, nwx, nwy = closest_point_on_annular_sector_2d(4.0, 1.0, 0.0, 18.0, half_arc)
    assert dist_wedge_in < 0.0
    assert math.isclose(nwx, -math.sin(half_arc), abs_tol=1e-5)
    assert math.isclose(nwy, math.cos(half_arc), abs_tol=1e-5)

    # Ray hitting the outer wall, ray passing through hollow bore to inner wall, and ray missing outside angle
    origin_out = Vec3(30.0, 0.0, -25.0)
    hit_out = ray_annular_sector_prism_intersect(
        origin_out,
        Vec3(-1.0, 0.0, 0.0),
        Vec3(0.0, 0.0, 0.0),
        Vec3(0.0, 0.0, -1.0),
        Vec3(1.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        0.0,
        12.0,
        18.0,
        half_arc,
        100.0,
    )
    assert hit_out is not None
    assert math.isclose(hit_out.distance, 12.0, abs_tol=1e-4)
    assert math.isclose(hit_out.normal.x, 1.0, abs_tol=1e-4)

    # Ray from central bore shooting along +X hits inner curved wall at r = 12
    hit_bore = ray_annular_sector_prism_intersect(
        Vec3(0.0, 0.0, -25.0),
        Vec3(1.0, 0.0, 0.0),
        Vec3(0.0, 0.0, 0.0),
        Vec3(0.0, 0.0, -1.0),
        Vec3(1.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        0.0,
        12.0,
        18.0,
        half_arc,
        100.0,
    )
    assert hit_bore is not None
    assert math.isclose(hit_bore.distance, 12.0, abs_tol=1e-4)
    assert math.isclose(hit_bore.normal.x, -1.0, abs_tol=1e-4)

    # Ray shooting along -X misses the +X 60-degree slice completely
    miss = ray_annular_sector_prism_intersect(
        Vec3(0.0, 0.0, -25.0),
        Vec3(-1.0, 0.0, 0.0),
        Vec3(0.0, 0.0, 0.0),
        Vec3(0.0, 0.0, -1.0),
        Vec3(1.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        0.0,
        12.0,
        18.0,
        half_arc,
        100.0,
    )
    assert miss is None


def test_warship_hull_keeps_cylindrical_silhouette() -> None:
    radius, length = 18.0, 155.0
    for i in range(200):
        for j in range(72):
            r = warship_hull_radius(length * i / 199, math.tau * j / 72, radius, length)
            assert 0.93 * radius < r < 1.05 * radius


def test_planet_raycast_skips_no_triangle_that_the_ray_hits() -> None:
    planet = PlanetSurface()
    rng = random.Random(1)
    hits = 0
    for _ in range(300):
        origin = Vec3(
            planet.center_x + rng.uniform(-400, 400), rng.uniform(5, 150), planet.center_z + rng.uniform(-400, 400)
        )
        direction = Vec3(rng.uniform(-1, 1), rng.uniform(-1, 0.1), rng.uniform(-1, 1)).normalize()
        distances = [
            hit.distance
            for tri in planet.triangles
            if math.hypot(tri.center_xz[0] - origin.x, tri.center_xz[1] - origin.z) <= 480.0
            and (hit := ray_triangle_intersect(origin, direction, tri)) is not None
            and hit.distance <= 220.0
        ]
        found = planet.raycast(origin, direction)
        assert (found.distance if found is not None else None) == min(distances, default=None)
        hits += found is not None
    assert hits > 50


def test_moon_terrain_stays_below_its_ceiling() -> None:
    rng = random.Random(2)
    for seed in range(5):
        ridges = build_moon_crater_ridges(build_moon_rail(), random.Random(seed))
        for _ in range(4000):
            x = rng.uniform(-250.0, 250.0)
            z = rng.choice(ridges).position.z + rng.uniform(-160.0, 160.0)
            assert moon_terrain_height(x, z, ridges) <= moon_terrain_ceiling(x, z, ridges)
            assert moon_floor_height(x, z) <= moon_terrain_ceiling(x, z)
