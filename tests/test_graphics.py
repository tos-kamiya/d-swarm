# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

from pyglet.math import Mat4, Vec3, Vec4

import dswarm
from dswarm.geometry import (
    ROCK_FACES,
    ROCK_PERCHES,
    ROCK_VERTICES,
    PlanetSurface,
    build_moon_crater_ridges,
    compute_face_normal,
    compute_rock_surface_pose,
    rock_surface_distance,
    rotate_euler_xy,
)
from dswarm.graphics import (
    BOSS_ASTEROID_TERRACES,
    WarshipGunPorts,
    build_barrier_generator_mesh,
    build_basis_matrix,
    build_beacon_carrier_mesh,
    build_beacon_mesh,
    build_beam_cylinder_mesh,
    build_boss_asteroid_mesh,
    build_boss_core_mesh,
    build_boss_pod_mesh,
    build_boss_pyramid_mesh,
    build_box_mesh,
    build_chain_drone_mesh,
    build_charger_mesh,
    build_column_mesh,
    build_crab_mesh,
    build_crater_wall_mesh,
    build_dashed_segment_positions,
    build_dome_mesh,
    build_enemy_mesh,
    build_gun_column_mesh,
    build_hatch_drone_mesh,
    build_heavy_turret_mesh,
    build_hull_parasite_mesh,
    build_impact_marker_mesh,
    build_lockon_rect_mesh,
    build_mass_driver_mesh,
    build_mining_robot_mesh,
    build_missile_mesh,
    build_moon_collector_mesh,
    build_moon_floor_mesh,
    build_moon_laser_cannon_mesh,
    build_moon_refinery_mesh,
    build_moon_tank_mesh,
    build_moon_tower_mesh,
    build_moon_tower_panel_mesh,
    build_moon_tower_pillar_mesh,
    build_pillar_mesh,
    build_planet_mesh,
    build_repair_bot_mesh,
    build_repair_pillars_mesh,
    build_ring_guide_mesh,
    build_rock_mesh,
    build_shadow_disc_mesh,
    build_shaft_mesh,
    build_shot_mesh,
    build_small_turret_mesh,
    build_spacedust_mesh,
    build_sphere_mesh,
    build_spiral_carrier_mesh,
    build_square_room_mesh,
    build_starfield_mesh,
    build_station_hatch_bay_mesh,
    build_station_hatch_door_mesh,
    build_turret_mesh,
    build_warship_hull_mesh,
    build_warship_split_slice_mesh,
)
from dswarm.rail import build_moon_rail
from dswarm.world import ASTEROID_BOSS_DRIVER_OFFSET, ASTEROID_BOSS_ROBOT_OFFSET, METEOR_SOLID_CORE_RATIO


def test_package_version() -> None:
    assert isinstance(dswarm.__version__, str)
    assert dswarm.__version__


def test_rock_is_closed_and_crabs_perch_on_its_surface() -> None:
    sides: dict[tuple[int, int], int] = {}
    for i, j, k in ROCK_FACES:
        a, b, c = ROCK_VERTICES[i], ROCK_VERTICES[j], ROCK_VERTICES[k]
        assert compute_face_normal(a, b, c).dot(a + b + c) > 0.0
        for edge in ((i, j), (j, k), (k, i)):
            sides[edge] = sides.get(edge, 0) + 1
    assert all(count == 1 and sides.get((q, p)) == 1 for (p, q), count in sides.items())
    # The rock fills the sphere that the player bounces off, without sticking out of it noticeably
    assert all(0.55 < v.length() < 1.1 for v in ROCK_VERTICES)

    assert len(set(ROCK_PERCHES)) == 8
    for perch in range(len(ROCK_PERCHES)):
        pos, normal, tangent = compute_rock_surface_pose(Vec3(), 0.0, 0.0, Vec3(1.0, 1.0, 1.0), perch)
        assert pos.length() > METEOR_SOLID_CORE_RATIO
        assert normal.dot(pos) > 0.0
        assert abs(normal.dot(tangent)) < 1e-5


def test_rock_surface_distance_follows_the_spinning_facets() -> None:
    center, rot_x, rot_y, scale = Vec3(3.0, -2.0, 5.0), 0.7, 1.9, Vec3(11.2, 9.6, 10.6)
    assert rock_surface_distance(center, center, rot_x, rot_y, scale) < -5.0
    for perch in range(len(ROCK_PERCHES)):
        pos, normal, _ = compute_rock_surface_pose(center, rot_x, rot_y, scale, perch)
        for offset in (-0.4, 0.0, 0.4):
            distance = rock_surface_distance(pos + normal * offset, center, rot_x, rot_y, scale)
            assert abs(distance - offset) < 1e-4


def test_boss_asteroid_is_level_where_its_units_stand() -> None:
    mesh = build_boss_asteroid_mesh()
    points = [Vec3(*mesh.positions[i : i + 3]) for i in range(0, len(mesh.positions), 3)]
    for terrace, offset in zip(
        BOSS_ASTEROID_TERRACES, (ASTEROID_BOSS_ROBOT_OFFSET, ASTEROID_BOSS_DRIVER_OFFSET), strict=True
    ):
        assert (terrace.x, terrace.y) == (offset.x, offset.y)
        assert 0.0 < -offset.z - terrace.z < 4.0
        near = [p for p in points if p.z > 0.0 and math.hypot(p.x - terrace.x, p.y - terrace.y) < 14.0]
        assert near
        assert all(abs(p.z - terrace.z) < 1.5 for p in near)


def test_low_poly_meshes_have_unit_normals_and_edges() -> None:
    for mesh in (
        build_beacon_mesh(),
        build_beam_cylinder_mesh(segments=8),
        build_rock_mesh(),
        build_box_mesh(),
        build_chain_drone_mesh(),
        build_charger_mesh(),
        build_crab_mesh(),
        build_pillar_mesh(),
        build_enemy_mesh(),
        build_spiral_carrier_mesh(),
        build_missile_mesh(),
        build_sphere_mesh(),
        build_shot_mesh(),
        build_warship_hull_mesh(),
        build_warship_hull_mesh(gun_ports=WarshipGunPorts()),
        build_warship_split_slice_mesh(first_facet=0),
        build_warship_split_slice_mesh(first_facet=1),
        build_repair_pillars_mesh([(10.0, 0.4, 36.0), (14.0, 2.0, 22.0)]),
        build_repair_bot_mesh(),
        build_station_hatch_bay_mesh(rows=1),
        build_station_hatch_bay_mesh(rows=2),
        build_station_hatch_door_mesh(rows=1),
        build_station_hatch_door_mesh(rows=2),
        build_hatch_drone_mesh(),
        build_turret_mesh(),
        build_small_turret_mesh(),
        build_heavy_turret_mesh(),
        build_hull_parasite_mesh(),
        build_moon_floor_mesh(cols=6, rows=8),
        build_moon_floor_mesh(cols=12, rows=24, ridges=build_moon_crater_ridges(build_moon_rail())),
        build_moon_refinery_mesh(),
        build_moon_collector_mesh(),
        build_moon_tank_mesh(),
        build_crater_wall_mesh(),
        build_moon_tower_mesh(),
        build_moon_laser_cannon_mesh(),
        build_moon_tower_panel_mesh(),
        build_moon_tower_pillar_mesh(),
        build_dome_mesh(segments=10, rings=4),
        build_column_mesh(),
        build_shaft_mesh(radius=70.0, height=288.0, opening_radius=14.0, rows=6, rail_depth=1.2),
        build_gun_column_mesh(3.2, 34.0, (11.0, 19.0)),
        build_square_room_mesh(half_width=100.0, height=34.0, opening_radius=14.0),
        build_boss_core_mesh(),
        build_boss_pod_mesh(),
        build_boss_asteroid_mesh(),
        build_boss_pyramid_mesh(),
        build_mining_robot_mesh(),
        build_mass_driver_mesh(),
        build_beacon_carrier_mesh(),
        build_barrier_generator_mesh(),
    ):
        assert mesh.vertex_count > 0
        assert mesh.vertex_count % 3 == 0
        assert len(mesh.positions) == mesh.vertex_count * 3
        assert len(mesh.normals) == mesh.vertex_count * 3
        assert len(mesh.colors) == mesh.vertex_count * 4
        assert mesh.edge_vertex_count > 0
        assert mesh.edge_vertex_count % 2 == 0

        for i in range(0, len(mesh.normals), 3):
            nx, ny, nz = mesh.normals[i : i + 3]
            assert math.isclose(math.sqrt(nx * nx + ny * ny + nz * nz), 1.0, abs_tol=1e-4)


def test_planet_shadow_and_starfield_meshes() -> None:
    planet_mesh = build_planet_mesh(PlanetSurface())
    assert planet_mesh.vertex_count > 300
    assert planet_mesh.edge_vertex_count > 300

    disc, ring = build_shadow_disc_mesh()
    assert disc.vertex_count == 36
    assert ring.vertex_count == 60
    for i in range(0, len(ring.colors), 4):
        assert ring.colors[i : i + 3] == (1.0, 1.0, 1.0)

    stars = build_starfield_mesh(count=64)
    assert stars.vertex_count == 64

    ring = build_ring_guide_mesh(segments=24)
    assert ring.vertex_count == 48
    for i in range(0, len(ring.colors), 4):
        assert ring.colors[i : i + 3] == (1.0, 1.0, 1.0)

    dashed_ring = build_ring_guide_mesh(segments=80, dashes=80, dash_ratio=0.55)
    assert dashed_ring.vertex_count == 160

    dashes = build_dashed_segment_positions(Vec3(0.0, 12.0, 0.0), Vec3(0.0, 0.0, 0.0))
    assert 15 <= len(dashes) <= 20
    assert dashes[0][2] == 0.0
    assert dashes[-1][3] <= 1.0

    lock_rect = build_lockon_rect_mesh()
    assert lock_rect.vertex_count == 16
    for i in range(0, len(lock_rect.colors), 4):
        r, g, b, a = lock_rect.colors[i : i + 4]
        assert (r, g, b) == (1.0, 1.0, 1.0)
        assert a <= 0.65

    impact_marker = build_impact_marker_mesh(segments=16)
    assert impact_marker.vertex_count == 40

    dust = build_spacedust_mesh((Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -10.0), Vec3(0.0, 0.0, -20.0)))
    assert dust.vertex_count > 0

    # Unified moon terrain mesh embeds crater rim walls directly into the ground elevation
    flat_moon = build_moon_floor_mesh(cols=16, rows=32)
    ridged_moon = build_moon_floor_mesh(cols=16, rows=32, ridges=build_moon_crater_ridges(build_moon_rail()))
    flat_corridor_max_y = max(
        flat_moon.positions[i + 1] for i in range(0, len(flat_moon.positions), 3) if abs(flat_moon.positions[i]) <= 30.0
    )
    ridged_corridor_max_y = max(
        ridged_moon.positions[i + 1]
        for i in range(0, len(ridged_moon.positions), 3)
        if abs(ridged_moon.positions[i]) <= 30.0
    )
    assert ridged_corridor_max_y > flat_corridor_max_y + 7.0


def test_build_basis_matrix_maps_neg_z_to_forward() -> None:
    m = build_basis_matrix(
        position=Vec3(10.0, 2.0, -5.0),
        right=Vec3(1.0, 0.0, 0.0),
        up=Vec3(0.0, 1.0, 0.0),
        forward=Vec3(0.0, 0.0, -1.0),
    )
    nose = m @ Vec4(0.0, 0.0, -2.0, 1.0)
    assert math.isclose(nose.x, 10.0, abs_tol=1e-5)
    assert math.isclose(nose.y, 2.0, abs_tol=1e-5)
    assert math.isclose(nose.z, -7.0, abs_tol=1e-5)


def test_crab_mesh_is_compact_and_rotate_euler_xy_matches_mat4() -> None:
    crab = build_crab_mesh()
    std_enemy = build_enemy_mesh()
    crab_max_x = max(abs(crab.positions[i]) for i in range(0, len(crab.positions), 3))
    std_max_x = max(abs(std_enemy.positions[i]) for i in range(0, len(std_enemy.positions), 3))
    crab_min_y = min(crab.positions[i + 1] for i in range(0, len(crab.positions), 3))
    assert crab_max_x < std_max_x
    assert crab_min_y >= -0.05

    v = Vec3(0.4, -0.7, 0.9)
    rx, ry = 0.85, 1.32
    mat = Mat4.from_rotation(ry, Vec3(0.0, 1.0, 0.0)) @ Mat4.from_rotation(rx, Vec3(1.0, 0.0, 0.0))
    mv = mat @ Vec4(v.x, v.y, v.z, 1.0)
    rv = rotate_euler_xy(v, rx, ry)
    assert math.isclose(rv.x, mv.x, abs_tol=1e-5)
    assert math.isclose(rv.y, mv.y, abs_tol=1e-5)
    assert math.isclose(rv.z, mv.z, abs_tol=1e-5)


def test_warship_gun_ports_are_recessed_into_a_gapless_cap() -> None:
    ports = WarshipGunPorts()
    radius = 18.0
    pos = build_warship_hull_mesh(radius=radius, gun_ports=ports).positions
    verts = [pos[i : i + 3] for i in range(0, len(pos), 3)]
    # Nothing protrudes ahead of the end cap
    assert max(v[2] for v in verts) <= 1e-6

    # Cap plate plus the hole outlines (as cut by the recess walls) covers the whole 12-sided end face
    def area(tri: list[tuple[float, ...]]) -> float:
        (ax, ay, _), (bx, by, _), (cx, cy, _) = tri
        return 0.5 * ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))

    front = [
        t for t in (verts[i : i + 3] for i in range(0, len(verts), 3)) if min(v[2] for v in t) > -ports.depth - 1e-6
    ]
    end_face = 0.5 * 12 * radius**2 * math.sin(math.tau / 12)
    assert all(area(t) > -1e-6 for t in front)
    assert math.isclose(sum(area(t) for t in front), end_face, rel_tol=1e-4)
