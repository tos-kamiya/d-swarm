# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import random
import re

from pyglet.math import Mat4, Vec3, Vec4

import dswarm
from dswarm.geometry import (
    PLANET_RADII,
    PLANET_SPHERE_CENTER,
    PLANET_SPHERE_RADIUS,
    ROCK_FACES,
    ROCK_PERCHES,
    ROCK_VERTICES,
    PlanetSurface,
    build_detailed_rock_shape,
    build_moon_crater_ridges,
    compute_face_normal,
    compute_rock_surface_pose,
    meadow_share,
    moon_terrain_height,
    rock_surface_distance,
    rotate_euler_xy,
)
from dswarm.graphics import (
    BOSS_ASTEROID_TERRACES,
    CLOUD_BAKE_FRAGMENT_SHADER,
    CLOUD_FRAGMENT_SHADER,
    CLOUD_HEIGHTS,
    DAWN_GLSL,
    GRASS_BAKE_FRAGMENT_SHADER,
    GROUND_FRAGMENT_SHADER,
    MOON_ENVIRONMENT,
    PERIODIC_NOISE_GLSL,
    PLANET_DAWN_ENVIRONMENT,
    PLANET_TWILIGHT_ENVIRONMENT,
    ROCK_BAKE_FRAGMENT_SHADER,
    ROCK_FRAGMENT_SHADER,
    ROCK_SURFACE_GLSL,
    ROCK_TEX_SIZE,
    ROCK_VERTEX_SHADER,
    ROOM_MIRROR_GLSL,
    SAND_BAKE_FRAGMENT_SHADER,
    SOLID_FRAGMENT_SHADER,
    SOLID_VERTEX_SHADER,
    SPACE_ENVIRONMENT,
    STRONGHOLD_ENVIRONMENT,
    VAULT_LIGHT_GLSL,
    build_basis_matrix,
    build_beam_cylinder_mesh,
    build_boss_asteroid_mesh,
    build_box_mesh,
    build_dashed_segment_positions,
    build_glow_disc,
    build_grass_mesh,
    build_holed_square,
    build_lockon_circle_mesh,
    build_missile_mesh,
    build_moon_floor_mesh,
    build_planet_mesh,
    build_ring_guide_mesh,
    build_rock_mesh,
    build_shadow_disc_mesh,
    build_shot_mesh,
    build_spacedust_mesh,
    build_sphere_mesh,
    build_starfield_mesh,
    solid_environment,
)
from dswarm.models import load_model
from dswarm.moon_city import build_moon_city
from dswarm.rail import build_moon_rail, build_prototype_rail
from dswarm.tuning import (
    ASTEROID_BOSS_DRIVER_OFFSET,
    ASTEROID_BOSS_ROBOT_OFFSET,
    METEOR_SOLID_CORE_RATIO,
    MOON_ROOF,
    MOON_TERRAIN_SEED,
)
from dswarm.world import GameWorld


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
        build_beam_cylinder_mesh(segments=8),
        build_rock_mesh(),
        build_box_mesh(),
        build_missile_mesh(),
        build_sphere_mesh(),
        build_shot_mesh(),
        build_moon_floor_mesh(cols=6, rows=8),
        build_moon_floor_mesh(
            cols=12, rows=24, ridges=build_moon_crater_ridges(build_moon_rail(), random.Random(MOON_TERRAIN_SEED))
        ),
        build_boss_asteroid_mesh(),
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


def test_glow_disc_is_bright_in_the_middle_and_fades_out_at_its_rim() -> None:
    positions, colors = build_glow_disc(sides=12, rings=4)
    assert len(positions) % 9 == 0
    assert len(positions) // 3 == len(colors) // 4 == 12 * (2 * 4 - 1) * 3
    for i in range(len(positions) // 3):
        x, y, z = positions[3 * i : 3 * i + 3]
        radius, alpha = math.hypot(x, z), colors[4 * i + 3]
        assert y == 0.0
        assert math.isclose(alpha, (1.0 - radius * radius) ** 2, abs_tol=1e-6)


def test_holed_square_faces_up_and_leaves_only_the_round_hole_open() -> None:
    positions = build_holed_square(100.0, 14.0)
    points = list(zip(positions[0::3], positions[1::3], positions[2::3], strict=True))
    area = 0.0
    for a, b, c in zip(points[0::3], points[1::3], points[2::3], strict=True):
        up = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2])
        assert up > 0.0
        area += up / 2.0
    assert math.isclose(area, 200.0**2 - math.pi * 14.0**2, rel_tol=0.001)


def test_half_of_the_planet_is_grass_and_tufts_stand_only_there() -> None:
    planet = PlanetSurface()
    spots = [(x, z) for x in range(-1400, 1401, 25) for z in range(-2160, 641, 25)]
    grass = sum(meadow_share(x, z) > 0.0 for x, z in spots) / len(spots)
    assert 0.45 < grass < 0.55
    # Both are in sight all along the route
    route = [f.position for f in build_prototype_rail().sample_frames if f.position.y < 120.0]
    for spot in route[::20]:
        near = [meadow_share(spot.x + dx, spot.z - dz) for dx in range(-150, 151, 25) for dz in range(0, 251, 25)]
        assert min(near) < 0.0 < max(near)

    tufts = build_grass_mesh(planet, route)
    assert tufts.vertex_count > 3000
    for i in range(0, len(tufts.positions), 9 * 97):
        x, y, z = tufts.positions[i : i + 3]
        assert meadow_share(x, z) > -0.05
        assert abs(planet.surface_y(x, z) - y) < 0.3


def test_surface_height_matches_the_ground_that_rays_hit() -> None:
    planet = PlanetSurface()
    for x, z in ((3.0, -755.0), (-20.0, -735.0), (60.0, -700.0), (12.0, -300.0), (-130.0, 40.0), (90.0, 400.0)):
        hit = planet.raycast(Vec3(x, 100.0, z), Vec3(0.0, -1.0, 0.0), max_distance=300.0)
        assert hit is not None
        assert math.isclose(hit.point.y, planet.surface_y(x, z), abs_tol=1e-3)


def test_shaft_of_the_planet_looks_open() -> None:
    planet = PlanetSurface()
    mesh = build_planet_mesh(planet)
    center = Vec3(planet.center_x, 0.0, planet.center_z)
    corners = [Vec3(*mesh.positions[i : i + 3]) for i in range(0, len(mesh.positions), 3)]
    normals = [Vec3(*mesh.normals[i : i + 3]) for i in range(0, len(mesh.normals), 3)]
    dark = 0
    for i in range(0, len(corners), 3):
        a, b, c = corners[i : i + 3]
        inside = all(planet.is_over_shaft(center + (p - center) * 0.999) for p in (a, b, c))
        assert inside == (mesh.colors[i * 4 + 3] == 2.0)
        if inside:
            dark += 1
            # Its faces look into the shaft, and none of them closes it near the mouth
            assert (b - a).cross(c - a).dot(normals[i]) > 0.0
            assert min(a.y, b.y, c.y) < -50.0
    assert dark

    # The guide lines do not meet in the middle, as they would on a floor
    ends = [Vec3(*mesh.edge_positions[i : i + 3]) for i in range(0, len(mesh.edge_positions), 3)]
    assert min(math.hypot(p.x - center.x, p.z - center.z) for p in ends) > 19.0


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

    lock_circle = build_lockon_circle_mesh()
    assert lock_circle.vertex_count == 256
    for i in range(0, len(lock_circle.positions), 3):
        x, y, z = lock_circle.positions[i : i + 3]
        assert math.isclose(math.hypot(x, y), 1.0)
        assert z == 0.0
    for i in range(0, len(lock_circle.colors), 4):
        r, g, b, a = lock_circle.colors[i : i + 4]
        assert (r, g, b) == (1.0, 1.0, 1.0)
        assert a <= 0.65

    dust = build_spacedust_mesh((Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -10.0), Vec3(0.0, 0.0, -20.0)))
    assert dust.vertex_count > 0

    # Unified moon terrain mesh embeds crater rim walls directly into the ground elevation
    flat_moon = build_moon_floor_mesh(cols=16, rows=32)
    ridged_moon = build_moon_floor_mesh(
        cols=16, rows=32, ridges=build_moon_crater_ridges(build_moon_rail(), random.Random(MOON_TERRAIN_SEED))
    )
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
    crab = load_model("crab")
    std_enemy = load_model("fighter")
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


def test_planet_continues_around_its_curve_beyond_the_horizon() -> None:
    mesh = build_planet_mesh(PlanetSurface())
    corners = [Vec3(*mesh.positions[i : i + 3]) for i in range(0, len(mesh.positions), 3)]
    distances = [math.hypot(c.x - PLANET_SPHERE_CENTER.x, c.z - PLANET_SPHERE_CENTER.z) for c in corners]
    curve = [c for c, d in zip(corners, distances, strict=True) if d > PLANET_RADII[-1] + 1.0]
    assert curve
    assert all(abs((c - PLANET_SPHERE_CENTER).length() - PLANET_SPHERE_RADIUS) < 1.0 for c in curve)

    start = build_prototype_rail().sample(0.0).position
    horizon = PLANET_SPHERE_RADIUS * math.sin(math.acos(PLANET_SPHERE_RADIUS / (start - PLANET_SPHERE_CENTER).length()))
    # The curve reaches past the horizon in every direction, also as seen from the start of the route
    assert max(distances) > horizon + math.hypot(start.x - PLANET_SPHERE_CENTER.x, start.z - PLANET_SPHERE_CENTER.z)


def test_guide_lines_of_rocks_are_a_coarse_net_around_them() -> None:
    for mesh in (build_rock_mesh(), build_boss_asteroid_mesh()):
        facet_edges = mesh.vertex_count // 2
        assert mesh.edge_vertex_count // 2 <= facet_edges / 3.9
        corners = [Vec3(*mesh.positions[i : i + 3]) for i in range(0, len(mesh.positions), 3)]
        lines = [Vec3(*mesh.edge_positions[i : i + 3]) for i in range(0, len(mesh.edge_positions), 3)]
        for axis in range(3):
            for sign in (-1.0, 1.0):
                rock, net = (max(sign * p[axis] for p in points) for points in (corners, lines))
                assert rock < net < rock * 1.4


def test_moon_rooftop_has_one_steel_surface() -> None:
    city = build_moon_city([])
    roof = MOON_ROOF[1]
    assert math.isclose(max(city.positions[1::3]), roof)
    top = [
        city.palette[city.slots[vertex]].name
        for vertex, height in enumerate(city.positions[1::3])
        if math.isclose(height, roof) and city.normals[3 * vertex + 1] > 0
    ]
    assert top == ["steel"] * 4


def test_moon_city_leaves_the_flight_path_and_the_plants_free() -> None:
    world = GameWorld(stage="moon")
    city = build_moon_city(world.crater_ridges)
    points = [Vec3(*city.positions[i : i + 3]) for i in range(0, len(city.positions), 3)]
    tower_x, _, tower_z = MOON_ROOF
    others = [p for p in points if abs(p.x - tower_x) > 3.0 or abs(p.z - tower_z) > 3.0]
    assert max(p.y for p in others) < 9.5  # The level flight is at 10.6
    assert max(p.y for p in points if abs(p.x) < 4.0) < 2.5
    assert max(math.hypot(p.x, p.z - tower_z - 10.0) for p in points) < 36.0
    # The city gets lower toward its outskirts
    away = [
        (math.hypot(p.x, p.z - tower_z - 10.0), p.y - moon_terrain_height(p.x, p.z, world.crater_ridges))
        for p in others
    ]
    assert max(y for r, y in away if r > 24.0) < 4.0 < max(y for r, y in away if r < 18.0)
    # Built from the same seed every time
    assert build_moon_city(world.crater_ridges) == city


def test_guide_lines_of_the_moon_run_above_its_ground() -> None:
    ridges = build_moon_crater_ridges(build_moon_rail(), random.Random(MOON_TERRAIN_SEED))
    mesh = build_moon_floor_mesh(ridges=ridges)
    points = mesh.edge_positions
    assert mesh.edge_vertex_count // 2 < mesh.vertex_count // 2 / 3
    gaps = []
    for i in range(0, len(points), 6):
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            x, y, z = (points[i + n] + (points[i + 3 + n] - points[i + n]) * t for n in range(3))
            if abs(x) < 40.0:
                gaps.append(y - moon_terrain_height(x, z, ridges))
    assert min(gaps) > -1.5  # The ground is made of flat facets, which differ a little from its exact height
    assert max(gaps) < 7.0
    assert sum(gap > 0.0 for gap in gaps) > 0.98 * len(gaps)
    assert sum(gaps) / len(gaps) < 1.5


def test_vault_light_follows_the_channels_of_the_floor_model() -> None:
    paths: dict[str, list[tuple[float, float]]] = {}
    for name, body in re.findall(r"vec2 (\w+)\[8\] = vec2\[8\]\((.*?)\);", VAULT_LIGHT_GLSL, re.DOTALL):
        paths[name] = [(float(x), float(y)) for x, y in re.findall(r"vec2\(([-\d.]+), ([-\d.]+)\)", body)]
    assert len(paths) == 4
    model = load_model("dome_floor")
    lit = [i for i, slot in enumerate(model.slots) if model.palette[slot].glow > 0.0]
    assert lit
    found = set()
    for i in lit:
        x, _, z = model.positions[i * 3 : i * 3 + 3]
        bay = math.floor(math.atan2(z, -x) / (math.tau / 12) + 0.5)
        c, s = math.cos(bay * math.tau / 12), math.sin(bay * math.tau / 12)
        along, aside = -x * c + z * s, z * c + x * s
        suffix = "ODD" if bay % 2 else "EVEN"
        corners = [(name, p) for name, path in paths.items() if name.endswith(suffix) for p in path]
        name, corner = min(corners, key=lambda item: math.dist(item[1], (along, aside)))
        assert math.dist(corner, (along, aside)) < 0.4
        found.add(name)
    assert found == set(paths)


def test_solid_environment_matches_stage_and_planet_altitude() -> None:
    for stage in ("space", "asteroid", "fleet"):
        assert solid_environment(stage) == SPACE_ENVIRONMENT
    assert solid_environment("moon") == MOON_ENVIRONMENT
    assert solid_environment("stronghold") == STRONGHOLD_ENVIRONMENT

    assert solid_environment("planet", air=0.0, sunlight=1.0) == SPACE_ENVIRONMENT
    assert solid_environment("planet", air=1.0, sunlight=0.0) == PLANET_TWILIGHT_ENVIRONMENT
    assert solid_environment("planet", air=1.0, sunlight=1.0) == PLANET_DAWN_ENVIRONMENT
    assert solid_environment("planet", air=1.0, sunlight=0.0, underground=1.0) == STRONGHOLD_ENVIRONMENT

    mid = solid_environment("planet", air=0.5, sunlight=0.5)
    assert SPACE_ENVIRONMENT.env_band[0] < mid.env_band[0] < PLANET_DAWN_ENVIRONMENT.env_band[0]
    assert PLANET_TWILIGHT_ENVIRONMENT.env_band[0] > PLANET_TWILIGHT_ENVIRONMENT.env_band[2]
    assert STRONGHOLD_ENVIRONMENT.env_high[2] < SPACE_ENVIRONMENT.env_high[2]


def test_solid_fragment_shader_includes_dawn_horizon_fog_without_name_collision() -> None:
    assert DAWN_GLSL in SOLID_FRAGMENT_SHADER
    assert "uniform float dawn_fog;" in SOLID_FRAGMENT_SHADER
    assert "float sunlight(" not in SOLID_FRAGMENT_SHADER
    assert "float sun_visibility(" in SOLID_FRAGMENT_SHADER


def test_only_the_solid_models_mirror_the_rooms_of_the_stronghold() -> None:
    assert ROOM_MIRROR_GLSL in SOLID_FRAGMENT_SHADER
    assert "if (gloss > 0.0)" in SOLID_FRAGMENT_SHADER  # Everything else must not pay for it
    assert "gloss" not in ROCK_FRAGMENT_SHADER


def test_clouds_use_baked_tiles_without_noise_in_each_frame() -> None:
    assert PERIODIC_NOISE_GLSL in CLOUD_BAKE_FRAGMENT_SHADER
    assert "uniform sampler2D cloud_map;" in CLOUD_FRAGMENT_SHADER
    assert "uniform sampler3D puff_map;" in CLOUD_FRAGMENT_SHADER
    assert "noise(" not in CLOUD_FRAGMENT_SHADER


def test_the_details_of_the_plains_come_from_baked_tiles() -> None:
    for shader in (SAND_BAKE_FRAGMENT_SHADER, GRASS_BAKE_FRAGMENT_SHADER):
        assert PERIODIC_NOISE_GLSL in shader  # Seamless
    assert "uniform sampler2D sand_map;" in GROUND_FRAGMENT_SHADER
    assert "uniform sampler2D grass_map;" in GROUND_FRAGMENT_SHADER
    assert "bool dry = " in GROUND_FRAGMENT_SHADER  # The noise of the coast is left out around the route


def test_small_puffs_of_the_clouds_cost_nothing_during_the_game() -> None:
    assert "uniform float fineness;" in CLOUD_FRAGMENT_SHADER
    for kind in ("small_puffs", "tiny_puffs"):
        body = CLOUD_FRAGMENT_SHADER.split(f"float {kind}(", 1)[1].split("}", 1)[0]
        assert "return fineness > 0.0 ?" in body


def test_the_squadron_falls_through_the_only_layer_of_clouds() -> None:
    world = GameWorld(stage="planet")
    bottom, top = (PLANET_SPHERE_CENTER.y + PLANET_SPHERE_RADIUS + height for height in CLOUD_HEIGHTS)
    heights = [frame.position.y for frame in world.rail.sample_frames]
    assert heights[0] > top + 2000.0  # High enough to look down on it
    assert min(heights) < bottom
    assert "cloud" not in GROUND_FRAGMENT_SHADER  # None is painted on the ground


def test_rock_shaders_use_baked_2d_tile_without_heavy_3d_loops() -> None:
    assert ROCK_TEX_SIZE >= 256
    assert "periodic_craters" in ROCK_BAKE_FRAGMENT_SHADER
    assert "periodic_noise" in ROCK_BAKE_FRAGMENT_SHADER
    assert ROCK_SURFACE_GLSL in ROCK_FRAGMENT_SHADER
    assert ROCK_SURFACE_GLSL in SOLID_FRAGMENT_SHADER
    assert "rock_planar_xz" in ROCK_FRAGMENT_SHADER
    assert "rock_triplanar" in ROCK_FRAGMENT_SHADER
    assert "uniform float rock_detail;" in SOLID_FRAGMENT_SHADER
    assert "flat out vec3 v_axis_x;" in ROCK_VERTEX_SHADER
    assert "flat out vec3 v_axis_x;" in SOLID_VERTEX_SHADER
    assert "for (int" not in ROCK_FRAGMENT_SHADER


def test_detailed_rock_and_boss_asteroid_are_finely_subdivided_and_smooth() -> None:
    points, faces = build_detailed_rock_shape(3)
    assert len(faces) == 1280
    assert all(0.50 < p.length() < 1.12 for p in points)
    sides: dict[tuple[int, int], int] = {}
    for i, j, k in faces:
        assert compute_face_normal(points[i], points[j], points[k]).dot(points[i] + points[j] + points[k]) > 0.0
        for edge in ((i, j), (j, k), (k, i)):
            sides[edge] = sides.get(edge, 0) + 1
    assert all(count == 1 and sides.get((q, p)) == 1 for (p, q), count in sides.items())

    rock = build_rock_mesh()
    assert rock.vertex_count == 1280 * 3
    boss = build_boss_asteroid_mesh()
    assert boss.vertex_count == 5120 * 3
    # Smooth shading: a triangle's three vertices have distinct normals rather than one flat face normal
    for mesh in (rock, boss):
        differing = 0
        for t in range(0, min(mesh.vertex_count, 300), 3):
            n0 = mesh.normals[t * 3 : t * 3 + 3]
            n1 = mesh.normals[(t + 1) * 3 : (t + 1) * 3 + 3]
            if any(abs(a - b) > 1e-4 for a, b in zip(n0, n1, strict=True)):
                differing += 1
        assert differing > 50


def test_moon_ground_runs_out_into_a_flat_plain_up_to_the_horizon() -> None:
    mesh = build_moon_floor_mesh(cols=12, rows=24)
    points = [Vec3(*mesh.positions[i : i + 3]) for i in range(0, len(mesh.positions), 3)]
    triangles = [points[i : i + 3] for i in range(0, len(points), 3)]
    assert all((b - a).cross(c - a).y > 0.0 for a, b, c in triangles)
    # Only the outer border of the plain belongs to a single triangle, so that there is no gap before it
    sides: dict[frozenset[tuple[float, ...]], int] = {}
    for a, b, c in triangles:
        for side in ((a, b), (b, c), (c, a)):
            key = frozenset(tuple(p) for p in side)
            sides[key] = sides.get(key, 0) + 1
    border = [p for key, count in sides.items() if count == 1 for p in key]
    assert border
    assert all(y == 0.0 and (abs(x) > 2000.0 or z > 2000.0 or z < -4000.0) for x, y, z in border)


def test_moon_floor_refines_crater_ridges_without_bloating_flat_basins() -> None:
    flat = build_moon_floor_mesh(cols=12, rows=24, ridges=())
    ridges = build_moon_crater_ridges(build_moon_rail(), random.Random(MOON_TERRAIN_SEED))
    ridged = build_moon_floor_mesh(cols=12, rows=24, ridges=ridges)
    assert ridged.vertex_count > flat.vertex_count
    # Full stage mesh stays compact because only crater ridges and steep walls are subdivided
    full = build_moon_floor_mesh(ridges=ridges)
    assert 25760 * 3 < full.vertex_count < 65000 * 3
