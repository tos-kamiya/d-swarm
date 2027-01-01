# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from itertools import pairwise

from dswarm.cover import COLUMN_RADIUS, GUN_COLUMN_NOTCHES, GUN_COLUMN_RADIUS
from dswarm.geometry import (
    PLANET_CENTER_Z,
    WARSHIP_FACETS,
    WARSHIP_PLATES,
    PlanetSurface,
    build_prototype_obstacles,
    build_tower_field,
    warship_hull_radius,
)
from dswarm.models import (
    SolidModel,
    build_model_voxels,
    build_pillar_rows,
    build_tower_field_model,
    load_model,
    parse_model,
)
from dswarm.opening import DECK_RADIUS, LIFT_DEPTH
from dswarm.rail import build_prototype_rail
from dswarm.tuning import STATION_RADIUS, STATION_SEGMENT_LENGTH, STRONGHOLD_VAULT_HEIGHT, STRONGHOLD_WALL_HEIGHT
from dswarm.world import GameWorld

ARMORED_SHIPS = (
    "gunship",
    "mining_ship",
    "carrier",
    "ironclad",
    "split_wedge",
    "hatch_bay",
    "hatch_bay_single",
    "hatch_door",
    "hatch_door_single",
)


def test_ship_models_are_well_formed() -> None:
    for name in ("player", "wingman"):
        _check_model(load_model(name))


def _check_model(model: SolidModel) -> None:
    assert len(model.positions) == len(model.normals) == model.vertex_count * 3
    assert len(model.vertex_colors()) == model.vertex_count * 3
    assert len(model.vertex_surfaces()) == model.vertex_count * 4
    assert max(model.indices) < model.vertex_count
    assert len(model.indices) % 3 == 0
    for i in range(0, len(model.normals), 3):
        assert math.isclose(math.hypot(*model.normals[i : i + 3]), 1.0, abs_tol=1e-3)
    # The parts split up all triangles without gaps
    end = 0
    for first, count in sorted(model.parts.values()):
        assert first == end
        end = first + count
    assert end == len(model.indices)


def test_ship_models_face_forward_with_glowing_engines_at_the_rear() -> None:
    for name in ("player", "wingman"):
        model = load_model(name)
        engine = next(i for i, m in enumerate(model.palette) if m.name == "engine")
        assert model.palette[engine].glow > 0.0
        engine_z = [model.positions[i * 3 + 2] for i, slot in enumerate(model.slots) if slot == engine]
        assert engine_z
        assert min(engine_z) > 0.5  # The game's ships fly toward -Z
        assert min(model.positions[2::3]) < -0.9
        assert math.isclose(max(model.positions[0::3]), -min(model.positions[0::3]), abs_tol=1e-3)


def test_enemy_models_are_well_formed_and_carry_guide_lines() -> None:
    for name in (
        "fighter",
        "chain",
        "charger",
        "spiral",
        "beacon",
        "generator",
        "boss",
        "crab",
        "mining_robot",
        "mass_driver",
        "tank",
        "springer",
        "laser_cannon",
        "moon_tower",
        "turret",
        "small_turret",
        "heavy_turret",
        "hatch_drone",
        "leech",
        "bomber",
        "howitzer",
        "siege_mortar",
        "warden",
        "crusher",
        "overmind",
        "boss_pod",
        *ARMORED_SHIPS,
    ):
        model = load_model(name)
        _check_model(model)
        assert model.line_positions
        assert len(model.line_positions) == len(model.line_colors)
        assert len(model.line_positions) % 6 == 0
        names = {model.palette[slot].name for slot in model.slots}
        assert {"armor" if name in ARMORED_SHIPS else "ceramic", "machine", "lamp"} <= names
        # Only the fighters parked in the carrier are pale, so that units stand out against the hulls
        assert name not in ARMORED_SHIPS or ("ceramic" in names) == (name == "carrier")
        assert ("rock" in names) == (name in ("beacon", "boss", "mining_robot", "mass_driver", "mining_ship"))


def test_unarmed_models_are_bare_metal_and_tower_parts_fit_their_targets() -> None:
    for name in ("refinery", "collector", "repair_ship", "repair_bot", "repair_pillar"):
        model = load_model(name)
        _check_model(model)
        assert model.line_positions
        names = {model.palette[slot].name for slot in model.slots}
        assert {"steel", "machine", "lamp"} <= names
        assert "ceramic" not in names
    for name, half_width, half_height in (("tower_panel", 4.05, 3.6), ("tower_pillar", 2.05, 2.65)):
        model = load_model(name)
        _check_model(model)
        assert model.line_positions
        assert math.isclose(max(model.positions[0::3]), half_width, abs_tol=0.2)
        assert math.isclose(max(model.positions[1::3]), half_height, abs_tol=0.1)
    for name in ("tank", "springer"):
        assert min(load_model(name).positions[1::3]) > -0.01  # Stands on the ground


def test_energy_towers_fill_their_obstacles() -> None:
    towers = [o for o in build_prototype_obstacles(build_prototype_rail()) if o.kind == "tower"]
    model = load_model("energy_tower")
    for name in ("energy_tower", "energy_base", "siege_reserve", "siege_fortress", "siege_core", "siege_shutters"):
        _check_model(load_model(name))
    assert {model.palette[slot].name for slot in model.slots} == {"black", "lamp"}
    assert math.isclose(max(model.positions[0::3]), 2.4, abs_tol=0.01)
    assert math.isclose(max(model.positions[1::3]), 0.0, abs_tol=0.01)
    planet = PlanetSurface()
    for tower in towers:
        top = tower.position.y + tower.half_extents.y
        scale = tower.half_extents.x / 2.4
        assert top + min(model.positions[1::3]) * scale < planet.height_at(tower.position.x, tower.position.z) - 1.0


def test_hall_towers_fill_the_first_room_of_the_stronghold() -> None:
    world = GameWorld(stage="stronghold")
    tower = world.cover_pillars[0]
    assert tower.kind == "tower"
    model = load_model("hall_tower")
    _check_model(model)
    assert model.line_positions
    assert {model.palette[slot].name for slot in model.slots} == {"black", "lamp"}
    assert math.isclose(min(model.positions[1::3]), 0.0, abs_tol=0.05)
    assert math.isclose(max(model.positions[1::3]), tower.height, abs_tol=0.05)
    # Between the plinths, the monolith is as wide as the obstacle
    middle = [i for i in range(model.vertex_count) if 1.0 < model.positions[i * 3 + 1] < tower.height - 1.0]
    for axis in (0, 2):
        assert math.isclose(max(model.positions[i * 3 + axis] for i in middle), tower.radius, abs_tol=0.01)


def test_columns_fill_their_obstacles_and_leave_room_for_the_guns() -> None:
    height = STRONGHOLD_WALL_HEIGHT + STRONGHOLD_VAULT_HEIGHT
    for name, radius in (("column", COLUMN_RADIUS), ("gun_column", GUN_COLUMN_RADIUS)):
        model = load_model(name)
        _check_model(model)
        assert model.line_positions
        assert {model.palette[slot].name for slot in model.slots} == {"armor", "machine", "black", "lamp"}
        points = list(zip(*(model.positions[axis::3] for axis in range(3)), strict=True))
        assert math.isclose(max(math.hypot(x, z) for x, _, z in points), radius, abs_tol=0.05)
        assert math.isclose(min(y for _, y, _ in points), 0.0, abs_tol=0.05)
        assert math.isclose(max(y for _, y, _ in points), height, abs_tol=0.05)
        if name == "gun_column":
            for low, high in GUN_COLUMN_NOTCHES:
                assert max(z for _, y, z in points if low + 0.1 < y < high - 0.1) < 0.1


def test_attacking_enemies_face_backward_with_engines_behind() -> None:
    for name in ("fighter", "chain", "charger"):
        model = load_model(name)
        lamp = next(i for i, m in enumerate(model.palette) if m.name == "lamp")
        # Enemies face +Z, against the ships of the player
        assert max(model.positions[2::3]) > 1.2
        assert min(model.positions[i * 3 + 2] for i, slot in enumerate(model.slots) if slot == lamp) < -0.8


def test_only_player_carries_missiles() -> None:
    player_missiles = [part for part in load_model("player").parts if part.startswith("missile")]
    assert len(player_missiles) == 6
    assert set(load_model("wingman").parts) == {"hull"}


def test_wingman_voxels_cover_the_model() -> None:
    model = load_model("wingman")
    size = 0.24
    voxels = build_model_voxels(model, size)
    assert 60 < len(voxels) < 400
    assert math.isclose(max(v.x for v, _ in voxels), max(model.positions[0::3]), abs_tol=size)
    assert len({color for _, color in voxels}) > 2


def test_ships_follow_the_hull_that_units_stand_on() -> None:
    for name in ("gunship", "repair_ship", "mining_ship", "carrier", "ironclad"):
        model = load_model(name)
        points = [model.positions[i : i + 3] for i in range(0, len(model.positions), 3)]
        assert math.isclose(min(z for _, _, z in points), -STATION_SEGMENT_LENGTH, abs_tol=0.5)
        for x, y, z in points:
            if z < -2.0:
                surface = warship_hull_radius(-z, math.atan2(y, x), STATION_RADIUS, STATION_SEGMENT_LENGTH)
                # The squadron keeps more distance from the hull than this
                assert math.hypot(x, y) < surface + 1.3
        # Turrets and crabs stand on this profile, so that every plate must lie on it
        gaps: dict[tuple[int, int], float] = {}
        for x, y, z in points:
            angle = math.atan2(y, x) % math.tau
            frac = -z / STATION_SEGMENT_LENGTH
            row = next((i for i, plate in enumerate(WARSHIP_PLATES) if frac <= plate[0]), None)
            if z > -0.5 or row is None:
                continue
            cell = (row, int(angle / math.tau * WARSHIP_FACETS) % WARSHIP_FACETS)
            surface = warship_hull_radius(-z, angle, STATION_RADIUS, STATION_SEGMENT_LENGTH)
            gaps[cell] = min(gaps.get(cell, math.inf), abs(math.hypot(x, y) - surface))
        assert len(gaps) == len(WARSHIP_PLATES) * WARSHIP_FACETS
        assert max(gaps.values()) < 0.15


def test_split_wedge_is_centered_on_the_x_axis() -> None:
    model = load_model("split_wedge")
    angles = [
        math.atan2(model.positions[i + 1], model.positions[i])
        for i in range(0, len(model.positions), 3)
        if math.hypot(model.positions[i], model.positions[i + 1]) > 10.0
    ]
    assert math.isclose(min(angles), -math.pi / 4, abs_tol=0.03)
    assert math.isclose(max(angles), math.pi / 4, abs_tol=0.03)


def test_pillar_rows_reach_their_tips() -> None:
    pillar = load_model("repair_pillar")
    rows = build_pillar_rows(pillar, [(10.0, 0.4, 58.0), (30.0, 2.0, 23.0)], 16.5)
    _check_model(rows)
    assert rows.vertex_count == 2 * pillar.vertex_count
    half = len(rows.positions) // 2
    for part, s_local, angle, tip in (
        (rows.positions[:half], 10.0, 0.4, 58.0),
        (rows.positions[half:], 30.0, 2.0, 23.0),
    ):
        along = [part[i] * math.cos(angle) + part[i + 1] * math.sin(angle) for i in range(0, half, 3)]
        assert math.isclose(max(along), tip, abs_tol=1e-3)
        assert math.isclose(min(along), 16.5, abs_tol=1e-3)
        assert all(abs(z + s_local) < 1.0 for z in part[2::3])


def test_other_files_are_rejected() -> None:
    message = ""
    try:
        parse_model(b"something else")
    except ValueError as error:
        message = str(error)
    assert "not a dswarm model" in message


def test_hex_carrier_has_two_independent_clamps_on_each_deck() -> None:
    model = load_model("hex_carrier")
    _check_model(model)
    lifts = {f"lift_{n:02}" for n in range(1, 4)}
    hatches = {f"hatch_{n:02}_{side}" for n in range(1, 4) for side in ("port", "starboard")}
    shafts = {f"shaft_{n:02}" for n in range(1, 4)}
    assert set(model.parts) == {"hull"} | lifts | shafts | hatches | {
        f"clamp_{deck:02}_{side}" for deck in range(1, 4) for side in ("port", "starboard")
    }
    for deck in range(3):
        angle = math.tau * deck / 3
        for side, sign in (("port", -1), ("starboard", 1)):
            first, count = model.parts[f"clamp_{deck + 1:02}_{side}"]
            assert count > 0
            for i in model.indices[first : first + count]:
                x, y, z = model.positions[3 * i : 3 * i + 3]
                assert sign * (x * math.cos(angle) - y * math.sin(angle)) > 0
                assert math.isclose(x * math.sin(angle) + y * math.cos(angle), 16.48, abs_tol=0.38)
                assert math.isclose(z, 24.0, abs_tol=1.0)


def test_clamps_are_bodies_of_many_facets_with_room_for_the_wing_between_their_jaws() -> None:
    model = load_model("hex_carrier")
    wing_tip = max(load_model("player").positions[::3])
    for deck in range(3):
        for side, sign in (("port", -1), ("starboard", 1)):
            corners = _on_deck(model, f"clamp_{deck + 1:02}_{side}", deck)
            faces = [corners[i : i + 3] for i in range(0, len(corners), 3)]
            assert len(faces) > 150
            jaws = [r for _, x, r, z in corners if sign * x < wing_tip and abs(z - 23.93) < 0.32]
            # Both jaws reach over the tip of the wing, one above and one below it
            assert min(jaws) < 16.54
            assert max(jaws) > 16.66
            assert not any(16.545 < r < 16.66 for r in jaws)


def test_hex_carrier_ends_at_the_three_open_deck_edges() -> None:
    positions = load_model("hex_carrier").positions
    points = list(zip(positions[::3], positions[1::3], positions[2::3], strict=True))
    bow = min(z for _, _, z in points)
    assert math.isclose(max(z for _, _, z in points) - bow, 138, abs_tol=0.5)
    # The small blue edge lights project 2 cm beyond the steel.
    assert math.isclose(bow, -36.5, abs_tol=0.025)
    # Only the decks and their supports extend past the forward bulkhead.
    assert all(math.hypot(x, y) > 10 for x, y, z in points if z < 10.9)
    for deck in range(3):
        angle = deck * math.tau / 3
        assert any(
            math.isclose(z, bow, abs_tol=0.025)
            and math.isclose(y * math.cos(angle) + x * math.sin(angle), 16, abs_tol=0.01)
            for x, y, z in points
        )


def _on_deck(model: SolidModel, part: str, deck: int) -> list[tuple[str, float, float, float]]:
    """Return material, place across the deck, distance from the axis, and z of the corners of a part."""
    first, count = model.parts[part]
    angle = deck * math.tau / 3
    corners = []
    for i in model.indices[first : first + count]:
        x, y, z = model.positions[i * 3 : i * 3 + 3]
        across = x * math.cos(angle) - y * math.sin(angle)
        corners.append((model.palette[model.slots[i]].name, across, x * math.sin(angle) + y * math.cos(angle), z))
    return corners


def test_carrier_elevators_are_low_boxes_with_floors_level_with_the_deck() -> None:
    model = load_model("hex_carrier")
    ships = [load_model(name) for name in ("player", "wingman")]
    ship_top = DECK_RADIUS + max(max(ship.positions[1::3]) for ship in ships)
    ship_side = max(max(ship.positions[::3]) for ship in ships)
    for deck in range(3):
        corners = _on_deck(model, f"lift_{deck + 1:02}", deck)
        assert "sheet" in {material for material, *_ in corners}
        assert any(material == "floor" and math.isclose(r, 16, abs_tol=0.01) for material, _, r, _ in corners)
        assert all(math.isclose(z, 35, abs_tol=4) for *_, z in corners)
        # The roof is right above the ships
        assert ship_top < max(r for _, _, r, _ in corners) < ship_top + 0.3
        # Only the piston rods reach below the floor
        assert all(r > (9.7 if material == "steel" else 15.7) for material, _, r, _ in corners)
        # Nothing closes the passage toward the bow
        for i in range(0, len(corners), 3):
            face = corners[i : i + 3]
            across = [x for _, x, _, _ in face]
            heights = [r for _, _, r, _ in face]
            if all(z < 32 for *_, z in face) and min(across) < ship_side and max(across) > -ship_side:
                assert max(heights) < 16.2 or min(heights) > ship_top


def test_carrier_shafts_have_low_numbered_roofs_over_the_elevators() -> None:
    model = load_model("hex_carrier")
    for deck in range(3):
        car = _on_deck(model, f"lift_{deck + 1:02}", deck)
        shaft = _on_deck(model, f"shaft_{deck + 1:02}", deck)
        # The roof is about as high as the plates beside it, at 17.35, and has the number on it
        assert math.isclose(max(r for _, _, r, _ in shaft), 17.35, abs_tol=0.2)
        assert all(r > 17.4 for material, _, r, _ in shaft if material == "ceramic")
        assert any(material == "ceramic" for material, *_ in shaft)
        # The car moves below the roof and between the walls
        assert max(r for _, _, r, _ in car) < min(r for material, _, r, _ in shaft if material == "armor")
        assert max(abs(x) for _, x, _, _ in car) < min(abs(x) for material, x, r, _ in shaft if material == "steel")
        # The lowered car is out of the way below the deck
        assert max(r for _, _, r, _ in car) - LIFT_DEPTH < 15.24


def test_nothing_on_the_catapult_is_in_the_way_of_the_ships_and_clamps() -> None:
    carrier, catapult = load_model("hex_carrier"), load_model("catapult")
    _check_model(catapult)
    # The details are only on the first deck, where the camera rides along above the coil frames
    for model in (carrier, catapult):
        assert max(r for _, x, r, z in _on_deck(model, "hull", 0) if abs(x) < 5 and z < 21) < 17.7
    for model, deck in ((carrier, 0), (carrier, 1), (carrier, 2), (catapult, 0)):
        corners = _on_deck(model, "hull", deck)
        # Along the rails, from ahead of the launch shoe to the lip
        faces = [corners[i : i + 3] for i in range(0, len(corners), 3)]
        faces = [face for face in faces if all(z < 21 for *_, z in face) and max(r for _, _, r, _ in face) > 16.13]
        for side, low, high in ((1.95, 16.13, 17.1), (2.13, 16.13, 16.48)):
            for face in faces:
                across = [x for _, x, _, _ in face]
                heights = [r for _, _, r, _ in face]
                assert min(across) > side or max(across) < -side or min(heights) >= high or max(heights) <= low
        lamps = {
            round(z) for material, x, r, z in corners if material.startswith("lamp") and 2 < abs(x) < 2.5 and r > 16.9
        }
        assert model is carrier or len(lamps) >= 14  # They rush past the camera


def test_recovery_hatches_span_the_inner_runways() -> None:
    model = load_model("hex_carrier")
    for deck in range(3):
        angle = deck * math.tau / 3
        for side, sign in (("port", -1), ("starboard", 1)):
            start, count = model.parts[f"hatch_{deck + 1:02}_{side}"]
            points = [model.positions[i * 3 : i * 3 + 3] for i in model.indices[start : start + count]]
            lateral = [sign * (x * math.cos(angle) - y * math.sin(angle)) for x, y, _ in points]
            radial = [x * math.sin(angle) + y * math.cos(angle) for x, y, _ in points]
            assert math.isclose(min(lateral), 0, abs_tol=0.001)
            assert math.isclose(max(lateral), 3, abs_tol=0.001)
            assert math.isclose(max(radial), 14.45, abs_tol=0.01)
            assert all(math.isclose(z, 12.5, abs_tol=0.5) for _, _, z in points)


def test_tower_field_surrounds_the_shaft_but_leaves_the_route_free() -> None:
    route = [f.position for f in build_prototype_rail().sample_frames if f.position.y < 120.0]
    towers = build_tower_field(route)
    assert 300 < len(towers) < 700
    # Fewer and fewer of them stand on the same area away from the shaft
    rings = [0] * 4
    for t in towers:
        rings[min(3, int(math.hypot(t.x, t.z - PLANET_CENTER_Z) / 360.0))] += 1
    densities = [count / (2 * i + 1) for i, count in enumerate(rings)]
    assert all(outer < inner * 0.6 for inner, outer in pairwise(densities))
    # All around the shaft, though the sea cuts it short on the left
    for turn in range(8):
        sector = [t for t in towers if int(math.atan2(t.z - PLANET_CENTER_Z, t.x) % math.tau / (math.tau / 8)) == turn]
        assert len(sector) > 15
    assert all(math.hypot(t.x - p.x, t.z - p.z) >= 30.0 for t in towers for p in route)
    # Those that the squadron comes near while they fade out are all real
    plains = [p for p in route if p.z > PLANET_CENTER_Z + 500.0]
    assert all(math.hypot(t.x - p.x, t.z - p.z) >= 170.0 for t in towers for p in plains)

    model = build_tower_field_model(towers, load_model("energy_tower"), -65.0)
    assert len(model.indices) // 3 == len(towers) * 12
    planet = PlanetSurface()
    assert all(-65.0 < planet.height_at(t.x, t.z) < t.top - 15.0 for t in towers)
