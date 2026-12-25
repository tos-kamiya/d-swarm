# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

from dswarm.factory import CRANE_BASE_HALF, CRANES, JIB_HEIGHT, JIB_REACH, LOADED_HEIGHT, TRANSPORTERS
from dswarm.models import load_model
from dswarm.world import STRONGHOLD_OCULUS_RADIUS, STRONGHOLD_ORBIT_HEIGHT, GameWorld

FLIGHT_REACH = 7.5  # Of the player above and below the track


def test_factory_scenery_stands_clear_of_towers_hatch_and_flight_path() -> None:
    world = GameWorld(stage="stronghold")
    layer = world.stronghold_layers[0]
    towers = [(p.base.x, p.base.z, p.radius) for p in world.cover_pillars]
    assert LOADED_HEIGHT < STRONGHOLD_ORBIT_HEIGHT - FLIGHT_REACH
    assert JIB_HEIGHT - 2.5 > STRONGHOLD_ORBIT_HEIGHT + FLIGHT_REACH
    for i, cart in enumerate(TRANSPORTERS):
        half_x, half_z = cart.half_extents
        assert max(abs(cart.x) + half_x, abs(cart.z) + half_z) < layer.dome_radius
        gap = math.hypot(max(0.0, abs(cart.x) - half_x), max(0.0, abs(cart.z) - half_z))
        assert gap > STRONGHOLD_OCULUS_RADIUS
        assert all(abs(x - cart.x) > half_x + r or abs(z - cart.z) > half_z + r for x, z, r in towers)
        for other in TRANSPORTERS[:i]:
            wide_x, wide_z = other.half_extents
            assert abs(other.x - cart.x) > half_x + wide_x or abs(other.z - cart.z) > half_z + wide_z
        for crane in CRANES:
            reach_x, reach_z = half_x + CRANE_BASE_HALF, half_z + CRANE_BASE_HALF
            assert abs(crane.x - cart.x) > reach_x or abs(crane.z - cart.z) > reach_z
    for crane in CRANES:
        for step in range(-7, int(JIB_REACH) + 1):
            x, z = crane.x + math.sin(crane.yaw) * step, crane.z + math.cos(crane.yaw) * step
            assert max(abs(x), abs(z)) < layer.dome_radius
            assert all(max(abs(x - tx), abs(z - tz)) > r + 0.6 for tx, tz, r in towers)


def test_factory_models_fit_their_places_and_wear_the_colors_of_the_enemies() -> None:
    for name in ("crane", "transporter", "rocket_load", "crate_load"):
        model = load_model(name)
        names = {model.palette[slot].name for slot in model.slots}
        assert {"ceramic", "machine", "lamp"} <= names <= {"ceramic", "machine", "black", "lamp"}
        assert model.line_positions
        if name != "crane":
            assert max(model.positions[1::3]) <= LOADED_HEIGHT + 0.2
    crane = load_model("crane")
    assert math.isclose(max(crane.positions[2::3]), JIB_REACH, abs_tol=0.5)
    assert max(crane.positions[1::3]) < GameWorld(stage="stronghold").stronghold_layers[0].room_height


def test_room_models_have_the_size_of_their_rooms() -> None:
    hall, dome, shaft = GameWorld(stage="stronghold").stronghold_layers
    wall = load_model("hall_wall").positions
    assert math.isclose(max(wall[0::3]), hall.dome_radius, abs_tol=0.5)
    assert math.isclose(max(wall[1::3]), hall.room_height, abs_tol=0.01)
    vault = load_model("dome_wall").positions
    assert math.isclose(max(vault[1::3]), dome.room_height, abs_tol=0.7)
    assert math.isclose(max(math.hypot(x, z) for x, z in zip(vault[0::3], vault[2::3], strict=True)), 88.0, abs_tol=1.0)
    band = load_model("shaft_wall").positions
    assert shaft.room_height % 18.0 == 0.0
    assert math.isclose(max(band[0::3]), shaft.dome_radius, abs_tol=1.0)
