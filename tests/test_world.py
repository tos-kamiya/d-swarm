# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

from dswarm.input import InputState
from dswarm.world import BASE_SPEED, GameWorld


def test_world_descends_toward_planet() -> None:
    world = GameWorld()
    initial_y = world.player.world_pos.y
    initial_z = world.player.world_pos.z
    world.update(0.5, InputState(move_x=0.5, move_y=0.25))

    assert world.player.world_pos.y < initial_y
    assert world.player.world_pos.z < initial_z
    assert world.altitude < initial_y
    assert world.player.u > 0.0
    assert world.player.v > 0.0


def test_world_projects_shadow_onto_planet_at_mid_altitude() -> None:
    world = GameWorld()
    world.player.s = world.rail.total_length * 0.72
    world.update(0.05, InputState())
    assert world.player.shadow_hit is not None
    assert world.below_distance is not None
    assert world.below_distance > 0.0


def test_world_boost_and_brake() -> None:
    world = GameWorld()
    for _ in range(20):
        world.update(0.05, InputState(boost=True))
    assert world.player.speed > BASE_SPEED

    for _ in range(30):
        world.update(0.05, InputState(brake=True))
    assert world.player.speed < BASE_SPEED


def test_world_diagonal_aim_deflects_shots() -> None:
    world = GameWorld()
    for _ in range(15):
        world.update(0.05, InputState(aim_x=1.0, aim_y=0.5, fire=False))
    world.update(0.05, InputState(aim_x=1.0, aim_y=0.5, fire=True))

    friendly = [p for p in world.projectiles if p.friendly]
    assert friendly
    shot_dir = friendly[-1].velocity.normalize()
    assert shot_dir.dot(world.player.forward) > 0.75
    assert shot_dir.dot(world.player.right) > 0.25


def test_world_offscreen_enemies_activate_and_swoop_inward() -> None:
    world = GameWorld()
    flankers = [e for e in world.enemies if e.kind == "flank"]
    assert flankers
    enemy = flankers[0]
    assert enemy.active is False
    initial_abs_u = abs(enemy.spawn_u)
    assert initial_abs_u > world.rail.sample(enemy.s).u_half * 2.0

    # Advance player past trigger point and step simulation so enemy swoops inward toward combat lane
    world.player.s = enemy.trigger_s + 2.0
    for _ in range(15):
        world.update(0.05, InputState())
    assert enemy.active is True
    assert abs(enemy.u) < initial_abs_u
    assert enemy.s < enemy.base_s
