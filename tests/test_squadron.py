# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools
from dataclasses import replace

from dswarm.input import InputState
from dswarm.squadron import (
    ATTACK_DAMAGE,
    CLOUD_HEAL,
    CLOUD_HEAL_SMALL,
    CLOUD_KILLS,
    COLLISION_DAMAGE,
    DEBRIEF_TIME,
    PLAYER_MAX_HP,
    REPAIR_ABSORB_TIME,
    REPAIR_DOCK_TIME,
    REPAIR_HP_LOSS,
    SquadronState,
    needs_wingman_repair,
    repair_voxel_motion,
)
from dswarm.world import STAGE_ORDER, GameWorld


def _clear_space_stage(world: GameWorld) -> None:
    world.enemies.clear()
    world.projectiles.clear()
    world.space_cleared = True
    for _ in range(int(DEBRIEF_TIME / 0.05) + 2):
        world.update(0.05, InputState())


def test_attacks_hurt_much_more_than_collisions() -> None:
    assert ATTACK_DAMAGE >= 3 * COLLISION_DAMAGE
    world = GameWorld(stage="space")
    world._damage_player_by_collision("obstacle")  # noqa: SLF001
    assert world.player.hp == PLAYER_MAX_HP - COLLISION_DAMAGE
    # A scrape protects against further scrapes, but not against a shot
    world._damage_player_by_collision("obstacle")  # noqa: SLF001
    world._damage_player("shot")  # noqa: SLF001
    assert world.player.hp == PLAYER_MAX_HP - COLLISION_DAMAGE - ATTACK_DAMAGE
    assert [(e.cause, e.source) for e in world.damage_log] == [("collision", "obstacle"), ("attack", "shot")]


def test_running_out_of_hp_fails_the_stage_until_it_is_restarted() -> None:
    world = GameWorld(stage="space", squadron=SquadronState(hp=ATTACK_DAMAGE, wingmen=3))
    assert len(world.wingmen) == 3
    world._damage_player("shot")  # noqa: SLF001
    assert world.mission_failed
    s_before = world.player.s
    world.update(0.05, InputState())
    assert world.player.s == s_before
    world.reset()
    assert not world.mission_failed
    # The retry starts with what the squadron had when it entered the stage
    assert world.player.hp == ATTACK_DAMAGE
    assert len(world.wingmen) == 3


def test_wingman_is_spent_on_repairs_after_heavy_damage() -> None:
    world = GameWorld(stage="space")
    world.player.hp = PLAYER_MAX_HP - REPAIR_HP_LOSS
    _clear_space_stage(world)
    assert world.debrief is not None
    assert world.debrief.repaired
    assert world.debrief.is_ready_for_next_stage
    assert world.squadron_after_stage() == SquadronState(hp=PLAYER_MAX_HP, wingmen=4)
    next_world = GameWorld(stage="asteroid", squadron=world.squadron_after_stage())
    assert len(next_world.wingmen) == 4


def test_light_damage_or_no_wingmen_means_no_repair() -> None:
    light = GameWorld(stage="space")
    light.player.hp = PLAYER_MAX_HP - REPAIR_HP_LOSS + 1
    _clear_space_stage(light)
    assert light.squadron_after_stage() == SquadronState(hp=PLAYER_MAX_HP - REPAIR_HP_LOSS + 1, wingmen=5)

    alone = GameWorld(stage="space", squadron=SquadronState(hp=10, wingmen=0))
    assert alone.wingmen == []
    _clear_space_stage(alone)
    assert alone.squadron_after_stage() == SquadronState(hp=10, wingmen=0)
    assert not needs_wingman_repair(10, 0)


def test_every_stage_runs_without_wingmen() -> None:
    for stage in STAGE_ORDER:
        world = GameWorld(stage=stage, squadron=SquadronState(wingmen=0))
        for _ in range(60):
            world.update(0.05, InputState())
        assert world.wingmen == []
    # The anti-ship salvo of the fleet has no wingmen left to graze
    fleet = GameWorld(stage="fleet", squadron=SquadronState(wingmen=1))
    fleet.invincible = True
    first = fleet.station_cylinders[0]
    fleet.player.s = first.s_start - 260.0
    while not fleet.fleet_gun_beams and fleet.player.s < first.s_start:
        fleet.update(0.05, InputState())
    assert fleet.fleet_gun_beams


def test_repairing_wingman_docks_alongside_then_dissolves_while_hp_returns() -> None:
    assert REPAIR_DOCK_TIME + REPAIR_ABSORB_TIME < DEBRIEF_TIME
    world = GameWorld(stage="space")
    world.player.hp = 20
    world.enemies.clear()
    world.space_cleared = True
    while world.repair_wingman is None:
        assert len(world.wingmen) == 5
        assert world.player.hp == 20
        world.update(0.05, InputState())
    # It stops beside the player instead of overlapping it, and no longer counts as a wingman
    assert 2.5 < (world.repair_wingman.position - world.player.world_pos).length() < 5.0
    assert len(world.wingmen) == world.wingmen_left == 4
    hps = [world.player.hp]
    while world.repair_wingman is not None:
        world.update(0.05, InputState())
        hps.append(world.player.hp)
    assert hps == sorted(hps)
    assert len(set(hps)) > 10
    assert hps[-1] == PLAYER_MAX_HP


def test_repair_voxels_come_loose_then_vanish_into_the_player_one_by_one() -> None:
    assert repair_voxel_motion(0.0, 0.5) == (0.0, 0.0, 1.0)
    first, last = repair_voxel_motion(0.5, 0.0), repair_voxel_motion(0.5, 1.0)
    assert first[0] == last[0] == 1.0
    assert first[1] > last[1] == 0.0
    assert first[2] < last[2]
    assert all(repair_voxel_motion(1.0, order)[1:] == (1.0, 0.0) for order in (0.0, 0.5, 1.0))


def _destroy_enemy_at(world: GameWorld, ahead: float, u: float, *, max_hp: int = 2) -> None:
    enemy = world.enemies[0]
    enemy.alive = enemy.active = True
    enemy.hp = 1
    enemy.max_hp = max_hp
    enemy.position = world.player.world_pos + world.player.forward * ahead + world.player.right * u
    world.supply_carrier = None
    world._supply_mark_delay = 0.0  # noqa: SLF001
    world._update_supply_carrier(0.05)  # noqa: SLF001
    world._apply_damage_to_enemy(enemy, damage=1, from_wingman=False)  # noqa: SLF001


def _quiet_world() -> GameWorld:
    world = GameWorld(stage="space")
    world.update(0.05, InputState())
    del world.enemies[1:]
    world.beacons.clear()
    world.wingmen.clear()
    world.supply_carrier = None
    world._kills_until_cloud = 0  # noqa: SLF001
    return world


def test_only_enemies_within_reach_leave_repair_clouds() -> None:
    world = _quiet_world()
    for ahead, u in ((40.0, 30.0), (40.0, -30.0), (5.0, 0.0), (200.0, 0.0), (-10.0, 0.0)):
        _destroy_enemy_at(world, ahead, u)
    assert world.repair_clouds == []
    _destroy_enemy_at(world, 40.0, 3.0)
    assert len(world.repair_clouds) == 1
    # The next one takes about 20 more
    for _ in range(CLOUD_KILLS[0]):
        _destroy_enemy_at(world, 40.0, 3.0)
    assert len(world.repair_clouds) == 1
    for _ in range(CLOUD_KILLS[1] - CLOUD_KILLS[0] + 1):
        _destroy_enemy_at(world, 40.0, 3.0)
    assert len(world.repair_clouds) == 2


def test_flying_through_a_repair_cloud_restores_some_hp_gradually() -> None:
    assert CLOUD_HEAL_SMALL < CLOUD_HEAL <= PLAYER_MAX_HP * 0.1
    for start_hp, max_hp, expected in ((50, 2, 50 + CLOUD_HEAL), (50, 1, 50 + CLOUD_HEAL_SMALL), (95, 2, 100)):
        world = _quiet_world()
        world.player.hp = start_hp
        _destroy_enemy_at(world, 30.0, 0.0, max_hp=max_hp)
        place = world.repair_clouds[0].position
        hps = [world.player.hp]
        while world.repair_clouds:
            if world.repair_clouds[0].absorb_age is None:
                assert world.repair_clouds[0].position == place  # Stays where the enemy was
            world.update(0.05, InputState())
            hps.append(world.player.hp)
            assert world.elapsed < 10.0
        assert hps == sorted(hps)
        assert hps[-1] == expected
        assert max(b - a for a, b in itertools.pairwise(hps)) < CLOUD_HEAL


def test_missed_repair_cloud_is_lost() -> None:
    world = _quiet_world()
    world.player.hp = 50
    _destroy_enemy_at(world, 30.0, 5.0)
    for _ in range(60):
        world.update(0.05, InputState())
    assert world.repair_clouds == []
    assert world.player.hp == 50


def test_supply_carrier_is_marked_before_it_is_destroyed() -> None:
    world = _quiet_world()
    enemy = world.enemies[0]
    enemy.active = True
    ahead = world.player.world_pos + world.player.forward * 60.0
    enemy.position = ahead + world.player.right * 30.0
    world._update_supply_carrier(0.05)  # noqa: SLF001
    assert world.supply_carrier is enemy
    assert not world.supply_ready  # Its cloud would be out of reach
    enemy.position = ahead
    world._update_supply_carrier(0.05)  # noqa: SLF001
    assert world.supply_carrier is enemy
    assert world.supply_ready
    world._apply_damage_to_enemy(enemy, damage=enemy.hp, from_wingman=True)  # noqa: SLF001
    assert world.supply_carrier is None
    assert [cloud.position for cloud in world.repair_clouds] == [ahead]


def test_wingmen_leave_the_supply_carrier_to_the_player() -> None:
    world = GameWorld(stage="space")
    world.update(0.05, InputState())
    del world.enemies[1:]
    enemy = world.enemies[0]
    enemy.active = True
    enemy.kind = "flank"
    enemy.s = world.player.s + 40.0
    enemy.position = world.player.world_pos + world.player.forward * 40.0
    for wingman in world.wingmen:
        wingman.fire_cooldown = 0.0
    world.projectiles.clear()
    world.supply_carrier = enemy
    world._update_wingman_fire(0.05)  # noqa: SLF001
    assert world.projectiles == []
    world.supply_carrier = None
    world._update_wingman_fire(0.05)  # noqa: SLF001
    assert world.projectiles


def test_supply_marker_does_not_hop_between_enemies() -> None:
    world = _quiet_world()
    first = world.enemies[0]
    first.active = True
    p = world.player
    first.position = p.world_pos + p.forward * 60.0
    world._update_supply_carrier(0.05)  # noqa: SLF001
    second = replace(first, enemy_id=first.enemy_id + 1000)
    world.enemies.append(second)
    # The marked one leaves the player's reach while its neighbour is well within
    first.position = p.world_pos + p.forward * 60.0 + p.right * 30.0
    world._update_supply_carrier(0.05)  # noqa: SLF001
    assert world.supply_carrier is first
    assert not world.supply_ready
    # Once it is gone, the next one is marked only after a pause
    first.position = p.world_pos - p.forward * 10.0
    world._update_supply_carrier(0.05)  # noqa: SLF001
    assert world.supply_carrier is None
    for _ in range(20):
        world._update_supply_carrier(0.05)  # noqa: SLF001
    assert world.supply_carrier is second
