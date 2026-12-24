# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

from dswarm.input import InputState
from dswarm.squadron import (
    ATTACK_DAMAGE,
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
