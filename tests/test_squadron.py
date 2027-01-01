# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

from pyglet.math import Vec3

from dswarm.entities import Projectile, StageId, SupplyCarrier, VoxelBurst
from dswarm.input import InputState
from dswarm.squadron import (
    ATTACK_DAMAGE,
    COLLISION_DAMAGE,
    DEBRIEF_TIME,
    PLAYER_MAX_HP,
    REPAIR_ABSORB_START,
    REPAIR_ABSORB_TIME,
    REPAIR_DOCK_TIME,
    REPAIR_HP_LOSS,
    SUPPLY_HEAL,
    SUPPLY_HEAL_SMALL,
    SUPPLY_KILLS,
    VOXEL_BURST_TIME,
    SquadronState,
    needs_wingman_repair,
    repair_voxel_motion,
    wrap_around,
)
from dswarm.tuning import (
    END_MARGIN_S,
    MISSILE_CAPACITY,
    MISSILE_RESPAWN_BONUS,
    SCORE_POPUP_TIME,
    SPEED_BONUS,
    SPEED_BONUS_TIME,
    STAGE_ORDER,
)
from dswarm.world import GameWorld


def _clear_space_stage(world: GameWorld) -> None:
    world.enemies.clear()
    world.projectiles.clear()
    world.space_cleared = True
    for _ in range(int(DEBRIEF_TIME / 0.05) + 2):
        world.update(0.05, InputState())


def test_attacks_hurt_much_more_than_collisions() -> None:
    assert ATTACK_DAMAGE >= 3 * COLLISION_DAMAGE
    world = GameWorld(stage="space")
    world.damage_player_by_collision("obstacle")
    assert world.player.hp == PLAYER_MAX_HP - COLLISION_DAMAGE
    # A scrape protects against further scrapes, but not against a shot
    world.damage_player_by_collision("obstacle")
    world.damage_player("shot")
    assert world.player.hp == PLAYER_MAX_HP - COLLISION_DAMAGE - ATTACK_DAMAGE
    assert [(e.cause, e.source) for e in world.damage_log] == [("collision", "obstacle"), ("attack", "shot")]


def test_last_ship_lost_fails_the_stage_until_it_is_restarted() -> None:
    world = GameWorld(stage="space", squadron=SquadronState(hp=ATTACK_DAMAGE, wingmen=0))
    assert not world.wingmen
    world.damage_player("shot")
    assert world.mission_failed
    s_before = world.player.s
    world.update(0.05, InputState())
    assert world.player.s == s_before
    world.reset()
    assert not world.mission_failed
    # The retry starts with what the squadron had when it entered the stage
    assert world.player.hp == ATTACK_DAMAGE
    assert not world.wingmen


def test_score_adds_up_over_the_stages_and_a_retry_takes_back_that_of_the_stage() -> None:
    world = GameWorld(stage="space")
    world.player.score += 500
    assert world.stage_score == 500
    next_world = GameWorld(stage="asteroid", squadron=world.squadron_after_stage())
    assert next_world.player.score == 500
    assert next_world.stage_score == 0
    next_world.player.score += 120
    assert next_world.stage_score == 120
    next_world.reset()
    assert next_world.player.score == 500
    assert next_world.stage_score == 0


def test_points_show_for_a_moment_where_the_player_destroys_a_target() -> None:
    world = GameWorld(stage="space", seed=1)
    own, shared = world.beacons[:2]
    world.damage.damage_target(shared, damage=shared.hp, from_wingman=True)
    assert world.player.score == 100
    assert not world.score_popups  # The points of the wingmen only count
    world.damage.damage_target(own, damage=own.hp, from_wingman=False)
    assert world.player.score == 300
    assert [popup.points for popup in world.score_popups] == [200]
    assert world.score_popups[0].place.z < 0.0  # In front of the camera
    distance = (own.position - world.camera.position).length()
    assert abs(world.score_popups[0].place.length() - distance) < 1e-3
    for _ in range(round(SCORE_POPUP_TIME / 0.05) + 1):
        world.update(0.05, InputState())
    assert not any(popup.points == 200 for popup in world.score_popups)


def test_all_shots_vanish_and_points_stop_after_a_clear() -> None:
    fire = InputState(fire=True)
    for stage in STAGE_ORDER:
        world = GameWorld(stage=stage, seed=1)
        world.invincible = True
        targets: list[SupplyCarrier] = [*world.beacons, *world.turrets, *world.enemies]
        target = targets[0]
        for friendly in (True, False):
            shot = Projectile(position=target.position, velocity=Vec3(0.0, 0.0, 1.0), friendly=friendly, ttl=9.0)
            world.projectiles.append(shot)
        world.score_popups.clear()
        setattr(world, f"{stage}_cleared", True)
        score, hp = world.player.score, target.hp
        for step in range(200):
            world.update(0.05, fire if step % 20 else InputState())
            shots = (world.projectiles, world.missiles, world.lasers, world.boss_rocks, world.tower_strikes)
            assert not any((*shots, world.fleet_gun_beams, world.locked_targets)), stage
        world.damage.damage_target(target, damage=99, from_wingman=False)
        assert target.hp == hp
        assert world.player.score == score


def test_points_of_the_last_hit_still_count() -> None:
    world = GameWorld(stage="moon", seed=1)
    tower = world.active_boss
    assert tower is not None
    pillar = next(pod for pod in tower.pods if pod.pod_kind == "tower_pillar" and pod.barrier_group == 0)
    tower.waiting = False
    for pod in tower.pods:
        pod.alive = pod.pod_kind == "tower_pillar"
    world.damage.damage_target(pillar, damage=tower.hp, from_wingman=False)
    assert world.moon_cleared
    assert world.player.score == 2000 + SPEED_BONUS * SPEED_BONUS_TIME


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


def test_repair_voxels_wrap_the_player_before_they_sink_in() -> None:
    orders = (0.0, 0.5, 1.0)
    assert all(repair_voxel_motion(0.0, order) == (0.0, 0.0, 0.0) for order in orders)
    # The whole cloud is in place around the time at which the first voxels sink in
    assert all(repair_voxel_motion(REPAIR_ABSORB_START, order)[2] == 0.0 for order in orders)
    assert all(repair_voxel_motion(REPAIR_ABSORB_START, order)[1] > 0.98 for order in orders)
    assert repair_voxel_motion(0.75, 0.0)[2] > repair_voxel_motion(0.75, 1.0)[2] > 0.0
    assert all(math.isclose(repair_voxel_motion(1.0, order)[2], 1.0) for order in orders)


def test_repair_voxels_go_around_the_player() -> None:
    start = Vec3(3.6, 0.0, 0.0)
    for goal in (Vec3(-2.7, 0.0, 0.0), Vec3(0.0, 2.7, 0.0), Vec3(2.7, 0.0, 0.0), Vec3(-1.9, 0.0, 1.9)):
        path = [wrap_around(start, goal, i / 10) for i in range(11)]
        assert (path[0] - start).length() < 1e-5
        assert (path[-1] - goal).length() < 1e-5
        assert all(p.length() > 2.6 for p in path)


def _destroy_enemy_at(world: GameWorld, ahead: float, u: float, *, max_hp: int = 2) -> None:
    enemy = world.enemies[0]
    enemy.alive = enemy.active = True
    enemy.hp = 1
    enemy.max_hp = max_hp
    enemy.position = world.player.world_pos + world.player.forward * ahead + world.player.right * u
    world.supply_carrier = None
    world._supply_mark_delay = 0.0  # noqa: SLF001
    world.update_supply_carrier(0.05)
    world.damage.apply_damage_to_enemy(enemy, damage=1, from_wingman=False)


def _quiet_world() -> GameWorld:
    world = GameWorld(stage="space")
    world.update(0.05, InputState())
    del world.enemies[1:]
    world.beacons.clear()
    world.wingmen.clear()
    world.supply_carrier = None
    world._kills_until_supply = 0  # noqa: SLF001
    return world


def test_only_marked_enemies_repair_the_player() -> None:
    world = _quiet_world()
    world.player.hp = 10
    for ahead, u in ((40.0, 60.0), (5.0, 0.0), (200.0, 0.0), (-10.0, 0.0)):
        _destroy_enemy_at(world, ahead, u)
    assert world.supplies_taken == 0
    assert world.player.hp == 10
    _destroy_enemy_at(world, 40.0, 30.0)
    assert world.supplies_taken == 1
    # The next one takes about 20 more
    for _ in range(SUPPLY_KILLS[0]):
        _destroy_enemy_at(world, 40.0, 3.0)
    assert world.supplies_taken == 1
    for _ in range(SUPPLY_KILLS[1] - SUPPLY_KILLS[0] + 1):
        _destroy_enemy_at(world, 40.0, 3.0)
    assert world.supplies_taken == 2


def test_destroying_a_supply_carrier_repairs_at_once() -> None:
    assert SUPPLY_HEAL_SMALL < SUPPLY_HEAL <= PLAYER_MAX_HP * 0.1
    for start_hp, max_hp, expected in ((50, 2, 50 + SUPPLY_HEAL), (50, 1, 50 + SUPPLY_HEAL_SMALL), (95, 2, 100)):
        world = _quiet_world()
        world.player.hp = start_hp
        _destroy_enemy_at(world, 60.0, 30.0, max_hp=max_hp)
        assert world.player.hp == expected
        assert len(world.voxel_bursts) == 1
        for _ in range(int(VOXEL_BURST_TIME / 0.05) + 2):
            world.update(0.05, InputState())
        assert world.voxel_bursts == []
        assert world.player.hp == expected


def test_voxels_of_a_supply_carrier_stay_in_view_when_a_boss_corridor_starts_over() -> None:
    stages: tuple[StageId, ...] = ("space", "asteroid")
    for stage in stages:
        world = GameWorld(stage=stage)
        world.enemies.clear()
        world.player.s = world.rail.total_length * 0.9  # In the corridor of the boss
        for _ in range(3):
            world.update(0.05, InputState())
        assert world.active_boss is not None
        world.player.s = world.rail.total_length - END_MARGIN_S - 0.1
        p = world.player
        before = world.rail.sample(p.s)
        burst = VoxelBurst("beacon", before.forward, before.position + before.forward * 40.0)
        world.voxel_bursts.append(burst)
        s_before = p.s
        world.update(0.05, InputState())
        assert p.s < s_before - 100.0
        after = world.rail.sample(p.s)
        assert abs((burst.position - after.position).dot(after.forward) - 40.0) < 0.1


def test_supply_carrier_is_marked_before_it_is_destroyed() -> None:
    world = _quiet_world()
    enemy = world.enemies[0]
    enemy.active = True
    enemy.position = world.player.world_pos + world.player.forward * 60.0 + world.player.right * 30.0
    world.update_supply_carrier(0.05)
    assert world.supply_carrier is enemy
    world.damage.apply_damage_to_enemy(enemy, damage=enemy.hp, from_wingman=True)
    assert world.supply_carrier is None
    assert [burst.position for burst in world.voxel_bursts] == [enemy.position]
    # Even with plenty of kills, the next one is not marked right away
    world._kills_until_supply = 0  # noqa: SLF001
    enemy.alive = True
    world.update_supply_carrier(1.0)
    assert world.supply_carrier is None


def test_wingmen_leave_the_supply_carrier_to_the_player() -> None:
    world = GameWorld(stage="space")
    world.update(0.05, InputState())
    del world.enemies[1:]
    enemy = world.enemies[0]
    enemy.active = True
    enemy.kind = "flank"
    enemy.entry_t = 1.0  # Already in place
    enemy.s = world.player.s + 40.0
    enemy.position = world.player.world_pos + world.player.forward * 40.0
    for wingman in world.wingmen:
        wingman.fire_cooldown = 0.0
    world.projectiles.clear()
    world.supply_carrier = enemy
    world.weapons.update_wingman_fire(0.05)
    assert world.projectiles == []
    world.supply_carrier = None
    world.weapons.update_wingman_fire(0.05)
    assert world.projectiles


def test_supply_marker_does_not_hop_between_enemies() -> None:
    world = _quiet_world()
    first = world.enemies[0]
    first.active = True
    p = world.player
    first.position = p.world_pos + p.forward * 60.0
    world.update_supply_carrier(0.05)
    second = replace(first, enemy_id=first.enemy_id + 1000)
    world.enemies.append(second)
    # The marked one moves aside while its neighbour is straight ahead
    first.position = p.world_pos + p.forward * 60.0 + p.right * 30.0
    world.update_supply_carrier(0.05)
    assert world.supply_carrier is first
    # Once it is gone, the next one is marked only after a pause
    first.position = p.world_pos - p.forward * 10.0
    world.update_supply_carrier(0.05)
    assert world.supply_carrier is None
    for _ in range(20):
        world.update_supply_carrier(0.05)
    assert world.supply_carrier is second


def test_wingman_replaces_player_in_flight() -> None:
    world = GameWorld(stage="space", squadron=SquadronState(hp=ATTACK_DAMAGE, wingmen=2))
    world.enemies.clear()
    world.player.score = 500
    world.damage_player("shot")
    assert not world.mission_failed
    assert len(world.wingmen) == world.wingmen_left == 1
    start = world.player.s
    for _ in range(19):
        world.update(0.1, InputState(fire=True, move_x=1.0))
    assert world.player.s > start
    assert world.player.hp == 0
    assert not world.prev_fire[0]
    world.update(0.1, InputState())
    assert world.squadron_after_stage() == SquadronState(hp=PLAYER_MAX_HP, wingmen=1, score=500)
    for _ in range(29):
        world.update(0.1, InputState())
    world.damage_player("shot")
    world.damage_player_by_collision("wall")
    assert world.player.hp == PLAYER_MAX_HP
    world.update(0.11, InputState())
    world.damage_player("shot")
    assert world.player.hp == PLAYER_MAX_HP - ATTACK_DAMAGE


def test_replacement_brings_ten_missiles_up_to_the_capacity() -> None:
    for left, expected in ((0, MISSILE_RESPAWN_BONUS), (4, 4 + MISSILE_RESPAWN_BONUS), (17, MISSILE_CAPACITY)):
        world = GameWorld(stage="space", squadron=SquadronState(hp=ATTACK_DAMAGE, wingmen=2))
        world.enemies.clear()
        world.damage_player("shot")
        while world.respawn_timer > 0.0:
            world.player.missiles_ready = left  # Apart from the usual reloading
            world.player.missile_reload = 0.0
            world.update(0.1, InputState())
        assert world.player.missiles_ready == expected


def test_clear_during_replacement_does_not_spend_another_wingman() -> None:
    world = GameWorld(stage="space", squadron=SquadronState(hp=1, wingmen=2))
    world.damage_player_by_collision("wall")
    _clear_space_stage(world)
    assert world.debrief is not None
    assert world.debrief.hp_at_clear == PLAYER_MAX_HP
    assert world.wingmen_left == 1


def test_replacement_prefers_offscreen_wingmen_and_respects_window_aspect() -> None:
    for aspect, expected in ((1.0, 1), (2.0, 0)):
        world = GameWorld(stage="space", squadron=SquadronState(hp=1, wingmen=3))
        world.view_aspect = aspect
        world.camera.position = Vec3(0, 0, 0)
        world.camera.target = Vec3(0, 0, -10)
        world.camera.up = Vec3(0, 1, 0)
        world.player.world_pos = Vec3(0, 0, -10)
        # The nearer wingman's center is just outside a square view, but its wing is visible.
        for wm, x in zip(world.wingmen, (6.5, 9, 11), strict=True):
            wm.position = Vec3(x, 0, -10)
        chosen = world.wingmen[expected]
        world.damage_player("shot")
        assert chosen not in world.wingmen
        assert (world.replacement_offset is None) == (expected == 1)


def test_wingmen_wait_for_a_formation_to_settle_and_open_fire_one_after_another() -> None:
    world = GameWorld(stage="fleet")
    squad = [e for e in world.enemies if e.formation_id == 2]
    world.enemies = squad
    world.player.s = squad[0].trigger_s - 30.0
    fired_at: list[float] = []
    for _ in range(180):
        before = {id(p) for p in world.projectiles}
        world.update(1.0 / 60.0, InputState())
        new = [p for p in world.projectiles if p.from_wingman and id(p) not in before]
        if new:
            assert len(new) == 1
            assert any(e.active and not e.is_entering for e in squad)
            fired_at.append(world.elapsed)
    assert len(fired_at) >= 3
    assert any(e.hp < e.max_hp for e in squad)


def test_a_squadron_shot_down_to_the_last_ship_earns_a_bonus() -> None:
    def play(lost: str = "") -> tuple[int, list[int]]:
        world = GameWorld(stage="space")
        squad = [e for e in world.enemies if e.formation_id == 2]
        assert len(squad) == 4
        if lost:
            squad[0].alive = False  # Got away, or rammed a ship
            squad = squad[1:]
        for index, enemy in enumerate(squad):
            assert not any(popup.is_bonus for popup in world.score_popups)
            world.damage.apply_damage_to_enemy(enemy, damage=enemy.hp, from_wingman=index == 1)
        return world.player.score, [popup.points for popup in world.score_popups if popup.is_bonus]

    assert play() == (3 * 100 + 50 + 3 * 100 + 50, [350])
    assert play(lost="one") == (2 * 100 + 50, [])


def test_the_points_for_enemies_are_told_apart_from_the_squadron_bonus() -> None:
    world = GameWorld(stage="stronghold")
    for sentry in [e for e in world.enemies if e.squad_key == world.enemies[0].squad_key]:
        world.damage.apply_damage_to_enemy(sentry, damage=sentry.hp, from_wingman=False)
    assert world.squadron_bonus == 300
    assert world.enemy_score == world.stage_score - 300 > 0


def test_a_boss_earns_ten_points_for_each_second_that_is_left() -> None:
    boss = GameWorld(stage="stronghold").active_boss
    assert boss is not None
    points = []
    for fight_time in (0.0, 0.1, 19.5, 20.0, 20.1, 29.0, 29.5, 90.0):
        boss.fight_time = fight_time
        points.append((boss.fight_seconds, boss.speed_bonus))
    assert points == [(0, 300), (1, 290), (20, 100), (20, 100), (21, 90), (29, 10), (30, 0), (90, 0)]


def test_a_boss_shot_down_quickly_earns_the_speed_bonus_even_by_a_wingman() -> None:
    for fight_time, from_wingman, bonus in ((5.0, False, [250]), (20.0, True, [100]), (50.0, False, [])):
        world = GameWorld(stage="stronghold")
        boss = world.active_boss
        assert boss is not None
        boss.waiting = False
        boss.fight_time = fight_time
        world.damage.damage_target(boss, damage=boss.hp, from_wingman=from_wingman)
        assert not boss.alive
        assert [popup.points for popup in world.score_popups if popup.is_speed] == bonus
        assert world.player.score == 1000 + sum(bonus)
        assert world.squadron_bonus == 0
        assert world.boss_results == [(fight_time, sum(bonus))]
        assert world.enemy_score == 1000
        world.reset()
        assert world.boss_results == []


def test_the_time_of_a_boss_fight_starts_when_the_boss_is_in_place() -> None:
    world = GameWorld(stage="stronghold")
    boss = world.active_boss
    assert boss is not None
    assert boss.waiting
    world.update(0.05, InputState())
    assert boss.fight_time == 0.0

    fleet = GameWorld(stage="fleet")
    fleet.invincible = True
    leech = fleet.active_boss
    host = next(c for c in fleet.station_cylinders if c.carries_boss)
    assert leech is not None
    fleet.player.s = host.s_start + 20.0
    fleet.update(0.05, InputState())
    assert fleet.fleet_stage.fleet_boss_engaged
    assert host.angle != 0.0  # Still rolls
    assert leech.fight_time == 0.0
    fleet.elapsed = 400.0
    for _ in range(3):
        fleet.update(0.05, InputState())
    assert host.angle == 0.0
    assert 0.1 <= leech.fight_time <= 0.16


def test_every_chain_and_charger_wave_is_a_squadron_of_its_own() -> None:
    sizes = {
        stage: sorted(
            Counter(e.squad_key for e in GameWorld(stage=stage).enemies if e.kind in ("chain", "charger")).values()
        )
        for stage in ("space", "asteroid", "fleet")
    }
    assert sizes == {"space": [2, 3, 8, 12], "asteroid": [3, 8, 8, 10, 10], "fleet": [2, 3, 12, 12, 12, 12]}


def test_the_units_on_the_fleet_ships_earn_the_bonus_by_row_hatch_and_cut_face() -> None:
    world = GameWorld(stage="fleet")
    rows = Counter(e.squad_key for e in world.enemies if e.host_group > 0)
    sizes = {kind: sorted(n for key, n in rows.items() if key and key[0] == kind) for kind in ("crab", "hatch_drone")}
    assert sizes == {"crab": [3] * 12, "hatch_drone": [5] * 10 + [10] * 2}
    escorts = {c.cylinder_id for c in world.station_cylinders if c.is_boss_escort}
    replaced = [e for e in world.enemies if e.kind == "hatch_drone" and e.host_cylinder_id in escorts]
    assert replaced
    assert all(e.squad_key is None for e in replaced)

    faces = Counter(t.squad_key for t in world.turrets if t.squad_key)
    assert sorted(faces.values()) == [2, 2, 4, 4]
    guns = [t for t in world.turrets if t.cut_group == 1]
    for gun in guns:
        assert not any(popup.is_bonus for popup in world.score_popups)
        world.damage.apply_damage_to_turret(gun, damage=gun.hp, from_wingman=False)
    assert [popup.points for popup in world.score_popups if popup.is_bonus] == [400]


def test_the_fighters_parked_in_the_split_ship_stay_on_its_walls_and_hold_fire() -> None:
    world = GameWorld(stage="fleet")
    parked = [e for e in world.enemies if e.cut_side != 0]
    assert len(parked) == 20
    ship = world.station_cyl_by_id[parked[0].host_cylinder_id]
    assert ship.is_splittable
    world.enemies = parked
    world.turrets = []
    world.invincible = True
    world.player.s = ship.s_start - 130.0
    world.update(1.0 / 60.0, InputState())
    assert not any(e.active for e in parked)  # Still inside the closed ship
    hittable: set[int] = set()
    while world.player.s < ship.s_end:
        world.update(1.0 / 60.0, InputState())
        assert not any(e.hatch_launched for e in parked)
        assert all(p.friendly for p in world.projectiles)
        ahead = [e for e in parked if e.alive and e.active and e.base_s > world.player.s + 10.0]
        hittable |= {e.enemy_id for e in ahead if not world.fleet_stage.is_enemy_occluded_by_station(e)}
    assert len(hittable) == 20
