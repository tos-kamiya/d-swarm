# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

from dswarm.cover import arc_ahead, cover_between, point_hits_cover
from dswarm.entities import Projectile
from dswarm.factory import TRANSPORTERS
from dswarm.input import InputState
from dswarm.main import enemy_lamp_level
from dswarm.simulation import find_threats
from dswarm.tuning import AMBUSH_SPOTS, AMBUSH_TOWER_IDS, PLAYER_RADIUS, SWEEP_FIRE_TIME
from dswarm.world import GameWorld

if TYPE_CHECKING:
    from dswarm.entities import Enemy

STEP = 1.0 / 60.0


def _step(world: GameWorld, move_x: float = 0.0) -> None:
    """Go on with a fight that the boss never loses."""
    if world.active_boss is not None:
        world.active_boss.hp = world.active_boss.max_hp
    world.update(STEP, InputState(move_x=move_x))


def _world_in_sweep() -> GameWorld:
    """Return the first room at the moment the boss starts charging its first sweep."""
    world = GameWorld(stage="stronghold", seed=0)
    world.invincible = True
    while world.room_sweep is None:
        _step(world)
        assert world.elapsed < 40.0
    return world


def _group(world: GameWorld, tower_id: int) -> list[Enemy]:
    return [e for e in world.enemies if e.kind == "sentry" and e.host_pillar_id == tower_id]


def test_sentries_wait_on_free_floor_behind_their_towers_from_the_start() -> None:
    world = GameWorld(stage="stronghold")
    layer = world.stronghold_layers[0]
    assert len(world.enemies) == len(AMBUSH_TOWER_IDS) * len(AMBUSH_SPOTS)
    for tower_id in AMBUSH_TOWER_IDS:
        tower = next(p for p in world.cover_pillars if p.pillar_id == tower_id)
        group = _group(world, tower_id)
        assert len(group) == 3
        for sentry in group:
            assert sentry.sentry_state == "parked"
            assert sentry.is_visible
            assert not sentry.active  # Cannot be aimed at
            assert enemy_lamp_level(sentry) < 1.0
            assert math.isclose(sentry.position.y, layer.floor_y)
            assert (sentry.position - tower.base).length() < 10.0
            assert point_hits_cover(sentry.position, 2.2, world.cover_pillars) is None
            for cart in TRANSPORTERS:
                half_x, half_z = cart.half_extents
                gap_x, gap_z = abs(sentry.position.x - cart.x) - half_x, abs(sentry.position.z - cart.z) - half_z
                assert max(gap_x, gap_z) > 1.3


@pytest.mark.parametrize(("steering", "least_share"), [(0.0, 1.0), (1.0, 0.8)])
def test_waiting_sentries_are_hidden_from_the_approaching_squadron(steering: float, least_share: float) -> None:
    world = _world_in_sweep()
    while world.room_sweep is not None:  # Leave the first tower behind
        _step(world)
    tower_id = AMBUSH_TOWER_IDS[1]
    tower = next(p for p in world.cover_pillars if p.pillar_id == tower_id)
    hidden: list[bool] = []
    while world.room_sweep is None:
        _step(world, steering * math.sin(world.elapsed))
        assert world.elapsed < 60.0
        if arc_ahead(world.stronghold_angle, tower, world.stronghold_radius) > 60.0:
            continue
        for sentry in _group(world, tower_id):
            hidden.extend(
                cover_between(eye, sentry.position, world.cover_pillars) is not None
                for eye in (world.player.world_pos, world.camera.position)
            )
    assert len(hidden) > 200
    assert sum(hidden) >= least_share * len(hidden)  # Far to the side, the player may catch a glimpse


def test_first_boss_sweeps_the_room_where_sentries_wait_and_they_all_take_off_as_it_fires() -> None:
    world = _world_in_sweep()
    sweep = world.room_sweep
    assert sweep is not None
    tower_id = sweep.ambush_tower_id
    assert tower_id in AMBUSH_TOWER_IDS
    tower = next(p for p in world.cover_pillars if p.pillar_id == tower_id)
    assert 0.0 < arc_ahead(world.stronghold_angle, tower, world.stronghold_radius) < 15.0
    group = _group(world, tower_id)
    others = [e for e in world.enemies if e not in group]
    while not sweep.is_firing:
        assert all(e.sentry_state == "parked" for e in group)
        _step(world)
    assert [e.sentry_state for e in group] == ["swinging"] * 3
    assert all(e.active for e in group)
    assert all(e.sentry_state == "parked" for e in others)


def test_sentries_get_behind_the_player_fire_from_there_and_overtake() -> None:
    world = _world_in_sweep()
    sweep = world.room_sweep
    assert sweep is not None
    group = _group(world, sweep.ambush_tower_id)
    seen: set[int] = set()
    fired_from_behind = 0
    first_shot = math.inf
    while not sweep.is_firing:
        _step(world)
    sweep_start = world.elapsed
    while any(e.alive for e in group):
        _step(world)
        assert world.elapsed < 60.0
        for sentry in group:
            if sentry.alive and sentry.active:
                assert point_hits_cover(sentry.position, 0.8, world.cover_pillars) is None
                assert (sentry.position - world.player.world_pos).length() > sentry.radius + PLAYER_RADIUS
            if sentry.sentry_state == "tailing":
                assert (sentry.position - world.player.world_pos).dot(world.player.forward) < -4.0
        for shot in world.projectiles:
            if shot.source == "sentry shot" and shot.shot_id not in seen:
                seen.add(shot.shot_id)
                first_shot = min(first_shot, world.elapsed - sweep_start)
                fired_from_behind += (shot.position - world.player.world_pos).dot(world.player.forward) < 0.0
                assert world.room_sweep is not sweep  # Never while the player has to stay in the shelter
    assert fired_from_behind == len(seen) >= 3
    assert first_shot < SWEEP_FIRE_TIME + 1.0  # Still felt as one attack with the sweep
    assert all(e.sentry_state == "escaping" and not e.shot_down_by for e in group)


def test_new_sentries_replace_those_that_are_gone_out_of_sight() -> None:
    world = _world_in_sweep()
    sweep = world.room_sweep
    assert sweep is not None
    tower_id = sweep.ambush_tower_id
    tower = next(p for p in world.cover_pillars if p.pillar_id == tower_id)
    old_ids = {e.enemy_id for e in _group(world, tower_id)}
    while old_ids & {e.enemy_id for e in _group(world, tower_id)}:
        _step(world)
        assert world.elapsed < 60.0
    group = _group(world, tower_id)
    assert [e.sentry_state for e in group] == ["parked"] * 3
    assert abs(arc_ahead(world.stronghold_angle, tower, world.stronghold_radius)) > 185.0


def test_only_the_first_sentries_of_each_tower_earn_the_squadron_bonus() -> None:
    world = GameWorld(stage="stronghold", seed=0)
    world.invincible = True
    assert {e.squad_key for e in world.enemies} == {("sentry", 0, tower_id) for tower_id in AMBUSH_TOWER_IDS}
    tower_id = AMBUSH_TOWER_IDS[0]
    for wave_bonus in (300, 0):
        before = world.squadron_bonus
        group = _group(world, tower_id)
        assert len(group) == 3
        for sentry in group:
            assert world.squadron_bonus == before
            world.damage.apply_damage_to_enemy(sentry, damage=sentry.hp, from_wingman=False)
        assert world.squadron_bonus == before + wave_bonus
        while not any(e.alive for e in _group(world, tower_id)):
            _step(world)
            assert world.elapsed < 120.0
    world.reset()
    assert all(e.squad_key is not None for e in world.enemies)


def test_sentries_blow_up_with_the_first_boss() -> None:
    world = _world_in_sweep()
    boss = world.active_boss
    assert boss is not None
    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
    assert not any(e.kind == "sentry" for e in world.enemies)


def test_simulated_player_notices_shots_that_catch_up_from_behind() -> None:
    world = _world_in_sweep()
    p = world.player
    for direction in (1.0, -1.0):
        shot = Projectile(
            position=p.world_pos - p.forward * 10.0,
            velocity=p.forward * (p.speed + 12.0 * direction),
            friendly=False,
            ttl=3.0,
        )
        world.projectiles = [shot]
        threats = [t for t in find_threats(world, {}) if t.key == ("shot", shot.shot_id)]
        assert len(threats) == (1 if direction > 0.0 else 0)
        assert all(math.isclose(t.time, 10.0 / 12.0, rel_tol=0.01) for t in threats)
