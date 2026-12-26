# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from collections import Counter

from dswarm.input import InputState
from dswarm.stages.stronghold import shaft_volley_points
from dswarm.tuning import (
    SHAFT_LASER_BEAM_SCALE,
    SHAFT_LASER_EMERGE_TIME,
    SHAFT_LASER_RADIUS,
    SHAFT_LASER_RESPAWN_TIME,
    SHAFT_LASER_ROWS,
    TOWER_STRIKE_RADIUS,
)
from dswarm.world import GameWorld

STEP = 1.0 / 30.0


def _world_in_shaft() -> GameWorld:
    world = GameWorld(stage="stronghold")
    world.invincible = True
    layer = world.stronghold_layers[2]
    world.stronghold_layer_idx = 2
    world.stronghold_phase = "orbit"
    world.stronghold_pitch = 0.0
    world.stronghold_y = layer.orbit_y
    world.stronghold_radius = layer.orbit_radius
    world.stronghold_stage._spawn_layer_boss(2)  # noqa: SLF001
    return world


def _step(world: GameWorld) -> None:
    world.update(STEP, InputState())
    boss = world.active_boss
    assert boss is not None
    boss.hp = boss.max_hp


def test_third_room_is_a_deep_shaft_lined_with_upright_rows_of_guns() -> None:
    world = _world_in_shaft()
    layer = world.stronghold_layers[2]
    assert layer.room_height > 2.0 * layer.dome_radius
    assert layer.ceiling_y < world.stronghold_layers[1].floor_y
    assert not world.cover_pillars
    rows = Counter(round(math.degrees(math.atan2(t.position.z, t.position.x))) % 360 for t in world.turrets)
    assert len(rows) == SHAFT_LASER_ROWS
    assert min(rows.values()) >= 8
    for gun in world.turrets:
        assert math.hypot(gun.position.x, gun.position.z) < layer.dome_radius
        assert gun.normal.dot(gun.position) < 0.0


def test_wall_lasers_are_thin_and_announce_where_they_will_hit() -> None:
    world = _world_in_shaft()
    announced: set[int] = set()
    for _ in range(900):
        _step(world)
        for strike in world.tower_strikes:
            if strike.source_turret_id == 0:
                continue
            assert strike.radius == SHAFT_LASER_RADIUS < TOWER_STRIKE_RADIUS
            assert strike.beam_scale == SHAFT_LASER_BEAM_SCALE < 1.0
            # The gun stays ahead of the plane of the marker until the beam is over
            assert (strike.origin - world.player.world_pos).dot(world.player.forward) > 5.0
            if strike.is_firing:
                assert strike.strike_id in announced
            elif strike.age >= 0.0:
                announced.add(strike.strike_id)
    assert len(announced) >= 12
    assert any(e.source == "wall laser" for e in world.damage_log)  # Hits a player who does not move


def test_wall_laser_volleys_grow_as_a_line_and_then_as_a_cross() -> None:
    volleys = [shaft_volley_points(i) for i in range(9)]
    assert [len(points) for points in volleys] == [3, 4, 5, 6, 5, 8, 9, 12, 3]
    assert volleys[8] == volleys[0]
    for points in volleys[:4]:
        assert all(y == 0.0 for _, y, _ in points)
    for line, cross in zip(volleys[:4], volleys[4:8], strict=True):
        places = {(x, y) for x, y, _ in cross}
        assert len(places) == len(cross)
        assert places == {(x, 0.0) for x, _, _ in line} | {(0.0, x) for x, _, _ in line}
    gaps = [points[1][0] - points[0][0] for points in volleys[:4]]
    assert gaps[0] == 5.0
    assert gaps == sorted(gaps, reverse=True)
    assert min(gaps) > 2.0 * SHAFT_LASER_RADIUS - 1e-6  # The circles do not overlap

    # The guns fire them in this order, even when there are fewer guns than lasers
    world = _world_in_shaft()
    fired: dict[float, set[int]] = {}
    seen: set[int] = set()
    while len(fired) < 9:
        _step(world)
        new = {s.strike_id for s in world.tower_strikes if s.source_turret_id} - seen
        if new:
            fired[world.elapsed] = new
            seen |= new
        assert world.elapsed < 60.0
    assert [len(ids) for ids in fired.values()] == [3, 4, 5, 6, 5, 8, 9, 12, 3]


def test_destroyed_wall_gun_falls_down_the_shaft_and_is_replaced() -> None:
    world = _world_in_shaft()
    while not any(s.source_turret_id for s in world.tower_strikes):
        _step(world)
    strike = next(s for s in world.tower_strikes if s.source_turret_id)
    gun = next(t for t in world.turrets if t.turret_id == strike.source_turret_id)
    for _ in range(2):  # Again and again
        count = len(world.turrets)
        start_y = gun.position.y
        world.falling_guns.clear()
        world.damage.apply_damage_to_turret(gun, damage=gun.hp, from_wingman=False)
        _step(world)
        assert all(s.source_turret_id != gun.turret_id for s in world.tower_strikes)
        wreck = world.falling_guns[0]
        for _ in range(60):
            _step(world)
        assert wreck.position.y < start_y - 20.0
        assert not gun.alive
        for _ in range(int((SHAFT_LASER_RESPAWN_TIME + SHAFT_LASER_EMERGE_TIME) / STEP) + 5):
            _step(world)
            if gun.alive and gun.emerge < 1.0:
                assert not world.weapons.is_turret_visible_to_player(gun)
        assert wreck not in world.falling_guns
        assert gun.alive
        assert len(world.turrets) == count
