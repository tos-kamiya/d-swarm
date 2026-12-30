# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from collections import Counter

from pyglet.math import Vec3

from dswarm.cover import (
    COLUMN_OFFSETS,
    GUN_COLUMN_NOTCHES,
    TOWER_TRACK_CLEARANCE,
    arc_ahead,
    build_cover_towers,
    build_first_columns,
    build_gun_column,
    cover_between,
    find_clear_offset,
    point_hits_cover,
)
from dswarm.entities import Projectile
from dswarm.input import InputState
from dswarm.tuning import (
    AMBUSH_TOWER_IDS,
    GUN_COLUMN_LATE_ARC,
    GUN_COLUMN_WAVE_GUNS,
    GUN_COLUMN_WAVES,
    PLAYER_RADIUS,
    PLAYER_STRAFE_SPEED,
    STRONGHOLD_CORRIDOR_U_HALF,
    SWEEP_CHARGE_TIME,
    SWEEP_PAUSE_TIMES,
)
from dswarm.world import GameWorld

STEP = 1.0 / 30.0


def _world_with_pillars_up(layer_idx: int = 0) -> GameWorld:
    world = GameWorld(stage="stronghold")
    world.invincible = True
    if layer_idx > 0:
        layer = world.stronghold_layers[layer_idx]
        world.stronghold_layer_idx = layer_idx
        world.stronghold_y = layer.orbit_y
        world.stronghold_radius = layer.orbit_radius
        world.stronghold_pitch = 0.0
        world.stronghold_phase = "orbit"
        world.stronghold_stage._spawn_layer_boss(layer_idx)  # noqa: SLF001
        world.update(STEP, InputState())
    while world.stronghold_phase == "descent":
        world.update(STEP, InputState())
    for pillar in world.cover_pillars:
        pillar.rise = 1.0
    return world


def test_pillars_keep_the_arrival_point_clear_and_wrap_around_the_room() -> None:
    pillars = build_first_columns(floor_y=0.0, ceiling_height=30.0, orbit_radius=60.0, start_angle=1.0)
    assert all(abs(arc_ahead(1.0, p, 60.0)) >= 25.0 for p in pillars)
    clear_u = find_clear_offset(pillars, pillars[0].angle, 60.0, pillars[0].u, 2.0, 5.0)
    assert abs(clear_u - pillars[0].u) >= pillars[0].radius + 2.0 - 1e-6


def test_towers_reach_the_ceiling_and_leave_the_track_and_the_shaft_open() -> None:
    towers = build_cover_towers(floor_y=5.0, ceiling_height=34.0, orbit_radius=74.0, start_angle=0.0)
    on_track = [t for t in towers if abs(t.u) < STRONGHOLD_CORRIDOR_U_HALF]
    assert len(on_track) >= 10
    assert len(towers) - len(on_track) >= 10
    assert all(t.kind == "tower" and t.base.y + t.current_height == 39.0 for t in towers)
    for tower in towers:
        assert math.hypot(tower.base.x, tower.base.z) > 20.0
        assert max(abs(tower.base.x), abs(tower.base.z)) + tower.radius < 100.0
        if tower not in on_track:
            assert abs(tower.u) - tower.outer_radius >= TOWER_TRACK_CLEARANCE
    # The squadron always has a wide way around a tower on the track
    assert all(STRONGHOLD_CORRIDOR_U_HALF + abs(t.u) - t.outer_radius > 4.0 * PLAYER_RADIUS for t in on_track)


def test_every_tower_carries_turrets_on_its_surface() -> None:
    world = _world_with_pillars_up()
    for tower in world.cover_pillars:
        mounted = [
            t
            for t in world.turrets
            if math.isclose(max(abs(t.position.x - tower.base.x), abs(t.position.z - tower.base.z)), 2.95)
        ]
        assert mounted
        for turret in mounted:
            behind = tower.base + turret.normal * -9.0
            world.player.world_pos = Vec3(behind.x, turret.position.y, behind.z)
            assert not world.weapons.is_turret_visible_to_player(turret)
            world.player.world_pos = turret.position + turret.normal * 6.0
            assert world.weapons.is_turret_visible_to_player(turret)


def test_tower_turrets_fire_at_the_player_and_can_be_destroyed() -> None:
    world = _world_with_pillars_up()
    sources: set[str] = set()
    for _ in range(240):
        world.update(STEP, InputState())
        sources |= {p.source for p in world.projectiles}
    assert "turret shot" in sources
    turret = world.turrets[0]
    world.damage.apply_damage_to_turret(turret, damage=turret.hp, from_wingman=False)
    assert not turret.alive


def test_pillar_stops_shots_and_line_of_sight() -> None:
    for layer_idx, kind in ((0, "tower"), (1, "column")):
        world = _world_with_pillars_up(layer_idx)
        pillar = next(p for p in world.cover_pillars if p.kind == kind)
        center = pillar.base + world.player.up * 10.0
        side = world.player.forward * (pillar.radius + 4.0)
        assert cover_between(center - side, center + side, world.cover_pillars) is pillar
        assert point_hits_cover(center, 0.1, world.cover_pillars) is pillar
        world.projectiles = [
            Projectile(position=center + side, velocity=world.player.forward * -30.0, friendly=False, ttl=5.0)
        ]
        shot = world.projectiles[0]
        for _ in range(15):
            world.weapons.update_projectiles(STEP)
        assert all(p is not shot for p in world.projectiles)


def test_flying_into_a_pillar_costs_little_hp_and_pushes_the_craft_aside() -> None:
    for layer_idx in (0, 1):
        world = _world_with_pillars_up(layer_idx)
        world.enemies.clear()
        world.turrets.clear()
        world.active_boss = None
        for _ in range(520):
            world.update(STEP, InputState())
            assert point_hits_cover(world.player.world_pos, 0.0, world.cover_pillars) is None
        assert world.damage_log
        assert {e.cause for e in world.damage_log} == {"collision"}


def test_room_sweep_hits_in_the_open_but_not_behind_a_pillar() -> None:
    for layer_idx in (0, 1):
        outcomes: dict[bool, bool] = {}
        for hide in (False, True):
            world = _world_with_pillars_up(layer_idx)
            world.enemies.clear()
            world.turrets.clear()
            while world.room_sweep is None:
                world.update(STEP, InputState())
                assert world.elapsed < 60.0
            world.projectiles.clear()
            world.damage_log.clear()
            # Look for a place in the corridor that is or is not in the shadow of a pillar, and stay there
            while world.room_sweep is not None:
                boss = world.active_boss
                assert boss is not None
                for step in range(-24, 25):
                    spot = world._frame.to_world(step * 0.5, 0.0)  # noqa: SLF001
                    shaded = cover_between(boss.position, spot, world.cover_pillars) is not None
                    if shaded == hide and point_hits_cover(spot, PLAYER_RADIUS, world.cover_pillars) is None:
                        world.player.offset_u = step * 0.5
                        world.player.offset_v = 0.0
                        break
                world.projectiles.clear()
                world.update(STEP, InputState())
            outcomes[hide] = any(e.source == "room sweep" for e in world.damage_log)
        assert outcomes == {False: True, True: False}


def _sheltered_offsets(world: GameWorld) -> set[float]:
    """Return the offsets from the flight path that are safe from the sweep and clear of the pillars."""
    boss = world.active_boss
    assert boss is not None
    steps = int((STRONGHOLD_CORRIDOR_U_HALF - PLAYER_RADIUS) / 0.25)
    offsets: set[float] = set()
    for step in range(-steps, steps + 1):
        spot = world._frame.to_world(step * 0.25, world.player.v)  # noqa: SLF001
        shaded = cover_between(boss.position, spot, world.cover_pillars) is not None
        if shaded and point_hits_cover(spot, PLAYER_RADIUS, world.cover_pillars) is None:
            offsets.add(step * 0.25)
    return offsets


def test_every_room_sweep_leaves_a_shelter_within_reach_all_around_the_room() -> None:
    for layer_idx in range(2):
        world = _world_with_pillars_up(layer_idx)
        start_angle = world.stronghold_angle
        sweeps = 0
        while start_angle - world.stronghold_angle < math.tau:
            assert world.elapsed < 200.0
            # Sweep often, but move on to the next pillar in between
            world.stronghold_stage._sweep_timer = min(world.stronghold_stage._sweep_timer, 1.0)  # noqa: SLF001
            if layer_idx > 0:  # The first boss only sweeps the room where sentries lie in ambush
                world.enemies.clear()
            world.projectiles.clear()
            world.update(STEP, InputState(move_x=math.sin(world.elapsed * 0.9)))
            boss = world.active_boss
            assert boss is not None
            boss.hp = boss.max_hp
            if world.room_sweep is None:
                continue
            sweeps += 1
            start_u = world.player.u
            sheltered: set[float] | None = None
            while world.room_sweep is not None:
                if world.room_sweep.is_firing:
                    offsets = _sheltered_offsets(world)
                    sheltered = offsets if sheltered is None else sheltered & offsets
                world.projectiles.clear()
                world.update(STEP, InputState())
            assert sheltered
            assert len(sheltered) * 0.25 >= 2.5
            # No pillar beside the player bars the way to the shadow
            for step in range(-24, 25):
                spot = world._frame.to_world(step * 0.5, world.player.v)  # noqa: SLF001
                assert point_hits_cover(spot, PLAYER_RADIUS, world.cover_pillars) is None
            assert min(abs(u - start_u) for u in sheltered) < PLAYER_STRAFE_SPEED * (SWEEP_CHARGE_TIME - 0.5)
        assert sweeps >= (len(AMBUSH_TOWER_IDS) if layer_idx == 0 else 5)


def test_second_room_starts_with_a_few_plain_columns_already_standing() -> None:
    world = _world_with_pillars_up()
    boss = world.active_boss
    assert boss is not None
    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
    columns = list(world.cover_pillars)
    assert len(columns) == len(COLUMN_OFFSETS) <= 6
    assert all(c.kind == "column" and c.rise == 1.0 for c in columns)
    while world.stronghold_phase == "descent":
        world.update(STEP, InputState())
        assert point_hits_cover(world.player.world_pos, PLAYER_RADIUS, columns) is None
    assert world.cover_pillars == columns
    assert not world.turrets
    radius = world.stronghold_layers[1].orbit_radius
    assert all(abs(arc_ahead(world.stronghold_angle, c, radius)) > 25.0 for c in columns)


def test_only_the_pillars_in_the_way_of_the_dive_vanish() -> None:
    for layer_idx in range(2):
        for flown in range(6):  # The fight may end anywhere on the track
            for side in (-1.0, 0.0, 1.0):
                world = _world_with_pillars_up(layer_idx)
                world.stronghold_angle -= flown * math.tau / 6
                world.invincible = True
                before = list(world.cover_pillars)
                boss = world.active_boss
                assert boss is not None
                world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
                left = world.old_pillars
                assert all(pillar in before for pillar in left)
                if layer_idx == 0:
                    assert len(before) / 3 < len(left) < len(before)
                while world.player.world_pos.y > before[0].base.y:
                    world.update(STEP, InputState(move_x=side))
                    ships = [world.player.world_pos, *(wm.position for wm in world.wingmen)]
                    for spot in (*ships, world.camera.position):
                        assert point_hits_cover(spot, 1.0, left) is None


def _world_with_gun_columns(guns: int = 2) -> GameWorld:
    world = _world_with_pillars_up(1)
    world.stronghold_stage._raise_gun_columns(guns)  # noqa: SLF001
    return world


def test_gun_columns_rise_with_time_or_boss_damage() -> None:
    for hurt in (False, True):
        world = _world_with_pillars_up(1)
        boss = world.active_boss
        assert boss is not None
        if hurt:
            boss.hp = int(boss.max_hp * 0.8)
        while not world.turrets:
            world.update(STEP, InputState())
            assert world.elapsed < 60.0
        assert (world.stronghold_stage._room_age < 1.0) == hurt  # noqa: SLF001
        guns = [p for p in world.cover_pillars if p.kind == "gun_column"]
        assert len(guns) == 3
        assert all(g.rise < 1.0 for g in guns)
        assert not any(world.weapons.is_turret_visible_to_player(t) for t in world.turrets)


def test_one_column_of_each_wave_waits_below_the_floor_until_the_squadron_is_close() -> None:
    world = _world_with_gun_columns()
    radius = world.stronghold_layers[1].orbit_radius
    columns = [p for p in world.cover_pillars if p.kind == "gun_column"]
    late = [c for c in columns if c.is_waiting]
    assert len(columns) == 3
    assert len(late) == 1
    guns = [t for t in world.turrets if t.host_pillar_id == late[0].pillar_id]
    while late[0].is_waiting:
        world.update(STEP, InputState())
        assert late[0].rise < 0.1
        assert not any(world.weapons.is_turret_visible_to_player(t) for t in guns)
        assert world.elapsed < 60.0
    assert all(c.rise == 1.0 for c in columns if c is not late[0])
    assert math.isclose(arc_ahead(world.stronghold_angle, late[0], radius), GUN_COLUMN_LATE_ARC, abs_tol=1.0)
    world.stronghold_stage._sweep_timer = 99.0  # noqa: SLF001
    while late[0].rise < 1.0:
        world.update(STEP, InputState())
    assert arc_ahead(world.stronghold_angle, late[0], radius) > 28.0  # Time left to shoot its guns


def test_columns_still_below_the_floor_vanish_unseen_with_the_boss() -> None:
    world = _world_with_gun_columns()
    late = next(p for p in world.cover_pillars if p.is_waiting)
    boss = world.active_boss
    assert boss is not None
    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
    assert late not in world.old_pillars
    assert not any((b.position - late.base).length() < 5.0 for b in world.bursts)


def test_sentries_of_the_second_room_fire_at_the_sheltered_player_during_the_sweep() -> None:
    world = _world_with_pillars_up(1)
    world.invincible = True
    boss = world.active_boss
    assert boss is not None
    sweeps = attacked = 0
    seen: set[int] = set()
    was_sweeping = has_fired = False
    while world.elapsed < 60.0:
        before = {e.enemy_id: e.position for e in world.enemies if e.active}
        world.update(STEP, InputState())
        boss.hp = boss.max_hp
        is_sweeping = world.room_sweep is not None
        new = {p.shot_id for p in world.projectiles if p.source == "sentry shot"} - seen
        seen |= new
        if is_sweeping and not was_sweeping:
            sweeps += 1
            has_fired = False
        if is_sweeping and new and not has_fired:
            attacked += 1
            has_fired = True
        was_sweeping = is_sweeping
        for sentry in world.enemies:
            if sentry.alive and sentry.active and sentry.sentry_state != "peeking":
                assert point_hits_cover(sentry.position, 0.7, world.cover_pillars) is None
                if sentry.enemy_id in before:
                    assert (sentry.position - before[sentry.enemy_id]).length() < 1.5
    assert sweeps >= 3
    assert attacked >= sweeps - 1


def test_notch_opens_to_the_front_and_is_solid_from_behind() -> None:
    world = _world_with_gun_columns()
    column = next(p for p in world.cover_pillars if p.kind == "gun_column")
    column.rise = 1.0
    for low, high in GUN_COLUMN_NOTCHES:
        middle = column.base + Vec3(0.0, (low + high) / 2.0, 0.0)
        inside = middle + column.facing * 1.5
        front, back = middle + column.facing * 12.0, middle - column.facing * 12.0
        assert cover_between(front, inside, [column]) is None
        assert cover_between(inside, front, [column]) is None
        assert cover_between(back, inside, [column]) is column
        assert cover_between(front, back, [column]) is column
        above = Vec3(0.0, (high - low) / 2.0 + 1.0, 0.0)  # Between the notches, or over the upper one
        assert cover_between(front + above, inside + above, [column]) is column
        assert point_hits_cover(inside, 0.4, [column], through_notch=True) is None
        assert point_hits_cover(inside, 0.4, [column]) is column
        assert point_hits_cover(middle - column.facing * 1.5, 0.4, [column], through_notch=True) is column


def test_gun_column_sinks_once_all_its_guns_are_destroyed() -> None:
    world = _world_with_gun_columns()
    world.enemies.clear()
    column = next(p for p in world.cover_pillars if p.kind == "gun_column")
    column.rise = 1.0
    guns = [t for t in world.turrets if t.host_pillar_id == column.pillar_id]
    assert len(guns) == 2
    for gun in guns:
        assert not column.retracting
        world.damage.apply_damage_to_turret(gun, damage=gun.hp, from_wingman=False)
        world.update(STEP, InputState())
    assert column.retracting
    for _ in range(75):
        world.update(STEP, InputState())
    assert column not in world.cover_pillars
    assert any(p.kind == "gun_column" for p in world.cover_pillars)  # The others still have guns


def test_squadron_can_shoot_the_guns_in_the_notch() -> None:
    world = _world_with_gun_columns()
    destroyed = world.player.turrets_destroyed
    for _ in range(600):
        guns = [t for t in world.turrets if world.weapons.is_turret_visible_to_player(t)]
        if guns:
            nearest = min(guns, key=lambda t: (t.position - world.player.world_pos).length())
            shot_dir = (nearest.position - world.player.world_pos).normalize()
            world.projectiles.append(
                Projectile(position=world.player.world_pos, velocity=shot_dir * 60.0, friendly=True, ttl=2.0)
            )
        world.update(STEP, InputState())
    assert world.player.turrets_destroyed > destroyed


def test_wingmen_hide_behind_pillars_during_the_sweep_and_return_smoothly() -> None:
    for layer_idx in (0, 1):
        world = _world_with_pillars_up(layer_idx)
        world.invincible = True
        hidden = checked = sweeps = 0
        was_sweeping = False
        previous = [wm.position for wm in world.wingmen]
        for _ in range(1500):
            world.update(1.0 / 30.0, InputState())
            boss = world.active_boss
            assert boss is not None
            boss.hp = boss.max_hp
            sweep = world.room_sweep
            sweeps += sweep is not None and not was_sweeping
            was_sweeping = sweep is not None
            for wm, old in zip(world.wingmen, previous, strict=True):
                assert (wm.position - old).length() < 2.0
                if sweep is not None and sweep.is_firing:
                    checked += 1
                    hidden += cover_between(boss.position, wm.position, world.cover_pillars) is not None
            previous = [wm.position for wm in world.wingmen]
        assert sweeps >= 2
        assert hidden >= checked * 0.8
        # Without a sweep, everybody finds back into formation
        world.stronghold_stage._sweep_timer = 99.0  # noqa: SLF001
        for _ in range(300):
            world.update(1.0 / 30.0, InputState())
        assert world.room_sweep is None
        assert not any(wm.is_hiding for wm in world.wingmen)


def test_shadow_of_a_sinking_column_matches_its_current_shape() -> None:
    column = build_gun_column(1, floor_y=0.0, ceiling_height=34.0, orbit_radius=64.0, angle=0.3, u=4.5)
    across = Vec3(column.facing.z, 0.0, -column.facing.x)

    def is_solid(point: Vec3) -> bool:
        rel = point - column.base
        height = point.y - column.slide_y
        if math.hypot(rel.x, rel.z) > column.radius or not (point.y >= 0.0 and height <= column.height):
            return False
        in_notch = any(low < height < high for low, high in GUN_COLUMN_NOTCHES)
        return not (in_notch and rel.dot(column.facing) > 0.0)

    checked = {True: 0, False: 0}
    for rise in (1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.0):
        column.rise = rise
        for side in (-2.0, 0.5, 2.5, 4.0):
            for start_y in (9.3, 16.1, 20.7):
                for end_y in (8.6, 14.9, 19.4):
                    for sign in (-1.0, 1.0):
                        offset = Vec3(column.base.x, 0.0, column.base.z) + across * side
                        start = offset + column.facing * (12.0 * sign) + Vec3(0.0, start_y, 0.0)
                        end = offset - column.facing * (12.0 * sign) + Vec3(0.0, end_y, 0.0)
                        expected = any(is_solid(start + (end - start) * (k / 600.0)) for k in range(601))
                        assert (cover_between(start, end, [column]) is not None) == expected
                        checked[expected] += 1
    assert min(checked.values()) > 50


def test_gun_column_sinks_even_during_the_sweep_and_wingmen_look_for_another_shield() -> None:
    world = _world_with_gun_columns()
    world.invincible = True
    boss = world.active_boss
    assert boss is not None
    column = None
    while column is None:
        world.update(STEP, InputState())
        boss.hp = boss.max_hp
        assert world.elapsed < 120.0
        if world.room_sweep is not None:
            used = {wm.hide_pillar_id for wm in world.wingmen}
            column = next((p for p in world.cover_pillars if p.kind == "gun_column" and p.pillar_id in used), None)
    for gun in [t for t in world.turrets if t.host_pillar_id == column.pillar_id]:
        world.damage.apply_damage_to_turret(gun, damage=gun.hp, from_wingman=False)
    world.update(STEP, InputState())
    before = [wm.position for wm in world.wingmen]
    world.update(STEP, InputState())  # The wingmen notice it one step later
    assert world.room_sweep is not None
    assert column.retracting
    for _ in range(50):
        assert all(wm.hide_pillar_id != column.pillar_id for wm in world.wingmen)
        assert all((wm.position - old).length() < 2.0 for wm, old in zip(world.wingmen, before, strict=True))
        before = [wm.position for wm in world.wingmen]
        world.update(STEP, InputState())
    assert column.rise < 0.1


def _world_after_sweep_behind_pillar(layer_idx: int) -> GameWorld:
    """Return a world at the end of a sweep, with the player straight behind the pillar that shielded it."""
    world = _world_with_pillars_up(layer_idx)
    world.invincible = True
    boss = world.active_boss
    assert boss is not None
    while world.sweep_pause is None:
        move = 0.0
        if world.room_sweep is not None:
            shield = min(
                (p for p in world.cover_pillars if (p.base - world.player.world_pos).dot(world.player.forward) > 0.0),
                key=lambda p: (p.base - world.player.world_pos).length(),
            )
            move = max(-1.0, min(1.0, shield.u - world.player.u))
        world.update(STEP, InputState(move_x=move))
        boss.hp = boss.max_hp
        assert world.elapsed < 90.0
    assert world.stronghold_stage.is_pillar_ahead
    return world


def test_squadron_waits_after_the_sweep_until_the_player_has_cleared_the_pillar() -> None:
    for layer_idx in (0, 1):
        for direction in (-1.0, 1.0):
            world = _world_after_sweep_behind_pillar(layer_idx)
            start = world.elapsed
            hits = len(world.damage_log)
            while world.elapsed - start < 3.5:
                waited = world.elapsed - start
                # A player who needs 1.5 s to react still gets away without a scratch
                steer = direction if waited > 1.5 and world.stronghold_stage.is_pillar_ahead else 0.0
                world.update(STEP, InputState(move_x=steer))
                if world.sweep_pause is not None:
                    assert world.player.speed < 1.0
            assert world.sweep_pause is None
            assert world.player.speed > 5.0
            assert not any(e.source == "pillar" for e in world.damage_log[hits:])


def test_touching_a_pillar_during_the_wait_is_harmless() -> None:
    for waiting in (True, False):
        world = _world_after_sweep_behind_pillar(0)
        pillar = world.cover_pillars[0]
        pillar.base = Vec3(world.player.world_pos.x, pillar.base.y, world.player.world_pos.z)
        pillar.angle = world.stronghold_angle
        pillar.u = world.player.u
        world.player.collision_timer = world.player.invuln_timer = 0.0
        if not waiting:
            world.sweep_pause = None
        hits = len(world.damage_log)
        world.update(STEP, InputState())
        assert any(e.source == "pillar" for e in world.damage_log[hits:]) != waiting
        assert point_hits_cover(world.player.world_pos, 0.8, [pillar]) is None


def test_squadron_does_not_wait_forever_after_the_sweep() -> None:
    world = _world_after_sweep_behind_pillar(0)
    start = world.elapsed
    while world.sweep_pause is not None:
        world.update(STEP, InputState())
        assert world.elapsed - start < SWEEP_PAUSE_TIMES[1] + 0.2
    assert world.elapsed - start > SWEEP_PAUSE_TIMES[1] - 0.2


def test_both_guns_of_a_tower_or_column_earn_the_squadron_bonus() -> None:
    def bonuses(world: GameWorld) -> list[int]:
        return [popup.points for popup in world.score_popups if popup.is_bonus]

    towers = GameWorld(stage="stronghold")
    sizes = Counter(t.squad_key for t in towers.turrets)
    assert None not in sizes
    assert Counter(sizes.values()) == {2: 13, 1: 24}
    alone = next(t for t in towers.turrets if sizes[t.squad_key] == 1)
    towers.damage.apply_damage_to_turret(alone, damage=alone.hp, from_wingman=False)
    assert bonuses(towers) == []

    columns = _world_with_gun_columns()
    columns.enemies.clear()
    columns.wingmen.clear()
    pairs = Counter(t.squad_key for t in columns.turrets)
    assert set(pairs.values()) == {2}

    for world, key in ((towers, next(k for k, n in sizes.items() if n == 2)), (columns, next(iter(pairs)))):
        for gun in [t for t in world.turrets if t.squad_key == key]:
            assert bonuses(world) == []
            world.damage.apply_damage_to_turret(gun, damage=gun.hp, from_wingman=False)
            points = bonuses(world)
            world.update(STEP, InputState())
        assert points == [200]


def test_later_gun_columns_carry_up_to_four_guns_in_two_notches() -> None:
    for wave, count in enumerate(GUN_COLUMN_WAVE_GUNS):
        world = _world_with_pillars_up(1)
        boss = world.active_boss
        assert boss is not None
        world.stronghold_stage._gun_waves = wave  # noqa: SLF001
        boss.hp = int(boss.max_hp * GUN_COLUMN_WAVES[wave][0])
        world.update(STEP, InputState())
        assert set(Counter(t.host_pillar_id for t in world.turrets).values()) == {count}
        assert {t.notch_index for t in world.turrets} == {0, 1}

    world = _world_with_gun_columns(4)
    assert len({t.turret_id for t in world.turrets}) == len(world.turrets)
    column = next(p for p in world.cover_pillars if p.kind == "gun_column")
    column.rise = 1.0
    world.update(STEP, InputState())
    guns = [t for t in world.turrets if t.host_pillar_id == column.pillar_id]
    assert min((a.position - b.position).length() for a in guns for b in guns if a is not b) > 2.0 * 1.3
    for gun in guns:
        low, high = GUN_COLUMN_NOTCHES[gun.notch_index]
        assert low + 1.4 < gun.position.y - column.base.y < high - 1.4
        front = Vec3(column.base.x, column.base.y + 15.0, column.base.z) + column.facing * 25.0
        assert cover_between(front, gun.position, [column]) is None  # Both notches are open to the squadron
