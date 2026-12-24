# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools

from dswarm.cover import (
    COVER_ROWS,
    arc_ahead,
    build_cover_pillars,
    cover_between,
    find_clear_offset,
    point_hits_cover,
)
from dswarm.input import InputState
from dswarm.world import PLAYER_RADIUS, STRONGHOLD_CORRIDOR_U_HALF, GameWorld, Projectile

STEP = 1.0 / 30.0


def _world_with_pillars_up() -> GameWorld:
    world = GameWorld(stage="stronghold")
    world.invincible = True
    for pillar in world.cover_pillars:
        pillar.rise = 1.0
    return world


def test_every_pillar_row_leaves_a_passage() -> None:
    for row in COVER_ROWS:
        walls = sorted((u - radius, u + radius) for kind, u, radius in row if kind == "pillar")
        edges = [-STRONGHOLD_CORRIDOR_U_HALF, *itertools.chain(*walls), STRONGHOLD_CORRIDOR_U_HALF]
        widest = max(edges[i + 1] - edges[i] for i in range(0, len(edges), 2))
        assert widest > 4.0 * PLAYER_RADIUS


def test_pillars_keep_the_arrival_point_clear_and_wrap_around_the_room() -> None:
    pillars = build_cover_pillars(floor_y=0.0, ceiling_height=30.0, orbit_radius=60.0, start_angle=1.0)
    assert all(abs(arc_ahead(1.0, p, 60.0)) >= 25.0 for p in pillars)
    clear_u = find_clear_offset(pillars, pillars[0].angle, 60.0, pillars[0].u, 2.0, 5.0)
    assert abs(clear_u - pillars[0].u) >= pillars[0].radius + 2.0 - 1e-6


def test_pillar_stops_shots_and_line_of_sight() -> None:
    world = _world_with_pillars_up()
    pillar = next(p for p in world.cover_pillars if p.kind == "pillar")
    center = pillar.base + world.player.up * 10.0
    side = world.player.forward * (pillar.radius + 4.0)
    assert cover_between(center - side, center + side, world.cover_pillars) is pillar
    assert point_hits_cover(center, 0.1, world.cover_pillars) is pillar
    world.projectiles = [
        Projectile(position=center + side, velocity=world.player.forward * -30.0, friendly=False, ttl=5.0)
    ]
    shot = world.projectiles[0]
    for _ in range(15):
        world._update_projectiles(STEP)  # noqa: SLF001
    assert all(p is not shot for p in world.projectiles)


def test_flying_into_a_pillar_costs_little_hp_and_pushes_the_craft_aside() -> None:
    world = _world_with_pillars_up()
    world.enemies.clear()
    world.active_boss = None
    for _ in range(300):
        world.update(STEP, InputState())
        assert point_hits_cover(world.player.world_pos, 0.0, world.cover_pillars) is None
    assert world.damage_log
    assert {e.cause for e in world.damage_log} == {"collision"}


def test_room_sweep_hits_in_the_open_but_not_behind_a_pillar() -> None:
    outcomes: dict[bool, bool] = {}
    for hide in (False, True):
        world = _world_with_pillars_up()
        world.enemies.clear()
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
