# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Tests of the missile upgrades won by shooting down spirals."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from dswarm.entities import LockedTarget
from dswarm.geometry import moon_terrain_height
from dswarm.input import InputState
from dswarm.squadron import ATTACK_DAMAGE, SquadronState
from dswarm.tuning import (
    MAX_LOCKONS,
    MAX_MISSILE_UPGRADES,
    MISSILE_CAPACITY,
    MISSILE_RELOAD_TIME,
    MISSILE_RESPAWN_BONUS,
    MOON_WAVE2_TRIGGER_S,
    STAGE_ORDER,
)
from dswarm.world import GameWorld

if TYPE_CHECKING:
    from dswarm.entities import Enemy, StageId


def _spiral(world: GameWorld) -> Enemy:
    spiral = next(e for e in world.enemies if e.kind == "spiral")
    spiral.active = True
    return spiral


def _shoot_down(world: GameWorld, spiral: Enemy) -> None:
    spiral.alive = True
    spiral.hp = spiral.max_hp
    world.damage.damage_target(spiral, damage=spiral.hp, from_wingman=False)


def test_one_spiral_in_each_stage_but_the_stronghold() -> None:
    counts = {stage: sum(e.kind == "spiral" for e in GameWorld(stage=stage).enemies) for stage in STAGE_ORDER}
    assert counts == {"space": 1, "asteroid": 1, "moon": 1, "fleet": 1, "planet": 1, "stronghold": 0}


def test_the_spiral_does_not_shift_the_numbers_of_the_howitzers() -> None:
    # Which of their shells go wide depends on whether the number is odd or even
    enemies = GameWorld(stage="planet").enemies
    first = next(e for e in enemies if e.kind == "howitzer")
    before = [e for e in enemies if e.kind in ("flank", "swoop", "bomber")]
    assert first.enemy_id == len(before) + 1
    assert enemies[-1].kind == "spiral"


def test_spirals_raise_the_limits_up_to_the_top() -> None:
    world = GameWorld(stage="space")
    p = world.player
    spiral = _spiral(world)
    limits = []
    for _ in range(MAX_MISSILE_UPGRADES + 1):
        _shoot_down(world, spiral)
        limits.append((p.max_lockons, p.missile_capacity, p.missiles_ready))
    assert limits == [(8, 21, 21), (10, 22, 22), (12, 23, 23), (12, 23, 23)]
    # The last one breaks like any other enemy and brings only its points
    assert [burst.is_upgrade for burst in world.voxel_bursts] == [True] * MAX_MISSILE_UPGRADES
    assert len(world.wrecks) == 1
    assert sum(popup.is_upgrade for popup in world.score_popups) == MAX_MISSILE_UPGRADES
    assert p.score == 300 * (MAX_MISSILE_UPGRADES + 1)
    p.missiles_ready = 0
    world.weapons.reload_missiles(MISSILE_RELOAD_TIME * 100.0)
    assert p.missiles_ready == 23


def test_ramming_a_spiral_gains_nothing() -> None:
    world = GameWorld(stage="space")
    spiral = _spiral(world)
    world.enemies = [spiral]
    spiral.position = world.player.world_pos
    world._check_ramming()  # noqa: SLF001
    assert not spiral.alive
    assert world.player.missile_upgrades == 0
    assert not world.voxel_bursts


def test_an_upgraded_salvo_is_full_and_no_wider() -> None:
    world = GameWorld(stage="space", squadron=SquadronState(missile_upgrades=MAX_MISSILE_UPGRADES))
    world.update(0.02, InputState())
    p = world.player
    assert p.lock_limit == 12

    def widest(count: int) -> float:
        world.missiles.clear()
        p.missiles_ready = p.missile_capacity
        ahead = p.world_pos + p.forward * 40.0
        world.locked_targets = [LockedTarget("beacon", idx, ahead, 40.0) for idx in range(count)]
        world.weapons._fire_missile_salvo()  # noqa: SLF001
        assert len(world.missiles) == count
        return max(abs(missile.velocity.dot(p.lock_right)) for missile in world.missiles)

    assert widest(12) == pytest.approx(widest(MAX_LOCKONS), rel=0.02)


def test_upgrades_are_carried_on_but_lost_with_the_ship() -> None:
    world = GameWorld(stage="space", squadron=SquadronState(hp=ATTACK_DAMAGE, wingmen=2))
    _shoot_down(world, _spiral(world))
    state = world.squadron_after_stage()
    assert state.missile_upgrades == 1
    following = GameWorld(stage="asteroid", squadron=state)
    p = following.player
    assert (p.max_lockons, p.missile_capacity, p.missiles_ready) == (8, 21, 21)

    following.enemies.clear()
    following.meteors.clear()
    following.damage_player("shot")
    assert (p.missile_upgrades, p.missiles_ready) == (0, MISSILE_CAPACITY)
    p.missiles_ready = MISSILE_CAPACITY - MISSILE_RESPAWN_BONUS + 1
    while following.respawn_timer > 0.0:
        following.update(0.1, InputState())
    assert p.missiles_ready == MISSILE_CAPACITY
    assert following.squadron_after_stage().missile_upgrades == 0
    # A retry starts with what the squadron brought into the stage
    assert following.squadron.missile_upgrades == 1


def test_a_spiral_is_never_a_supply_carrier() -> None:
    world = GameWorld(stage="space")
    spiral = _spiral(world)
    world.enemies = [spiral]
    world.beacons.clear()
    assert spiral not in list(world._supply_candidates())  # noqa: SLF001


@pytest.mark.parametrize("stage", ["moon", "planet"])
def test_spirals_above_the_ground_come_alone_and_within_reach(stage: StageId) -> None:
    world = GameWorld(stage=stage)
    world.invincible = True
    spiral = next(e for e in world.enemies if e.kind == "spiral")
    world.player.s = spiral.trigger_s - 1.0
    others = [e for e in world.enemies if e.kind in ("flank", "swoop", "bomber")]
    for enemy in others:
        if enemy.trigger_s < spiral.trigger_s:
            enemy.alive = False
    seen = 0.0
    while spiral.alive and spiral.s > world.player.s:
        world.update(0.05, InputState())
        if not spiral.active:
            continue
        seen += 0.05
        if stage == "moon":
            place = spiral.position
            assert place.y > moon_terrain_height(place.x, place.z, world.crater_ridges) + spiral.radius + 2.0
            assert not any(e.alive and e.active for e in others)
    assert 4.5 < seen < 9.0
    if stage == "moon":
        assert spiral.trigger_s < MOON_WAVE2_TRIGGER_S
        assert world.player.section_name == "QUIET MARE"
