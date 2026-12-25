# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from itertools import pairwise

from pyglet.math import Mat4, Vec3, Vec4

from dswarm.input import InputState
from dswarm.main import SOLID_ENEMY_MODELS
from dswarm.models import load_model
from dswarm.world import BLAST_MAX_RADIUS, BurstEffect, GameWorld
from dswarm.wreck import (
    LAMP_OUT,
    SEQUENCE_TIME,
    WHOLE_KINDS,
    WRECK_MAX_SPEED,
    WRECK_PACE,
    WRECK_SEQUENCES,
    WRECK_TIME,
    Wreck,
    build_wreck_parts,
    wreck_part_matrix,
    wreck_shape,
)


def _place(matrix: Mat4, point: Vec3) -> Vec3:
    spot = matrix @ Vec4(point.x, point.y, point.z, 1.0)
    return Vec3(spot.x, spot.y, spot.z)


def test_every_enemy_breaks_up_as_the_shape_it_is_drawn_with() -> None:
    assert set(SOLID_ENEMY_MODELS) == WHOLE_KINDS | (set(WRECK_SEQUENCES) - {"fighter"})
    assert wreck_shape("flank") == wreck_shape("swoop") == "fighter"
    assert wreck_shape("chain") == "chain"
    assert wreck_shape("crab") is None


def test_wrecks_start_as_the_intact_enemy_and_come_apart() -> None:
    for shape, sequences in WRECK_SEQUENCES.items():
        intact, model = load_model(shape), load_model(f"{shape}_wreck")
        assert len(sequences) == 3
        for axis in range(3):
            assert math.isclose(max(intact.positions[axis::3]), max(model.positions[axis::3]), abs_tol=1e-3)
            assert math.isclose(min(intact.positions[axis::3]), min(model.positions[axis::3]), abs_tol=1e-3)
        for sequence in sequences:
            parts = build_wreck_parts(model, sequence)
            assert sum(len(part.model.indices) for part in parts) == len(model.indices)
            # Every break finds pieces to take off, all of them before the wreck fades
            assert {id(part.release) for part in parts if part.release} == {id(b) for b in sequence.breaks}
            assert all(b.start < SEQUENCE_TIME * 0.7 for b in sequence.breaks)
            for part in parts:
                start = _place(wreck_part_matrix(sequence, part, 0.0), part.pivot)
                assert (start - part.pivot).length() < 1e-4
                if part.release is None:
                    continue
                # No jump at the moment of the break, and a clear way off from there
                before, after, late = (
                    _place(wreck_part_matrix(sequence, part, age), part.pivot)
                    for age in (part.release.start, part.release.start + 1e-4, SEQUENCE_TIME)
                )
                assert (after - before).length() < 0.01
                assert (late - before).length() > 0.2


def test_shot_enemies_leave_wrecks_that_vary_and_vanish() -> None:
    world = GameWorld(stage="space")
    world.invincible = True
    enemy = next(e for e in world.enemies if e.kind == "chain")
    enemy.active = True
    enemy.velocity = Vec3(0.0, 0.0, 90.0)
    variants = []
    for _ in range(12):
        enemy.alive = True
        enemy.hp = 1
        world._apply_damage_to_enemy(enemy, damage=1, from_wingman=False)  # noqa: SLF001
        variants.append(world.wrecks[-1].variant)
    assert all(a != b for a, b in pairwise(variants))
    assert set(variants) == {0, 1, 2}
    assert len(world.bursts) == 12
    assert all(burst.is_blast for burst in world.bursts)
    assert world.bursts[-1].velocity == world.wrecks[-1].velocity  # The explosion stays with the wreck
    assert world.wrecks[-1].velocity.length() <= WRECK_MAX_SPEED + 1e-6
    shot = list(world.wrecks)
    for _ in range(int(WRECK_TIME / 0.05) + 2):
        world.update(0.05, InputState())
    assert not any(wreck is old for wreck in world.wrecks for old in shot)


def test_supply_carrier_leaves_voxels_instead_of_a_wreck() -> None:
    world = GameWorld(stage="space")
    enemy = world.enemies[0]
    enemy.active = True
    world.supply_carrier = enemy
    world._apply_damage_to_enemy(enemy, damage=enemy.hp, from_wingman=False)  # noqa: SLF001
    assert len(world.voxel_bursts) == 1
    assert world.wrecks == []


def test_lamps_of_wrecks_go_out_and_they_fade() -> None:
    wreck = Wreck("fighter", 0, Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), velocity=Vec3(1.0, 0.0, 0.0))
    assert wreck.lamp == wreck.opacity == 1.0
    wreck.advance(LAMP_OUT * WRECK_PACE + 0.01)
    assert wreck.lamp == 0.0
    assert wreck.position.x > 0.0
    wreck.advance(WRECK_TIME)
    assert wreck.opacity == 0.0


def test_only_destruction_explodes() -> None:
    world = GameWorld(stage="space")
    enemy = world.enemies[0]
    enemy.active = True
    enemy.hp = 2
    world._apply_damage_to_enemy(enemy, damage=1, from_wingman=False)  # noqa: SLF001
    assert not world.bursts[-1].is_blast
    world._apply_damage_to_enemy(enemy, damage=1, from_wingman=False)  # noqa: SLF001
    assert world.bursts[-1].is_blast
    assert 1.0 < world.bursts[-1].blast_radius <= BLAST_MAX_RADIUS
    assert world.bursts[-1].lifetime < WRECK_TIME / 2  # The pieces outlast the light
    assert not BurstEffect(Vec3(0.0, 0.0, 0.0), duration=0.8, is_ring=True).is_blast
