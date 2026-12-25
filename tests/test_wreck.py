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
from dswarm.world import (
    BLAST_MAX_RADIUS,
    BurstEffect,
    GameWorld,
    _build_asteroid_mining_boss,
    _build_space_beacon_carrier,
)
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
    assert set(SOLID_ENEMY_MODELS) == WHOLE_KINDS | (
        set(WRECK_SEQUENCES)
        - {"fighter", "beacon", "generator", "boss", "mining_robot", "mass_driver", "tank"}
        - {"laser_cannon", "tower_panel", "tower_pillar", "moon_tower"}
    )
    assert wreck_shape("flank") == wreck_shape("swoop") == "fighter"
    assert wreck_shape("chain") == "chain"
    assert wreck_shape("repair_bot") is None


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
    wreck = Wreck("fighter", 0, Vec3(0.0, 0.0, 0.0), Mat4(), velocity=Vec3(1.0, 0.0, 0.0))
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


def test_beacons_and_the_carrier_of_the_space_stage_leave_wrecks() -> None:
    world = GameWorld(stage="space")
    beacon = world.beacons[0]
    world._apply_damage_to_beacon(beacon, damage=beacon.hp, from_wingman=False)  # noqa: SLF001
    assert [wreck.shape for wreck in world.wrecks] == ["beacon"]

    boss = _build_space_beacon_carrier(world.player.world_pos + world.player.forward * 48.0, world.rail.sample(0.0))
    world.active_boss = boss
    for pod in boss.pods:
        world._apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)  # noqa: SLF001
    assert [wreck.shape for wreck in world.wrecks[1:]] == ["generator"] * len(boss.pods)
    world._apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)  # noqa: SLF001
    assert not boss.alive
    wreck = world.wrecks[-1]
    assert wreck.shape == "boss"
    # Further explosions go off all over the wreck
    world.bursts.clear()
    blasts = 0
    while not wreck.is_over:
        known = len(world.bursts)
        world._update_bursts(0.02)  # noqa: SLF001
        blasts += max(0, len(world.bursts) - known)
    assert wreck.age > 2 * WRECK_TIME
    assert blasts >= 4


def test_wrecks_on_the_mining_asteroid_move_with_it() -> None:
    world = GameWorld(stage="asteroid")
    world.invincible = True
    world.asteroid_boss_spawned = True
    boss = _build_asteroid_mining_boss(world.rail.sample(world.player.s))
    boss.approach_age = 20.0
    world.active_boss = boss
    world.update(0.02, InputState())
    pod = next(pod for pod in boss.pods if pod.pod_kind == "barrier_gen")
    world._apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)  # noqa: SLF001
    wreck, burst = world.wrecks[-1], world.bursts[-1]
    assert wreck.shape == "generator"
    for _ in range(10):
        world.update(0.02, InputState())
        assert (wreck.position - pod.position).length() < 1e-3
        assert (burst.position - pod.position).length() < 1e-3

    robot = next(pod for pod in boss.pods if pod.pod_kind == "mining_robot")
    for pod in boss.pods:
        pod.alive = pod.alive and pod.barrier_group != robot.barrier_group
    robot.alive = True
    world._apply_damage_to_boss_pod(robot, damage=robot.hp, from_wingman=False)  # noqa: SLF001
    wreck = world.wrecks[-1]
    assert wreck.shape == "mining_robot"
    world.bursts.clear()
    for _ in range(10):
        world.update(0.02, InputState())
    assert (wreck.position - robot.position).length() < 1e-3
    assert any(burst.is_blast and burst.mount is not None for burst in world.bursts)

    # The wreck of the last unit drifts off on the asteroid
    driver = next(pod for pod in boss.pods if pod.pod_kind == "mass_driver")
    for pod in boss.pods:
        pod.alive = pod is driver
    known = len(world.wrecks)
    world._apply_damage_to_boss_pod(driver, damage=driver.hp, from_wingman=False)  # noqa: SLF001
    assert world.asteroid_cleared
    assert [wreck.shape for wreck in world.wrecks[known:]] == ["mass_driver"]
    wreck = world.wrecks[-1]
    offset = (wreck.position - boss.asteroid_pos).length()
    start = boss.asteroid_pos
    for _ in range(20):
        world.update(0.02, InputState())
    assert (boss.asteroid_pos - start).length() > 5.0
    assert math.isclose((wreck.position - boss.asteroid_pos).length(), offset, abs_tol=1e-2)


def test_loose_pieces_fall_where_the_sequence_says_so() -> None:
    model = load_model("tower_panel_wreck")
    for sequence in WRECK_SEQUENCES["tower_panel"]:
        for part in build_wreck_parts(model, sequence):
            assert part.release is not None
            since = SEQUENCE_TIME - part.release.start
            flown = part.pivot + part.release.drift(part.pivot) * since
            place = _place(wreck_part_matrix(sequence, part, SEQUENCE_TIME), part.pivot)
            assert math.isclose(flown.y - place.y, sequence.fall * since**2 / 2, abs_tol=1e-3)
            assert place.y < flown.y - 1.0


def test_moon_tanks_leave_wrecks_unless_they_carry_supplies() -> None:
    world = GameWorld(stage="moon")
    tank, carrier = world.moon_tanks[:2]
    world._apply_damage_to_moon_tank(tank, damage=1)  # noqa: SLF001
    assert [wreck.shape for wreck in world.wrecks] == ["tank"]
    assert world.wrecks[0].position == tank.position
    assert (world.wrecks[0].locate(Vec3(0.0, 1.0, 0.0)) - tank.position - tank.normal).length() < 1e-4
    world.supply_carrier = carrier
    world._apply_damage_to_moon_tank(carrier, damage=1)  # noqa: SLF001
    assert len(world.wrecks) == 1
    assert len(world.voxel_bursts) == 1


def test_laser_tower_comes_apart_with_what_is_left_of_it() -> None:
    world = GameWorld(stage="moon")
    boss = world.active_boss
    assert boss is not None
    world.elapsed = 3.0
    panel, cannon, generator = (
        next(pod for pod in boss.pods if pod.pod_kind == kind)
        for kind in ("tower_panel", "laser_cannon", "barrier_gen")
    )
    shapes = {"tower_panel": "tower_panel", "laser_cannon": "laser_cannon", "barrier_gen": "generator"}
    for pod in (panel, cannon, generator):
        turned = world.generator_orientation(pod, boss)
        world._apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)  # noqa: SLF001
        assert world.wrecks[-1].shape == shapes[pod.pod_kind]
        if pod is generator:
            assert world.wrecks[-1].orientation == turned
    assert len(world.wrecks) == 3
    assert not world.moon_cleared

    world.wrecks.clear()
    pillar = next(
        pod for pod in boss.pods if pod.pod_kind == "tower_pillar" and pod.barrier_group == panel.barrier_group
    )
    world._apply_damage_to_boss_pod(pillar, damage=pillar.hp, from_wingman=False)  # noqa: SLF001
    assert world.moon_cleared
    assert not any(pod.alive for pod in boss.pods)
    # The other pillars were hidden behind their panels, and the lowest one is part of the tower
    left = sorted(wreck.shape for wreck in world.wrecks)
    assert left == ["generator"] * 4 + ["laser_cannon"] * 4 + ["moon_tower"] + ["tower_panel"] * 5 + ["tower_pillar"]


def test_claws_of_the_mining_robot_come_off_whole_and_one_by_one() -> None:
    parts = build_wreck_parts(load_model("mining_robot_wreck"), WRECK_SEQUENCES["mining_robot"][0])
    claws = [part for part in parts if part.release and part.pivot.z > 1.25 and math.hypot(*part.pivot.xy) > 0.4]
    assert len({part.release.start for part in claws if part.release}) == len(claws) == 3
    assert len({len(part.model.indices) for part in claws}) == 1
