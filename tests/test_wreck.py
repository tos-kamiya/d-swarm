# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise

from pyglet.math import Mat4, Vec3, Vec4

from dswarm.entities import BurstEffect, StationCylinder
from dswarm.input import InputState
from dswarm.main import SOLID_ENEMY_MODELS
from dswarm.models import load_model
from dswarm.placement import build_asteroid_mining_boss, build_space_beacon_carrier
from dswarm.tuning import BLAST_MAX_RADIUS, STRONGHOLD_DESCENT_DELAY
from dswarm.world import GameWorld
from dswarm.wreck import (
    LAMP_OUT,
    PLAYER_WRECK_SEQUENCES,
    SEQUENCE_TIME,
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
    assert all(wreck_shape(kind) == shape for kind, shape in SOLID_ENEMY_MODELS.items())
    assert wreck_shape("flank") == wreck_shape("swoop") == "fighter"
    assert wreck_shape("chain") == "chain"
    assert wreck_shape("sentry") == "hatch_drone"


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
        world.damage.apply_damage_to_enemy(enemy, damage=1, from_wingman=False)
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
    world.damage.apply_damage_to_enemy(enemy, damage=enemy.hp, from_wingman=False)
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
    world.damage.apply_damage_to_enemy(enemy, damage=1, from_wingman=False)
    assert not world.bursts[-1].is_blast
    world.damage.apply_damage_to_enemy(enemy, damage=1, from_wingman=False)
    assert world.bursts[-1].is_blast
    assert 1.0 < world.bursts[-1].blast_radius <= BLAST_MAX_RADIUS
    assert world.bursts[-1].lifetime < WRECK_TIME / 2  # The pieces outlast the light
    assert not BurstEffect(Vec3(0.0, 0.0, 0.0), duration=0.8, is_ring=True).is_blast


def test_beacons_and_the_carrier_of_the_space_stage_leave_wrecks() -> None:
    world = GameWorld(stage="space")
    beacon = world.beacons[0]
    world.damage.apply_damage_to_beacon(beacon, damage=beacon.hp, from_wingman=False)
    assert [wreck.shape for wreck in world.wrecks] == ["beacon"]

    boss = build_space_beacon_carrier(world.player.world_pos + world.player.forward * 48.0, world.rail.sample(0.0))
    world.active_boss = boss
    for pod in boss.pods:
        world.damage.apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)
    assert [wreck.shape for wreck in world.wrecks[1:]] == ["generator"] * len(boss.pods)
    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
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
    boss = build_asteroid_mining_boss(world.rail.sample(world.player.s))
    boss.approach_age = 20.0
    world.active_boss = boss
    world.update(0.02, InputState())
    pod = next(pod for pod in boss.pods if pod.pod_kind == "barrier_gen")
    world.damage.apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)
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
    world.damage.apply_damage_to_boss_pod(robot, damage=robot.hp, from_wingman=False)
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
    world.damage.apply_damage_to_boss_pod(driver, damage=driver.hp, from_wingman=False)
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
    tank, carrier = [e for e in world.enemies if e.kind == "tank"][:2]
    world.damage.apply_damage_to_enemy(tank, damage=1, from_wingman=False)
    assert [wreck.shape for wreck in world.wrecks] == ["tank"]
    assert world.wrecks[0].position == tank.position
    assert (world.wrecks[0].locate(Vec3(0.0, 1.0, 0.0)) - tank.position - tank.surface_normal).length() < 1e-4
    world.supply_carrier = carrier
    world.damage.apply_damage_to_enemy(carrier, damage=1, from_wingman=False)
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
        world.damage.apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)
        assert world.wrecks[-1].shape == shapes[pod.pod_kind]
        if pod is generator:
            assert world.wrecks[-1].orientation == turned
    assert len(world.wrecks) == 3
    assert not world.moon_cleared

    world.wrecks.clear()
    pillar = next(
        pod for pod in boss.pods if pod.pod_kind == "tower_pillar" and pod.barrier_group == panel.barrier_group
    )
    world.damage.apply_damage_to_boss_pod(pillar, damage=pillar.hp, from_wingman=False)
    assert world.moon_cleared
    assert not any(pod.alive for pod in boss.pods)
    # The other pillars were hidden behind their panels, and the lowest one is part of the tower
    left = sorted(wreck.shape for wreck in world.wrecks)
    assert left == ["generator"] * 4 + ["laser_cannon"] * 4 + ["moon_tower"] + ["tower_panel"] * 5 + ["tower_pillar"]


def test_wrecks_of_the_fleet_turn_with_the_ship_under_them() -> None:
    world = GameWorld(stage="fleet")
    world.invincible = True
    world.update(0.02, InputState())
    whole = [
        t for t in world.turrets if not t.is_cut_turret and not world.station_cylinders[t.cylinder_id - 1].split_age
    ]
    gun, heavy = next(t for t in whole if not t.is_heavy), next(t for t in whole if t.is_heavy)
    bot = next(e for e in world.enemies if e.kind == "repair_bot")
    world.player.s = bot.base_s - 40.0
    world.update(0.02, InputState())
    for turret in (gun, heavy):
        world.damage.apply_damage_to_turret(turret, damage=turret.hp, from_wingman=False)
    world.damage.apply_damage_to_enemy(bot, damage=bot.hp, from_wingman=False)
    assert [wreck.shape for wreck in world.wrecks] == ["turret", "heavy_turret", "repair_bot"]
    assert len(world.bursts) == 3
    ships = {c.cylinder_id: c for c in world.station_cylinders}
    hosts = [ships[gun.cylinder_id], ships[heavy.cylinder_id], ships[bot.host_cylinder_id]]
    effects: list[tuple[Wreck | BurstEffect, StationCylinder]] = [
        *zip(world.wrecks, hosts, strict=True),
        *zip(world.bursts, hosts, strict=True),
    ]

    def seen_from(ship: StationCylinder, point: Vec3) -> tuple[float, float, float]:
        offset = point - ship.axis_origin
        x, y = offset.dot(ship.right), offset.dot(ship.up)
        return math.atan2(y, x) - ship.angle, math.hypot(x, y), offset.dot(ship.axis_dir)

    before = [(effect.position, seen_from(ship, effect.position)) for effect, ship in effects]
    ups = [wreck.orientation @ Vec4(0.0, 1.0, 0.0, 0.0) for wreck in world.wrecks]
    for _ in range(10):
        world.update(0.02, InputState())
    for (effect, ship), (start, place) in zip(effects, before, strict=True):
        assert (effect.position - start).length() > 0.3
        turned, radius, along = seen_from(ship, effect.position)
        assert math.isclose(math.cos(turned - place[0]), 1.0, abs_tol=1e-6)
        assert math.isclose(radius, place[1], abs_tol=1e-2)
        assert math.isclose(along, place[2], abs_tol=1e-2)
    # The guns still stand upright on the hull
    for wreck, ship, up in zip(world.wrecks[:2], hosts[:2], ups[:2], strict=True):
        now = wreck.orientation @ Vec4(0.0, 1.0, 0.0, 0.0)
        outward = wreck.position - ship.axis_origin
        outward -= ship.axis_dir * outward.dot(ship.axis_dir)
        assert Vec3(now.x, now.y, now.z).normalize().dot(outward.normalize()) > 0.95
        assert (Vec3(now.x, now.y, now.z) - Vec3(up.x, up.y, up.z)).length() > 0.01


def test_wrecks_on_the_ship_that_splits_drift_off_with_its_pieces() -> None:
    world = GameWorld(stage="fleet")
    world.invincible = True
    ship = next(c for c in world.station_cylinders if c.is_splittable)
    world.player.s = ship.s_start - 40.0
    for _ in range(5):
        world.update(0.02, InputState())
    gun = next(t for t in world.turrets if t.is_cut_turret and t.cylinder_id == ship.cylinder_id)
    world.damage.apply_damage_to_turret(gun, damage=gun.hp, from_wingman=False)
    wreck = world.wrecks[-1]
    assert wreck.shape == "small_turret"
    piece = next(p for p in world.station_split_pieces if p.piece_id == gun.split_piece_id)
    distance = (wreck.position - piece.axis_origin).length()
    start, origin = wreck.position, piece.axis_origin
    for _ in range(10):
        world.update(0.02, InputState())
    assert (piece.axis_origin - origin).length() > 0.05
    assert (wreck.position - start).length() > 0.05
    assert math.isclose((wreck.position - piece.axis_origin).length(), distance, abs_tol=1e-2)


def test_hull_leech_leaves_a_wreck_on_its_ship() -> None:
    world = GameWorld(stage="fleet")
    world.update(0.02, InputState())
    boss = world.active_boss
    assert boss is not None
    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
    assert world.fleet_cleared
    wreck = world.wrecks[-1]
    assert wreck.shape == "leech"
    assert wreck.hull_mount is not None
    assert (wreck.locate(Vec3(0.0, 1.0, 0.0)) - wreck.position).normalize().dot(boss.surface_normal) > 0.999
    world.bursts.clear()
    for _ in range(20):
        world._update_bursts(0.02)  # noqa: SLF001
    assert any(burst.is_blast and burst.hull_mount is not None for burst in world.bursts)


def test_bosses_of_the_stronghold_leave_wrecks_with_their_pods() -> None:
    world = GameWorld(stage="stronghold")
    for layer, shape in enumerate(("warden", "crusher", "overmind")):
        assert world.stronghold_layer_idx == layer
        world.stronghold_phase = "orbit"
        world.stronghold_stage._spawn_layer_boss(layer)  # noqa: SLF001
        world.update(0.02, InputState())
        boss = world.active_boss
        assert boss is not None
        world.wrecks.clear()
        pod = boss.pods[0]
        world.damage.apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)
        assert [wreck.shape for wreck in world.wrecks] == ["boss_pod"]
        assert world.wrecks[0].position == pod.position
        turned = world.stronghold_stage.stronghold_boss_orientation(boss)
        world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
        assert [wreck.shape for wreck in world.wrecks] == ["boss_pod"] * len(boss.pods) + [shape]
        wreck = world.wrecks[-1]
        assert wreck.orientation == turned
        assert wreck.velocity.length() > 1.0
        assert any(burst.position == boss.position and burst.velocity == wreck.velocity for burst in world.bursts)
    assert world.stronghold_cleared


def test_squadron_watches_the_boss_of_a_room_fall_apart_before_it_dives() -> None:
    world = GameWorld(stage="stronghold")
    world.stronghold_phase = "orbit"
    layer = world.stronghold_layers[0]
    world.stronghold_y, world.stronghold_radius, world.stronghold_pitch = layer.orbit_y, layer.orbit_radius, 0.0
    world.stronghold_stage._spawn_layer_boss(0)  # noqa: SLF001
    for _ in range(60):
        world.update(1 / 60, InputState())
    boss = world.active_boss
    assert boss is not None
    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
    wreck = world.wrecks[-1]
    for _ in range(round(60 * STRONGHOLD_DESCENT_DELAY)):
        world.update(1 / 60, InputState())
        assert world.enemy_motion.is_point_on_screen(wreck.position)
    assert abs(world.stronghold_pitch) < 0.01
    for _ in range(60):
        world.update(1 / 60, InputState())
    assert world.stronghold_y < layer.orbit_y - 5.0


def test_pieces_fall_down_however_the_enemy_was_turned() -> None:
    model = load_model("boss_pod_wreck")
    sequence = WRECK_SEQUENCES["boss_pod"][0]
    turned = Mat4.from_rotation(1.1, Vec3(0.3, 0.5, 1.0).normalize())
    wreck = Wreck("boss_pod", 0, Vec3(0.0, 0.0, 0.0), turned)
    weightless = replace(sequence, fall=0.0)
    for part in build_wreck_parts(model, sequence):
        assert part.release is not None
        since = SEQUENCE_TIME - part.release.start
        end, floating = (
            _place(turned @ wreck_part_matrix(s, part, SEQUENCE_TIME, wreck.down), part.pivot)
            for s in (sequence, weightless)
        )
        assert (end - floating - Vec3(0.0, -0.5 * sequence.fall * since**2, 0.0)).length() < 1e-3


def test_enemies_of_the_planet_leave_wrecks() -> None:
    world = GameWorld(stage="planet")
    for kind in ("bomber", "howitzer"):
        enemy = next(e for e in world.enemies if e.kind == kind)
        enemy.active = True
        world.damage.apply_damage_to_enemy(enemy, damage=enemy.hp, from_wingman=False)
        assert world.wrecks[-1].shape == kind


def test_fortress_falls_into_the_shaft_with_its_core() -> None:
    world = GameWorld(stage="planet")
    boss = world.active_boss
    assert boss is not None
    reserves = list(boss.reserve_pods)
    mortar = boss.pods[0]
    world.damage.apply_damage_to_boss_pod(mortar, damage=mortar.hp, from_wingman=False)
    assert [wreck.shape for wreck in world.wrecks] == ["siege_mortar"]
    assert world.wrecks[0].position == mortar.position
    boss.pods, boss.reserve_pods = reserves, []
    for pod in reserves:
        pod.rise = 1.0
        world.damage.apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)
    assert [wreck.shape for wreck in world.wrecks[1:]] == ["siege_reserve"] * len(reserves)
    world.wrecks.clear()
    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
    assert [wreck.shape for wreck in world.wrecks] == ["siege_fortress", "siege_core"]
    model = load_model("siege_fortress_wreck")
    for sequence in WRECK_SEQUENCES["siege_fortress"]:
        for part in build_wreck_parts(model, sequence):
            # Nothing is left in the way of the squadron
            assert part.release is not None
            assert _place(wreck_part_matrix(sequence, part, SEQUENCE_TIME), part.pivot).y < -5.0


def test_guns_of_the_shaft_and_supply_carriers_leave_no_wreck() -> None:
    world = GameWorld(stage="fleet")
    gun = world.turrets[0]
    world.supply_carrier = gun
    world.damage.apply_damage_to_turret(gun, damage=gun.hp, from_wingman=False)
    assert world.wrecks == []
    assert len(world.voxel_bursts) == 1

    world = GameWorld(stage="stronghold")
    world.stronghold_stage._build_room_cover(0, 0.0)  # noqa: SLF001
    tower_gun = world.turrets[0]
    world.damage.apply_damage_to_turret(tower_gun, damage=tower_gun.hp, from_wingman=False)
    assert [wreck.shape for wreck in world.wrecks] == ["turret"]
    world.stronghold_stage._build_room_cover(2, 0.0)  # noqa: SLF001
    shaft_gun = world.turrets[0]
    world.damage.apply_damage_to_turret(shaft_gun, damage=shaft_gun.hp, from_wingman=False)
    assert len(world.wrecks) == 1


def test_claws_of_the_mining_robot_come_off_whole_and_one_by_one() -> None:
    parts = build_wreck_parts(load_model("mining_robot_wreck"), WRECK_SEQUENCES["mining_robot"][0])
    claws = [part for part in parts if part.release and part.pivot.z > 1.25 and math.hypot(*part.pivot.xy) > 0.4]
    assert len({part.release.start for part in claws if part.release}) == len(claws) == 3
    assert len({len(part.model.indices) for part in claws}) == 1


def test_player_nose_keeps_canopy_visor_and_shells_together() -> None:
    model = load_model("player_wreck")
    for sequence in PLAYER_WRECK_SEQUENCES:
        parts = build_wreck_parts(model, sequence)
        assert sum(len(part.model.indices) for part in parts) == len(model.indices)
        (nose,) = (part for part in parts if part.release is sequence.breaks[0])
        materials = {nose.model.palette[i].name.partition(".")[0] for i in nose.model.slots}
        assert {"black", "lamp", "ceramic", "machine"} <= materials
        assert min(nose.model.positions[2::3]) == min(model.positions[2::3])
        assert max(nose.model.positions[2::3]) < 0


def test_player_breakups_cycle_across_replacements_and_retries() -> None:
    world = GameWorld(stage="space")
    for i in range(len(PLAYER_WRECK_SEQUENCES) + 1):
        world.enemies.clear()
        world.projectiles.clear()
        world.player.hp = 1
        world.damage_player("shot")
        assert world.player_wreck_variant == i % len(PLAYER_WRECK_SEQUENCES)
        if i == 1:
            world.reset()
        else:
            for _ in range(100):
                world.update(0.05, InputState())
