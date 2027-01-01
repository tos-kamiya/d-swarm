# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from collections import Counter

from pyglet.math import Vec3

from dswarm.input import InputState
from dswarm.planet import (
    PLANET_GRAVITY,
    ballistic_position,
    entry_buffet_velocity,
    entry_turbulence,
    free_fall_time,
    siege_curtain_rows,
    solve_ballistic_velocity,
)
from dswarm.rail import planet_course_s
from dswarm.tuning import BASE_SPEED
from dswarm.world import GameWorld


def _planet_world(rail_fraction: float) -> GameWorld:
    world = GameWorld(stage="planet")
    world.invincible = True
    world.player.s = planet_course_s(world.rail, rail_fraction)
    return world


def _entry_world(altitude: float) -> GameWorld:
    world = _planet_world(0.5)
    world.player.s = next(f.s for f in world.rail.sample_frames if f.position.y <= altitude)
    return world


def test_squadron_falls_fast_from_orbit_and_slows_down_before_the_plains() -> None:
    world = GameWorld(stage="planet")
    world.invincible = True
    assert world.player.world_pos.y > 4000.0
    debris = [o for o in world.obstacles if o.pass_time is not None]
    near_misses: dict[float, float] = {}
    fastest = 0.0
    entry_end = planet_course_s(world.rail, 0.275)
    while world.player.s < entry_end:
        world.update(1.0 / 60.0, InputState())
        fastest = max(fastest, world.player.speed)
        for o in world.obstacles:
            if o.pass_time is not None and abs(o.s - world.player.s) < 1.0:
                near_misses.setdefault(o.pass_time, world.elapsed)
        assert all((wm.position - world.player.world_pos).length() < 60.0 for wm in world.wingmen)
    assert fastest > 500.0
    assert 23.0 < world.elapsed < 29.0  # The last seconds are a glide in view of the other squadrons
    assert world.player.speed < BASE_SPEED * 1.3
    # The debris falls along, so that it passes one after the other, and slowly enough to dodge
    assert len(near_misses) >= len(debris) - 1
    assert all(abs(passed - planned) < 0.3 for planned, passed in near_misses.items())


def test_turbulence_is_limited_to_the_atmospheric_entry() -> None:
    assert entry_turbulence(4500.0) == 0.0
    assert entry_turbulence(1500.0) == 1.0
    assert entry_turbulence(20.0) == 0.0
    assert entry_buffet_velocity(3.0, 0.0) == (0.0, 0.0)


def test_controls_answer_poorly_during_the_entry() -> None:
    def drift(world: GameWorld, move_x: float) -> float:
        for _ in range(12):
            world.update(1.0 / 30.0, InputState(move_x=move_x))
        return world.player.u

    # Compare flying with and without the stick, which cancels out the buffeting itself
    entry_answer = drift(_entry_world(2500.0), 1.0) - drift(_entry_world(2500.0), 0.0)
    plains_answer = drift(_planet_world(0.45), 1.0) - drift(_planet_world(0.45), 0.0)
    assert 0.0 < entry_answer < plains_answer * 0.5
    # The craft is pushed off course even though nobody touches the stick
    idle = _entry_world(3000.0)
    offsets = []
    for _ in range(90):
        idle.update(1.0 / 30.0, InputState())
        offsets.append(math.hypot(idle.player.u, idle.player.v))
    assert max(offsets) > 2.0


def test_no_enemy_appears_before_the_entry_is_over() -> None:
    world = _entry_world(4500.0)
    entry_end = next(f.s for f in world.rail.sample_frames if f.section_name == "AIR DEFENSE ZONE")
    assert all(e.trigger_s > entry_end * 0.95 for e in world.enemies)
    kinds = [e.kind for e in sorted(world.enemies, key=lambda e: e.trigger_s)]
    assert kinds.index("bomber") < kinds.index("howitzer")


def test_ballistic_solution_reaches_the_target_on_a_curve() -> None:
    origin, target = Vec3(0.0, 0.0, 0.0), Vec3(10.0, 5.0, -60.0)
    velocity = solve_ballistic_velocity(origin, target, 2.0)
    assert (ballistic_position(origin, velocity, 2.0) - target).length() < 1e-6
    midpoint = ballistic_position(origin, velocity, 1.0)
    assert midpoint.y > 5.0 + 1.0  # Well above the straight line
    assert math.isclose(-0.5 * PLANET_GRAVITY.y * free_fall_time(15.0) ** 2, 15.0)


def test_each_battery_of_howitzers_earns_the_squadron_bonus() -> None:
    world = GameWorld(stage="planet")
    howitzers = [e for e in world.enemies if e.kind == "howitzer"]
    sizes = Counter(e.squad_key for e in howitzers)
    assert None not in sizes
    assert list(sizes.values()) == [2, 2, 3, 3, 2]
    third = [e for e in howitzers if e.squad_key == list(sizes)[2]]
    for howitzer in third:
        assert world.squadron_bonus == 0
        world.damage.apply_damage_to_enemy(howitzer, damage=howitzer.hp, from_wingman=False)
    assert world.squadron_bonus == 300


def test_no_energy_tower_hides_a_howitzer_from_the_flight_path() -> None:
    world = GameWorld(stage="planet")
    for howitzer in (e for e in world.enemies if e.kind == "howitzer"):
        for ahead in (30.0, 40.0, 50.0, 60.0):  # Leaves more than two seconds to shoot it
            origin = world.rail.sample(howitzer.s - ahead).position
            line = howitzer.position - origin
            free = world.weapons._raycast_blocker_distance(origin, line.normalize(), line.length())  # noqa: SLF001
            assert free > line.length() - howitzer.radius, (howitzer.enemy_id, ahead)


def test_howitzer_shell_curves_into_a_player_that_does_not_dodge() -> None:
    world = _planet_world(0.60)
    for enemy in world.enemies:
        enemy.alive = enemy.kind == "howitzer"
    world.turrets.clear()
    world.obstacles.clear()
    paths: dict[int, list[Vec3]] = {}
    for _ in range(300):
        world.update(1.0 / 30.0, InputState())
        for shell in world.projectiles:
            if shell.is_ballistic:
                paths.setdefault(id(shell), []).append(shell.position)
        if any(e.source == "shell" for e in world.damage_log):
            break
    assert any(e.source == "shell" for e in world.damage_log)
    # The flight path bulges upward from the straight line between its ends
    path = max(paths.values(), key=len)
    middle = len(path) // 2
    straight = path[0] + (path[-1] - path[0]) * (middle / (len(path) - 1))
    assert path[middle].y > straight.y + 2.0


def test_siege_curtain_fills_up_row_by_row() -> None:
    volleys = [siege_curtain_rows(i) for i in range(8)]
    assert [sum(len(row) for row in rows) for rows in volleys] == [4, 6, 8, 10, 12, 12, 12, 12]
    for rows in volleys:
        assert all(len(row) <= 4 for row in rows)  # Never a closed row
        assert all(len(row) == 4 for row in rows[:-1])
    assert volleys[4] != volleys[5]


def test_exposed_core_throws_growing_volleys() -> None:
    world = _planet_world(0.90)
    for _ in range(300):
        world.update(1.0 / 30.0, InputState())
    boss = world.active_boss
    assert boss is not None
    world.wingmen.clear()
    world.projectiles.clear()
    boss.reserve_pods = []
    for pod in boss.pods:
        pod.alive = False
    seen: dict[int, float] = {}
    alive_shells = []
    for _ in range(int(30 * 12.0)):
        boss.fire_timer = 9.0  # No aimed shots
        world.update(1.0 / 30.0, InputState())
        for shell in world.projectiles:
            if shell.is_ballistic and id(shell) not in seen:
                seen[id(shell)] = world.elapsed
                alive_shells.append(shell)  # Keeps the ids unique
    # Shells of one row are launched together
    row_sizes = [count for _, count in sorted(Counter(seen.values()).items())]
    assert row_sizes[:11] == [4, 4, 2, 4, 4, 4, 4, 2, 4, 4, 4]


def _is_hit_by_curtain_when_staying_at(u: float) -> bool:
    world = _planet_world(0.90)
    boss = world.active_boss
    assert boss is not None
    world.wingmen.clear()
    boss.reserve_pods = []
    for pod in boss.pods:
        pod.alive = False
    for _ in range(int(30 * 20.0)):
        boss.fire_timer = 9.0  # No aimed shots
        world.player.offset_u = u
        world.update(1.0 / 30.0, InputState())
    assert abs(world.player.u - u) < 0.5
    return any(e.source == "shell" for e in world.damage_log)


def test_no_place_is_safe_from_the_siege_curtain_without_moving() -> None:
    assert all(_is_hit_by_curtain_when_staying_at(u) for u in (-8.3, -2.76, 0.0, 2.76, 8.3))


def test_siege_mortar_blocks_the_shaft_until_destroyed() -> None:
    world = _planet_world(0.90)
    for _ in range(300):
        world.update(1.0 / 30.0, InputState())
    boss = world.active_boss
    assert boss is not None
    assert boss.alive
    assert world.planet_stage.siege_engaged
    assert world.player.speed < 1.0
    # The core is armored while a mortar is left
    hp_before = boss.hp
    world.damage.apply_damage_to_boss(boss, damage=5, from_wingman=False)
    assert boss.hp == hp_before
    for pod in boss.pods:
        world.damage.apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)
    # Six reserve mortars come up, armored until they are in place, and keep the core protected
    world.wingmen.clear()
    assert boss.has_active_barrier
    world.update(1.0 / 30.0, InputState())
    reserves = [pod for pod in boss.pods if pod.alive]
    assert len(reserves) == 6
    assert world.planet_stage.siege_reserves_rising
    low = [pod.position.y for pod in reserves]
    world.damage.apply_damage_to_boss_pod(reserves[0], damage=99, from_wingman=False)
    world.damage.apply_damage_to_boss(boss, damage=5, from_wingman=False)
    assert reserves[0].alive
    assert boss.hp == hp_before
    for _ in range(120):
        world.update(1.0 / 30.0, InputState())
    assert not world.planet_stage.siege_reserves_rising
    assert all(pod.position.y > y + 10.0 for pod, y in zip(reserves, low, strict=True))
    for pod in reserves:
        world.damage.apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)
    assert not boss.has_active_barrier
    assert boss.core_exposure == 0.0
    for _ in range(40):
        world.update(1.0 / 30.0, InputState())
    assert boss.core_exposure == 1.0
    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
    assert not boss.alive
    assert not world.planet_cleared
    for _ in range(300):
        world.update(1.0 / 30.0, InputState())
    assert world.planet_cleared
    assert world.player.lap == 1
