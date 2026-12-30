# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import random
from dataclasses import replace

from dswarm.entities import Projectile
from dswarm.simulation import SKILLS, SimulatedPilot, find_threats, simulate_stage
from dswarm.world import GameWorld


def test_simulated_run_is_repeatable_and_accounts_for_all_damage() -> None:
    first = simulate_stage("planet", SKILLS["average"], 3, invincible=True, time_limit=30.0)
    second = simulate_stage("planet", SKILLS["average"], 3, invincible=True, time_limit=30.0)
    assert first == second
    assert first.kills > 0
    assert sum(first.damage_by_source.values()) == first.total_damage


def test_shots_are_told_apart_by_their_own_numbers() -> None:
    world = GameWorld(stage="space", seed=1)
    p = world.player
    for side in (0.0, 1.0):
        place = p.world_pos + p.forward * 30.0 + p.right * side
        world.projectiles.append(Projectile(position=place, velocity=p.forward * -40.0, friendly=False, ttl=5.0))
    keys = [threat.key for threat in find_threats(world, {}) if isinstance(threat.key, tuple)]
    assert keys == [("shot", proj.shot_id) for proj in world.projectiles]
    assert len(set(keys)) == 2


def test_careful_pilot_takes_less_damage_than_a_blind_one() -> None:
    expert = SKILLS["expert"]
    blind = replace(expert, miss_rate=1.0)
    careful_damage = sum(
        simulate_stage("stronghold", expert, s, invincible=True, time_limit=32.0).total_damage for s in range(3)
    )
    blind_damage = sum(
        simulate_stage("stronghold", blind, s, invincible=True, time_limit=32.0).total_damage for s in range(3)
    )
    assert careful_damage < blind_damage


def test_anchi_only_holds_the_trigger_down() -> None:
    world = GameWorld(stage="space", seed=0)
    pilot = SimulatedPilot(SKILLS["anchi"], random.Random(1))
    for _ in range(90):
        inp = pilot.poll(world)
        assert inp.fire
        assert (inp.move_x, inp.move_y, inp.aim_x, inp.aim_y) == (0.0, 0.0, 0.0, 0.0)
        world.update(1.0 / 30.0, inp)
    assert (world.player.offset_u, world.player.offset_v) == (0.0, 0.0)


def test_pilot_keeps_track_of_moves_it_has_already_decided_on() -> None:
    pilot = SimulatedPilot(SKILLS["novice"], random.Random(1))
    pilot._move = (1.0, 0.0)  # noqa: SLF001
    pilot._moves.extend([(10.2, -1.0, 0.0), (10.5, 0.0, 1.0)])  # noqa: SLF001
    for duration, expected in ((0.1, (0.1, 0.0)), (0.4, (0.0, 0.0)), (0.6, (-0.1, 0.1))):
        shift = pilot._pending_shift(10.0, duration)  # noqa: SLF001
        assert all(abs(a - b) < 1e-9 for a, b in zip(shift, expected, strict=True))
