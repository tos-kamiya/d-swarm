# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import csv
import io
import random
from dataclasses import replace
from typing import TYPE_CHECKING

from dswarm.entities import LockedTarget, Projectile
from dswarm.simulation import (
    CROWDED_ZONES,
    MISSILE_RESERVE,
    SKILLS,
    SimulatedPilot,
    find_threats,
    simulate_stage,
    write_campaigns,
)
from dswarm.squadron import SquadronState
from dswarm.world import GameWorld

if TYPE_CHECKING:
    from dswarm.entities import TargetKind


def test_simulated_run_is_repeatable_and_accounts_for_all_damage() -> None:
    first = simulate_stage("planet", SKILLS["average"], 3, invincible=True, time_limit=30.0)
    second = simulate_stage("planet", SKILLS["average"], 3, invincible=True, time_limit=30.0)
    assert first == second
    assert first.kills > 0
    assert sum(first.damage_by_source.values()) == first.total_damage


def test_records_of_campaigns_tell_what_happened_in_each_stage() -> None:
    novice = SKILLS["novice"]
    cleared = simulate_stage("space", novice, 1)
    lost = simulate_stage("stronghold", novice, 1, squadron=SquadronState(hp=1, wingmen=1, score=500))
    cut_short = simulate_stage("space", SKILLS["average"], 0, time_limit=5.0)
    file = io.StringIO()
    write_campaigns(file, [[cleared, lost], [cut_short]])
    assert "\r" not in file.getvalue()
    rows = list(csv.DictReader(io.StringIO(file.getvalue())))
    assert [(r["skill"], r["stage"], r["outcome"]) for r in rows] == [
        ("average", "space", "timeout"),
        ("novice", "space", "clear"),
        ("novice", "stronghold", "lost"),
    ]
    for r in rows:
        assert int(r["wingmen_start"]) - int(r["respawns"]) - int(r["repairs"]) == int(r["wingmen_end"])
        assert 0 <= int(r["squadron_bonus"]) <= int(r["stage_score"])
    assert int(rows[1]["squadron_bonus"]) > 0
    assert rows[1]["hp_before_repair"] == rows[1]["hp_at_end"]
    assert (rows[2]["hp_at_start"], rows[2]["wingmen_start"], rows[2]["respawns"]) == ("1", "1", "1")
    assert (rows[2]["hp_at_end"], rows[2]["hp_before_repair"]) == ("0", "0")
    assert int(rows[2]["stage_score"]) == lost.squadron.score - 500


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


def test_ace2_saves_its_missiles_for_crowds_and_bosses() -> None:
    world = GameWorld(stage="space", seed=0)
    pilot = SimulatedPilot(SKILLS["ace2"], random.Random(1))
    place = world.player.world_pos + world.player.forward * 40.0

    def release_time(kind: TargetKind, targets: int, each: int = 1) -> float | None:
        """Return how long the pilot holds the trigger with these locks, or None if it is not released at all."""
        world.elapsed += 10.0
        begin = world.elapsed
        world.locked_targets = []
        assert pilot._holds_trigger(world)  # noqa: SLF001
        world.locked_targets = [LockedTarget(kind, i % targets, place, 40.0) for i in range(targets * each)]
        while world.elapsed < begin + 5.0:
            world.elapsed += 0.05
            if not pilot._holds_trigger(world):  # noqa: SLF001
                return world.elapsed - begin
        return None

    assert release_time("enemy", 3) is None
    crowd = release_time("enemy", 4)
    assert crowd is not None
    assert 0.2 <= crowd <= 0.5
    boss = release_time("boss", 1, each=2)
    assert boss is not None
    assert 0.6 <= boss <= 0.8
    # A full salvo leaves at once, and is larger after an upgrade
    full = release_time("boss", 1, each=6)
    assert full is not None
    assert full < 0.1
    world.player.missile_upgrades = 1
    upgraded = release_time("boss", 1, each=6)
    assert upgraded is not None
    assert upgraded >= 0.6


def test_ace2_keeps_a_reserve_outside_the_zones_with_many_enemies() -> None:
    world = GameWorld(stage="space", seed=0)
    pilot = SimulatedPilot(SKILLS["ace2"], random.Random(1))
    place = world.player.world_pos + world.player.forward * 40.0

    def launches(targets: int, ready: int) -> bool:
        world.elapsed += 10.0
        world.player.missiles_ready = ready
        world.locked_targets = []
        assert pilot._holds_trigger(world)  # noqa: SLF001
        world.locked_targets = [LockedTarget("enemy", i, place, 40.0) for i in range(targets)]
        for _ in range(40):
            world.elapsed += 0.05
            if not pilot._holds_trigger(world):  # noqa: SLF001
                return True
        return False

    zone_start = CROWDED_ZONES["space"][0][0]
    world.player.s = zone_start - 1.0
    assert launches(4, MISSILE_RESERVE + 4)
    assert not launches(4, MISSILE_RESERVE + 3)
    assert not launches(3, 20)
    world.player.s = zone_start
    assert launches(3, 3)
    assert not launches(2, 20)


def test_pilot_keeps_track_of_moves_it_has_already_decided_on() -> None:
    pilot = SimulatedPilot(SKILLS["novice"], random.Random(1))
    pilot._move = (1.0, 0.0)  # noqa: SLF001
    pilot._moves.extend([(10.2, -1.0, 0.0), (10.5, 0.0, 1.0)])  # noqa: SLF001
    for duration, expected in ((0.1, (0.1, 0.0)), (0.4, (0.0, 0.0)), (0.6, (-0.1, 0.1))):
        shift = pilot._pending_shift(10.0, duration)  # noqa: SLF001
        assert all(abs(a - b) < 1e-9 for a, b in zip(shift, expected, strict=True))
