# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import csv
import io
import random
from dataclasses import replace
from typing import TYPE_CHECKING

from dswarm.entities import LockedTarget, Missile, Projectile
from dswarm.simulation import (
    SKILLS,
    SimulatedPilot,
    find_threats,
    find_whole_squads,
    simulate_stage,
    write_campaigns,
)
from dswarm.squadron import SquadronState
from dswarm.world import GameWorld

if TYPE_CHECKING:
    from dswarm.entities import Enemy, TargetKind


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


def _squads_of_size(world: GameWorld, size: int) -> list[list[Enemy]]:
    squads: dict[tuple[str, int, float], list[Enemy]] = {}
    for enemy in world.enemies:
        if enemy.squad_key is not None:
            squads.setdefault(enemy.squad_key, []).append(enemy)
    return [squad for squad in squads.values() if len(squad) == size]


def _launches(world: GameWorld, pilot: SimulatedPilot, targets: list[Enemy]) -> bool:
    """Return True if the pilot lets go of the trigger with locks on these enemies."""
    world.elapsed += 10.0
    world.locked_targets = []
    assert pilot._holds_trigger(world)  # noqa: SLF001
    world.locked_targets = [LockedTarget("enemy", e.enemy_id, e.position, 40.0) for e in targets]
    for _ in range(40):
        world.elapsed += 0.05
        if not pilot._holds_trigger(world):  # noqa: SLF001
            return True
    return False


def test_ace2_saves_its_missiles_for_crowds_and_bosses() -> None:
    world = GameWorld(stage="space", seed=0)
    pilot = SimulatedPilot(SKILLS["ace2"], random.Random(1))
    place = world.player.world_pos + world.player.forward * 40.0
    first_id = _squads_of_size(world, 5)[0][0].enemy_id  # The others follow it

    def release_time(kind: TargetKind, targets: int, each: int = 1) -> float | None:
        """Return how long the pilot holds the trigger with these locks, or None if it is not released at all."""
        world.elapsed += 10.0
        begin = world.elapsed
        world.locked_targets = []
        assert pilot._holds_trigger(world)  # noqa: SLF001
        world.locked_targets = [LockedTarget(kind, first_id + i % targets, place, 40.0) for i in range(targets * each)]
        while world.elapsed < begin + 5.0:
            world.elapsed += 0.05
            if not pilot._holds_trigger(world):  # noqa: SLF001
                return world.elapsed - begin
        return None

    world.player.missiles_ready = 9  # None to spare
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
    # There is nothing to wait for at a boss once no squadron is left to earn a bonus
    waiting = release_time("boss", 1, each=3)
    assert waiting is not None
    assert waiting >= 0.6
    world.enemies = []
    hurried = release_time("boss", 1, each=3)
    assert hurried is not None
    assert hurried < 0.1


def test_ace2_launches_when_the_salvo_finishes_off_a_squadron() -> None:
    world = GameWorld(stage="space", seed=0)
    pilot = SimulatedPilot(SKILLS["ace2"], random.Random(1))
    world.player.missiles_ready = 9  # None to spare
    squad = _squads_of_size(world, 3)[0]
    others = _squads_of_size(world, 5)[0]
    assert _launches(world, pilot, squad)
    assert not _launches(world, pilot, squad[:2])
    assert not _launches(world, pilot, squad[:2] + others[:2])  # Many, but of two squadrons
    # One that a missile already flies to counts as done, but needs no salvo of its own
    place = world.player.world_pos
    world.missiles = [Missile(place, place, place, "enemy", squad[2].enemy_id)]
    assert _launches(world, pilot, squad[:2])
    assert not _launches(world, pilot, squad[2:])
    world.missiles = []
    squad[2].alive = False
    squad[2].shot_down_by = "wingman"
    assert _launches(world, pilot, squad[:2])
    squad[2].shot_down_by = ""  # Got away, and the bonus with it
    assert not _launches(world, pilot, squad[:2])


def test_ace2_launches_at_any_targets_with_missiles_to_spare() -> None:
    world = GameWorld(stage="space", seed=0)
    pilot = SimulatedPilot(SKILLS["ace2"], random.Random(1))
    mixed = [squad[0] for squad in _squads_of_size(world, 5) + _squads_of_size(world, 4) + _squads_of_size(world, 3)]
    for upgrades, spare in ((0, 10), (3, 16)):  # Four more than a full salvo
        world.player.missile_upgrades = upgrades
        world.player.missiles_ready = spare
        assert _launches(world, pilot, mixed[:3])
        assert not _launches(world, pilot, mixed[:2])
        world.player.missiles_ready = spare - 1
        assert not _launches(world, pilot, mixed[:3])


def test_whole_squads_leave_out_those_that_lost_their_bonus() -> None:
    world = GameWorld(stage="fleet", seed=0)
    squads = find_whole_squads(world)
    assert any(key[0] == "turret" for squad in squads for key in squad.left)
    assert all(len(squad.left) == squad.size > 1 for squad in squads)
    member = _squads_of_size(world, 4)[0][0]
    member.alive = False
    assert len(find_whole_squads(world)) == len(squads) - 1
    member.shot_down_by = "player"
    found = find_whole_squads(world)
    assert len(found) == len(squads)
    (hit,) = [squad for squad in found if len(squad.left) < squad.size]
    assert hit.preference > max(squad.preference for squad in squads if squad.size == hit.size)


def test_ace2_prefers_the_last_ship_of_a_squadron() -> None:
    world = GameWorld(stage="space", seed=0)
    p = world.player
    squad = _squads_of_size(world, 3)[0]
    stray = _squads_of_size(world, 4)[0]
    stray[1].alive = False  # Got away
    for enemy in squad[1:]:
        enemy.alive = False
        enemy.shot_down_by = "player"
    for enemy, side in ((squad[0], 6.0), (stray[0], -3.0)):
        enemy.active = True
        enemy.position = p.world_pos + p.forward * 50.0 + p.right * side
    aims = {}
    for name in ("ace", "ace2"):
        pilot = SimulatedPilot(SKILLS[name], random.Random(1))
        aims[name] = pilot._choose_aim(world)[0]  # noqa: SLF001
    assert aims["ace"] < 0.0 < aims["ace2"]


def test_pilot_keeps_track_of_moves_it_has_already_decided_on() -> None:
    pilot = SimulatedPilot(SKILLS["novice"], random.Random(1))
    pilot._move = (1.0, 0.0)  # noqa: SLF001
    pilot._moves.extend([(10.2, -1.0, 0.0), (10.5, 0.0, 1.0)])  # noqa: SLF001
    for duration, expected in ((0.1, (0.1, 0.0)), (0.4, (0.0, 0.0)), (0.6, (-0.1, 0.1))):
        shift = pilot._pending_shift(10.0, duration)  # noqa: SLF001
        assert all(abs(a - b) < 1e-9 for a, b in zip(shift, expected, strict=True))
