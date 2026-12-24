# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import random
from dataclasses import replace

from dswarm.simulation import SKILLS, SimulatedPilot, simulate_stage


def test_simulated_run_is_repeatable_and_accounts_for_all_damage() -> None:
    first = simulate_stage("planet", SKILLS["average"], 3, invincible=True, time_limit=30.0)
    second = simulate_stage("planet", SKILLS["average"], 3, invincible=True, time_limit=30.0)
    assert first == second
    assert first.kills > 0
    assert sum(first.damage_by_source.values()) == first.total_damage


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


def test_pilot_keeps_track_of_moves_it_has_already_decided_on() -> None:
    pilot = SimulatedPilot(SKILLS["novice"], random.Random(1))
    pilot._move = (1.0, 0.0)  # noqa: SLF001
    pilot._moves.extend([(10.2, -1.0, 0.0), (10.5, 0.0, 1.0)])  # noqa: SLF001
    for duration, expected in ((0.1, (0.1, 0.0)), (0.4, (0.0, 0.0)), (0.6, (-0.1, 0.1))):
        shift = pilot._pending_shift(10.0, duration)  # noqa: SLF001
        assert all(abs(a - b) < 1e-9 for a, b in zip(shift, expected, strict=True))
