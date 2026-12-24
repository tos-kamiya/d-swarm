# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

from dataclasses import replace

from dswarm.simulation import SKILLS, simulate_stage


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
