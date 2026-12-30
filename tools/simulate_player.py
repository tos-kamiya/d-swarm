# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001  (standalone script, not a package)
"""Let simulated players of several skill levels play the game without a window, for tuning its difficulty.

stage:    play single stages with a fresh squadron. The player cannot die, so the full damage of a run is measured;
          "survive" is the share of runs that stayed below 100 damage.
campaign: play all stages in order with HP and wingmen carried over, stopping at the first failure.
          --csv FILE also saves every stage of every run, in the format described in docs/difficulty.md.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

from dswarm.simulation import SKILLS, StageResult, simulate_campaign, simulate_stage, write_campaigns
from dswarm.squadron import PLAYER_MAX_HP, REPAIR_HP_LOSS
from dswarm.tuning import STAGE_ORDER

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dswarm.entities import StageId


def _run_stage(job: tuple[StageId, str, int]) -> StageResult:
    stage, skill, seed = job
    return simulate_stage(stage, SKILLS[skill], seed, invincible=True)


def _run_campaign(job: tuple[str, int]) -> list[StageResult]:
    skill, seed = job
    return simulate_campaign(SKILLS[skill], seed)


def _write_stages(pool: ProcessPoolExecutor, stages: Sequence[StageId], skills: Sequence[str], runs: int) -> None:
    jobs = [(stage, skill, seed) for stage in stages for skill in skills for seed in range(runs)]
    results = list(pool.map(_run_stage, jobs))
    sys.stdout.write(
        f"{'stage':<11}{'skill':<9}{'clear':>6}{'survive':>8}{'repair':>7}{'time':>6}{'damage':>7}"
        f"{'(min-max)':>10}{'collide':>8}{'attack':>7}{'kills':>6}  damage by source per run\n"
    )
    for stage in stages:
        for skill in skills:
            group = [r for r in results if r.stage == stage and r.skill == skill]
            totals = [r.total_damage for r in group]
            sources = Counter[str]()
            for result in group:
                sources.update(result.damage_by_source)
            detail = ", ".join(f"{name} {amount / runs:.0f}" for name, amount in sources.most_common())
            sys.stdout.write(
                f"{stage:<11}{skill:<9}{mean(r.cleared for r in group):>6.0%}"
                f"{mean(t < PLAYER_MAX_HP for t in totals):>8.0%}{mean(t >= REPAIR_HP_LOSS for t in totals):>7.0%}"
                f"{mean(r.time for r in group):>6.0f}{mean(totals):>7.0f}{f'({min(totals)}-{max(totals)})':>10}"
                f"{mean(r.collision_damage for r in group):>8.0f}{mean(r.attack_damage for r in group):>7.0f}"
                f"{mean(r.kills for r in group):>6.0f}  {detail}\n"
            )


def _write_campaigns(pool: ProcessPoolExecutor, skills: Sequence[str], runs: int, csv_path: Path | None) -> None:
    jobs = [(skill, seed) for skill in skills for seed in range(runs)]
    campaigns = list(pool.map(_run_campaign, jobs))
    if csv_path is not None:
        with csv_path.open("x", encoding="utf-8", newline="") as file:
            write_campaigns(file, campaigns)
    for skill in skills:
        group = [c for (s, _), c in zip(jobs, campaigns, strict=True) if s == skill]
        finished = [c for c in group if len(c) == len(STAGE_ORDER) and c[-1].cleared]
        sys.stdout.write(f"{skill}: completed {len(finished)}/{len(group)}\n")
        for campaign in group:
            steps = [
                f"{r.stage} hp{r.hp_at_clear}{'+repair' if r.repaired else ''} w{r.wingmen_left}"
                if r.cleared
                else f"{r.stage} FAILED at {r.time:.0f}s"
                for r in campaign
            ]
            sys.stdout.write(f"  {' > '.join(steps)}\n")


def main() -> None:
    """Parse arguments and run the simulations on several CPU cores."""
    parser = argparse.ArgumentParser(description="Simulate players of several skill levels without a window.")
    parser.add_argument("mode", nargs="?", choices=("stage", "campaign"), default="stage")
    parser.add_argument("--stage", nargs="+", choices=STAGE_ORDER, default=list(STAGE_ORDER))
    parser.add_argument("--skill", nargs="+", choices=tuple(SKILLS), default=list(SKILLS))
    parser.add_argument("--runs", type=int, default=6, help="runs per stage and skill (default: 6)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel processes")
    parser.add_argument("--csv", type=Path, metavar="FILE", help="new file for the records of a campaign by stage")
    args = parser.parse_args()
    if args.csv is not None:  # Found out before the long simulation, not after it
        if args.mode != "campaign":
            parser.error("--csv needs the campaign mode")
        if args.csv.exists():
            parser.error(f"{args.csv} already exists")
        if not args.csv.parent.is_dir():
            parser.error(f"there is no folder {args.csv.parent}")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if args.mode == "stage":
            _write_stages(pool, args.stage, args.skill, args.runs)
        else:
            _write_campaigns(pool, args.skill, args.runs, args.csv)


if __name__ == "__main__":
    main()
