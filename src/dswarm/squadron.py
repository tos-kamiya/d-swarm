# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Hit points, damage bookkeeping, and the wingman repair rule applied at the end of every stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DamageCause = Literal["collision", "attack"]

PLAYER_MAX_HP = 100
COLLISION_DAMAGE = 3  # Scraping walls, rocks, pillars, and other scenery
ATTACK_DAMAGE = 12  # Enemy shots, lasers, thrown rocks, and ramming enemies
ATTACK_INVULN_TIME = 1.1  # Full invulnerability after an enemy attack lands
COLLISION_INVULN_TIME = 0.6  # Protects against further collisions only, never against attacks

SQUADRON_WINGMEN = 5
REPAIR_HP_LOSS = 40  # HP missing at the end of a stage from which a wingman is spent on repairs
REPAIR_DOCK_TIME = 2.6  # Seconds the repairing wingman takes to reach the player
DEBRIEF_TIME = 5.0  # Seconds after the clear until the next stage can be started


@dataclass(frozen=True, slots=True)
class SquadronState:
    """What the squadron carries from one stage to the next."""

    hp: int = PLAYER_MAX_HP
    wingmen: int = SQUADRON_WINGMEN


@dataclass(frozen=True, slots=True)
class DamageEvent:
    """One hit taken by the player, kept for the debrief and for difficulty tuning."""

    time: float
    cause: DamageCause
    source: str
    amount: int


@dataclass(slots=True)
class StageDebrief:
    """End-of-stage sequence: a wingman may dock with the player and give itself up for repairs."""

    hp_at_clear: int
    repairing_slot: int | None = None  # Formation slot of the wingman spent on the repair
    repaired: bool = False
    age: float = 0.0

    @property
    def dock_progress(self) -> float:
        return min(1.0, self.age / REPAIR_DOCK_TIME)

    @property
    def is_ready_for_next_stage(self) -> bool:
        return self.age >= DEBRIEF_TIME


def needs_wingman_repair(hp: int, wingmen: int, max_hp: int = PLAYER_MAX_HP) -> bool:
    """Return True when enough HP is missing that a remaining wingman is spent to restore it."""
    return wingmen > 0 and max_hp - hp >= REPAIR_HP_LOSS
