# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Hit points, damage bookkeeping, and the wingman repair rule applied at the end of every stage."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pyglet.math import Vec3

if TYPE_CHECKING:
    from dswarm.entities import StageId

DamageCause = Literal["collision", "attack"]

PLAYER_MAX_HP = 100
COLLISION_DAMAGE = 3  # Scraping walls, rocks, pillars, and other scenery
ATTACK_DAMAGE = 12  # Enemy shots, lasers, thrown rocks, and ramming enemies
RESPAWN_TIME = 2.0
RESPAWN_INVULN_TIME = 3.0
ATTACK_INVULN_TIME = 1.1  # Full invulnerability after an enemy attack lands
COLLISION_INVULN_TIME = 1.2  # Protects against further collisions only, never against attacks

SQUADRON_WINGMEN = 5
REPAIR_HP_LOSS = 40  # HP missing at the end of a stage from which a wingman is spent on repairs
REPAIR_DOCK_TIME = 2.0  # Seconds the repairing wingman takes to come alongside the player
REPAIR_ABSORB_TIME = 2.8  # Seconds it then takes to fall apart into voxels that wrap the player and sink into it
REPAIR_ABSORB_START = 0.54  # Share of that time after which the first voxels sink in and HP comes back
SUPPLY_FIRST_KILLS = (1, 3)  # Kills until the first enemy of a stage is marked as a supply carrier
SUPPLY_KILLS = (15, 23)  # Kills from a destroyed carrier until the next one is marked
SUPPLY_INTERVAL = 25.0  # Least seconds between them, as some stages swarm with enemies
SUPPLY_HEAL = 10  # HP restored at once by destroying a regular enemy that is marked
SUPPLY_HEAL_SMALL = 5  # The same for an enemy with a single hit point
VOXEL_BURST_TIME = 1.0  # How long the voxels of a destroyed carrier are seen
DEBRIEF_TIME = 5.0  # Seconds after the clear until the next stage can be started


@dataclass(frozen=True, slots=True)
class SquadronState:
    """What the squadron carries from one stage to the next."""

    hp: int = PLAYER_MAX_HP
    wingmen: int = SQUADRON_WINGMEN
    score: int = 0
    missile_upgrades: int = 0


@dataclass(frozen=True, slots=True)
class StageResult:
    """What the squadron has achieved in one stage, for the result after the ending."""

    stage: StageId
    score: int
    destroyed: int  # Enemies, beacons, guns, and parts of bosses, including those that fell to wingmen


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
    dock_side: float = 0.0  # Side of the player on which the wingman docks: -1 left, 1 right, 0 undecided
    age: float = 0.0

    @property
    def dock_progress(self) -> float:
        return min(1.0, self.age / REPAIR_DOCK_TIME)

    @property
    def absorb_progress(self) -> float:
        """Return how far the wingman has been taken apart: 0 while it is still whole, 1 when it is gone."""
        return max(0.0, min(1.0, (self.age - REPAIR_DOCK_TIME) / REPAIR_ABSORB_TIME))

    @property
    def is_ready_for_next_stage(self) -> bool:
        return self.age >= DEBRIEF_TIME


def _smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def repair_voxel_motion(progress: float, order: float) -> tuple[float, float, float]:
    """Return (loosening, wrapping, absorption) of one voxel of the dissolving wingman, each in [0, 1].

    The voxels come loose, drift around the player until they wrap it on all sides, and then sink into it from every
    direction. The order in [0, 1] staggers them a little, so that the cloud stays soft.
    """
    loosening = _smooth(progress / 0.20)
    wrapping = _smooth((progress - 0.04 - 0.12 * order) / 0.40)
    absorption = _smooth((progress - REPAIR_ABSORB_START - 0.14 * order) / (0.86 - REPAIR_ABSORB_START))
    return loosening, wrapping, absorption


def wrap_around(start: Vec3, goal: Vec3, share: float) -> Vec3:
    """Move from start to goal, both relative to the player, by turning around the player instead of crossing it."""
    begin, end = start.normalize(), goal.normalize()
    side = end - begin * end.dot(begin)
    if side.length() < 1e-4:  # noqa: PLR2004
        side = begin.cross(Vec3(0.0, 1.0, 0.0) if abs(begin.y) < 0.9 else Vec3(1.0, 0.0, 0.0))  # noqa: PLR2004
    angle = math.acos(max(-1.0, min(1.0, begin.dot(end)))) * share
    distance = start.length() + (goal.length() - start.length()) * share
    return (begin * math.cos(angle) + side.normalize() * math.sin(angle)) * distance


def needs_wingman_repair(hp: int, wingmen: int, max_hp: int = PLAYER_MAX_HP) -> bool:
    """Return True when enough HP is missing that a remaining wingman is spent to restore it."""
    return wingmen > 0 and max_hp - hp >= REPAIR_HP_LOSS
