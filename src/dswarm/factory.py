# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Scenery of the Enemy Stronghold: the factory in its first room, and the arsenal in the second one.

Nothing collides with it. That is why it stands where the squadron never flies. In the first room, the transporters lie
under its path, and the jibs of the cranes hang above it. In the second room, the half-built weapons stand between the
flight path and the central shaft, the low ones closer to the shaft, into which the squadron dives after the fight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Load = Literal["rocket", "crates", ""]

JIB_HEIGHT = 26.5  # Above the floor
JIB_REACH = 22.0
TRANSPORTER_HALF_SIZE = (5.0, 8.3)  # Across and along
LOADED_HEIGHT = 5.8
CRANE_BASE_HALF = 2.2


@dataclass(frozen=True, slots=True)
class Transporter:
    """Low crawler that carries a rocket, crates, or nothing."""

    x: float
    z: float
    is_turned: bool  # Along the x axis instead of the z axis
    load: Load = ""

    @property
    def yaw(self) -> float:
        return math.pi / 2.0 if self.is_turned else 0.0

    @property
    def half_extents(self) -> tuple[float, float]:
        """Half of its size along the x and z axes."""
        across, along = TRANSPORTER_HALF_SIZE
        return (along, across) if self.is_turned else (across, along)


@dataclass(frozen=True, slots=True)
class Crane:
    """Slender crane whose jib points in some direction."""

    x: float
    z: float
    jib_x: float
    jib_z: float

    @property
    def yaw(self) -> float:
        return math.atan2(self.jib_x, self.jib_z)


@dataclass(frozen=True, slots=True)
class Workstation:
    """Platform with half-built weapons, which face away from the center of the room."""

    model: str
    distance: float  # From the center of the room
    degrees: float

    @property
    def x(self) -> float:
        return self.distance * math.cos(math.radians(self.degrees))

    @property
    def z(self) -> float:
        return self.distance * math.sin(math.radians(self.degrees))

    @property
    def yaw(self) -> float:
        return math.atan2(self.x, self.z)


# Relative to the center of the room
TRANSPORTERS = (
    Transporter(-70.0, -30.0, is_turned=False, load="rocket"),
    Transporter(-70.0, 30.0, is_turned=False, load="crates"),
    Transporter(70.0, -30.0, is_turned=False, load="crates"),
    Transporter(70.0, 32.0, is_turned=False, load="rocket"),
    Transporter(-30.0, 70.0, is_turned=True, load="rocket"),
    Transporter(42.0, 64.0, is_turned=False),
    Transporter(42.0, -64.0, is_turned=False, load="rocket"),
    Transporter(-52.0, -70.0, is_turned=True, load="crates"),
    Transporter(42.0, 6.0, is_turned=False, load="crates"),
    Transporter(10.0, 42.0, is_turned=True, load="rocket"),
    Transporter(10.0, -42.0, is_turned=True),
    Transporter(-42.0, -4.0, is_turned=False, load="rocket"),
    Transporter(62.0, 93.0, is_turned=True),
    Transporter(50.0, -93.0, is_turned=True, load="crates"),
)
CRANES = (
    Crane(72.0, 72.0, -1.0, -1.0),
    Crane(-72.0, 72.0, 1.0, -1.0),
    Crane(72.0, -72.0, -1.0, 1.0),
    Crane(-72.0, -72.0, 1.0, 1.0),
    Crane(52.0, 20.0, 0.9, 0.45),
    Crane(20.0, -52.0, -0.25, -1.0),
)

# Between the channels of energy, which run over the floor every 30 degrees
HIGH_WEAPONS = ("work_cannon", "work_leech", "work_howitzer", "work_crusher", "work_robot", "work_howitzer")
LOW_WEAPONS = ("work_tanks", "work_bomber", "work_turrets", "work_fighters", "work_tanks", "work_bomber")
WORKSTATIONS = (
    *(Workstation(model, 46.0, 15.0 + 60.0 * i) for i, model in enumerate(HIGH_WEAPONS)),
    *(Workstation(model, 36.0, 45.0 + 60.0 * i) for i, model in enumerate(LOW_WEAPONS)),
)
