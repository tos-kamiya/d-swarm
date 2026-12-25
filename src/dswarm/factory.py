# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Cranes and transporters in the first room of the Enemy Stronghold.

They are only scenery, which nothing collides with. That is why they stand where the squadron never flies: the
transporters lie under its path, and the jibs of the cranes hang above it.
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
