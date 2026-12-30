# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Target Planet physics: atmospheric entry turbulence and gravity-bent projectile paths."""

from __future__ import annotations

import math

from pyglet.math import Vec3

PLANET_GRAVITY = Vec3(0.0, -20.0, 0.0)

# Entry turbulence fades in between the first two altitudes and out between the last two
ENTRY_ALTITUDES = (3950.0, 3000.0, 520.0, 260.0)
ENTRY_SPEED = 520.0  # Speed of the fall from orbit (u/s)
ENTRY_BRAKING = 60.0  # The air slows the craft down by this much per second at the end of the entry
ENGINE_ALTITUDES = (520.0, 190.0)  # The engines come up between them, while the roar of the entry dies away
GLIDE_DISTANCE = 340.0  # The last part of the entry, where the craft levels off slowly in view of the other squadrons
GLIDE_SPEED = 62.0  # At its start
# The camera looks up to the horizon between the first two distances before the end, and back between the last two
GLIDE_VIEW_DISTANCES = (440.0, 310.0, 90.0, -20.0)
GLIDE_VIEW_RISE = 0.24  # Tangent of the angle by which it looks up
GLIDE_VIEW_DROP = 0.5  # Share of its height over the craft that it gives up, which keeps the craft in the picture
GLIDE_VIEW_FOV = 9.0  # Degrees by which the view widens
ENTRY_STEER_LOSS = 0.50  # Fraction of the strafe speed lost at full turbulence
ENTRY_STEER_LAG = 0.55  # Time constant (s) with which the craft answers the stick at full turbulence
ENTRY_BUFFET_U = 8.5  # Peak drift speed forced on the craft (u/s)
ENTRY_BUFFET_V = 5.0
ENTRY_AIM_SHAKE = 0.16


def _smooth_step(value: float, start: float, end: float) -> float:
    t = max(0.0, min(1.0, (value - start) / (end - start)))
    return t * t * (3.0 - 2.0 * t)


def entry_speed(remaining: float, cruise_speed: float) -> float:
    """Return the speed at a distance before the end of the entry, where the craft has slowed down to cruise_speed."""
    if remaining < GLIDE_DISTANCE:
        return cruise_speed + (GLIDE_SPEED - cruise_speed) * max(0.0, remaining) / GLIDE_DISTANCE
    return min(ENTRY_SPEED, math.sqrt(GLIDE_SPEED**2 + 2.0 * ENTRY_BRAKING * (remaining - GLIDE_DISTANCE)))


def glide_view(remaining: float) -> float:
    """Return how far the camera has turned to the view of the glide, from 0 to 1, before the end of the entry."""
    rise_start, rise_end, fall_start, fall_end = GLIDE_VIEW_DISTANCES
    return _smooth_step(-remaining, -rise_start, -rise_end) * (1.0 - _smooth_step(-remaining, -fall_start, -fall_end))


def entry_turbulence(altitude: float) -> float:
    """Return the atmospheric entry intensity in [0, 1] at an altitude."""
    enter_top, enter_full, leave_full, leave_bottom = ENTRY_ALTITUDES
    return _smooth_step(altitude, enter_top, enter_full) * _smooth_step(altitude, leave_bottom, leave_full)


def engine_power(altitude: float) -> float:
    """Return how far the engines that hold the craft up have been started at an altitude, in [0, 1]."""
    return 1.0 - _smooth_step(altitude, ENGINE_ALTITUDES[1], ENGINE_ALTITUDES[0])


def entry_buffet_velocity(elapsed: float, intensity: float) -> tuple[float, float]:
    """Return the (u, v) drift velocity that friction-heated air forces on the craft."""
    # Slow gusts carry the craft off course; the quicker terms only rattle it
    gust_u = 0.62 * math.sin(elapsed * 1.13 + 0.4) + 0.38 * math.sin(elapsed * 2.47 + 1.9)
    gust_v = 0.60 * math.sin(elapsed * 1.41 + 2.2) + 0.40 * math.sin(elapsed * 2.89 + 0.7)
    rattle_u = 0.30 * math.sin(elapsed * 23.0) * math.sin(elapsed * 3.1)
    rattle_v = 0.36 * math.sin(elapsed * 27.0 + 1.0) * math.sin(elapsed * 3.7)
    return (
        (gust_u + rattle_u) * ENTRY_BUFFET_U * intensity,
        (gust_v + rattle_v) * ENTRY_BUFFET_V * intensity,
    )


# Volleys of 4, 6, 8, 10, and 12 shells; "o" is a shell, and full rows leave one gap
SIEGE_CURTAIN_PATTERNS: tuple[tuple[str, ...], ...] = (
    ("ooo_o",),
    ("oo_oo", "o__o_"),
    ("oooo_", "oo_oo"),
    ("o_ooo", "ooo_o", "_o__o"),
    ("oo_oo", "oooo_", "oo_oo"),
)


def siege_curtain_rows(volley: int) -> list[list[int]]:
    """Return the shell columns (-2 to 2) of each row of the given volley, counted from 0.

    The last pattern repeats from then on; every other volley is mirrored so that the gaps change sides.
    """
    pattern = SIEGE_CURTAIN_PATTERNS[min(volley, len(SIEGE_CURTAIN_PATTERNS) - 1)]
    side = -1 if volley % 2 else 1
    return [[side * (idx - 2) for idx, mark in enumerate(row) if mark == "o"] for row in pattern]


def solve_ballistic_velocity(origin: Vec3, target: Vec3, flight_time: float, gravity: Vec3 = PLANET_GRAVITY) -> Vec3:
    """Return the launch velocity that carries a projectile from origin to target in flight_time seconds."""
    return (target - origin) * (1.0 / flight_time) - gravity * (0.5 * flight_time)


def ballistic_position(position: Vec3, velocity: Vec3, time: float, gravity: Vec3 = PLANET_GRAVITY) -> Vec3:
    """Return where a ballistic projectile is (or was, for negative time) relative to its current state."""
    return position + velocity * time + gravity * (0.5 * time * time)


def free_fall_time(drop: float, gravity: Vec3 = PLANET_GRAVITY) -> float:
    """Return how long a bomb released without vertical speed takes to fall the given height."""
    return math.sqrt(max(0.0, 2.0 * drop / -gravity.y))
