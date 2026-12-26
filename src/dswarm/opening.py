# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Carrier launch in the reference frame of the squadron, before the first simulation tick."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3

from dswarm.graphics import build_basis_matrix
from dswarm.tuning import OUTWARD_FLARE_RAD
from dswarm.world import compute_outward_ship_frame

if TYPE_CHECKING:
    from dswarm.world import GameWorld

DECK_CUT = 3.4
CHASE_CUT = 6.45
LAUNCH = 7.0
RAIL_TIME = 1.8
CLEAR = LAUNCH + RAIL_TIME
DURATION = 14.5
STAGE_TITLE = 12.55
RAIL_LENGTH = 60.5  # From the shuttle at +24 to the lip at -36.5 in hex_carrier.model
DECK_RADIUS = 16.55


def ease(t: float, start: float, end: float) -> float:
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3.0 - 2.0 * u)


def travel(t: float) -> float:
    """Constant acceleration on the rails, then coast clear at the exit speed."""
    u = max(0.0, (t - LAUNCH) / RAIL_TIME)
    return RAIL_LENGTH * (u * u if u < 1 else 2 * u - 1)


@dataclass(frozen=True)
class LaunchFrame:
    eye: Vec3
    target: Vec3
    up: Vec3
    fov: float
    carrier: Mat4
    ships: tuple[Mat4, ...]
    lift: float
    clamp: float

    def part(self, name: str) -> Mat4:
        """Translate the lifts and clamps along the axes of their own decks."""
        if name == "hull":
            return self.carrier
        kind, deck, *side = name.split("_")
        angle = math.tau * (int(deck) - 1) / 6
        outward = Vec3(math.sin(angle), math.cos(angle), 0)
        if kind == "lift":
            shift = outward * self.lift
        else:
            sign = -1 if side[0] == "port" else 1
            shift = (Vec3(outward.y, -outward.x, 0) * sign - outward * 0.45) * self.clamp
        return self.carrier @ Mat4.from_translation(shift)


def launch_frame(world: GameWorld, t: float) -> LaunchFrame:
    """Sample any instant without changing the positions, timers or random state of the game."""
    player = world.player
    right, up, forward = compute_outward_ship_frame(player.forward, player.outward_dir, flare_rad=0)
    center = world.ring_center_world
    distance = travel(t)
    carrier = build_basis_matrix(center + forward * (24 - distance), right, up, forward)
    raised = ease(t, 3.3, 4.45) - ease(t, 5.6, 6.35)
    lift = -4.1 * (1 - raised)
    transfer = ease(t, 4.5, 5.95)
    radius = (19.35 + lift) * (1 - transfer) + DECK_RADIUS * transfer
    radius += 1.08 * math.sin(math.pi * transfer)
    radius += 0.48 * ease(t, 6.45, LAUNCH)
    spread = ease(t, CLEAR, 10.75)
    settle = ease(t, 10.6, 13.9)
    radius += 6.6 * spread
    ships = []
    destinations = [(player.world_pos, player.outward_dir), *((wm.position, wm.outward_dir) for wm in world.wingmen)]
    for index, (position, outward) in enumerate(destinations):
        angle = math.tau * index / 6
        radial = up * math.cos(angle) - right * math.sin(angle)
        origin = center + radial * radius - forward * (11 * (1 - transfer))
        direction = radial.lerp(outward, settle).normalize()
        flare = math.radians(8) if index == 0 else OUTWARD_FLARE_RAD
        pitch = 0.1 * math.sin(math.pi * spread) + flare * settle
        axes = compute_outward_ship_frame(forward, direction, flare_rad=pitch)
        ships.append(build_basis_matrix(origin.lerp(position, settle), *axes))

    # Establish the carrier, follow the top elevator, then ride through the three coil frames.
    if t < DECK_CUT:
        u = t / DECK_CUT
        eye = center + right * (86 + 24 * u) + up * (55 - 17 * u) - forward * (154 - 49 * u)
        target = center - forward * 15 + up * 8
        fov = 43.0
    elif t < CHASE_CUT:
        u = ease(t, DECK_CUT, CHASE_CUT)
        focus = center + up * radius - forward * (11 * (1 - transfer))
        eye = focus + right * (7.8 - 4.6 * u) + up * (6.6 - 4.5 * u) - forward * (6.2 - 1.2 * u)
        target = focus + forward * 0.35
        fov = 44.0
    elif t < CLEAR:
        u = ease(t, CHASE_CUT, CLEAR)
        eye = center + up * 18.72 - forward * (5.4 + 1.8 * u)
        target = center + up * 16.9 + forward * (2 + u * 5)
        fov = 55 + u * 17
    else:
        # Orbit outside the ring, then match the exact initial chase camera.
        orbit = ease(t, 9.45, 12.85)
        angle = math.pi * orbit
        # Pass close above the lead ship while crossing the formation plane.
        flyby = math.sin(angle) ** 4
        eye = center + (forward * math.cos(angle) + right * math.sin(angle)) * (51 - 34 * flyby)
        eye += up * (27 * flyby)
        join = ease(t, 12.15, DURATION)
        camera = world.camera
        eye = eye.lerp(camera.position, join)
        target = (center + up * (23 * flyby)).lerp(camera.target, join)
        up = up.lerp(camera.up, join).normalize()
        fov = 58 + 4 * join
    clamp = 1 - ease(t, 5.55, 6.0) + ease(t, 6.15, 6.7)
    return LaunchFrame(eye, target, up, fov, carrier, tuple(ships), lift, clamp)
