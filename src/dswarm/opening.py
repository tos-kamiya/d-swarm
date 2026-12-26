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
CHASE_CUT = 7.1
LAUNCH = 7.7
RAIL_TIME = 1.8
CLEAR = LAUNCH + RAIL_TIME
BOW_CUT = CLEAR + 0.55  # The camera stays at the lip for a moment, with the empty clamps
STAGE_TITLE = BOW_CUT + 3.75
DURATION = BOW_CUT + 5.7
RAIL_LENGTH = 60.5  # From the shuttle at +24 to the lip at -36.5 in hex_carrier.model
DECK_RADIUS = 16.55
LIFT_DEPTH = 4.1
LIFT_DISTANCE = 11.0  # From the middle of the lift to the shuttle
DOOR_SLIDE = 1.55
CLAMP_SLIDE = 0.28  # Clears the wing tips
RELEASE_START = 49.0
BRAKE_START = 53.0
CLAMP_STOP = 59.2  # Leaves the carriages on the deck, just short of the lip
CHASE_STOP = 53.2


def ease(t: float, start: float, end: float) -> float:
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3.0 - 2.0 * u)


def travel(t: float) -> float:
    """Constant acceleration on the rails, then coast clear at the exit speed."""
    u = max(0.0, (t - LAUNCH) / RAIL_TIME)
    return RAIL_LENGTH * (u * u if u < 1 else 2 * u - 1)


def brake(distance: float, start: float, stop: float) -> float:
    """Follow the ships to start, then slow down evenly and halt at stop."""
    if distance <= start:
        return distance
    # The ships cover twice the braking distance meanwhile, as their speed hardly changes
    u = min(1.0, (distance - start) / (2 * (stop - start)))
    return start + (stop - start) * u * (2 - u)


@dataclass(frozen=True)
class LaunchFrame:
    eye: Vec3
    target: Vec3
    up: Vec3
    fov: float
    carrier: Mat4
    ships: tuple[Mat4, ...]
    lift: float
    door: float
    clamp: float  # 0 while the clamps hold the wings, 1 when they are open
    carriage: float  # How far the clamps have come along the rails

    def part(self, name: str) -> Mat4:
        """Translate the lifts, their doors and the clamps along the axes of their own decks."""
        if name == "hull":
            return self.carrier
        kind, deck, *side = name.split("_")
        angle = math.tau * (int(deck) - 1) / 6
        outward = Vec3(math.sin(angle), math.cos(angle), 0)
        aside = Vec3(outward.y, -outward.x, 0) * (-1 if side == ["port"] else 1)
        if kind == "lift":
            shift = outward * self.lift
        elif kind == "door":
            shift = outward * self.lift + aside * (DOOR_SLIDE * self.door)
        else:
            shift = aside * (CLAMP_SLIDE * self.clamp) + Vec3(0, 0, -self.carriage)
        return self.carrier @ Mat4.from_translation(shift)


def launch_frame(world: GameWorld, t: float) -> LaunchFrame:
    """Sample any instant without changing the positions, timers or random state of the game."""
    player = world.player
    right, up, forward = compute_outward_ship_frame(player.forward, player.outward_dir, flare_rad=0)
    center = world.ring_center_world
    distance = travel(t)
    carrier = build_basis_matrix(center + forward * (24 - distance), right, up, forward)
    lift = -LIFT_DEPTH * (1 - ease(t, 3.3, 4.5) + ease(t, 6.75, 7.5))
    door = ease(t, 4.4, 4.95) - ease(t, 6.2, 6.7)
    transfer = ease(t, 4.85, 6.35)
    clamp = 1 - ease(t, 6.4, 6.75) + ease(distance, RELEASE_START, BRAKE_START)
    # The floor of the lift is level with the deck, so that the ships come out straight ahead
    radius = DECK_RADIUS + lift * (1 - transfer)
    spread = ease(t, BOW_CUT, BOW_CUT + 1.95)
    settle = ease(t, BOW_CUT + 1.8, BOW_CUT + 5.1)
    radius += 7.08 * spread
    ships = []
    destinations = [(player.world_pos, player.outward_dir), *((wm.position, wm.outward_dir) for wm in world.wingmen)]
    for index, (position, outward) in enumerate(destinations):
        angle = math.tau * index / 6
        radial = up * math.cos(angle) - right * math.sin(angle)
        origin = center + radial * radius - forward * (LIFT_DISTANCE * (1 - transfer))
        direction = radial.lerp(outward, settle).normalize()
        flare = math.radians(8) if index == 0 else OUTWARD_FLARE_RAD
        pitch = 0.1 * math.sin(math.pi * spread) + flare * settle
        axes = compute_outward_ship_frame(forward, direction, flare_rad=pitch)
        ships.append(build_basis_matrix(origin.lerp(position, settle), *axes))

    # Establish the carrier, watch the lead ship come out of its lift, then ride through the three coil frames.
    if t < DECK_CUT:
        u = t / DECK_CUT
        eye = center + right * (86 + 24 * u) + up * (55 - 17 * u) - forward * (154 - 49 * u)
        target = center - forward * 15 + up * 8
        fov = 43.0
    elif t < CHASE_CUT:
        u = ease(t, DECK_CUT, CHASE_CUT)
        # Look back at the doors from ahead of the shuttle
        eye = center + right * (3.0 - 1.4 * u) + up * (19.8 - 1.7 * u) + forward * (7.5 - 2.1 * u)
        target = center + up * (17.2 - 0.6 * u) - forward * (7.5 * (1 - u))
        fov = 44.0
    elif t < BOW_CUT:
        u = ease(t, CHASE_CUT, CLEAR)
        behind = 5.4 + 1.8 * u
        # Pull up at the lip to see the ships leave their clamps behind
        behind = distance - brake(distance - behind, BRAKE_START - 7.2, CHASE_STOP)
        eye = center + up * 18.72 - forward * behind
        target = center + up * 16.9 + forward * (2 + u * 5)
        fov = 55 + u * 17
    else:
        # Orbit outside the ring, then match the exact initial chase camera.
        orbit = ease(t, BOW_CUT + 0.65, BOW_CUT + 4.05)
        angle = math.pi * orbit
        # Pass close above the lead ship while crossing the formation plane.
        flyby = math.sin(angle) ** 4
        eye = center + (forward * math.cos(angle) + right * math.sin(angle)) * (51 - 34 * flyby)
        eye += up * (27 * flyby)
        join = ease(t, BOW_CUT + 3.35, DURATION)
        camera = world.camera
        eye = eye.lerp(camera.position, join)
        target = (center + up * (23 * flyby)).lerp(camera.target, join)
        up = up.lerp(camera.up, join).normalize()
        fov = 58 + 4 * join
    carriage = brake(distance, BRAKE_START, CLAMP_STOP)
    return LaunchFrame(eye, target, up, fov, carrier, tuple(ships), lift, door, clamp, carriage)
