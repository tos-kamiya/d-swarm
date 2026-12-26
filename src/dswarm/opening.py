# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Carrier launch in the reference frame of the squadron, and its arrival in the first stage."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3

from dswarm.graphics import build_basis_matrix
from dswarm.world import compute_outward_ship_frame

if TYPE_CHECKING:
    from dswarm.world import GameWorld

DECK_CUT = 3.4
CHASE_CUT = 7.1
LAUNCH = 7.7
RAIL_TIME = 1.8
CLEAR = LAUNCH + RAIL_TIME
BOW_CUT = CLEAR + 0.55  # The camera stays at the lip for a moment, with the empty clamps
DASH = BOW_CUT + 3.3  # The ships leave the camera behind
FADE_OUT = BOW_CUT + 4.3
DURATION = BOW_CUT + 5.3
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
SHIP_COUNT = 6

# The carrier waits very close to Phobos. Both bodies keep their directions from the camera, as it moves little compared
# with their distances: angle to the right of -Z, angle up, and apparent radius, all in degrees. Mars looks as large as
# it does from Phobos, but only its rim shows from behind the moon
PHOBOS = (-45.0, -40.0, 43.0)
MARS = (-29.0, -23.0, 21.0)
BODY_LIGHT = (0.80, 0.50, -0.45)  # More from the side than the light of the ships, to bring out the craters
BODY_DISTANCE = 1000.0

# Start of the first stage, apart from the launch. Times in seconds of the stage
ARRIVAL_FADE = 0.7
ARRIVAL_START = 0.35
ARRIVAL_STAGGER = 0.09  # Each wingman follows a little later than the one before
ARRIVAL_FLIGHT = 1.9
ARRIVAL = ARRIVAL_START + ARRIVAL_STAGGER * (SHIP_COUNT - 1) + ARRIVAL_FLIGHT
ARRIVAL_DISTANCE = 34.0  # Behind the far camera, so that the ships come in past it
STAGE_TITLE_END = 4.2


def ease(t: float, start: float, end: float) -> float:
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3.0 - 2.0 * u)


def body_direction(body: tuple[float, float, float]) -> Vec3:
    aside, above = math.radians(body[0]), math.radians(body[1])
    return Vec3(math.sin(aside) * math.cos(above), math.sin(above), -math.cos(aside) * math.cos(above))


def body_matrix(body: tuple[float, float, float], eye: Vec3, tilt: float, nod: float = 0.0) -> Mat4:
    """Place a body of radius 1, whose +Z side faces the camera. It leans aside by tilt and its top forward by nod."""
    direction = body_direction(body)
    right = direction.cross(Vec3(0, 1, 0)).normalize()
    up = right.cross(direction)
    lean = right * math.sin(tilt) + up * math.cos(tilt)
    size = BODY_DISTANCE * math.sin(math.radians(body[2]))
    axes = (direction.cross(lean), lean, direction)
    place = build_basis_matrix(eye + direction * BODY_DISTANCE, *axes, scale=Vec3(size, size, size))
    return place @ Mat4.from_rotation(nod, Vec3(1, 0, 0))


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


def arrival_offset(elapsed: float, index: int) -> float:
    """Return how far behind its place a ship still is. The player has index 0."""
    u = min(1.0, max(0.0, (elapsed - ARRIVAL_START - ARRIVAL_STAGGER * index) / ARRIVAL_FLIGHT))
    return ARRIVAL_DISTANCE * (1.0 - u) ** 3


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
    radius += 7.08 * spread
    dash = 230 * max(0.0, (t - DASH) / (DURATION - DASH)) ** 2
    ships = []
    for index in range(SHIP_COUNT):
        angle = math.tau * index / SHIP_COUNT
        radial = up * math.cos(angle) - right * math.sin(angle)
        origin = center + radial * radius + forward * (dash - LIFT_DISTANCE * (1 - transfer))
        axes = compute_outward_ship_frame(forward, radial, flare_rad=0.1 * math.sin(math.pi * spread))
        ships.append(build_basis_matrix(origin, *axes))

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
        # Orbit outside the ring, then watch the squadron fly away.
        orbit = ease(t, BOW_CUT + 0.65, BOW_CUT + 4.05)
        angle = math.pi * orbit
        # Pass close above the lead ship while crossing the formation plane.
        flyby = math.sin(angle) ** 4
        eye = center + (forward * math.cos(angle) + right * math.sin(angle)) * (51 - 34 * flyby)
        eye += up * (27 * flyby)
        target = center + up * (23 * flyby)
        fov = 58.0
    carriage = brake(distance, BRAKE_START, CLAMP_STOP)
    return LaunchFrame(eye, target, up, fov, carrier, tuple(ships), lift, door, clamp, carriage)
