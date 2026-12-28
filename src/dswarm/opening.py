# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Carrier launch in the reference frame of the carrier, and its arrival in the first stage."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3, Vec4

from dswarm.graphics import build_basis_matrix
from dswarm.world import compute_outward_ship_frame

if TYPE_CHECKING:
    from dswarm.world import GameWorld

DECK_CUT = 3.4
CHASE_CUT = 6.7
WAVE_INTERVAL = 4.5  # The decks do the same for the second wave, this much later
LAUNCHES = (7.3, 7.3 + WAVE_INTERVAL)
RAIL_TIMES = (2.4, 1.5)  # The second wave leaves harder, to catch up
CLEARS = (LAUNCHES[0] + RAIL_TIMES[0], LAUNCHES[1] + RAIL_TIMES[1])
CRUISE_CUT = CLEARS[0] + 0.55  # The camera stays at the lip for a moment, with the empty clamps
SECOND_CHASE_CUT = LAUNCHES[1] + 0.6  # The second wave is already on its way along the rails
CLAMP_RETURN = 0.9
BOW_CUT = CLEARS[1] + 0.35
JOIN = CLEARS[1] + 2.5  # The second wave has reached its places between the ships of the first one
DASH = BOW_CUT + 3.5  # The ships leave the camera behind
FADE_OUT = BOW_CUT + 4.5
DURATION = BOW_CUT + 5.5
CRUISE_SPEED = 12.0  # Of the first wave while it waits, relative to the carrier
CRUISE_SETTLE = 0.6
RAIL_LENGTH = 60.5  # From the shuttle at +24 to the lip at -36.5 in hex_carrier.model
DECK_RADIUS = 16.55
LIFT_DEPTH = 4.1
LIFT_DISTANCE = 11.0  # From the middle of the lift to the shuttle
CLAMP_SLIDE = 0.28  # Clears the wing tips
RELEASE_START = 49.0
BRAKE_START = 53.0
CLAMP_STOP = 59.2  # Leaves the carriages on the deck, just short of the lip
CHASE_STOP = 53.2
SHIP_COUNT = 6
DECK_COUNT = 3
RING_SPREAD = 7.08  # From the decks out to the ring of the formation

# The carrier waits very close to Phobos. Both bodies keep their directions from the camera, as it moves little compared
# with their distances: angle to the right of -Z, angle up, and apparent radius, all in degrees. Mars looks as large as
# it does from Phobos, but only its rim shows from behind the moon
PHOBOS = (-45.0, -40.0, 43.0)
MARS = (-29.0, -23.0, 21.0)
# The only light is the low sun ahead to the right. It leaves half of everything in the dark
SUN = (0.72, 0.34, -0.74)
SUN_COLOR = (4.4, 3.95, 3.35)
SPACE_COLOR = (0.004, 0.006, 0.012)
FILL = 0.10  # What the moon and the planet throw back, compared with the light in the game
BODY_DISTANCE = 1000.0
SHADOW_MAP_SIZE = 4096
SHADOW_DEPTH = 220.0  # On both sides of the focus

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


def shadow_view(frame: LaunchFrame) -> tuple[Mat4, Mat4]:
    """Return projection and view of the sun, which sees what may cast a shadow around the focus."""
    view = Mat4.look_at(Vec3(*SUN).normalize(), Vec3(0, 0, 0), Vec3(0, 1, 0))
    x, y, z, _ = view @ Vec4(*frame.focus, 1.0)
    # Move by whole texels only, or the edges of the shadows would crawl along with the camera
    r = frame.reach
    texel = 2 * r / SHADOW_MAP_SIZE
    x, y = round(x / texel) * texel, round(y / texel) * texel
    return Mat4.orthogonal_projection(x - r, x + r, y - r, y + r, -z - SHADOW_DEPTH, -z + SHADOW_DEPTH), view


def travel(t: float, wave: int = 0) -> float:
    """Return how far a wave has come from the shuttle, relative to the carrier."""
    u = max(0.0, (t - LAUNCHES[wave]) / RAIL_TIMES[wave])
    if u < 1.0:
        return RAIL_LENGTH * u * u
    exit_speed = 2 * RAIL_LENGTH / RAIL_TIMES[wave]
    after = t - CLEARS[wave]
    if wave == 0:
        # The ships slow down to a cruise and wait for the others
        lost = (exit_speed - CRUISE_SPEED) * CRUISE_SETTLE
        return RAIL_LENGTH + CRUISE_SPEED * after + lost * (1 - math.exp(-after / CRUISE_SETTLE))
    if t >= JOIN:
        return travel(t)
    # Close up along a smooth curve that ends at the place and speed of the first wave
    time = JOIN - CLEARS[1]
    v = after / time
    goal = travel(JOIN)
    curve = RAIL_LENGTH * (2 * v**3 - 3 * v**2 + 1) + goal * (3 * v**2 - 2 * v**3)
    return curve + time * (exit_speed * (v**3 - 2 * v**2 + v) + CRUISE_SPEED * (v**3 - v**2))


def engine_power(t: float, wave: int) -> float:
    """Return how far the engines of a wave have come up before the launch."""
    return ease(t, LAUNCHES[wave] - 1.3, LAUNCHES[wave])


def exhaust_boost(t: float, wave: int) -> float:
    """Return how hard a wave burns on top of that: the second one to catch up, and all of them at the end."""
    boost = ease(t, DASH - 0.4, DASH + 0.3)
    if wave == 1:
        boost += ease(t, LAUNCHES[1], CLEARS[1]) * (1 - ease(t, JOIN - 0.8, JOIN))
    return boost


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
    clamp: float  # 0 while the clamps hold the wings, 1 when they are open
    carriage: float  # How far the clamps have come along the rails
    focus: Vec3  # Middle of what is in sight, for the shadows
    reach: float  # Radius around it that needs shadows

    def part(self, name: str) -> Mat4:
        """Translate the lifts and the clamps along the axes of their own decks."""
        if name == "hull" or name.startswith(("hull_", "hatch_")):
            return self.carrier
        kind, deck, *side = name.split("_")
        if kind not in ("lift", "clamp"):
            return self.carrier
        angle = math.tau * (int(deck) - 1) / DECK_COUNT
        outward = Vec3(math.sin(angle), math.cos(angle), 0)
        aside = Vec3(outward.y, -outward.x, 0) * (-1 if side == ["port"] else 1)
        if kind == "lift":
            shift = outward * self.lift
        else:
            shift = aside * (CLAMP_SLIDE * self.clamp) + Vec3(0, 0, -self.carriage)
        return self.carrier @ Mat4.from_translation(shift)


def launch_frame(world: GameWorld, t: float) -> LaunchFrame:
    """Sample any instant without changing the positions, timers or random state of the game."""
    player = world.player
    right, up, forward = compute_outward_ship_frame(player.forward, player.outward_dir, flare_rad=0)
    center = world.ring_center_world
    distances = (travel(t), travel(t, 1))
    carrier = build_basis_matrix(center + forward * 24, right, up, forward)
    cycles = (t, t - WAVE_INTERVAL)
    raised = [ease(c, 3.3, 4.5) - ease(c, 6.35, 7.1) for c in cycles]
    transfers = [ease(c, 4.5, 5.95) for c in cycles]
    # The clamps close right before the launch, as they have to come back from the lip for the second wave
    grips = [ease(t, launch - 0.6, launch - 0.25) for launch in LAUNCHES]
    clamp = 1 - sum(
        grip - ease(distance, RELEASE_START, BRAKE_START) for grip, distance in zip(grips, distances, strict=True)
    )
    dash = 230 * max(0.0, (t - DASH) / (DURATION - DASH)) ** 2
    ships = []
    for index in range(SHIP_COUNT):
        # Three ships per wave, one from each deck. Those of the second wave settle between the others
        wave, deck = divmod(index, DECK_COUNT)
        spread = ease(t, CLEARS[0] + 0.5, CLEARS[0] + 2.6) if wave == 0 else ease(t, CLEARS[1] + 0.3, JOIN)
        angle = math.tau * (deck + 0.5 * wave * spread) / DECK_COUNT
        radial = up * math.cos(angle) - right * math.sin(angle)
        # The floor of the lift is level with the deck, so that the ships come out straight ahead
        radius = DECK_RADIUS - LIFT_DEPTH * (1 - raised[wave]) * (1 - transfers[wave]) + RING_SPREAD * spread
        ahead = distances[wave] + dash - LIFT_DISTANCE * (1 - transfers[wave])
        axes = compute_outward_ship_frame(forward, radial, flare_rad=0.1 * math.sin(math.pi * spread))
        ships.append(build_basis_matrix(center + radial * radius + forward * ahead, *axes))

    # Establish the carrier, watch the lead ship come out of its lift, ride through the three coil frames,
    # see the first wave cruise ahead, and ride along with the second one.
    if t < DECK_CUT:
        u = t / DECK_CUT
        eye = center + right * (86 + 24 * u) + up * (55 - 17 * u) - forward * (154 - 49 * u)
        target = center - forward * 15 + up * 8
        fov = 43.0
    elif t < CHASE_CUT:
        u = ease(t, DECK_CUT, CHASE_CUT)
        # Look back at the lifts from ahead of the shuttle
        eye = center + right * (3.0 - 1.4 * u) + up * (19.8 - 1.7 * u) + forward * (7.5 - 2.1 * u)
        target = center + up * (17.2 - 0.6 * u) - forward * (7.5 * (1 - u))
        fov = 44.0
    elif t < CRUISE_CUT or SECOND_CHASE_CUT <= t < BOW_CUT:
        wave = 0 if t < CRUISE_CUT else 1
        distance = distances[wave]
        u = ease(t, CHASE_CUT + WAVE_INTERVAL * wave, CLEARS[wave])
        behind = 5.4 + 1.8 * u
        # Pull up at the lip to see the ships leave their clamps behind
        eye = center + up * 18.72 + forward * brake(distance - behind, BRAKE_START - 7.2, CHASE_STOP)
        target = center + up * 16.9 + forward * (distance + 2 + u * 5)
        fov = 55 + u * 17
    elif t < SECOND_CHASE_CUT:
        # Follow the first wave as it drifts ahead of the decks, and back off while it spreads out
        u = (t - CRUISE_CUT) / (SECOND_CHASE_CUT - CRUISE_CUT)
        middle = center + forward * distances[0]
        eye = middle + right * (30 + 11 * u) + up * (25 + 6 * u) - forward * (27 + 9 * u)
        target = middle + right * 1 + up * 4 - forward * 3
        fov = 58.0
    else:
        # Orbit outside the ring as the second wave joins, then watch the squadron fly away.
        orbit = ease(t, BOW_CUT + 0.75, BOW_CUT + 4.15)
        angle = math.pi * orbit
        # Pass close above the lead ship while crossing the formation plane.
        flyby = math.sin(angle) ** 4
        middle = center + forward * distances[0]
        eye = middle + (forward * math.cos(angle) + right * math.sin(angle)) * (51 - 34 * flyby)
        eye += up * (27 * flyby)
        target = middle + up * (23 * flyby)
        fov = 58.0
    if t < DECK_CUT:
        focus, reach = center - forward * 30, 85.0
    elif t < CHASE_CUT:
        focus, reach = center + up * 16 - forward * 8, 32.0
    elif t < CRUISE_CUT or SECOND_CHASE_CUT <= t < BOW_CUT:
        focus, reach = eye + forward * 28, 42.0
    elif t < SECOND_CHASE_CUT:
        focus, reach = center + forward * (distances[0] - 15), 60.0
    else:
        focus, reach = center + forward * 60, 130.0
    # The clamps return to the shuttle for the second wave
    carriage = brake(distances[0], BRAKE_START, CLAMP_STOP) * (1 - ease(t, CRUISE_CUT, CRUISE_CUT + CLAMP_RETURN))
    carriage += brake(distances[1], BRAKE_START, CLAMP_STOP)
    lift = -LIFT_DEPTH * (1 - sum(raised))
    return LaunchFrame(eye, target, up, fov, carrier, tuple(ships), lift, clamp, carriage, focus, reach)
