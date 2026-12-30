# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""The squadrons that landed on the planet before the player, and fight on the plains (scenery without collisions).

Everything follows from the time since the start of the stage. They are so far away that only the faint lights of the
ships and of their fights are seen, all of them near the ground. The wingmen follow the way that their leader has flown.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyglet.math import Vec3

from dswarm.geometry import PLANET_CENTER_X, PLANET_CENTER_Z
from dswarm.placement import build_v_wingmen

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

Color = tuple[float, float, float]

LASER_COLOR = (0.34, 0.76, 1.0)  # Like the laser of the player
ENEMY_FIRE_COLOR = (1.0, 0.36, 0.10)
BLAST_COLOR = (1.0, 0.62, 0.26)
ENGINE_COLOR = (0.45, 0.72, 1.0)

# Places in the formation: right, up, and ahead. The first one is that of the leader
FORMATION = (Vec3(0.0, 0.0, 0.0), *(Vec3(w.v_offset_u, w.v_offset_v, w.v_offset_s) for w in build_v_wingmen()))

FAR_SCALE = 2.0  # The distant formations are this much wider than that of the player, or they would be single dots
ADVANCE_SPEED = 40.0
NEAREST = 300.0  # They come no closer to the shaft, which the fortress still blocks
CRUISE_HEIGHT = 110.0
WEAVE = (55.0, 26.0)  # How far a leader swerves to the sides, and up and down
WEAVE_RATES = (0.62, 0.47)
REACTION_TIME = 0.18  # By which each wingman follows later than the one before, on top of its distance
SLOT_DRIFT = 0.28  # Share of its distance to the side by which a wingman strays from its place
SLOT_BOB = 9.0
TRAIL_TIME = 0.9

BEAM_TIME = 0.24
BOLT_TIME = 0.9
BLAST_TIME = 1.0
BLAST_CHANCE = 0.4
BLAST_RADIUS = 34.0
LIGHT_STRENGTH = 0.6  # Of all lights, dimmed by the distance
DIMMING_DISTANCE = 3100.0  # The lights of squadrons that start further from the shaft are weaker still
GROUND_BLAST_HEIGHT = 25.0
GUN_CHANNELS = 3  # Series of shots of a squadron that overlap
GUN_PERIOD = 0.55
SPARKS = 7

FADE_IN_TIME = 0.8
FADE_OUT_DISTANCES = (170.0, 420.0)  # Beyond the end of the entry, well after the first fights of the player
# The haze near the ground: how far one sees through it grows with the height of the eye
HAZE_REACH = 250.0
HAZE_REACH_CLIMB = 65.0
HAZE_BLAST_POWER = 0.3  # Explosions shine through the haze that hides the ships,
HAZE_BLAST_SPREAD = 1.3  # and light up this much more of it around them

LIGHT_CORNERS = 8  # Of the disc of a flash
LIGHT_RIM = tuple(
    (math.cos(math.tau * i / LIGHT_CORNERS), math.sin(math.tau * i / LIGHT_CORNERS)) for i in range(LIGHT_CORNERS)
)


@dataclass(frozen=True, slots=True)
class Streak:
    """A line of light that fades toward its tail and its sides."""

    tail: Vec3
    head: Vec3
    width: float
    color: Color
    tail_alpha: float
    head_alpha: float


@dataclass(frozen=True, slots=True)
class Flash:
    """A ball of light that fades toward its rim."""

    position: Vec3
    radius: float
    color: Color
    alpha: float


@dataclass(slots=True)
class AlliedView:
    """All that is seen of the other squadrons at an instant."""

    streaks: list[Streak] = field(default_factory=list)
    flashes: list[Flash] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class FarSquadron:
    """A squadron on its own way to the shaft."""

    bearing: float  # Direction from the shaft in degrees: 0 is that of the player, 90 is to the right
    distance: float  # From the shaft at the start of the stage
    phase: float  # When it swerves, different for all of them
    ships: int  # Some have lost one or two of their six


# The phases are spread evenly over the circle
FAR_SQUADRONS = (
    FarSquadron(62.0, 3000.0, 0.0, 5),
    FarSquadron(126.0, 4300.0, 2.7, 6),
    FarSquadron(138.0, 2500.0, 5.4, 4),
    FarSquadron(162.0, 5400.0, 1.8, 5),
    FarSquadron(-165.0, 4600.0, 4.5, 6),
    FarSquadron(-132.0, 2300.0, 0.9, 5),
    FarSquadron(-58.0, 3100.0, 3.6, 4),
)


def _smooth(value: float, start: float, end: float) -> float:
    t = max(0.0, min(1.0, (value - start) / (end - start)))
    return t * t * (3.0 - 2.0 * t)


def allied_visibility(time: float, beyond_entry: float) -> float:
    """Return how bright the lights are, from the time and the distance of the player beyond the end of the entry."""
    return _smooth(time, 0.0, FADE_IN_TIME) * (1.0 - _smooth(beyond_entry, *FADE_OUT_DISTANCES))


def haze_clearness(distance: float, height: float) -> float:
    """Return the share of the light that gets through the haze to an eye at a height above the ground."""
    reach = HAZE_REACH + HAZE_REACH_CLIMB * max(0.0, height)
    return math.exp(-((distance / reach) ** 2))


def far_position(squadron: FarSquadron, time: float) -> Vec3:
    """Return where the leader of a distant squadron is."""
    away = max(NEAREST, squadron.distance - ADVANCE_SPEED * time)
    phase = squadron.phase
    aside = WEAVE[0] * math.sin(time * WEAVE_RATES[0] + phase)
    height = CRUISE_HEIGHT + WEAVE[1] * math.sin(time * WEAVE_RATES[1] + 2.0 * phase)
    bearing = math.radians(squadron.bearing)
    sin, cos = math.sin(bearing), math.cos(bearing)
    return Vec3(PLANET_CENTER_X + sin * away + cos * aside, height, PLANET_CENTER_Z + cos * away - sin * aside)


def _axes(position_at: Callable[[float], Vec3], at: float) -> tuple[Vec3, Vec3, Vec3, Vec3]:
    """Return the position on a path, and the directions to the front, the right, and up."""
    here = position_at(at)
    forward = (position_at(at + 0.01) - position_at(at - 0.01)).normalize()
    right = forward.cross(Vec3(0.0, 1.0, 0.0)).normalize()
    return here, forward, right, right.cross(forward)


def ship_position(squadron: FarSquadron, index: int, time: float) -> Vec3:
    """Return where a ship of a squadron is: 0 is the leader, whose way the others fly some moments later."""
    if index == 0:
        return far_position(squadron, time)
    slot = FORMATION[index]
    delay = -slot.z * FAR_SCALE / ADVANCE_SPEED + REACTION_TIME * index
    here, _, right, up = _axes(lambda at: far_position(squadron, at), time - delay)
    # Everyone steers by themselves, so that no two of them stray in step
    phase = squadron.phase + index * 1.9
    aside = slot.x * FAR_SCALE * (1.0 + SLOT_DRIFT * math.sin(time * (0.55 + 0.09 * index) + phase))
    above = slot.y * FAR_SCALE + SLOT_BOB * math.sin(time * (0.8 + 0.07 * index) + 1.7 * phase)
    return here + right * aside + up * above


def _add_blast(view: AlliedView, position: Vec3, age: float, brightness: float, clearness: float, seed: int) -> None:
    """Add an explosion with a few sparks. In the haze, only a wide glow is left of it."""
    if not 0.0 <= age < BLAST_TIME:
        return
    t = age / BLAST_TIME
    fade = (1.0 - t) ** 2 * brightness
    radius = BLAST_RADIUS
    size = radius * (0.35 + 0.65 * math.sqrt(t))
    glow = size * (1.0 + HAZE_BLAST_SPREAD * (1.0 - clearness))
    view.flashes.append(Flash(position, glow, BLAST_COLOR, fade * clearness**HAZE_BLAST_POWER))
    fade *= clearness
    view.flashes.append(Flash(position, size * 0.45, (1.0, 0.95, 0.85), fade))
    for i in range(SPARKS):
        around, rise = seed + i * 2.4, math.sin(seed * 1.7 + i * 1.9)
        way = Vec3(math.cos(around), rise, math.sin(around)) * (radius * (1.1 + 0.5 * math.sin(i * 5.1)))
        reach = math.sqrt(t)
        view.streaks.append(
            Streak(position + way * (reach * 0.7), position + way * reach, radius * 0.05, BLAST_COLOR, 0.0, fade * 0.9)
        )


def _add_far_fight(
    view: AlliedView, index: int, squadron: FarSquadron, time: float, strength: float, clearness: float
) -> None:
    """Add the shots around a distant squadron. Each of them depends only on its number in its series."""
    brightness = strength * clearness

    def path(at: float) -> Vec3:
        return far_position(squadron, at)

    here, forward, right, up = _axes(path, time)
    longest = max(BEAM_TIME, BOLT_TIME, BLAST_TIME)
    for channel in range(GUN_CHANNELS):
        period = GUN_PERIOD * (1.0 + 0.23 * channel)
        # The squadrons do not fire in step
        offset = period * (index * 0.37 + channel * 0.29)
        latest = math.floor((time + offset) / period)
        for number in range(max(0, latest - math.ceil(longest / period)), latest + 1):
            rng = random.Random(index * 1_000_003 + channel * 10_007 + number)  # noqa: S311
            fired = number * period - offset
            age = time - fired
            shooter = rng.randrange(squadron.ships)
            ahead, aside, above = rng.uniform(170.0, 400.0), rng.uniform(-170.0, 170.0), rng.uniform(-60.0, 90.0)
            hits = rng.random() < BLAST_CHANCE
            muzzle = ship_position(squadron, shooter, time)
            if age < BEAM_TIME:
                target = here + forward * ahead + right * aside + up * above
                fade = (1.0 - age / BEAM_TIME) * brightness
                view.streaks.append(Streak(muzzle, target, 2.6, LASER_COLOR, fade, fade))
            if hits:
                # The wreck stays where it was hit, and the squadron flies on
                there, ahead_then, right_then, up_then = _axes(path, fired)
                spot = there + ahead_then * ahead + right_then * aside + up_then * above
                if number % 2:
                    spot = Vec3(spot.x, GROUND_BLAST_HEIGHT, spot.z)  # A gun on the ground
                _add_blast(view, spot, age, strength, clearness, number)
            elif age < BOLT_TIME:
                origin = here + forward * ahead + right * aside + up * above
                if number % 2:
                    origin = Vec3(origin.x, 0.0, origin.z)
                flight = (muzzle + forward * 60.0 - origin) * 1.25  # Past the ship
                t = age / BOLT_TIME
                fade = min(1.0, 4.0 * (1.0 - t)) * brightness
                head = origin + flight * t
                view.streaks.append(Streak(head - flight * min(t, 0.13), head, 3.0, ENEMY_FIRE_COLOR, 0.0, fade))


def _add_far_ships(view: AlliedView, squadron: FarSquadron, time: float, brightness: float) -> None:
    """Add the ships of a distant squadron, as lights with short trails."""
    for index in range(squadron.ships):
        ship = ship_position(squadron, index, time)
        tail = ship_position(squadron, index, time - TRAIL_TIME)
        view.streaks.append(Streak(tail, ship, 2.6, ENGINE_COLOR, 0.0, 0.7 * brightness))
        view.flashes.append(Flash(ship, 3.6, (1.0, 0.94, 0.84), 0.9 * brightness))


def allied_view(time: float, beyond_entry: float, eye: Vec3) -> AlliedView:
    """Return what the eye sees of the other squadrons through the haze at a time since the start of the stage.

    The lights go out as the player gets beyond the end of the entry by the given distance.
    """
    view = AlliedView()
    brightness = LIGHT_STRENGTH * allied_visibility(time, beyond_entry)
    if brightness <= 0.0:
        return view
    for index, squadron in enumerate(FAR_SQUADRONS):
        strength = brightness * min(1.0, DIMMING_DISTANCE / squadron.distance)
        clearness = haze_clearness((far_position(squadron, time) - eye).length(), eye.y)
        _add_far_ships(view, squadron, time, strength * clearness)
        _add_far_fight(view, index, squadron, time, strength, clearness)
    return view


def build_light_triangles(
    streaks: Sequence[Streak], flashes: Sequence[Flash], eye: Vec3, thinnest: float
) -> tuple[list[float], list[float]]:
    """Return positions and colors of triangles that face the eye.

    No light looks thinner than the given share of its distance, so that it does not flicker when it is far away.
    """
    positions: list[float] = []
    colors: list[float] = []
    # Plain numbers instead of vectors, as this runs for hundreds of lights in every frame
    ex, ey, ez = eye.x, eye.y, eye.z
    for streak in streaks:
        (tx, ty, tz), (hx, hy, hz) = streak.tail, streak.head
        ax, ay, az = hx - tx, hy - ty, hz - tz
        bx, by, bz = ex - (tx + hx) * 0.5, ey - (ty + hy) * 0.5, ez - (tz + hz) * 0.5
        sx, sy, sz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        length = math.sqrt(sx * sx + sy * sy + sz * sz)
        if length < 1e-6:  # noqa: PLR2004
            continue  # Seen exactly from behind
        half = 0.5 * streak.width
        tail_reach = max(half, thinnest * math.dist((ex, ey, ez), (tx, ty, tz))) / length
        head_reach = max(half, thinnest * math.dist((ex, ey, ez), (hx, hy, hz))) / length
        tail_color, head_color = (*streak.color, streak.tail_alpha), (*streak.color, streak.head_alpha)
        clear = (*streak.color, 0.0)
        for sign in (-1.0, 1.0):
            t, h = tail_reach * sign, head_reach * sign
            head_rim = (hx + sx * h, hy + sy * h, hz + sz * h)
            positions += (tx, ty, tz, hx, hy, hz, *head_rim, tx, ty, tz, *head_rim)
            positions += (tx + sx * t, ty + sy * t, tz + sz * t)
            colors += (*tail_color, *head_color, *clear, *tail_color, *clear, *clear)
    for flash in flashes:
        px, py, pz = flash.position
        to_eye = eye - flash.position
        distance = to_eye.length()
        if distance < 1e-6:  # noqa: PLR2004
            continue
        away = to_eye * (1.0 / distance)
        right = away.cross(Vec3(1.0, 0.0, 0.0) if abs(away.y) > 0.9 else Vec3(0.0, 1.0, 0.0)).normalize()  # noqa: PLR2004
        (rx, ry, rz), (ux, uy, uz) = right, right.cross(away)
        radius = max(flash.radius, 1.5 * thinnest * distance)
        rim = [
            (px + (rx * c + ux * s) * radius, py + (ry * c + uy * s) * radius, pz + (rz * c + uz * s) * radius)
            for c, s in LIGHT_RIM
        ]
        for start, end in zip(rim, (*rim[1:], rim[0]), strict=True):
            positions += (px, py, pz, *start, *end)
        colors += (*flash.color, flash.alpha, *flash.color, 0.0, *flash.color, 0.0) * LIGHT_CORNERS
    return positions, colors
