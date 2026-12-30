# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Escape from the collapsing stronghold into the sunrise, and the way home from orbit, after the last boss of the game."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pyglet.math import Mat4, Vec3

from dswarm.cover import build_cover_towers, split_for_dive
from dswarm.factory import CRANES
from dswarm.geometry import PLANET_CENTER_Z
from dswarm.graphics import build_basis_matrix
from dswarm.opening import ease
from dswarm.placement import build_stronghold_layers
from dswarm.tuning import STRONGHOLD_ENTRY_ANGLE, STRONGHOLD_ENTRY_TURN
from dswarm.world import compute_outward_ship_frame

if TYPE_CHECKING:
    from collections.abc import Sequence

Place = Literal["stronghold", "planet"]

# Of the last fight, before the ending takes over in a white flash
FLASH_START = 0.45
FLASH_END = 0.9

TURN_CUT = 5.8  # The squadron pulls up around the place where the core was
SHAFT_CUT = 9.0
DOME_CUT = 11.6
HALL_CUT = 14.4
PLAIN_CUT = 17.2
CLIMB_CUT = 23.0
ORBIT_CUT = 28.0
SWING_TIME = 7.0  # The camera goes around the squadron in orbit
LONE_TIME = 2.5  # More of the quiet orbit if nobody but the player is left
DASH_TIME = 4.2  # From the start of the dash to the end
FADE_TIME = 1.3
RESULT_FADE = 1.2
RESULT_HOLD = 2.2  # Before a press of fire leaves the result
SKIP_GUARD = 1.0  # Whoever still hammers the fire button after the fight does not want to skip

SLOT_COUNT = 6  # The player and five wingmen
CORE = Vec3(0.0, -24.0, 0.0)
CORE_PACE = 3.6  # Seconds per second of the clock of the wreck
CORE_CLOCK_END = 1.08  # The bare core stays whole from then on
CORE_DROP = 2.5
CORE_GRAVITY = 26.0
SURGE_GLOW = 3.2
SURGE_START = 4.6  # The light at the bottom of the shaft swells
RING_RADIUS = 7.5
ORBIT_RING_RADIUS = 14.0
SHAFT_FLOOR = build_stronghold_layers()[2].floor_y
DOME_FLOOR = build_stronghold_layers()[1].floor_y
HALL_FLOOR = build_stronghold_layers()[0].floor_y
UP = Vec3(0.0, 1.0, 0.0)

# Columns that topple in the second room: direction from the center in degrees, distance, start, and direction of fall
FALLING_COLUMNS = (
    (205.0, 56.0, 0.0, 250.0),
    (238.0, 60.0, 0.35, 215.0),
    (268.0, 57.0, 0.1, 300.0),
    (300.0, 60.0, 0.6, 262.0),
    (175.0, 58.0, 0.5, 200.0),
)
# The same for the cranes of the first room: start, and direction of fall
FALLING_CRANES = ((0.5, 215.0), (0.15, 330.0), (0.3, 135.0), (0.0, 60.0), (0.45, 250.0), (0.25, 300.0))
TOPPLE_TIME = 2.4
_HALL = build_stronghold_layers()[0]
# The towers stand where the squadron has fought between them, but for those around the shaft, which are gone since the
# dive after the fight. One in a few holds out
TOWERS = tuple(
    tower.base
    for tower in split_for_dive(
        build_cover_towers(
            floor_y=_HALL.floor_y,
            ceiling_height=_HALL.room_height,
            orbit_radius=_HALL.orbit_radius,
            start_angle=STRONGHOLD_ENTRY_ANGLE - STRONGHOLD_ENTRY_TURN,
        ),
        (),
    )[0]
)
TOWER_HOLDS_OUT = 4  # Every one with a multiple of this number

SUN_AZIMUTH = Vec3(-0.503, 0.0, -0.864)  # That of the planet stage
SUN_HEIGHTS = (-6.5, 5.0)  # Degrees above the horizon of the plains, before and after sunrise
SUN_ORBIT_HEIGHT = 18.0  # Behind the squadron on its way home
SHAFT_MOUTH = Vec3(0.0, 0.0, PLANET_CENTER_Z)
ERUPTION = PLAIN_CUT + 1.9
ORBIT_CENTER = Vec3(-900.0, 9000.0, PLANET_CENTER_Z)
ORBIT_SPEED = 60.0  # Relative to the planet
ORBIT_ENTRY = 46.0  # They come into sight from this far back
ORBIT_DISTANCE = 33.0
# Phobos is over there, beside a red point of light that is Mars. The way is level, as in the opening, and
# leads away from the sun, which lights the ships from behind
HOME = Vec3(0.62, 0.03, 0.78).normalize()


@dataclass(frozen=True, slots=True)
class HomewardSquadron:
    """One of the other squadrons on their way home."""

    right: float  # Place relative to the squadron of the player in orbit
    above: float
    ahead: float
    departure: float  # Seconds after the player
    ships: int  # Of six. Lost ones leave gaps in the ring


# Those that have fought on the plains. The camera first looks to the right of the player, and then ahead
HOMEWARD_SQUADRONS = (
    HomewardSquadron(230.0, -4.0, -50.0, -2.2, 5),  # Overtakes the camera
    HomewardSquadron(-95.0, -12.0, 340.0, -1.0, 6),
    HomewardSquadron(300.0, 38.0, -190.0, -0.4, 4),
    HomewardSquadron(135.0, 34.0, 175.0, 0.6, 5),
    HomewardSquadron(-190.0, 46.0, 230.0, 1.2, 6),
    HomewardSquadron(110.0, 10.0, 430.0, 1.8, 5),
    HomewardSquadron(430.0, 62.0, 60.0, 2.4, 4),
)


@dataclass(frozen=True, slots=True)
class Blast:
    """Ball of light, whose age runs from 0 to 1."""

    position: Vec3
    radius: float
    age: float


@dataclass(frozen=True, slots=True)
class EndingFrame:
    """Everything that is seen at some instant."""

    place: Place
    eye: Vec3
    target: Vec3
    up: Vec3
    fov: float
    ships: tuple[tuple[int, Mat4], ...] = ()  # With their slots. The player has slot 0
    burn: float = 0.0  # Of the engines
    allies: tuple[tuple[Mat4, float], ...] = ()  # Ships of the other squadrons, and how their engines burn
    core: Mat4 | None = None
    core_clock: float = 0.0
    core_lamp: float = 1.0
    glow: float = 1.0  # Of the bottom of the shaft
    surge: float | None = None  # Height that the blue light has reached
    column: float = 0.0  # Height of the light above the plains
    sun_height: float = SUN_HEIGHTS[0]
    blasts: tuple[Blast, ...] = ()
    columns: tuple[Mat4, ...] = ()
    towers: tuple[Mat4, ...] = ()
    cranes: tuple[Mat4, ...] = ()
    shows_home: bool = False
    white: float = 0.0
    black: float = 0.0

    @property
    def sun_dir(self) -> Vec3:
        height = math.radians(self.sun_height)
        return SUN_AZIMUTH.normalize() * math.cos(height) + UP * math.sin(height)


def orbit_time(slots: Sequence[int]) -> float:
    """Return when the squadron leaves for home. The slots are those of the wingmen that are left."""
    return ORBIT_CUT + SWING_TIME + (0.0 if slots else LONE_TIME)


def duration(slots: Sequence[int]) -> float:
    return orbit_time(slots) + DASH_TIME


def slot_direction(slot: int, right: Vec3, up: Vec3) -> Vec3:
    """Return the direction of a place on the ring. The player is on top, and the others keep their places."""
    angle = math.tau * slot / SLOT_COUNT
    return up * math.cos(angle) - right * math.sin(angle)


def _ring(slots: Sequence[int], center: Vec3, forward: Vec3, radius: float) -> tuple[tuple[int, Mat4], ...]:
    """Place the ships on a ring across their course, with their backs outward. Lost ones leave gaps."""
    # Upright ships need another direction to tell their top
    right = forward.cross(Vec3(0.0, 0.0, 1.0) if forward.y > 0.5 else UP).normalize()  # noqa: PLR2004
    up = right.cross(forward)
    ships = []
    for slot in (0, *slots):
        radial = slot_direction(slot, right, up)
        axes = compute_outward_ship_frame(forward, radial, flare_rad=0.0)
        ships.append((slot, build_basis_matrix(center + radial * radius, *axes)))
    return tuple(ships)


def _pull_up(slots: Sequence[int], center: Vec3, share: float) -> tuple[tuple[int, Mat4], ...]:
    """Turn the ships, which face the middle of the ring in level flight, until they point straight up."""
    turn = math.pi / 2 * share
    ships = []
    for slot in (0, *slots):
        radial = slot_direction(slot, Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0))
        forward = radial * -math.cos(turn) + UP * math.sin(turn)
        up = UP * math.cos(turn) + radial * math.sin(turn)
        ships.append((slot, build_basis_matrix(center + radial * RING_RADIUS, forward.cross(up), up, forward)))
    return tuple(ships)


def _shake(t: float, strength: float) -> Vec3:
    return Vec3(math.sin(t * 47.0), math.sin(t * 59.0 + 1.0), math.sin(t * 53.0 + 2.0)) * strength


def _topple(base: Vec3, since: float, degrees: float) -> Mat4:
    """Tip something over that stands at the base. It falls faster and faster."""
    share = max(0.0, since / TOPPLE_TIME)
    angle = min(1.45, 1.45 * share**2)
    heading = math.radians(degrees)
    axis = Vec3(math.sin(heading), 0.0, -math.cos(heading))
    return Mat4.from_translation(base) @ Mat4.from_rotation(angle, axis)


def _spread_blasts(since: float, floor: float, reach: tuple[float, float], heights: float) -> tuple[Blast, ...]:
    """Let explosions go off all over a room."""
    blasts = []
    for i in range(16):
        age = (since - 0.17 * i + 0.4) / 0.9
        if not 0.0 < age < 1.0:
            continue
        angle = i * 2.39996
        distance = reach[0] + (reach[1] - reach[0]) * ((i * 0.618034) % 1.0)
        height = floor + 2.0 + heights * ((i * 0.754878) % 1.0)
        spot = Vec3(math.cos(angle) * distance, height, math.sin(angle) * distance)
        blasts.append(Blast(spot, 5.0 + 4.0 * ((i * 0.3819) % 1.0), age))
    return tuple(blasts)


def _core_frame(t: float) -> EndingFrame:
    """The last boss sheds its shells, goes dark, and falls into the light at the bottom of the shaft."""
    fallen = 0.5 * CORE_GRAVITY * max(0.0, t - CORE_DROP) ** 2
    drift = 0.35 + 0.05 * t
    look = Vec3(math.sin(drift) * 17.0, 4.5 + 1.2 * t, math.cos(drift) * 17.0)
    # Bend over to look after it
    lean = ease(t, CORE_DROP + 0.3, CORE_DROP + 1.6)
    eye = CORE + Vec3(look.x * (1 - 0.55 * lean), look.y + 7.0 * lean, look.z * (1 - 0.55 * lean))
    clock = min(CORE_CLOCK_END, t / CORE_PACE)
    turn = Mat4.from_rotation(0.45 * max(0.0, t - CORE_DROP), Vec3(1.0, 0.0, 0.3).normalize())
    place = Mat4.from_translation(CORE - UP * fallen) @ Mat4.from_rotation(drift, UP) @ turn
    lamp = 1.0 + 1.2 * math.sin(t * 9.0) ** 2 if t < CORE_DROP * 0.55 else 0.0
    if CORE_DROP * 0.55 <= t < CORE_DROP:
        lamp = 1.6 if int(t * 14.0) % 3 == 0 else 0.15  # Flickers and goes out
    surge = ease(t, SURGE_START, TURN_CUT)
    return EndingFrame(
        place="stronghold",
        eye=eye + _shake(t, 0.10 * (1 - ease(t, 0.0, 1.6)) + 0.12 * surge),
        target=CORE - UP * min(fallen, 60.0),
        up=UP,
        fov=52.0,
        core=place,
        core_clock=clock,
        core_lamp=lamp,
        glow=1.0 + (SURGE_GLOW - 1.0) * surge,
        blasts=tuple(
            Blast(CORE + Vec3(math.sin(i * 2.4) * 3.0, math.cos(i * 2.4) * 3.0, 1.5), 2.6, (t - 0.28 * i) / 0.6)
            for i in range(9)
            if 0.0 < (t - 0.28 * i) / 0.6 < 1.0
        ),
        white=1 - ease(t, 0.0, 0.5),
    )


def _turn_frame(t: float, slots: Sequence[int]) -> EndingFrame:
    """The squadron pulls up around the place of the core and shoots past the camera."""
    since = t - TURN_CUT
    climb = 0.5 * 58.0 * max(0.0, since - 1.7) ** 2
    height = CORE.y - 1.5 * ease(since, 0.0, 1.5) + climb
    return EndingFrame(
        place="stronghold",
        eye=Vec3(1.5, CORE.y + 25.0, 3.0) + _shake(t, 0.05 + 0.05 * since),
        target=Vec3(0.0, CORE.y, 0.0),
        up=Vec3(0.0, 0.0, -1.0),
        fov=52.0,
        ships=_pull_up(slots, Vec3(0.0, height, 0.0), ease(since, 0.3, 1.8)),
        burn=0.25 + 1.6 * ease(since, 1.3, 2.0),
        glow=SURGE_GLOW,
        surge=SHAFT_FLOOR + 40.0 + 45.0 * since,
    )


def _shaft_frame(t: float, slots: Sequence[int]) -> EndingFrame:
    """They race up the shaft, with the light close behind."""
    since = t - SHAFT_CUT
    height = -205.0 + 78.0 * since
    roll = 0.35 + 0.25 * since
    return EndingFrame(
        place="stronghold",
        eye=Vec3(math.cos(roll) * 13.0, height + 21.0, math.sin(roll) * 13.0) + _shake(t, 0.16),
        target=Vec3(0.0, height - 6.0, 0.0),
        up=UP,
        fov=66.0,
        ships=_ring(slots, Vec3(0.0, height, 0.0), UP, RING_RADIUS),
        burn=1.9,
        glow=SURGE_GLOW,
        surge=height - 44.0 + 9.0 * since,
        blasts=tuple(
            Blast(Vec3(math.cos(i * 2.4) * 55.0, -190.0 + 17.0 * i, math.sin(i * 2.4) * 55.0), 9.0, age)
            for i in range(14)
            if 0.0 < (age := (height + 6.0 - (-190.0 + 17.0 * i)) / 60.0) < 1.0
        ),
    )


def _dome_frame(t: float, slots: Sequence[int]) -> EndingFrame:
    """The columns of the arsenal come down, and the ships burst out of the pit and through the vault."""
    since = t - DOME_CUT
    height = DOME_FLOOR - 42.0 + 44.0 * since
    columns = []
    for degrees, distance, start, fall in FALLING_COLUMNS:
        angle = math.radians(degrees)
        base = Vec3(math.cos(angle) * distance, DOME_FLOOR, math.sin(angle) * distance)
        columns.append(_topple(base, since - start + 0.7, fall))
    return EndingFrame(
        place="stronghold",
        eye=Vec3(30.0, DOME_FLOOR + 13.0, 41.0) + _shake(t, 0.18),
        target=Vec3(0.0, DOME_FLOOR + 11.0 + 7.0 * ease(since, 0.9, 2.2), 0.0),
        up=UP,
        fov=68.0,
        ships=_ring(slots, Vec3(0.0, height, 0.0), UP, RING_RADIUS),
        burn=1.9,
        glow=SURGE_GLOW,
        surge=height - 34.0,
        blasts=_spread_blasts(since, DOME_FLOOR, (30.0, 74.0), 20.0),
        columns=tuple(columns),
    )


def _hall_frame(t: float, slots: Sequence[int]) -> EndingFrame:
    """The towers and cranes of the factory fall, while the ships leave through the hatch in its roof."""
    since = t - HALL_CUT
    height = HALL_FLOOR - 38.0 + 44.0 * since
    cranes = tuple(
        _topple(Vec3(crane.x, HALL_FLOOR, crane.z), since - start + 0.6, fall) @ Mat4.from_rotation(crane.yaw, UP)
        for crane, (start, fall) in zip(CRANES, FALLING_CRANES, strict=True)
    )
    towers = []
    for number, base in enumerate(TOWERS):
        start = 0.1 + 1.7 * ((number * 0.618034) % 1.0)
        # Outward, more or less, so that none of them bars the way of the ships
        fall = math.degrees(math.atan2(base.z, base.x)) + 70.0 * ((number * 0.754878) % 1.0 - 0.5)
        stands = number % TOWER_HOLDS_OUT == 0
        towers.append(_topple(base, 0.0 if stands else since - start, fall))
    gone = ease(since, PLAIN_CUT - HALL_CUT - 0.5, PLAIN_CUT - HALL_CUT)
    return EndingFrame(
        place="stronghold",
        eye=Vec3(-17.0, HALL_FLOOR + 6.0, 47.0) + _shake(t, 0.22),
        target=Vec3(2.0, HALL_FLOOR + 12.0 + 9.0 * ease(since, 0.8, 2.0), -4.0),
        up=UP,
        fov=70.0,
        ships=_ring(slots, Vec3(0.0, height, 0.0), UP, RING_RADIUS),
        burn=1.9,
        glow=SURGE_GLOW,
        surge=height - 28.0,
        blasts=_spread_blasts(since, HALL_FLOOR, (30.0, 88.0), 22.0),
        cranes=cranes,
        towers=tuple(towers),
        white=gone,
    )


def _sun_height(t: float) -> float:
    low, high = SUN_HEIGHTS
    return low + (high - low) * ease(t, PLAIN_CUT + 0.4, CLIMB_CUT + 2.5)


def _plain_frame(t: float, slots: Sequence[int]) -> EndingFrame:
    """They break out into the open, the light follows them, and the sun rises over the plains."""
    since = t - PLAIN_CUT
    height = -30.0 + 34.0 * max(0.0, since - 0.7) ** 1.5
    side = Vec3(0.864, 0.0, -0.503)
    eye = SHAFT_MOUTH - SUN_AZIMUTH * (112.0 + 3.0 * since) + side * -30.0 + UP * 13.0
    return EndingFrame(
        place="planet",
        eye=eye + _shake(t, 0.25 * ease(t, ERUPTION - 0.3, ERUPTION) * (1 - ease(t, ERUPTION + 0.5, ERUPTION + 3.0))),
        target=SHAFT_MOUTH + UP * (17.0 + 26.0 * ease(since, 1.2, 4.2)),
        up=UP,
        fov=60.0,
        ships=_ring(slots, SHAFT_MOUTH + UP * height, UP, RING_RADIUS),
        burn=1.8,
        column=170.0 * max(0.0, t - ERUPTION) ** 1.3,
        sun_height=_sun_height(t),
        white=1 - ease(since, 0.0, 0.35),
    )


def _climb_frame(t: float, slots: Sequence[int]) -> EndingFrame:
    """The camera climbs along with them in the first light of the day."""
    since = t - CLIMB_CUT
    forward = (UP * 0.92 + SUN_AZIMUTH * 0.39).normalize()
    center = SHAFT_MOUTH + UP * 330.0 + SUN_AZIMUTH * 140.0 + forward * (52.0 * since + 9.0 * since**2)
    angle = 0.45 - 0.05 * since
    # Look past them at the sun
    side = Vec3(0.864, 0.0, -0.503)
    away = SUN_AZIMUTH * math.cos(angle) - side * math.sin(angle)
    ahead = 26.0 * ease(since, 3.7, ORBIT_CUT - CLIMB_CUT) ** 2 * 6.0
    return EndingFrame(
        place="planet",
        eye=center - away * (29.0 - 1.5 * since) + UP * 7.0,
        target=center + UP * (0.5 + 1.5 * since),
        up=UP,
        fov=58.0,
        ships=_ring(slots, center + forward * ahead, forward, RING_RADIUS),
        burn=1.5,
        column=2000.0,
        sun_height=_sun_height(t),
        black=ease(since, ORBIT_CUT - CLIMB_CUT - 0.45, ORBIT_CUT - CLIMB_CUT),
    )


def _dash(since: float) -> float:
    return 520.0 * max(0.0, since / DASH_TIME) ** 2.4


def _burn(since: float) -> float:
    """Return how the engines burn at a time after the departure."""
    return 0.6 + 2.9 * ease(since, -0.4, 0.4)


def _orbit_ring_radius(since: float) -> float:
    """Return the radius of a ring at a time after its departure, for which the ships close up."""
    return ORBIT_RING_RADIUS - 4.0 * ease(since, -1.0, 1.0)


def _homeward_ships(center: Vec3, since: float) -> tuple[tuple[Mat4, float], ...]:
    """Place the other squadrons around that of the player, at a time after its departure.

    Each of them keeps the same ring as the player's, and all of its ships leave at once.
    """
    right = HOME.cross(UP).normalize()
    above = right.cross(HOME)
    ships = []
    for squadron in HOMEWARD_SQUADRONS:
        gone = since - squadron.departure
        ahead = squadron.ahead + _dash(gone)
        middle = center + right * squadron.right + above * squadron.above + HOME * ahead
        ring = _ring(range(1, squadron.ships), middle, HOME, _orbit_ring_radius(gone))
        ships += [(matrix, _burn(gone)) for _, matrix in ring]
    return tuple(ships)


def _orbit_frame(t: float, slots: Sequence[int]) -> EndingFrame:
    """See the squadron pass to the left, then swing behind it and watch it leave for Phobos.

    This mirrors the end of the opening, where the ships fly to the right before the camera gets behind them.
    """
    since = t - ORBIT_CUT
    leave = orbit_time(slots)
    center = ORBIT_CENTER + HOME * (ORBIT_SPEED * since)
    left = UP.cross(HOME).normalize()
    # From their left side, a little ahead, over the top of the ring, to their tail
    share = ease(t, ORBIT_CUT + 1.8, leave)
    angle = math.radians(72.0 + 108.0 * share)
    flyby = math.sin(math.pi * share) ** 2
    away = HOME * math.cos(angle) + left * math.sin(angle)
    ships = center + HOME * (_dash(t - leave) - ORBIT_ENTRY * (1 - ease(since, -1.0, 3.2)))
    return EndingFrame(
        place="planet",
        eye=center + away * (ORBIT_DISTANCE + 5.0 * share) + UP * (7.0 + 9.0 * flyby),
        target=center + HOME * _dash(t - leave),
        up=UP,
        fov=56.0,
        ships=_ring(slots, ships, HOME, _orbit_ring_radius(t - leave)),
        burn=_burn(t - leave),
        allies=_homeward_ships(center, t - leave),
        sun_height=SUN_ORBIT_HEIGHT,
        shows_home=True,
        black=max(1 - ease(since, 0.0, 0.9), ease(t, leave + DASH_TIME - FADE_TIME, leave + DASH_TIME - 0.1)),
    )


def ending_frame(t: float, slots: Sequence[int]) -> EndingFrame:
    """Sample any instant. The slots are the places of the wingmen that are left, from 1 to 5."""
    if t < TURN_CUT:
        return _core_frame(t)
    for end, scene in (
        (SHAFT_CUT, _turn_frame),
        (DOME_CUT, _shaft_frame),
        (HALL_CUT, _dome_frame),
        (PLAIN_CUT, _hall_frame),
        (CLIMB_CUT, _plain_frame),
        (ORBIT_CUT, _climb_frame),
    ):
        if t < end:
            return scene(t, slots)
    return _orbit_frame(t, slots)
