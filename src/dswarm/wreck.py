# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""How enemies come apart along the seams of their shells when they are shot down.

Every shape has a few sequences. In each, the wreck turns as a whole while breaks take pieces off it, which drift and
tumble from there. Wrecks are for looks only: they hit nothing.
Coordinates are those of the enemy models: +X to the side, +Y up, and +Z forward.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, TypeAlias

from pyglet.math import Mat4, Vec3, Vec4

from dswarm.models import pick_triangles

if TYPE_CHECKING:
    from dswarm.models import SolidModel

SEQUENCE_TIME = 1.1  # Length of the sequences below, on their own clock
WRECK_PACE = 0.6  # Share of that time in which they are played
WRECK_TIME = SEQUENCE_TIME * WRECK_PACE  # Bosses take longer
BOSS_WRECK_PACE = 1.7
HEAVY_WRECK_PACE = 1.0  # Of the triple gun, the bomber, and the mortars
TOWER_WRECK_PACE = 2.7  # As tall as it is, it takes even longer to come down
PANEL_WRECK_PACE = 1.1  # The weak point behind a panel must come into view soon
BOSS_WRECK_SLOWDOWN = 0.6  # The squadron must not catch up with it before it is gone
SEQUENCE_FADE_TIME = 0.25  # At the end of SEQUENCE_TIME
WRECK_MAX_SPEED = 25.0  # That a wreck keeps of the flight of the enemy
WRECK_SLOWDOWN = 2.5  # Per second
FLASH_TIME = 0.13  # This and the following are on the clock of the sequences
LAMP_FLICKER_START = 0.2
LAMP_OUT = 0.6  # Dark from then on, so that no wreck looks like an enemy shot

Drift: TypeAlias = Callable[[Vec3], Vec3]  # Velocity of a piece from its center


@dataclass(frozen=True, slots=True)
class Break:
    """Pieces that come off at some time."""

    start: float
    chosen: Callable[[str, Vec3], bool]  # By the material and the center of a piece
    drift: Drift
    axis: Vec3
    spin: float  # Radians per second
    mirrored: bool = False  # Pieces below the middle turn the other way
    together: bool = True  # As one group, instead of piece by piece


@dataclass(frozen=True, slots=True)
class WreckSequence:
    """One way to come apart."""

    breaks: tuple[Break, ...]
    axis: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 1.0))  # Of the wreck as a whole
    spin: float = 0.0
    flashes: tuple[tuple[float, Vec3], ...] = ()  # Time and place
    blasts: tuple[tuple[float, Vec3], ...] = ()  # The same for further explosions of a large wreck
    pace: float = WRECK_PACE
    slowdown: float = WRECK_SLOWDOWN
    fall: float = 0.0  # Downward acceleration of loose pieces, on the clock of the sequence


@dataclass(frozen=True, slots=True)
class WreckPart:
    """Pieces that move as one, and the break that takes them off, if any."""

    model: SolidModel
    pivot: Vec3
    release: Break | None


@dataclass(frozen=True, slots=True)
class HullMount:
    """Place on a ship of the fleet, or on a piece of the one that splits, which carries an effect along as it turns."""

    cylinder_id: int
    piece_id: int  # 0 on a whole ship
    place: Mat4  # Relative to the axis of the ship


@dataclass(slots=True)
class Wreck:
    """An enemy that comes apart where it was shot down."""

    shape: str  # A key of WRECK_SEQUENCES
    variant: int
    position: Vec3
    orientation: Mat4  # With the scale of the model
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    velocity: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    age: float = 0.0
    mount: Vec3 | None = None  # Place on the giant asteroid that carries it along, instead of a velocity
    hull_mount: HullMount | None = None  # The same on a ship of the fleet

    @property
    def sequence(self) -> WreckSequence:
        return WRECK_SEQUENCES[self.shape][self.variant]

    @property
    def clock(self) -> float:
        """Return the time within the sequence."""
        return self.age / self.sequence.pace

    @property
    def is_over(self) -> bool:
        return self.clock >= SEQUENCE_TIME

    @property
    def opacity(self) -> float:
        return max(0.0, min(1.0, (SEQUENCE_TIME - self.clock) / SEQUENCE_FADE_TIME))

    @property
    def lamp(self) -> float:
        """Return the brightness of the lamps, which flicker and go out."""
        if self.clock >= LAMP_OUT:
            return 0.0
        return 0.0 if self.clock > LAMP_FLICKER_START and int(self.clock * 20.0) % 3 == 0 else 1.0

    @property
    def down(self) -> Vec3:
        """Return the direction in which loose pieces fall, in the coordinates of the model."""
        m = self.orientation
        return Vec3(-m[1], -m[5], -m[9]).normalize()

    def advance(self, dt: float) -> list[Vec3]:
        """Move on by dt seconds, and return the places of the explosions that go off meanwhile."""
        before = self.clock
        self.age += dt
        self.position += self.velocity * dt
        self.velocity *= math.exp(-self.sequence.slowdown * dt)
        return [self.locate(spot) for start, spot in self.sequence.blasts if before <= start < self.clock]

    def locate(self, spot: Vec3) -> Vec3:
        """Return where a point of the model is in the world."""
        moved = self.orientation @ Vec4(spot.x, spot.y, spot.z, 1.0)
        return self.position + Vec3(moved.x, moved.y, moved.z)


def wreck_shape(kind: str) -> str:
    """Return the shape that an enemy of some kind breaks up as."""
    if kind == "sentry":
        return "hatch_drone"
    return kind if kind in WRECK_SEQUENCES else "fighter"


# --- Orientation of the models, which their wrecks take over ---


def basis_orientation(right: Vec3, up: Vec3, front: Vec3, scale: float = 1.0) -> Mat4:
    """Turn a model so that its +X, +Y, and +Z point along the given directions."""
    x, y, z = right * scale, up * scale, front * scale
    return Mat4(x.x, x.y, x.z, 0.0, y.x, y.y, y.z, 0.0, z.x, z.y, z.z, 0.0, 0.0, 0.0, 0.0, 1.0)


def flying_orientation(facing: Vec3, spin_angle: float) -> Mat4:
    """Turn a model toward the direction it faces, and roll it around that."""
    front = facing.normalize() if facing.length() > 1e-4 else Vec3(0.0, 0.0, 1.0)  # noqa: PLR2004
    ref_up = Vec3(0.0, 1.0, 0.0) if abs(front.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
    right = ref_up.cross(front).normalize()
    basis = basis_orientation(right, front.cross(right).normalize(), front)
    return basis @ Mat4.from_rotation(spin_angle, Vec3(0.0, 0.0, 1.0))


def perched_orientation(normal: Vec3, facing: Vec3) -> Mat4:
    """Stand a model on a surface, turned as far as possible toward the direction it faces."""
    up = normal.normalize() if normal.length() > 1e-4 else Vec3(0.0, 1.0, 0.0)  # noqa: PLR2004
    front = facing - up * facing.dot(up)
    if front.length() < 1e-4:  # noqa: PLR2004
        ref = Vec3(0.0, 0.0, 1.0) if abs(up.z) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
        front = ref - up * ref.dot(up)
    front = front.normalize()
    return basis_orientation(up.cross(front).normalize(), up, front)


def mounted_orientation(normal: Vec3, scale: float = 1.0) -> Mat4:
    """Stand a gun on a surface."""
    up = normal.normalize() if normal.length() > 1e-6 else Vec3(0.0, 1.0, 0.0)  # noqa: PLR2004
    ref = Vec3(0.0, 0.0, -1.0) if abs(up.z) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
    right = ref.cross(up).normalize()
    return basis_orientation(right, up, right.cross(up), scale)


def facing_orientation(away: Vec3, ref: Vec3, roll: float) -> Mat4:
    """Turn a model against some direction, with ref as far up as possible, and roll it around that."""
    right = away.cross(ref).normalize()
    return basis_orientation(right, right.cross(away), away * -1.0) @ Mat4.from_rotation(roll, Vec3(0.0, 0.0, 1.0))


def leech_orientation(normal: Vec3, forward: Vec3, scale: float) -> Mat4:
    """Stand the boss of the fleet on the hull, turned against the direction in which the ship points."""
    return basis_orientation(forward.cross(normal).normalize(), normal, forward * -1.0, scale)


def beacon_orientation(spin: float) -> Mat4:
    return Mat4.from_rotation(spin, Vec3(0.0, 1.0, 0.0)) @ Mat4.from_rotation(spin * 0.4, Vec3(1.0, 0.0, 0.0))


def generator_orientation(boss_spin: float, radius: float) -> Mat4:
    size = radius * 0.78
    return Mat4.from_rotation(-boss_spin * 1.4, Vec3(0.0, 1.0, 0.0)) @ Mat4.from_scale(Vec3(size, size, size))


def mining_orientation(right: Vec3, up: Vec3, forward: Vec3) -> Mat4:
    """Turn the robot or the mass driver on the giant asteroid toward the squadron, which flies forward."""
    return basis_orientation(right, up, forward * -1.0)


def carrier_orientation(right: Vec3, up: Vec3, forward: Vec3, boss_spin: float, radius: float) -> Mat4:
    """Turn the beacon carrier toward the squadron, which flies forward."""
    sway = Mat4.from_rotation(math.sin(boss_spin * 0.5) * 0.22, Vec3(0.0, 0.0, 1.0))
    return basis_orientation(right, up, forward * -1.0, radius * 0.65) @ sway


# --- Sequences ---


def _toward(x: float, y: float, z: float) -> Drift:
    return lambda _center: Vec3(x, y, z)


def _outward(speed: float, forward: float = 0.0) -> Drift:
    """Drift away from the forward axis."""

    def drift(center: Vec3) -> Vec3:
        reach = math.hypot(center.x, center.y)
        if reach < 1e-4:  # noqa: PLR2004
            return Vec3(0.0, 0.0, forward)
        return Vec3(center.x / reach * speed, center.y / reach * speed, forward)

    return drift


def _from_center(speed: float) -> Drift:
    return lambda center: center.normalize() * speed if center.length() > 1e-4 else Vec3(0.0, 0.0, 0.0)  # noqa: PLR2004


def _apart(speed: float, forward: float) -> Drift:
    """Drift up or down, away from the seam in the middle."""
    return lambda center: Vec3(0.0, math.copysign(speed, center.y), forward)


def _shells(material: str, _center: Vec3) -> bool:
    return material == "ceramic"


def _middle_shells(width: float) -> Callable[[str, Vec3], bool]:
    return lambda material, center: material == "ceramic" and abs(center.x) < width


def _shells_beside(width: float, *, right: bool) -> Callable[[str, Vec3], bool]:
    """Choose the shells of the body on one side, but not those of the legs further out."""
    return lambda material, center: material == "ceramic" and abs(center.x) < width and (center.x > 0.0) == right


def _sides(width: float) -> Callable[[str, Vec3], bool]:
    return lambda _material, center: abs(center.x) > width


def _right(width: float) -> Callable[[str, Vec3], bool]:
    return lambda _material, center: center.x > width


def _left(width: float) -> Callable[[str, Vec3], bool]:
    return lambda _material, center: center.x < -width


def _rest(_material: str, _center: Vec3) -> bool:
    return True


def _off_axis(center: Vec3) -> float:
    return math.hypot(center.x, center.y)


def _ring_segment(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the eight segments of the ring of the spiral."""

    def chosen(_material: str, center: Vec3) -> bool:
        turn = math.degrees(math.atan2(center.y, center.x)) + 382.5
        return _off_axis(center) > 1.1 and int(turn // 45.0) % 8 == index  # noqa: PLR2004

    return chosen


def _rocks(material: str, _center: Vec3) -> bool:
    return material == "rock"


# Gear of the beacon
def _mast(material: str, center: Vec3) -> bool:
    return material != "rock" and center.y > 0.9  # noqa: PLR2004


def _thruster(material: str, center: Vec3) -> bool:
    return material != "rock" and center.y < -0.9  # noqa: PLR2004


def _dish(material: str, center: Vec3) -> bool:
    return material != "rock" and center.x > 0.3  # noqa: PLR2004


def _instruments(material: str, center: Vec3) -> bool:
    return material != "rock" and center.x < -0.3  # noqa: PLR2004


def _leg(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the six legs of the crab: those on its right from the front to the rear, then those on its left."""

    def chosen(_material: str, center: Vec3) -> bool:
        row = 0 if center.z > 0.15 else 2 if center.z < -0.15 else 1  # noqa: PLR2004
        return abs(center.x) > 0.45 and row + (0 if center.x > 0.0 else 3) == index  # noqa: PLR2004

    return chosen


def _legs(_material: str, center: Vec3) -> bool:
    return abs(center.x) > 0.45  # noqa: PLR2004


# Parts of the mining robot
def _claw(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the three claws around the rock, which are at 30, 150, and 270 degrees."""

    def chosen(material: str, center: Vec3) -> bool:
        third = int((math.degrees(math.atan2(center.y, center.x)) + 30.0) % 360.0 // 120.0)
        return material != "rock" and center.z > 1.25 and _off_axis(center) > 0.4 and third == index  # noqa: PLR2004

    return chosen


def _claws(material: str, center: Vec3) -> bool:
    return material != "rock" and center.z > 1.25  # noqa: PLR2004


def _robot_leg(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the six legs: those on the right from the top down, then those on the left."""

    def chosen(_material: str, center: Vec3) -> bool:
        row = 0 if center.y > 0.6 else 2 if center.y < -0.6 else 1  # noqa: PLR2004
        return abs(center.x) > 1.9 and row + (0 if center.x > 0.0 else 3) == index  # noqa: PLR2004

    return chosen


def _robot_legs(_material: str, center: Vec3) -> bool:
    return abs(center.x) > 1.9  # noqa: PLR2004


def _back(index: int) -> Callable[[str, Vec3], bool]:
    """Choose a quarter of the armor on the back, with the empty bay in it."""

    def chosen(_material: str, center: Vec3) -> bool:
        quarter = int(math.degrees(math.atan2(center.y, center.x)) % 360.0 // 90.0)
        return min(abs(center.x), abs(center.y)) > 0.6 and quarter == index  # noqa: PLR2004

    return chosen


# Parts of the mass driver
def _barrel(first: int, last: int = 3) -> Callable[[str, Vec3], bool]:
    """Choose sections of the rails, counted from the breech, along with their frames."""
    low, high = BARREL_JOINTS[first], BARREL_JOINTS[last + 1]
    return lambda material, center: material != "rock" and _off_axis(center) < 1.75 and low < center.z < high  # noqa: PLR2004


def _breech(material: str, center: Vec3) -> bool:
    return material == "ceramic" and abs(center.x) < 0.1 and abs(center.y) < 1.2 and center.z < 1.0  # noqa: PLR2004


def _plant(row: int, *, right: bool) -> Callable[[str, Vec3], bool]:
    """Choose what stands beside the rails: three tanks on the right; on the left stacks, a gas sphere, and a hopper."""

    def chosen(_material: str, center: Vec3) -> bool:
        place = 0 if center.y > 0.7 else 2 if center.y < -0.7 else 1  # noqa: PLR2004
        return (center.x > 1.5 if right else center.x < -1.5) and place == row  # noqa: PLR2004

    return chosen


def _sideways(speed: float, up: float) -> Drift:
    """Drift off to the side where the pieces are, and up from the ground."""
    return lambda center: Vec3(math.copysign(speed, center.x), up, center.z)


# Parts of the moon tank
def _tank_leg(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the four legs: on the right the front and the rear one, then those on the left."""
    return lambda _material, c: abs(c.x) > 0.42 and (0 if c.z > 0.0 else 1) + (0 if c.x > 0.0 else 2) == index  # noqa: PLR2004


def _tank_cannon(material: str, center: Vec3) -> bool:
    return material != "ceramic" and center.y > 0.95  # noqa: PLR2004


# Parts of the trap of the moon
def _pleats(low: float = 0.0, high: float = math.inf) -> Callable[[str, Vec3], bool]:
    """Choose the cloth of the gas bag between two heights."""
    return lambda material, c: material in ("sheet", "stained") and low < c.y < high


def _trap_lid(_material: str, center: Vec3) -> bool:
    return center.y > 1.45  # noqa: PLR2004


# Parts of the laser tower
def _storeys(first: int, last: int | None = None, material: str | None = None) -> Callable[[str, Vec3], bool]:
    """Choose storeys of the tower above its foundation, counted from the ground up to the crown, which is number 4."""
    low, high = TOWER_JOINTS[first], TOWER_JOINTS[(first if last is None else last) + 1]
    return lambda name, center: low < center.y < high and material in (None, name)


def _petal(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the four petals around the laser cannon."""

    def chosen(material: str, center: Vec3) -> bool:
        quarter = int(math.degrees(math.atan2(center.z, center.x)) % 360.0 // 90.0)
        return material == "ceramic" and math.hypot(center.x, center.z) > 1.5 and quarter == index  # noqa: PLR2004

    return chosen


def _above(height: float) -> Callable[[str, Vec3], bool]:
    return lambda _material, center: center.y > height


def _below(height: float) -> Callable[[str, Vec3], bool]:
    return lambda _material, center: center.y < height


def _around_up(speed: float, up: float = 0.0, forward: float = 0.0) -> Drift:
    """Drift away from the vertical axis."""

    def drift(center: Vec3) -> Vec3:
        reach = math.hypot(center.x, center.z)
        if reach < 1e-4:  # noqa: PLR2004
            return Vec3(0.0, up, forward)
        return Vec3(center.x / reach * speed, up, center.z / reach * speed + forward)

    return drift


def _plate(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the eight plates of the generator: around the upper half first, then around the lower one."""

    def chosen(material: str, center: Vec3) -> bool:
        quarter = int(math.degrees(math.atan2(center.z, center.x)) % 360.0 // 90.0)
        return material == "ceramic" and quarter + (0 if center.y > 0.0 else 4) == index

    return chosen


def _quarter(index: int, *, least: float, most: float = math.inf) -> Callable[[str, Vec3], bool]:
    """Choose what surrounds the core of the carrier on one of its four sides, at some distances from the axis."""

    def chosen(material: str, center: Vec3) -> bool:
        side = int((math.degrees(math.atan2(center.y, center.x)) + 405.0) % 360.0 // 90.0)
        return material != "rock" and least < _off_axis(center) < most and side == index

    return chosen


def _side(index: int, reach: float) -> Vec3:
    return Vec3(math.cos(math.pi / 2 * index) * reach, math.sin(math.pi / 2 * index) * reach, 0.0)


# Parts of the units on the ships of the fleet
def _corner_shell(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the four shells of the turret, in the order of QUARTERS as the signs of X and Z."""
    x, z = QUARTERS[index]
    return lambda material, center: material == "ceramic" and center.x * x > 0.0 and center.z * z > 0.0


def _side_shell(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the three shells of the small turret, which are at 30, 150, and 270 degrees."""

    def chosen(material: str, center: Vec3) -> bool:
        third = int((math.degrees(math.atan2(center.z, center.x)) + 30.0) % 360.0 // 120.0)
        return material == "ceramic" and third == index

    return chosen


def _gun(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the three guns of the heavy turret from the left to the right."""
    return lambda _material, center: center.y > 1.5 and round(center.x / 0.54) + 1 == index  # noqa: PLR2004


def _engine(_material: str, center: Vec3) -> bool:
    return center.z < -0.6  # noqa: PLR2004


def _bot_arm(*, right: bool) -> Callable[[str, Vec3], bool]:
    return lambda _material, center: abs(center.x) > 0.4 and center.z > 0.3 and (center.x > 0.0) == right  # noqa: PLR2004


def _bot_legs(*, right: bool) -> Callable[[str, Vec3], bool]:
    return lambda _material, center: abs(center.x) > 0.4 and center.z < 0.3 and (center.x > 0.0) == right  # noqa: PLR2004


def _hoop_drift(center: Vec3) -> Vec3:
    return Vec3(0.0, 2.2, center.z * 2.0)


def _bot_hoops(material: str, center: Vec3) -> bool:
    return material == "tarnish" and abs(center.x) < 0.4  # noqa: PLR2004


def _leech_leg(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the six legs: those on the right from the front to the rear, then those on the left."""

    def chosen(_material: str, center: Vec3) -> bool:
        row = 0 if center.z > 0.8 else 2 if center.z < -0.8 else 1  # noqa: PLR2004
        return abs(center.x) > 2.0 and row + (0 if center.x > 0.0 else 3) == index  # noqa: PLR2004

    return chosen


def _cube_corner(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the eight corners of the leech. The bits of the index are the sides in X, Y, and Z."""

    def chosen(material: str, center: Vec3) -> bool:
        bits = (center.x > 0.0) + 2 * (center.y > CUBE_CENTER.y) + 4 * (center.z > 0.0)
        return material == "ceramic" and abs(center.x) < 2.0 and bits == index  # noqa: PLR2004

    return chosen


def _from_cube(speed: float) -> Drift:
    """Drift away from the center of the leech."""
    return lambda center: (center - CUBE_CENTER).normalize() * speed


# Parts of the enemies of the planet
def _mortar_barrel(low: float) -> Callable[[str, Vec3], bool]:
    """Choose the whole barrel of a mortar, all of which is above some height."""
    return lambda _material, center: abs(center.x) < 0.3 and center.y > low and center.z > -1.0  # noqa: PLR2004


def _cradle(*, right: bool) -> Callable[[str, Vec3], bool]:
    """Choose one of the two shells beside the barrel, which has a pale muzzle itself."""
    return lambda material, center: material == "ceramic" and abs(center.x) > 0.5 and (center.x > 0.0) == right  # noqa: PLR2004


def _muzzle(low: float, reach: float) -> Callable[[str, Vec3], bool]:
    return lambda _material, center: abs(center.x) < 0.3 and center.y > low and center.z > reach  # noqa: PLR2004


def _bomb(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the three bombs from the rear to the front."""

    def chosen(_material: str, center: Vec3) -> bool:
        row = 0 if center.z < -0.6 else 2 if center.z > 0.35 else 1  # noqa: PLR2004
        return abs(center.x) < 0.1 and center.y < -0.3 and row == index  # noqa: PLR2004

    return chosen


def _core_rib(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the four ribs around the core of the fortress."""

    def chosen(_material: str, center: Vec3) -> bool:
        side = int((math.degrees(math.atan2(center.z, center.x)) + 405.0) % 360.0 // 90.0)
        return math.hypot(center.x, center.z) > 1.0 and side == index

    return chosen


def _side_up(index: int, reach: float) -> Vec3:
    """Return a point on one of the four sides around the vertical axis."""
    return Vec3(math.cos(math.pi / 2 * index) * reach, 0.0, math.sin(math.pi / 2 * index) * reach)


def _fortress_tower(_material: str, center: Vec3) -> bool:
    return math.hypot(center.x, center.z) < 10.5  # noqa: PLR2004


def _fortress_sector(first: int, count: int = 1) -> Callable[[str, Vec3], bool]:
    """Choose some of the twelve sectors of the fortress around its tower, with all that stands on them."""

    def chosen(_material: str, center: Vec3) -> bool:
        # A little off the seams, on which the centers of some pieces lie
        sector = int((math.degrees(math.atan2(center.z, center.x)) + 376.3) % 360.0 // 30.0)
        return math.hypot(center.x, center.z) > 10.5 and (sector - first) % 12 < count  # noqa: PLR2004

    return chosen


def _fortress_slopes(_material: str, center: Vec3) -> bool:
    return math.hypot(center.x, center.z) > 35.0  # noqa: PLR2004


def _on_fortress(degrees: float, reach: float, up: float = 8.5) -> Vec3:
    turn = math.radians(degrees)
    return Vec3(math.cos(turn) * reach, up, math.sin(turn) * reach)


def _mortar_sequences(low: float, size: float, fall: float) -> tuple[WreckSequence, ...]:
    """Return how a mortar comes apart whose barrel is above some height. The size is relative to the howitzer."""
    k = size
    middle = Vec3(0.0, low + 0.9 * k, 1.0 * k)
    return (
        # The barrel is thrown out of its cradle, and the shells fall open to the sides
        WreckSequence(
            (
                Break(0.05, _mortar_barrel(low), _toward(0.6 * k, 7.5 * k, -1.0 * k), Vec3(1.0, 0.2, 0.4), -4.2),
                Break(0.14, _cradle(right=True), _toward(2.4 * k, 1.8 * k, 0.0), Z, -1.7),
                Break(0.14, _cradle(right=False), _toward(-2.4 * k, 1.8 * k, 0.0), Z, 1.7),
            ),
            blasts=((0.04, middle), (0.16, middle + Vec3(-0.8 * k, -0.6 * k, 0.4 * k))),
            pace=HEAVY_WRECK_PACE,
            fall=fall,
        ),
        # Both shells are blown far off, and the bare barrel tips over forward
        WreckSequence(
            (
                Break(0.05, _cradle(right=True), _toward(5.2 * k, 3.2 * k, 1.2 * k), Vec3(0.4, 1.0, 0.5), 4.0),
                Break(
                    0.11,
                    _cradle(right=False),
                    _toward(-5.2 * k, 3.4 * k, 0.6 * k),
                    Vec3(0.4, -1.0, 0.5),
                    4.0,
                ),
                Break(0.34, _mortar_barrel(low), _toward(0.0, 1.0 * k, 1.8 * k), Vec3(1.0, 0.0, 0.15), 1.9),
            ),
            blasts=((0.04, middle + Vec3(1.2 * k, 0.0, 0.0)), (0.10, middle - Vec3(1.2 * k, 0.0, 0.0)), (0.34, middle)),
            pace=HEAVY_WRECK_PACE,
            fall=fall,
        ),
        # A shell goes off in the barrel: the muzzle flies off, one shell with it, and the rest rolls to the other side
        WreckSequence(
            (
                Break(0.05, _muzzle(low, 0.8 * k), _toward(-0.8 * k, 4.6 * k, 4.4 * k), Vec3(1.0, 0.5, 0.0), 5.0),
                Break(0.12, _cradle(right=True), _toward(4.2 * k, 2.6 * k, 0.8 * k), Vec3(0.3, 0.5, 1.0), -3.4),
                Break(0.24, _above(low - 0.6 * k), _toward(-2.4 * k, 1.8 * k, 0.2 * k), Vec3(0.1, 0.0, 1.0), 1.6),
            ),
            blasts=((0.04, middle + Vec3(0.0, 1.2 * k, 0.8 * k)), (0.22, middle + Vec3(0.9 * k, -0.6 * k, 0.0))),
            pace=HEAVY_WRECK_PACE,
            fall=fall,
        ),
    )


# Parts of the bosses of the stronghold and of the pods around them
def _spoke(index: int, count: int, start: float = 0.0) -> Vec3:
    """Return the direction of one of some arms around the forward axis, the first of which is at start degrees."""
    turn = math.radians(start) + math.tau * index / count
    return Vec3(math.cos(turn), math.sin(turn), 0.0)


def _arm(index: int, count: int, start: float = 0.0) -> Callable[[str, Vec3], bool]:
    """Choose all of an arm."""

    def chosen(_material: str, center: Vec3) -> bool:
        turn = math.degrees(math.atan2(center.y, center.x)) - start + 180.0 / count
        return _off_axis(center) > 0.9 and int(turn % 360.0 // (360.0 / count)) == index  # noqa: PLR2004

    return chosen


def _hand(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the four claws of the crusher with its wrist."""
    return lambda material, center: center.z > 0.5 and _arm(index, 4, 45.0)(material, center)  # noqa: PLR2004


def _petal_of_star(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the five big shells of the overmind."""
    return lambda material, c: material == "ceramic" and c.z > -0.5 and _arm(index, 5)(material, c)  # noqa: PLR2004


def _star(material: str, center: Vec3) -> bool:
    return material == "ceramic" and center.z > -0.5  # noqa: PLR2004


def _fin(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the five shells behind the star, with its lamp."""
    return lambda material, center: center.z < -0.5 and _arm(index, 5, 36.0)(material, center)  # noqa: PLR2004


def _rib(index: int) -> Callable[[str, Vec3], bool]:
    """Choose one of the five ribs that hold the lit core of the overmind."""
    return lambda material, center: material == "machine" and _arm(index, 5)(material, center)


def _ahead_of(depth: float, reach: float = math.inf) -> Callable[[str, Vec3], bool]:
    return lambda _material, center: center.z > depth and _off_axis(center) < reach


def _behind(depth: float) -> Callable[[str, Vec3], bool]:
    return lambda _material, center: center.z < depth


FRONT = Vec3(0.0, 0.0, 1.5)  # Where the squadron sees the explosions on large wrecks
BARREL_JOINTS = (1.9, 3.4, 5.2, 7.0, 9.0)  # Of the mass driver
CLAW_SPOTS = (Vec3(1.1, 0.65, 1.7), Vec3(-1.1, 0.65, 1.7), Vec3(0.0, -1.3, 1.7))
TOWER_JOINTS = (0.5, 14.45, 22.65, 30.65, 38.5, 50.0)  # Storeys of the laser tower, just above its decks
CUBE_CENTER = Vec3(0.0, 2.1, 0.0)  # Of the body of the leech
QUARTERS = ((1, 1), (-1, 1), (-1, -1), (1, -1))  # Signs of X and Y, counterclockwise
X, Y, Z = Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), Vec3(0.0, 0.0, 1.0)

WRECK_SEQUENCES: dict[str, tuple[WreckSequence, ...]] = {
    "infantry": tuple(
        WreckSequence(
            (
                Break(0.04, lambda _m, c: c.z > 0.7, _toward(roll, 1.0, 3.0), X, 7.0),  # noqa: PLR2004
                Break(0.09, lambda _m, c: c.y > 2, _toward(-roll, 4.0, 0.3), Z, -6.0),  # noqa: PLR2004
                Break(0.14, lambda _m, c: abs(c.x) > 0.6, _sideways(3.0, 1.6), Y, 5.0, together=False),  # noqa: PLR2004
                Break(0.2, _rest, _sideways(1.4, 1.2), Z, -4.0, together=False),
            ),
            spin=roll,
            flashes=((0.05, Vec3(0, 1.5, 0.8)), (0.16, Vec3(0, 1.8, 0))),
            fall=4.0,
        )
        for roll in (-2.5, 0.0, 2.5)
    ),
    "fighter": (
        # The four shells peel open, and the bare core tumbles on
        WreckSequence(
            (
                Break(0.08, _shells, _outward(1.7), Y, -2.4, mirrored=True, together=False),
                Break(0.50, _sides(0.3), _outward(0.9, -0.4), X, -5.0),
            ),
            Vec3(1.0, 0.3, 0.0),
            -1.8,
            ((0.05, Vec3(0.0, 0.3, 0.2)), (0.50, Vec3(0.3, 0.0, -0.5))),
        ),
        # One side is torn off, and the rest rolls away around the side that is left
        WreckSequence(
            (
                Break(0.05, _right(0.3), _toward(1.5, 0.3, -0.3), Vec3(0.0, 0.4, 1.0), -5.0),
                Break(0.60, _shells, _outward(1.2), Z, -3.0, together=False),
            ),
            Z,
            6.5,
            ((0.03, Vec3(0.4, 0.0, 0.0)), (0.60, Vec3(-0.3, 0.0, 0.0))),
        ),
        # The machinery runs wild and shoots out through the front, leaving the shells behind
        WreckSequence(
            (
                Break(
                    0.14,
                    lambda material, center: material != "ceramic" and abs(center.x) > 0.3,  # noqa: PLR2004
                    lambda center: Vec3(center.x * 1.2, center.x, 3.6),
                    Z,
                    -9.0,
                ),
                Break(0.20, _shells, _outward(0.8, -0.5), X, -1.6, together=False),
            ),
            Y,
            -0.8,
            ((0.10, Vec3(0.4, 0.0, -0.7)), (0.16, Vec3(-0.4, 0.0, -0.7))),
        ),
    ),
    "chain": (
        # The beak opens until its halves come off
        WreckSequence(
            (
                Break(0.05, _middle_shells(0.1), _apart(1.1, 0.3), X, -3.0, mirrored=True, together=False),
                Break(0.35, _sides(0.25), _outward(0.9, -0.3), Z, -6.0, together=False),
            ),
            Z,
            -1.5,
            ((0.04, Vec3(0.0, 0.0, 0.3)),),
        ),
        # A blade breaks off, and the rest screws itself through space
        WreckSequence(
            (
                Break(0.04, _right(0.4), _toward(1.6, 0.5, -0.8), Y, -8.0),
                Break(0.55, _left(0.4), _toward(-1.6, 0.0, -0.5), Y, -7.0),
            ),
            Vec3(0.15, 0.0, 1.0),
            -11.0,
            ((0.03, Vec3(0.35, 0.0, -0.3)), (0.55, Vec3(-0.35, 0.0, -0.3))),
        ),
        # The spine snaps: head and tail tumble apart
        WreckSequence(
            (
                Break(
                    0.05,
                    lambda _material, center: center.z > 0.1,  # noqa: PLR2004
                    _toward(0.25, 0.5, 1.3),
                    Vec3(1.0, 0.3, 0.0),
                    -4.5,
                ),
                Break(0.05, _rest, _toward(-0.2, -0.4, -1.0), Vec3(1.0, -0.4, 0.0), 5.5),
            ),
            flashes=((0.03, Vec3(0.0, 0.0, -0.1)),),
        ),
    ),
    "charger": (
        # The lance splits lengthwise into its two jaws
        WreckSequence(
            (
                Break(0.10, _middle_shells(0.2), _apart(1.3, 0.5), X, -2.2, mirrored=True, together=False),
                Break(0.40, _sides(0.5), _outward(1.2), Y, -3.0, mirrored=True, together=False),
            ),
            Z,
            -1.6,
            ((0.05, Vec3(0.0, 0.0, 0.6)), (0.40, Vec3(0.5, 0.0, -0.3))),
        ),
        # A blade is lost, and the engines drive the rest into a flat spin
        WreckSequence(
            (
                Break(0.05, _right(0.5), _toward(1.8, 0.4, 0.9), Z, -7.0),
                Break(0.62, _left(0.5), _toward(-1.7, 0.0, 0.0), Y, -5.0),
            ),
            Y,
            -7.0,
            ((0.03, Vec3(0.6, 0.0, -0.3)), (0.62, Vec3(-0.6, 0.0, -0.3))),
        ),
        # The three engines burst apart, and the powerless lance glides on
        WreckSequence(
            (
                Break(
                    0.08,
                    lambda material, center: material != "ceramic" and center.z < -0.9,  # noqa: PLR2004
                    _outward(1.7, -0.8),
                    Vec3(1.0, 0.5, 0.0),
                    -8.0,
                    together=False,
                ),
                Break(0.35, _sides(0.5), _outward(0.7, -1.2), Z, -3.0, together=False),
            ),
            Vec3(1.0, 0.0, 0.4),
            -0.9,
            ((0.05, Vec3(0.0, 0.0, -1.0)),),
        ),
    ),
    "spiral": (
        # The ring comes undone one segment after another
        WreckSequence(
            tuple(
                Break(
                    0.06 + 0.075 * i,
                    _ring_segment(i),
                    lambda c: Vec3(c.x * 0.8 + c.y * 1.1, c.y * 0.8 - c.x * 1.1, 0.1),
                    Vec3(0.0, 0.5, 1.0),
                    -5.0,
                )
                for i in range(8)
            ),
            Z,
            -2.4,
            tuple(
                (0.05 + 0.15 * i, Vec3(1.5 * math.cos(math.pi / 2 * i), 1.5 * math.sin(math.pi / 2 * i), 0.0))
                for i in range(4)
            ),
        ),
        # The ring breaks into halves, and the hub falls out
        WreckSequence(
            (
                Break(
                    0.06,
                    lambda _material, c: _off_axis(c) > 0.9 and c.x > 0.0,  # noqa: PLR2004
                    _toward(1.2, 0.2, 0.0),
                    Vec3(0.2, 0.0, 1.0),
                    -1.8,
                ),
                Break(
                    0.06,
                    lambda _material, c: _off_axis(c) > 0.9,  # noqa: PLR2004
                    _toward(-1.2, -0.2, 0.0),
                    Vec3(0.2, 0.0, 1.0),
                    -1.8,
                ),
                Break(0.06, _rest, _toward(0.0, 0.0, 1.2), Vec3(1.0, 0.4, 0.0), -4.0),
            ),
            flashes=((0.04, Vec3(0.0, 1.5, 0.0)), (0.10, Vec3(0.0, -1.5, 0.0))),
        ),
        # The hub bursts out of the ring, which spins on empty and then collapses
        WreckSequence(
            (
                Break(0.05, lambda _material, c: _off_axis(c) < 0.9, _outward(0.9, 2.4), X, -5.0, together=False),  # noqa: PLR2004
                Break(0.62, _rest, _outward(1.1), Y, -4.0, together=False),
            ),
            Z,
            -3.5,
            ((0.03, Vec3(0.0, 0.0, 0.0)),),
        ),
    ),
    "beacon": (
        # The rock shatters, and the gear flies off in all directions
        WreckSequence(
            (
                Break(0.05, _rocks, _from_center(1.5), Vec3(0.4, 1.0, 0.2), 3.5, together=False),
                Break(0.05, _mast, _toward(0.3, 2.2, 0.0), Vec3(1.0, 0.0, 0.4), 3.0),
                Break(0.08, _thruster, _toward(-0.2, -2.2, 0.0), Vec3(1.0, 0.0, 0.0), -4.0),
                Break(0.08, _dish, _toward(1.7, 0.6, 1.4), Y, 4.0),
                Break(0.08, _instruments, _toward(-2.0, 0.0, 0.8), Z, 4.0),
            ),
            Y,
            0.8,
            ((0.03, Vec3(0.0, 0.0, 1.2)),),
        ),
        # The rock splits down the middle, and each half keeps its gear
        WreckSequence(
            (
                Break(0.06, lambda _material, c: c.x > 0.0, _toward(2.4, 0.5, 0.3), Vec3(0.3, 0.2, 1.0), -2.2),
                Break(0.06, _rest, _toward(-2.4, -0.5, -0.2), Vec3(0.3, -0.2, 1.0), 2.2),
            ),
            flashes=((0.03, Vec3(0.0, 1.0, 0.8)), (0.12, Vec3(0.0, -1.0, 0.8))),
        ),
        # The gear is swept off first; the bare rock spins on and then cracks
        WreckSequence(
            (
                Break(0.05, _mast, _toward(0.6, 1.8, 0.6), Vec3(0.3, 0.0, 1.0), 6.0),
                Break(0.12, _dish, _toward(1.8, 0.6, 1.0), Y, 6.0),
                Break(0.19, _instruments, _toward(-1.9, 0.2, 0.6), Y, -6.0),
                Break(0.26, _thruster, _toward(-0.4, -1.9, 0.3), X, 5.0),
                Break(0.52, _rocks, _from_center(1.3), Vec3(0.2, 1.0, 0.5), -3.0, together=False),
            ),
            Vec3(0.2, 1.0, 0.0),
            4.0,
            ((0.03, Vec3(0.0, 1.3, 0.0)), (0.52, Vec3(0.0, 0.0, 0.0))),
        ),
    ),
    "generator": (
        # All eight plates fly off and bare the core
        WreckSequence(
            (Break(0.05, _shells, _from_center(1.8), Vec3(0.3, 1.0, 0.0), 4.0, together=False),),
            Vec3(1.0, 0.0, 0.5),
            2.5,
            ((0.03, Vec3(0.0, 0.0, 0.0)),),
        ),
        # The octahedron breaks into its upper and lower half around the core
        WreckSequence(
            (
                Break(0.05, lambda _material, c: c.y > 0.05, _toward(0.3, 1.4, 0.0), Vec3(1.0, 0.0, 0.3), 2.6),  # noqa: PLR2004
                Break(0.05, lambda _material, c: c.y < -0.05, _toward(-0.3, -1.4, 0.0), Vec3(1.0, 0.0, 0.3), 2.6),  # noqa: PLR2004
            ),
            Z,
            5.0,
            ((0.03, Vec3(0.0, 0.0, 0.0)),),
        ),
        # The plates come off one after another around the axis
        WreckSequence(
            tuple(Break(0.05 + 0.07 * i, _plate(i), _from_center(2.0), Vec3(0.0, 1.0, 0.4), 6.0) for i in range(8)),
            Y,
            4.0,
            ((0.03, Vec3(0.4, 0.4, 0.4)), (0.33, Vec3(0.4, -0.4, 0.4))),
        ),
    ),
    "boss": (
        # The four hulls tear away from the core one by one, and the beacons drift out of the racks
        WreckSequence(
            (
                *(
                    Break(
                        0.10 + 0.08 * i,
                        _quarter(i, least=1.05),
                        _outward(2.3, 0.3 * (-1) ** i),
                        Vec3(1.0, 1.0, 0.0),
                        1.8,
                    )
                    for i in range(4)
                ),
                Break(0.36, _rocks, _outward(1.6, 0.8), Vec3(0.3, 1.0, 0.2), 2.5, together=False),
            ),
            Z,
            0.5,
            blasts=(*((0.08 + 0.08 * i, _side(i, 1.2) + FRONT) for i in range(4)), (0.50, FRONT)),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
        ),
        # The hull breaks in two, and the front tumbles off the core
        WreckSequence(
            (
                Break(0.16, lambda _material, c: c.z > 0.05, _toward(1.9, 1.2, 1.4), Vec3(1.0, -0.5, 0.0), 2.2),  # noqa: PLR2004
                Break(0.40, _rocks, _outward(1.7), X, 3.0, together=False),
                Break(0.46, _shells, _outward(1.8, -0.3), Y, 2.5, together=False),
            ),
            Vec3(0.4, 1.0, 0.0),
            -0.55,
            blasts=(
                (0.04, Vec3(1.2, 0.6, 1.4)),
                (0.10, Vec3(-1.0, -0.8, 1.4)),
                (0.16, Vec3(0.3, 1.3, 1.4)),
                (0.40, Vec3(0.0, 0.0, 1.2)),
                (0.48, Vec3(-0.7, 0.5, 1.0)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
        ),
        # The horns are blown off, then the shells, until the bare core is left
        WreckSequence(
            (
                *(
                    Break(0.06 + 0.06 * i, _quarter(i, least=1.55), _outward(2.8, 0.3), Vec3(1.0, 0.5, 1.0), 3.0)
                    for i in range(4)
                ),
                Break(0.36, _shells, _outward(2.2, 0.2), Vec3(0.3, 1.0, 0.0), 2.8, together=False),
                Break(0.44, _rocks, _outward(1.4, 0.9), X, 3.0, together=False),
            ),
            Z,
            1.1,
            blasts=(
                *((0.06 + 0.06 * i, _side(i, 1.7) + FRONT * 0.5) for i in range(4)),
                (0.34, Vec3(0.6, 0.6, 1.4)),
                (0.42, Vec3(-0.6, -0.5, 1.4)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
        ),
    ),
    "crab": (
        # The legs come off one after another, and the body tumbles on
        WreckSequence(
            tuple(
                Break(0.04 + 0.05 * order, _leg(leg), _sideways(1.7, 0.5), Vec3(0.3, 0.4, 1.0), 6.0)
                for order, leg in enumerate((0, 4, 2, 3, 1, 5))
            ),
            Vec3(1.0, 0.3, 0.0),
            3.5,
            ((0.03, Vec3(0.4, 0.2, 0.3)), (0.17, Vec3(-0.4, 0.2, 0.0))),
        ),
        # The two shells spring open like wings and bare the body
        WreckSequence(
            (
                Break(0.05, _shells_beside(0.45, right=True), _toward(1.3, 1.5, 0.0), Z, -5.0),
                Break(0.05, _shells_beside(0.45, right=False), _toward(-1.3, 1.5, 0.0), Z, 5.0),
                Break(0.32, _legs, _sideways(1.2, -0.4), Vec3(0.0, 0.3, 1.0), 4.0, together=False),
            ),
            X,
            -1.5,
            ((0.03, Vec3(0.0, 0.4, 0.0)),),
        ),
        # It splits lengthwise, and each half spins off with its three legs
        WreckSequence(
            (
                Break(0.06, _right(0.1), _toward(1.3, 0.5, 0.3), Vec3(0.2, 1.0, 0.5), 4.5),
                Break(0.06, _left(0.1), _toward(-1.3, 0.3, -0.3), Vec3(-0.2, 1.0, 0.5), -4.5),
            ),
            Z,
            1.5,
            ((0.03, Vec3(0.0, 0.3, 0.2)), (0.14, Vec3(0.0, 0.3, -0.3))),
        ),
    ),
    "mining_robot": (
        # The claws are torn off one after another and drop their rock, and the legs give way
        WreckSequence(
            (
                *(Break(0.06 + 0.10 * i, _claw(i), _outward(4.2, 1.5), Vec3(1.0, 0.4, 0.6), 3.5) for i in range(3)),
                Break(0.32, _rocks, _toward(-0.5, 0.9, 2.6), Vec3(0.3, 1.0, 0.0), 2.0),
                *(
                    Break(0.40 + 0.04 * order, _robot_leg(leg), _sideways(3.6, 0.0), Z, 2.4 * (1 if leg < 3 else -1))  # noqa: PLR2004
                    for order, leg in enumerate((0, 4, 2, 3, 1, 5))
                ),
            ),
            Z,
            0.25,
            blasts=(
                *((0.04 + 0.10 * i, spot) for i, spot in enumerate(CLAW_SPOTS)),
                (0.40, Vec3(1.9, 0.6, 1.0)),
                (0.48, Vec3(-1.9, -0.6, 1.0)),
            ),
            pace=BOSS_WRECK_PACE,
        ),
        # The armor on its back bursts into its quarters and bares the machine, whose claws let go
        WreckSequence(
            (
                *(Break(0.08 + 0.06 * i, _back(i), _outward(3.4, 1.3), Vec3(0.6, -0.6, 0.4), 2.8) for i in range(4)),
                Break(0.42, _rocks, _toward(0.7, -0.6, 2.4), X, -2.0),
                Break(0.46, _claws, _outward(1.6, 0.8), Vec3(1.0, 0.0, 0.5), 2.0, together=False),
                Break(0.54, _robot_legs, _sideways(1.8, 0.0), Z, 1.5, together=False),
            ),
            blasts=(
                *((0.06 + 0.06 * i, Vec3(1.0 * x, 1.0 * y, 1.2)) for i, (x, y) in enumerate(QUARTERS)),
                (0.42, FRONT),
            ),
            pace=BOSS_WRECK_PACE,
        ),
        # The legs on one side snap; it comes off the ground, swings around, and breaks in the middle
        WreckSequence(
            (
                *(
                    Break(0.05 + 0.05 * i, _robot_leg(i), _toward(4.2, 1.2 - 1.2 * i, 0.6), Vec3(0.3, 0.5, 1.0), 3.0)
                    for i in range(3)
                ),
                Break(0.22, _rocks, _toward(1.6, 0.8, 2.4), Y, 2.5),
                Break(0.30, _right(0.5), _toward(3.0, 1.2, 2.0), Vec3(0.4, 1.0, 0.3), 1.8),
                Break(0.30, _rest, _toward(-2.2, -0.8, 1.6), Vec3(0.2, 1.0, -0.5), -1.5),
            ),
            Vec3(0.0, 1.0, 0.4),
            -0.5,
            blasts=(
                *((0.03 + 0.05 * i, Vec3(2.0, 1.15 - 1.15 * i, 0.8)) for i in range(3)),
                (0.28, Vec3(0.4, 0.5, 1.5)),
                (0.38, Vec3(0.2, -0.8, 1.5)),
            ),
            pace=BOSS_WRECK_PACE,
        ),
    ),
    "mass_driver": (
        # The rails snap in two places, and the plant behind them burns
        WreckSequence(
            (
                Break(0.08, _barrel(2), _toward(2.6, 2.4, 0.8), Vec3(1.0, -0.8, 0.0), 1.6),
                Break(0.26, _barrel(0, 1), _toward(-2.4, 1.6, 0.6), Vec3(0.7, 1.0, 0.0), -1.5),
                *(
                    Break(0.42 + 0.05 * row, _plant(row, right=True), _outward(2.8, 1.0), Vec3(0.4, 1.0, 0.6), 1.8)
                    for row in range(3)
                ),
                *(
                    Break(0.52 + 0.05 * row, _plant(row, right=False), _outward(2.8, 0.8), Vec3(1.0, 0.4, 0.2), 1.6)
                    for row in range(3)
                ),
            ),
            blasts=(
                (0.05, Vec3(0.0, 0.6, 5.4)),
                (0.23, Vec3(0.0, 0.4, 2.6)),
                (0.42, Vec3(2.4, 0.6, 1.4)),
                (0.52, Vec3(-2.3, -0.3, 1.2)),
            ),
            pace=BOSS_WRECK_PACE,
        ),
        # The charge goes off in the breech and throws the rails apart
        WreckSequence(
            (
                Break(0.10, _breech, _apart(3.0, 1.0), X, 3.0, mirrored=True, together=False),
                Break(0.14, _rocks, _outward(1.6, 2.5), Vec3(0.4, 1.0, 0.0), 2.5, together=False),
                Break(
                    0.16,
                    lambda m, c: _barrel(0)(m, c) and c.x > 0.1,  # noqa: PLR2004
                    _toward(3.2, 0.6, 1.0),
                    Vec3(0.2, 1.0, 0.3),
                    1.4,
                ),
                Break(
                    0.16,
                    lambda m, c: _barrel(0)(m, c) and c.x < -0.1,  # noqa: PLR2004
                    _toward(-3.2, -0.6, 1.0),
                    Vec3(0.2, 1.0, -0.3),
                    -1.4,
                ),
                Break(0.18, _barrel(0), _outward(3.0, 1.2), X, 2.5, together=False),
            ),
            flashes=((0.04, Vec3(0.0, 0.0, 2.2)),),
            blasts=(
                (0.08, Vec3(0.0, 0.0, 2.4)),
                (0.16, Vec3(0.9, 0.9, 1.6)),
                (0.22, Vec3(-0.9, -0.9, 1.6)),
                (0.42, Vec3(1.8, 0.0, 1.0)),
                (0.50, Vec3(-1.8, 0.4, 1.0)),
            ),
            pace=BOSS_WRECK_PACE,
        ),
        # Explosions run down the rails from the muzzle, and the breech bursts last
        WreckSequence(
            (
                *(
                    Break(
                        0.05 + 0.11 * i,
                        _barrel(3 - i),
                        _toward(*((2.8, 1.4, 0.8), (-2.8, 1.0, 0.6), (1.2, -2.8, 0.5), (-1.2, 2.8, 0.4))[i]),
                        Vec3(0.6, 1.0, 0.8),
                        2.2 * (-1) ** i,
                    )
                    for i in range(4)
                ),
                Break(0.52, _breech, _apart(2.6, 0.8), X, 2.4, mirrored=True, together=False),
                Break(0.56, _rocks, _outward(1.5, 1.5), Y, 2.5, together=False),
            ),
            blasts=(
                *((0.03 + 0.11 * i, Vec3(0.3 * (-1) ** i, 0.5, 7.8 - 1.8 * i)) for i in range(4)),
                (0.50, Vec3(0.0, 0.0, 1.8)),
            ),
            pace=BOSS_WRECK_PACE,
        ),
    ),
    "tank": (
        # The ammunition goes off: the cannon is thrown up, the shells burst open, and the legs splay out
        WreckSequence(
            (
                Break(0.05, _tank_cannon, _toward(0.4, 4.6, -0.6), Vec3(1.0, 0.0, 0.3), -7.0),
                Break(0.09, _shells_beside(0.42, right=True), _toward(2.0, 1.5, 0.2), Z, -5.0),
                Break(0.09, _shells_beside(0.42, right=False), _toward(-2.0, 1.5, 0.2), Z, 5.0),
                *(
                    Break(0.20, _tank_leg(i), _sideways(1.1, 0.3), Vec3(0.0, 0.3, 1.0), -3.0 if i < 2 else 3.0)  # noqa: PLR2004
                    for i in range(4)
                ),
            ),
            flashes=((0.03, Vec3(0.0, 1.0, 0.1)), (0.09, Vec3(0.0, 0.6, 0.4))),
            fall=3.0,
        ),
        # The legs snap one after another, and the body rolls over
        WreckSequence(
            (
                *(
                    Break(0.04 + 0.07 * order, _tank_leg(leg), _sideways(1.9, 1.3), Vec3(0.3, 0.4, 1.0), 6.0)
                    for order, leg in enumerate((0, 3, 1, 2))
                ),
                Break(0.18, _rest, _toward(0.5, 1.5, 0.5), Vec3(0.2, 0.0, 1.0), -5.0),
            ),
            flashes=((0.03, Vec3(0.6, 0.6, 0.6)), (0.11, Vec3(-0.6, 0.6, -0.6)), (0.18, Vec3(0.0, 0.3, 0.3))),
            fall=3.0,
        ),
        # It splits lengthwise, and each half falls outward with its shell and two legs
        WreckSequence(
            (
                Break(0.06, _right(0.1), _toward(1.7, 0.7, 0.4), Vec3(0.0, 0.3, 1.0), -2.6),
                Break(0.06, _left(0.1), _toward(-1.7, 0.7, -0.4), Vec3(0.0, 0.3, 1.0), 2.6),
                Break(0.12, _rest, _toward(0.0, 1.5, 1.0), X, 5.0),
            ),
            flashes=((0.03, Vec3(0.0, 0.8, 0.5)), (0.12, Vec3(0.0, 0.5, 0.5))),
            fall=3.0,
        ),
    ),
    "springer": (
        # The bag bursts: its cloth is torn to shreds on all sides, and the lid is flung up
        WreckSequence(
            (
                Break(0.04, _pleats(), _around_up(3.4, 1.4), Vec3(0.5, 0.8, 0.6), 6.0, together=False),
                Break(0.06, _trap_lid, _toward(0.3, 5.0, -0.4), Vec3(1.0, 0.0, 0.4), 4.0),
            ),
            flashes=((0.03, Vec3(0.0, 0.8, 0.5)),),
            fall=3.0,
        ),
        # It tears across the middle, and the gas drives the upper half off in a spin
        WreckSequence(
            (
                Break(
                    0.05,
                    lambda m, c: _pleats(0.8)(m, c) or _trap_lid(m, c),
                    _toward(1.6, 4.2, 0.5),
                    Vec3(0.4, 0.2, 1.0),
                    8.0,
                ),
                Break(0.14, _pleats(0.0, 0.8), _around_up(1.8, 0.6), Vec3(0.6, 0.3, 1.0), -4.0, together=False),
            ),
            flashes=((0.04, Vec3(0.4, 0.8, 0.5)), (0.13, Vec3(-0.4, 0.5, 0.4))),
            fall=3.0,
        ),
        # The lid pops off, and the pleats come loose one ring after another from the top
        WreckSequence(
            (
                Break(0.04, _trap_lid, _toward(-2.0, 3.0, 0.3), Vec3(0.3, 0.0, 1.0), 5.0),
                *(
                    Break(
                        0.08 + 0.07 * i,
                        _pleats(1.19 - 0.26 * i, 1.45 - 0.26 * i),
                        _toward(1.5 * (-1) ** i, 2.4 - 0.35 * i, 0.4),
                        Vec3(0.3, 0.2, 1.0),
                        -4.0 * (-1) ** i,
                    )
                    for i in range(5)
                ),
            ),
            flashes=((0.03, Vec3(0.0, 1.4, 0.3)), (0.20, Vec3(0.0, 0.7, 0.6))),
            fall=3.0,
        ),
    ),
    "laser_cannon": (
        # The petals are blown off one after another, and the bare emitter topples from its pedestal
        WreckSequence(
            (
                *(
                    Break(0.06 + 0.09 * i, _petal(i), _around_up(7.0, 3.5), Vec3(0.4, 0.5, 1.0), 2.8 * (-1) ** i)
                    for i in range(4)
                ),
                Break(0.46, _above(0.6), _toward(3.2, 3.0, 1.5), Vec3(0.3, 0.0, 1.0), -2.4),
            ),
            blasts=(
                *((0.05 + 0.09 * i, Vec3(2.4 * x, -0.4, 2.4 * z)) for i, (x, z) in enumerate(QUARTERS)),
                (0.45, Vec3(0.0, 0.8, 2.0)),
            ),
            pace=BOSS_WRECK_PACE,
            fall=12.0,
        ),
        # The emitter overloads and shoots up out of the petals, which then all fold outward
        WreckSequence(
            (
                Break(0.10, _above(0.6), _toward(-0.8, 15.0, 0.5), Vec3(1.0, 0.4, 0.2), 3.2),
                *(
                    Break(0.26, _petal(i), _around_up(4.2, 0.6), Vec3(z, 0.0, -x), 1.9)
                    for i, (x, z) in enumerate(QUARTERS)
                ),
            ),
            blasts=(
                (0.06, Vec3(0.0, 1.2, 1.8)),
                (0.14, Vec3(0.0, 2.8, 0.5)),
                (0.26, Vec3(1.6, 0.0, 2.2)),
                (0.34, Vec3(-1.6, -0.6, 2.2)),
            ),
            pace=BOSS_WRECK_PACE,
            fall=12.0,
        ),
        # Two petals burst, and the rest of the cannon breaks off its pedestal and keels over on that side
        WreckSequence(
            (
                Break(0.06, _petal(0), _around_up(7.5, 4.0), Vec3(0.5, 1.0, 0.0), 3.0),
                Break(0.12, _petal(3), _around_up(7.0, 3.0), Vec3(1.0, 0.4, 0.0), -3.0),
                Break(0.24, _above(-1.0), _toward(5.0, 2.2, 1.0), Vec3(0.2, 0.0, 1.0), -1.9),
            ),
            blasts=(
                (0.04, Vec3(2.4, -0.4, 2.2)),
                (0.11, Vec3(2.6, -1.0, -1.0)),
                (0.22, Vec3(-0.6, -1.2, 3.0)),
                (0.44, Vec3(1.6, -1.6, 2.6)),
            ),
            pace=BOSS_WRECK_PACE,
            fall=12.0,
        ),
    ),
    "tower_panel": (
        # The slab shatters, and the dark backing breaks up behind it
        WreckSequence(
            (
                Break(0.05, _shells, _outward(6.5, 4.0), Vec3(1.0, 0.6, 0.0), 3.2, together=False),
                Break(0.22, _rest, _outward(4.5, 2.0), Vec3(0.6, 1.0, 0.0), -2.6, together=False),
            ),
            blasts=((0.03, Vec3(0.0, 0.0, 1.6)), (0.22, Vec3(-1.5, -1.0, 1.6))),
            pace=PANEL_WRECK_PACE,
            fall=9.0,
        ),
        # It is torn off in one piece, slab and backing apart, and both tumble down
        WreckSequence(
            (
                Break(0.06, _shells, _toward(3.5, 3.0, 5.0), Vec3(1.0, 0.3, 0.2), 3.6),
                Break(0.12, _rest, _toward(-3.0, -1.0, 3.0), Vec3(1.0, -0.5, 0.0), 2.2),
            ),
            blasts=((0.03, Vec3(-2.8, 2.4, 1.2)), (0.10, Vec3(2.8, 2.4, 1.2))),
            pace=PANEL_WRECK_PACE,
            fall=18.0,
        ),
        # It splits down the middle, and the halves swing open like a gate
        WreckSequence(
            (
                Break(0.06, lambda _material, c: c.x > 0.0, _toward(6.5, 0.5, 2.5), Vec3(0.0, 1.0, 0.2), 2.6),
                Break(0.06, _rest, _toward(-6.5, 0.0, 2.5), Vec3(0.0, 1.0, -0.2), -2.6),
            ),
            blasts=((0.03, Vec3(0.0, 1.8, 1.4)), (0.10, Vec3(0.0, -1.8, 1.4))),
            pace=PANEL_WRECK_PACE,
            fall=9.0,
        ),
    ),
    "tower_pillar": (
        # The pillar snaps in the middle section, which bursts out through the opening
        WreckSequence(
            (
                Break(0.06, lambda _material, c: abs(c.y) < 1.15, _around_up(3.0, 0.0, 5.0), Y, 3.0, together=False),  # noqa: PLR2004
                Break(0.24, _above(1.15), _toward(0.8, 1.0, 2.5), Vec3(1.0, 0.0, 0.4), 1.8),
                Break(0.24, _below(-1.15), _toward(-0.8, -1.0, 2.5), Vec3(1.0, 0.0, -0.4), -1.8),
            ),
            blasts=((0.04, Vec3(0.0, 0.0, 2.4)), (0.24, Vec3(0.4, 1.8, 2.4))),
            pace=BOSS_WRECK_PACE,
            fall=8.0,
        ),
        # The sections are blown out one after another from the top
        WreckSequence(
            (
                Break(0.06, _above(1.15), _toward(3.0, 2.5, 5.0), Vec3(1.0, 0.3, 0.6), 2.6),
                Break(0.20, _above(-1.15), _toward(-3.2, 1.0, 5.5), Vec3(1.0, -0.3, 0.6), -2.6),
                Break(0.34, _rest, _toward(1.0, 0.0, 5.0), Vec3(1.0, 0.0, -0.6), 2.4),
            ),
            blasts=((0.05, Vec3(0.0, 1.8, 2.2)), (0.19, Vec3(0.0, 0.0, 2.2)), (0.33, Vec3(0.0, -1.8, 2.2))),
            pace=BOSS_WRECK_PACE,
            fall=8.0,
        ),
        # The cage around the light bursts, and the light stands bare until it falls over
        WreckSequence(
            (
                Break(0.06, lambda material, _c: material != "lamp", _around_up(4.0, 1.0, 1.5), Z, 3.0, together=False),
                Break(0.48, _rest, _toward(2.0, 0.0, 3.0), Vec3(0.2, 0.0, 1.0), -2.2),
            ),
            blasts=((0.04, Vec3(0.0, 1.2, 2.4)), (0.12, Vec3(0.0, -1.2, 2.4)), (0.46, Vec3(0.0, -1.8, 2.2))),
            pace=BOSS_WRECK_PACE,
            fall=8.0,
        ),
    ),
    "moon_tower": (
        # The foot is blown away, and the storeys come down on it one after another, shedding their shells
        WreckSequence(
            (
                Break(0.10, _storeys(0), _around_up(13.0, 4.0), Vec3(0.6, 0.4, 1.0), 1.4, together=False),
                *(
                    Break(
                        0.18 + 0.08 * i,
                        _storeys(i, material="ceramic"),
                        _around_up(15.0, 6.0),
                        Vec3(1.0, 0.3, 0.6),
                        1.6 * (-1) ** i,
                        together=False,
                    )
                    for i in (1, 2, 3)
                ),
                *(
                    Break(
                        0.18 + 0.05 * i,
                        _storeys(i),
                        _toward(2.5 * (-1) ** i, 0.0, 1.0),
                        Vec3(0.4, 0.0, 1.0),
                        0.45 * (-1) ** (i + 1),
                    )
                    for i in (1, 2, 3, 4)
                ),
            ),
            blasts=(
                (0.02, Vec3(-3.0, 5.0, 7.0)),
                (0.06, Vec3(5.5, 9.0, 8.0)),
                (0.10, Vec3(-6.5, 11.0, 8.0)),
                (0.12, Vec3(0.5, 3.0, 8.0)),
                *((0.22 + 0.07 * i, Vec3(6.0 * (-1) ** i, 18.0 + 5.0 * i, 9.0)) for i in range(5)),
                (0.58, Vec3(-4.0, 8.0, 9.0)),
                (0.64, Vec3(5.0, 5.0, 9.0)),
            ),
            pace=TOWER_WRECK_PACE,
            fall=140.0,
        ),
        # It snaps halfway up: the upper half topples to the side, and what still stands bursts open
        WreckSequence(
            (
                Break(0.18, _storeys(2, 4), _toward(12.0, 2.0, 4.0), Vec3(0.25, 0.0, 1.0), -1.35),
                Break(
                    0.50,
                    _storeys(0, 1, material="ceramic"),
                    _around_up(14.0, 7.0),
                    Vec3(1.0, 0.3, 0.6),
                    1.5,
                    together=False,
                ),
                Break(0.62, _storeys(1), _toward(-5.0, 0.0, 1.0), Vec3(0.2, 0.0, 1.0), 0.8),
            ),
            blasts=(
                (0.02, Vec3(6.5, 22.0, 9.0)),
                (0.06, Vec3(-5.0, 23.5, 9.0)),
                (0.11, Vec3(1.0, 21.5, 9.0)),
                (0.17, Vec3(7.5, 24.5, 9.0)),
                (0.30, Vec3(-6.0, 20.0, 9.0)),
                (0.42, Vec3(13.0, 24.0, 10.0)),
                (0.48, Vec3(-7.0, 12.0, 9.0)),
                (0.52, Vec3(6.5, 16.0, 9.0)),
                (0.60, Vec3(0.0, 7.0, 8.0)),
            ),
            pace=TOWER_WRECK_PACE,
            fall=50.0,
        ),
        # Explosions climb the tower and strip it of its shells; the bare frame stands on before it gives way
        WreckSequence(
            (
                *(
                    Break(
                        0.05 + 0.09 * i,
                        _storeys(i, material="ceramic"),
                        _around_up(26.0, 14.0),
                        Vec3(1.0, 0.3, 0.6),
                        1.8 * (-1) ** i,
                        together=False,
                    )
                    for i in range(5)
                ),
                Break(0.54, _storeys(4), _toward(-9.0, 4.0, 2.0), Vec3(0.2, 0.0, 1.0), 1.5),
                Break(0.60, _storeys(2, 3), _around_up(8.0), Vec3(0.5, 0.3, 1.0), 1.0, together=False),
                Break(0.66, _storeys(0, 1), _around_up(6.0), Vec3(0.5, 0.3, 1.0), -1.0, together=False),
            ),
            blasts=(
                *(
                    (0.02 + 0.045 * i, Vec3((7.0 if i % 2 else -7.0) + (i % 3) - 1.0, 4.0 + 4.2 * i, 9.0))
                    for i in range(10)
                ),
                (0.54, Vec3(3.0, 39.0, 9.0)),
                (0.60, Vec3(-4.0, 28.0, 8.0)),
                (0.66, Vec3(4.0, 15.0, 8.0)),
            ),
            pace=TOWER_WRECK_PACE,
            fall=55.0,
        ),
    ),
    "turret": (
        # The ammunition goes off: the barrel shoots up, the shells open like petals, and the mount stays behind bare
        WreckSequence(
            (
                Break(0.05, _above(0.6), _toward(0.5, 4.8, 0.3), Vec3(1.0, 0.2, 0.4), -6.0),
                *(
                    Break(0.10, _corner_shell(i), _around_up(1.7, 0.9), Vec3(z, 0.0, -x), 2.6)
                    for i, (x, z) in enumerate(QUARTERS)
                ),
            ),
            flashes=((0.03, Vec3(0.0, 0.9, 0.0)), (0.10, Vec3(0.0, 0.5, 0.6))),
        ),
        # It is torn off its mount in one piece and tumbles away, short of the shell where it was hit
        WreckSequence(
            (
                Break(0.05, _corner_shell(0), _around_up(3.0, 1.6), Vec3(0.5, 1.0, 0.0), 6.0),
                Break(0.12, lambda _material, c: c.y > 0.33, _toward(-1.7, 2.3, 0.6), Vec3(0.3, 0.2, 1.0), 4.2),  # noqa: PLR2004
            ),
            flashes=((0.03, Vec3(0.5, 0.5, 0.5)), (0.12, Vec3(-0.2, 0.2, 0.5))),
        ),
        # It splits down the middle, and the halves fall over to the sides while the barrel drops between them
        WreckSequence(
            (
                Break(0.06, _right(0.1), _toward(1.9, 0.9, 0.0), Z, -2.8),
                Break(0.06, _left(0.1), _toward(-1.9, 0.9, 0.0), Z, 2.8),
                Break(0.24, _above(0.6), _toward(0.2, 0.7, 1.6), X, 3.4),
                Break(0.40, _rest, _toward(0.0, 1.0, -0.7), Vec3(1.0, 0.0, 0.5), -2.0),
            ),
            flashes=((0.03, Vec3(0.0, 0.8, 0.4)), (0.24, Vec3(0.0, 0.9, 0.3))),
        ),
    ),
    "small_turret": (
        # The three shells are blown off all around, and the bare emitter stays behind until it snaps
        WreckSequence(
            (
                Break(0.05, _shells, _around_up(2.3, 0.9), Vec3(0.4, 1.0, 0.0), 5.0, together=False),
                Break(0.36, _above(0.5), _toward(0.7, 0.8, 0.3), Vec3(0.3, 0.0, 1.0), -3.4),
            ),
            flashes=((0.03, Vec3(0.0, 0.4, 0.5)), (0.36, Vec3(0.0, 0.5, 0.0))),
        ),
        # The emitter shoots up like a cork, and the shells fold down where they stand
        WreckSequence(
            (
                Break(0.05, _above(0.5), _toward(-0.3, 4.2, 0.2), Vec3(1.0, 0.0, 0.4), 7.0),
                *(
                    Break(0.12, _side_shell(i), _around_up(0.7, 0.1), Vec3(z, 0.0, -x), 1.7)
                    for i, (x, z) in enumerate(((0.87, 0.5), (-0.87, 0.5), (0.0, -1.0)))
                ),
            ),
            flashes=((0.03, Vec3(0.0, 0.7, 0.0)), (0.12, Vec3(0.0, 0.5, 0.2))),
        ),
        # It comes off the wall in one piece and tumbles away
        WreckSequence(
            (
                Break(0.05, _side_shell(1), _around_up(2.6, 1.2), Vec3(0.2, 1.0, 0.0), -5.0),
                Break(0.10, _rest, _toward(1.5, 2.0, 0.4), Vec3(0.2, 0.3, 1.0), -4.4),
            ),
            flashes=((0.03, Vec3(-0.4, 0.4, 0.3)), (0.10, Vec3(0.2, 0.1, 0.4))),
        ),
    ),
    "heavy_turret": (
        # The guns are thrown out one after another, and then the slopes fall open
        WreckSequence(
            (
                *(
                    Break(
                        0.05 + 0.10 * i,
                        _gun(gun),
                        _toward(2.4 * (gun - 1), 5.0 - i, 0.8),
                        Vec3(1.0, 0.0, 0.6),
                        4.0 * (-1) ** i,
                    )
                    for i, gun in enumerate((2, 0, 1))
                ),
                Break(0.36, _right(0.1), _toward(2.4, 0.9, 0.0), Z, -1.9),
                Break(0.36, _left(0.1), _toward(-2.4, 0.9, 0.0), Z, 1.9),
            ),
            flashes=tuple((0.04 + 0.10 * i, Vec3(0.54 * (gun - 1), 1.7, 0.3)) for i, gun in enumerate((2, 0, 1))),
            blasts=((0.34, Vec3(0.0, 1.0, 0.8)),),
            pace=HEAVY_WRECK_PACE,
        ),
        # The magazine bursts: it splits in two, and the middle gun shoots up between the halves
        WreckSequence(
            (
                Break(0.05, _gun(1), _toward(0.2, 6.5, 0.0), Vec3(1.0, 0.0, 0.3), 3.6),
                Break(0.10, _right(0.1), _toward(3.0, 1.5, 0.5), Vec3(0.0, 0.4, 1.0), -2.4),
                Break(0.10, _left(0.1), _toward(-3.0, 1.5, -0.5), Vec3(0.0, 0.4, 1.0), 2.4),
                Break(0.46, _above(0.8), _toward(0.6, 1.6, 0.8), X, 2.2),
            ),
            flashes=((0.03, Vec3(0.0, 1.5, 0.6)),),
            blasts=((0.10, Vec3(0.0, 1.2, 0.8)), (0.44, Vec3(0.3, 0.8, 0.8))),
            pace=HEAVY_WRECK_PACE,
        ),
        # One slope is blown away, and everything above the mount keels over on the other side
        WreckSequence(
            (
                Break(0.05, _shells_beside(0.9, right=True), _toward(3.8, 1.9, 0.6), Vec3(0.3, 0.4, 1.0), -4.0),
                Break(0.16, _above(0.8), _toward(-2.5, 1.5, 0.3), Vec3(0.1, 0.0, 1.0), 1.9),
                Break(0.40, _shells, _toward(-1.6, 2.2, 0.8), Vec3(0.4, 0.0, 1.0), 2.4),
            ),
            flashes=((0.03, Vec3(1.2, 0.8, 0.5)), (0.40, Vec3(-0.9, 0.7, 0.5))),
            blasts=((0.14, Vec3(0.8, 0.9, 0.8)),),
            pace=HEAVY_WRECK_PACE,
        ),
    ),
    "hatch_drone": (
        # Both wings snap off, and the bare dart rolls on
        WreckSequence(
            (
                Break(0.06, _right(0.4), _toward(1.9, 0.3, -0.5), Vec3(0.2, 0.5, 1.0), -6.0),
                Break(0.12, _left(0.4), _toward(-1.9, 0.3, -0.5), Vec3(0.2, 0.5, 1.0), 6.0),
            ),
            Z,
            4.5,
            ((0.04, Vec3(0.35, 0.1, -0.2)), (0.12, Vec3(-0.35, 0.1, -0.2))),
        ),
        # It splits along its nose into halves that keep their wings, and the spine drops out
        WreckSequence(
            (
                Break(0.06, _right(0.05), _toward(1.3, 0.5, 0.4), Vec3(0.2, 0.6, 1.0), -3.2),
                Break(0.06, _left(0.05), _toward(-1.3, 0.5, 0.4), Vec3(0.2, -0.6, 1.0), 3.2),
                Break(0.18, _rest, _toward(0.0, -0.6, -0.9), X, 5.0),
            ),
            flashes=((0.03, Vec3(0.0, 0.4, 0.2)), (0.18, Vec3(0.0, 0.2, -0.4))),
        ),
        # The engine blows up, and the rest cartwheels on with one wing
        WreckSequence(
            (
                Break(0.04, _engine, _toward(0.2, 0.4, -2.6), Vec3(1.0, 0.4, 0.0), 7.0),
                Break(0.10, _left(0.4), _toward(-1.7, 0.9, -1.2), Vec3(0.5, 1.0, 0.0), 6.5),
                Break(0.44, lambda material, c: material == "ceramic" and c.x < 0.0, _toward(-0.9, 0.7, 0.3), Y, 3.0),
            ),
            Vec3(0.4, 1.0, 0.2),
            -4.6,
            ((0.03, Vec3(0.0, 0.2, -0.7)), (0.10, Vec3(-0.35, 0.1, -0.3))),
        ),
    ),
    "repair_bot": (
        # The arms are torn off along with the head, the hoops slip off, and the body lets go of the pillar
        WreckSequence(
            (
                Break(0.05, _bot_arm(right=True), _toward(1.8, 0.8, 0.8), Vec3(0.3, 1.0, 0.4), -4.5),
                Break(0.12, _bot_arm(right=False), _toward(-1.8, 1.0, 0.7), Vec3(0.3, 1.0, -0.4), 4.5),
                Break(0.20, lambda _material, c: c.z > 0.5, _toward(0.2, 1.8, 1.6), Vec3(1.0, 0.3, 0.0), -5.0),  # noqa: PLR2004
                Break(0.24, _bot_hoops, _hoop_drift, Vec3(1.0, 0.0, 0.5), 3.5, together=False),
                Break(0.26, _rest, _toward(0.0, 0.7, -0.9), Vec3(1.0, 0.0, 0.3), -2.2),
            ),
            flashes=((0.03, Vec3(0.7, 0.7, 0.4)), (0.11, Vec3(-0.7, 0.7, 0.4)), (0.20, Vec3(0.0, 1.0, 0.6))),
        ),
        # The body breaks in the middle, and its halves drift apart along the pillar
        WreckSequence(
            (
                Break(0.06, lambda _material, c: c.z > -0.2, _toward(0.2, 0.9, 1.7), Vec3(1.0, 0.2, 0.0), 2.4),  # noqa: PLR2004
                Break(0.06, _rest, _toward(-0.2, 0.9, -1.7), Vec3(1.0, -0.2, 0.0), -2.4),
            ),
            flashes=((0.03, Vec3(0.0, 1.1, -0.2)), (0.12, Vec3(0.3, 0.9, -0.3))),
        ),
        # The legs snap, and it tumbles off the pillar with its arms flailing
        WreckSequence(
            (
                Break(0.04, _bot_legs(right=True), _toward(1.7, 0.6, -0.4), Vec3(0.2, 0.3, 1.0), -5.0),
                Break(0.10, _bot_legs(right=False), _toward(-1.7, 0.6, 0.4), Vec3(0.2, 0.3, 1.0), 5.0),
                Break(0.14, _rest, _toward(0.7, 2.3, -0.4), Vec3(0.3, 0.4, 1.0), 4.0),
            ),
            flashes=((0.03, Vec3(0.6, 0.3, 0.2)), (0.10, Vec3(-0.6, 0.3, 0.2))),
        ),
    ),
    "leech": (
        # The shells of the cube burst off corner by corner; the bare core stands on its legs until they give way
        WreckSequence(
            (
                *(
                    Break(0.05 + 0.055 * i, _cube_corner(corner), _from_cube(5.5), Vec3(0.7, 1.0, 0.4), 3.0 * (-1) ** i)
                    for i, corner in enumerate((7, 2, 5, 0, 6, 3, 4, 1))
                ),
                *(
                    Break(0.58 + 0.02 * i, _leech_leg(i), _sideways(2.6, 0.8), Z, -1.6 if i < 3 else 1.6)  # noqa: PLR2004
                    for i in range(6)
                ),
                Break(0.62, _rest, _toward(0.0, 1.6, 0.0), Vec3(0.4, 0.2, 1.0), 0.9),
            ),
            blasts=(
                *(
                    (0.04 + 0.055 * i, Vec3(1.5 * x, 2.1 + 1.5 * y, 1.5 * z))
                    for i, (x, y, z) in enumerate(((1, 1, 1), (-1, 1, -1), (1, -1, 1), (-1, 1, 1), (1, 1, -1)))
                ),
                (0.58, Vec3(2.6, 1.6, 0.6)),
                (0.64, Vec3(-2.6, 1.6, 0.6)),
            ),
            pace=BOSS_WRECK_PACE,
        ),
        # The legs on one side snap one by one, and it is thrown off the hull over the legs that are left
        WreckSequence(
            (
                *(
                    Break(0.05 + 0.07 * i, _leech_leg(i), _toward(4.4, 1.6, 1.6 - 1.6 * i), Vec3(0.3, 0.6, 1.0), -3.4)
                    for i in range(3)
                ),
                Break(0.28, _rest, _toward(-3.6, 6.5, 0.6), Vec3(0.2, 0.15, 1.0), 2.5),
            ),
            blasts=(
                *((0.04 + 0.07 * i, Vec3(2.9, 1.7, 1.6 - 1.6 * i)) for i in range(3)),
                (0.27, Vec3(0.9, 0.2, 1.2)),
                (0.44, Vec3(0.3, 3.6, 1.6)),
                (0.60, Vec3(-1.0, 4.6, 1.2)),
            ),
            pace=BOSS_WRECK_PACE,
        ),
        # The cannon blows out of the top, and the cube breaks in two, each half with its three legs
        WreckSequence(
            (
                Break(0.06, _above(3.5), _toward(0.6, 9.0, 0.8), Vec3(1.0, 0.0, 0.5), 3.6),
                Break(0.18, _right(0.1), _toward(4.6, 1.5, 0.7), Vec3(0.1, 0.3, 1.0), -1.7),
                Break(0.18, _left(0.1), _toward(-4.6, 1.5, -0.7), Vec3(0.1, 0.3, 1.0), 1.7),
                Break(0.20, _rest, _from_cube(2.4), Vec3(1.0, 0.5, 0.0), 2.0, together=False),
            ),
            blasts=(
                (0.04, Vec3(0.0, 4.2, 0.6)),
                (0.17, Vec3(0.0, 2.6, 1.8)),
                (0.24, Vec3(0.2, 1.0, -1.6)),
                (0.42, Vec3(2.8, 2.6, 0.8)),
                (0.50, Vec3(-2.8, 2.6, 0.8)),
            ),
            pace=BOSS_WRECK_PACE,
        ),
    ),
    "bomber": (
        # The bombs go off in their rack: the wings fold up and away, and the hull drops between them
        WreckSequence(
            (
                *(Break(0.05, _bomb(i), _toward(1.2 - 1.2 * i, -2.6, 2.4 * i - 2.4), X, 4.0) for i in range(3)),
                Break(0.12, _right(0.7), _toward(3.4, 3.2, 0.4), Vec3(0.2, 0.2, 1.0), 2.2),
                Break(0.12, _left(0.7), _toward(-3.4, 3.2, 0.4), Vec3(0.2, -0.2, 1.0), -2.2),
                Break(0.16, _rest, _toward(0.0, 0.4, 1.2), Vec3(1.0, 0.0, 0.2), 1.4),
            ),
            blasts=((0.03, Vec3(0.0, -0.8, 0.0)), (0.12, Vec3(1.2, -0.3, -0.6)), (0.18, Vec3(-1.2, -0.3, -0.6))),
            pace=HEAVY_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=8.0,
        ),
        # One wing snaps off, and the rest rolls over and goes down on that side
        WreckSequence(
            (
                Break(0.05, _right(0.7), _toward(3.6, 2.4, -2.6), Vec3(0.3, 1.0, 0.6), 4.2),
                Break(0.10, _rest, _toward(-1.4, 0.8, 0.8), Vec3(0.15, 0.1, 1.0), -2.9),
            ),
            blasts=((0.03, Vec3(1.1, -0.2, -0.8)), (0.34, Vec3(-1.4, -0.4, -1.0)), (0.55, Vec3(0.0, -0.6, 0.0))),
            pace=HEAVY_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=10.0,
        ),
        # The shells are stripped off above and below, and the dark skeleton dives nose first
        WreckSequence(
            (
                Break(0.05, _shells, _apart(3.6, -1.4), Vec3(1.0, 0.0, 0.5), 3.2, mirrored=True, together=False),
                Break(0.18, _rest, _toward(0.0, 0.0, 2.4), X, 1.5),
            ),
            blasts=((0.03, Vec3(-1.8, -0.3, -0.6)), (0.08, Vec3(1.8, -0.3, -0.6)), (0.42, Vec3(0.0, -0.8, -1.2))),
            pace=HEAVY_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=12.0,
        ),
    ),
    "howitzer": _mortar_sequences(0.0, 1.0, 9.0),
    "siege_mortar": _mortar_sequences(-1.1, 1.45, 12.0),
    # The lift sinks back into the deck
    "siege_reserve": tuple(
        replace(
            sequence,
            breaks=(Break(0.20, _below(-2.6), _toward(0.0, -9.0, 0.0), Y, 0.0), *sequence.breaks),
        )
        for sequence in _mortar_sequences(-1.1, 1.45, 12.0)
    ),
    "siege_core": (
        # The cage is torn off rib by rib, and the bare bulb goes dark and drops
        WreckSequence(
            (
                *(
                    Break(0.05 + 0.08 * i, _core_rib(i), _around_up(7.5, 4.0), Vec3(0.5, 1.0, 0.3), 3.4)
                    for i in range(4)
                ),
                Break(0.44, _above(2.6), _toward(0.8, 6.0, 1.0), Vec3(1.0, 0.0, 0.4), 3.0),
                Break(0.52, _rest, _toward(0.0, 0.5, 0.0), Vec3(1.0, 0.0, 0.3), 0.6),
            ),
            blasts=(
                *((0.04 + 0.08 * i, _side_up(i, 3.4)) for i in range(4)),
                (0.42, Vec3(0.0, 2.4, 2.4)),
                (0.52, Vec3(0.6, -1.2, 3.0)),
            ),
            pace=BOSS_WRECK_PACE,
            fall=18.0,
        ),
        # The bulb bursts at the waist: its upper half shoots up with the cap, and the ribs fall outward
        WreckSequence(
            (
                Break(0.10, _above(0.5), _toward(1.0, 15.0, 1.5), Vec3(1.0, 0.2, 0.4), 2.6),
                *(
                    Break(0.16, _core_rib(i), _around_up(4.0, 0.5), Vec3(z, 0.0, -x), 1.8)
                    for i, (x, z) in enumerate(((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)))
                ),
                Break(0.30, _above(-0.5), _toward(-2.4, 5.0, 2.0), Vec3(1.0, 0.0, 0.8), -2.8),
                Break(0.36, _rest, _toward(0.0, -9.0, 0.0), Vec3(1.0, 0.0, 0.3), 0.5),  # Along with the tower under it
            ),
            blasts=(
                (0.05, Vec3(0.0, 0.0, 3.6)),
                (0.10, Vec3(-1.4, 1.2, 3.0)),
                (0.20, Vec3(1.8, -0.6, 3.0)),
                (0.36, Vec3(0.4, 3.0, 1.5)),
                (0.50, Vec3(0.0, -1.6, 3.0)),
            ),
            pace=BOSS_WRECK_PACE,
            fall=16.0,
        ),
        # It breaks off its foot in one piece and rolls forward off the tower
        WreckSequence(
            (
                Break(0.18, _above(-2.9), _toward(1.6, 5.0, 7.5), Vec3(1.0, 0.0, -0.2), 2.2),
                Break(0.36, _rest, _toward(0.0, -9.0, 0.0), Vec3(1.0, 0.0, 0.3), 0.5),  # Along with the tower under it
            ),
            blasts=(
                (0.04, Vec3(1.8, -2.6, 2.2)),
                (0.10, Vec3(-1.8, -2.6, 2.2)),
                (0.18, Vec3(0.0, -2.8, 2.8)),
                (0.38, Vec3(1.2, 1.6, 5.6)),
                (0.56, Vec3(1.0, -0.6, 7.0)),
            ),
            pace=BOSS_WRECK_PACE,
            fall=22.0,
        ),
    ),
    "siege_fortress": (
        # The floor falls into the shaft sector by sector around the tower, which goes down last
        WreckSequence(
            (
                *(
                    Break(
                        0.10 + 0.035 * i,
                        _fortress_sector(3 + i),
                        _around_up(-3.0),
                        _on_fortress(90 + 30 * i, 1.0, 0.0).cross(Y),
                        0.5,
                    )
                    for i in range(12)
                ),
                Break(0.54, _fortress_tower, _toward(0.0, 0.0, 2.0), Vec3(1.0, 0.0, 0.3), 0.35),
            ),
            blasts=(
                *((0.08 + 0.035 * i, _on_fortress(90 + 30 * i, 27.0)) for i in range(12)),
                (0.52, Vec3(0.0, 12.0, 9.0)),
            ),
            pace=TOWER_WRECK_PACE,
            fall=150.0,
        ),
        # The tower sinks through the floor and drags the sectors down after it, opposite ones together
        WreckSequence(
            (
                Break(0.08, _fortress_tower, _toward(0.0, 0.0, 0.0), Vec3(0.3, 0.0, 1.0), 0.12),
                *(Break(0.26 + 0.05 * (i % 6), _fortress_sector(i), _around_up(-9.0), Y, 0.1) for i in range(12)),
            ),
            blasts=(
                *((0.05 + 0.03 * i, _on_fortress(45 + 90 * i, 13.0)) for i in range(4)),
                *((0.24 + 0.05 * i, _on_fortress(30 * i, 24.0)) for i in range(6)),
                *((0.26 + 0.05 * i, _on_fortress(180 + 30 * i, 24.0)) for i in range(6)),
            ),
            pace=TOWER_WRECK_PACE,
            fall=150.0,
        ),
        # The slopes are blown outward all at once, and the deck breaks in two and drops
        WreckSequence(
            (
                Break(0.10, _fortress_slopes, _around_up(16.0, 26.0), Vec3(0.6, 0.3, 1.0), 0.9, together=False),
                Break(0.24, _fortress_tower, _toward(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.2), 0.3),
                Break(0.30, _fortress_sector(4, 6), _toward(-7.0, 0.0, 0.0), Vec3(0.1, 0.0, 1.0), -0.55),
                Break(0.30, _rest, _toward(7.0, 0.0, 0.0), Vec3(0.1, 0.0, 1.0), 0.55),
            ),
            blasts=(
                *((0.06 + 0.012 * i, _on_fortress(15 + 150 * i, 39.0, 6.5)) for i in range(12)),
                *((0.26 + 0.03 * i, _on_fortress(90, 30.0 - 7.0 * i)) for i in range(4)),
            ),
            pace=TOWER_WRECK_PACE,
            fall=130.0,
        ),
    ),
    "boss_pod": (
        # Both shells burst off, and the bare gun tumbles down
        WreckSequence(
            (
                Break(0.05, _right(0.3), _toward(2.8, 0.8, 0.4), Vec3(0.3, 1.0, 0.2), 4.5),
                Break(0.10, _left(0.3), _toward(-2.8, 1.0, 0.2), Vec3(0.3, 1.0, -0.2), -4.5),
                Break(0.16, _rest, _toward(0.0, 0.6, 0.4), Vec3(1.0, 0.0, 0.2), 4.0),
            ),
            flashes=((0.03, Vec3(0.4, 0.3, 0.8)), (0.10, Vec3(-0.4, 0.3, 0.8))),
            fall=5.0,
        ),
        # The gun blows up: the barrel is shot out of the shells, which drop as one
        WreckSequence(
            (
                Break(0.05, _ahead_of(0.6), _toward(0.5, 2.8, 2.8), Vec3(1.0, 0.4, 0.0), 6.0),
                Break(0.12, _rest, _toward(-0.4, 0.2, -1.2), Vec3(1.0, 0.0, 0.3), -2.6),
            ),
            flashes=((0.03, Vec3(0.0, 0.1, 1.4)), (0.12, Vec3(0.0, 0.2, 0.8))),
            fall=5.0,
        ),
        # One shell is torn off, and the rest cartwheels away to the other side
        WreckSequence(
            (
                Break(0.05, _right(0.3), _toward(2.4, 1.6, 0.6), Vec3(0.2, 0.4, 1.0), -5.0),
                Break(0.10, _rest, _toward(-2.2, 1.4, 0.0), Vec3(0.0, 0.2, 1.0), 5.5),
            ),
            flashes=((0.03, Vec3(0.5, 0.2, 0.8)), (0.10, Vec3(0.2, 0.0, 0.9))),
            fall=5.0,
        ),
    ),
    "warden": (
        # The three shields are blown off one after another, and the bare eye goes dark and drops
        WreckSequence(
            (
                *(
                    Break(0.06 + 0.13 * i, _arm(i, 3), _outward(6.0, 1.6), Vec3(0.6, 1.0, 0.4), 2.8 * (-1) ** i)
                    for i in range(3)
                ),
                Break(0.50, _rest, _toward(0.0, 0.6, 0.8), Vec3(1.0, 0.0, 0.3), 1.8),
            ),
            blasts=(
                *((0.05 + 0.13 * i, _spoke(i, 3) * 2.4 + Vec3(0.0, 0.0, 1.4)) for i in range(3)),
                (0.48, Vec3(0.0, 0.0, 2.2)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=12.0,
        ),
        # It breaks at the waist: the face with its shields falls forward, and the drive is thrown back
        WreckSequence(
            (
                Break(0.14, _behind(-0.7), _toward(1.4, 3.6, -5.0), Vec3(1.0, 0.3, 0.0), -3.0),
                Break(0.14, _rest, _toward(0.0, 1.0, 1.6), Vec3(1.0, 0.0, 0.1), 1.9),
            ),
            blasts=(
                (0.04, Vec3(1.6, 1.4, 0.8)),
                (0.09, Vec3(-1.7, 0.4, 0.8)),
                (0.14, Vec3(0.3, -1.6, 0.8)),
                (0.34, Vec3(0.8, 2.4, -1.4)),
                (0.50, Vec3(-0.6, 0.4, 2.0)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=12.0,
        ),
        # Two shields go at once, and the last one drags the eye around and down
        WreckSequence(
            (
                Break(0.08, _arm(1, 3), _outward(5.4, 1.0), Vec3(0.4, 0.6, 1.0), 3.6),
                Break(0.12, _arm(2, 3), _outward(5.4, 1.0), Vec3(0.4, -0.6, 1.0), -3.6),
                Break(0.20, _rest, _toward(2.6, 1.6, 0.6), Vec3(0.1, 0.1, 1.0), -4.2),
            ),
            blasts=(
                (0.06, _spoke(1, 3) * 2.4 + Vec3(0.0, 0.0, 1.4)),
                (0.11, _spoke(2, 3) * 2.4 + Vec3(0.0, 0.0, 1.4)),
                (0.20, Vec3(-0.4, 0.0, 2.2)),
                (0.46, Vec3(1.8, 0.4, 1.8)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=12.0,
        ),
    ),
    "crusher": (
        # The claws snap at the wrists one after another; the stumps fall away from the eye last
        WreckSequence(
            (
                *(
                    Break(0.05 + 0.09 * i, _hand(i), _outward(5.0, 4.0), Vec3(1.0, 0.5, 0.4), 3.6 * (-1) ** i)
                    for i in range(4)
                ),
                *(Break(0.50, _arm(i, 4, 45.0), _outward(3.0, -1.0), Z, 1.2) for i in range(4)),
                Break(0.54, _rest, _toward(0.0, 0.4, 0.6), Vec3(1.0, 0.0, 0.2), 1.4),
            ),
            blasts=(
                *((0.04 + 0.09 * i, _spoke(i, 4, 45.0) * 2.8 + Vec3(0.0, 0.0, 1.6)) for i in range(4)),
                (0.48, Vec3(0.0, 0.0, 2.0)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=12.0,
        ),
        # The core bursts: all four arms swing open like a hand, and the eye is shot out between them
        WreckSequence(
            (
                Break(0.08, _ahead_of(0.1, 0.9), _toward(0.4, 3.2, 7.0), Vec3(1.0, 0.3, 0.0), 3.4),
                *(
                    Break(
                        0.14,
                        _arm(i, 4, 45.0),
                        _outward(3.4, 0.6),
                        Vec3(-_spoke(i, 4, 45.0).y, _spoke(i, 4, 45.0).x, 0.0),
                        1.7,
                    )
                    for i in range(4)
                ),
                Break(0.40, _rest, _toward(0.0, 0.8, -2.0), Vec3(1.0, 0.0, 0.4), -2.0),
            ),
            blasts=(
                (0.04, Vec3(0.0, 0.0, 2.0)),
                (0.12, Vec3(1.4, 1.2, 1.4)),
                (0.16, Vec3(-1.4, -1.2, 1.4)),
                (0.34, Vec3(0.0, 0.4, 0.6)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=12.0,
        ),
        # The arms on one side are torn off together, and the rest rolls over with the other two
        WreckSequence(
            (
                Break(0.10, _right(0.9), _toward(5.4, 1.8, 1.2), Vec3(0.2, 0.7, 1.0), -2.2),
                Break(0.20, _rest, _toward(-2.4, 2.0, 0.6), Vec3(0.1, 0.4, 1.0), 2.8),
            ),
            blasts=(
                (0.04, Vec3(1.8, 1.4, 1.6)),
                (0.09, Vec3(1.8, -1.4, 1.6)),
                (0.19, Vec3(0.6, 0.0, 2.0)),
                (0.40, Vec3(-1.6, 0.8, 1.8)),
                (0.54, Vec3(-2.6, -0.4, 1.8)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=12.0,
        ),
    ),
    "overmind": (
        # The star sheds its shells in turn, then the ring behind goes, and the bare core falls into the dark
        WreckSequence(
            (
                *(
                    Break(0.05 + 0.08 * i, _petal_of_star(i), _outward(6.0, 1.8), Vec3(0.5, 1.0, 0.5), 3.0 * (-1) ** i)
                    for i in range(5)
                ),
                *(Break(0.46, _fin(i), _outward(5.5, -1.0), Vec3(1.0, 0.4, 0.3), 2.6) for i in range(5)),
                Break(0.56, _rest, _toward(0.0, 0.4, 0.4), Vec3(1.0, 0.0, 0.2), 1.2),
            ),
            blasts=(
                *((0.04 + 0.08 * i, _spoke(i, 5) * 2.6 + Vec3(0.0, 0.0, 1.4)) for i in range(5)),
                (0.46, Vec3(1.6, 1.0, 1.0)),
                (0.50, Vec3(-1.6, -0.8, 1.0)),
                (0.56, Vec3(0.0, 0.0, 2.4)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=14.0,
        ),
        # The lit core bursts out through its ribs, and the empty star turns away like a wheel
        WreckSequence(
            (
                Break(0.12, _ahead_of(0.7, 0.9), _toward(0.6, 2.6, 7.0), Vec3(1.0, 0.4, 0.0), 2.8),
                *(
                    Break(0.14, _rib(i), _outward(5.0, 3.0), Vec3(-_spoke(i, 5).y, _spoke(i, 5).x, 0.0), 4.0)
                    for i in range(5)
                ),
                Break(0.28, _star, _toward(0.0, 1.6, 1.0), Vec3(0.35, 0.25, 1.0), 3.4),
                Break(0.38, _rest, _toward(0.0, 0.6, -4.0), Vec3(1.0, 0.0, 0.4), -1.6),
            ),
            blasts=(
                (0.04, Vec3(0.8, 0.8, 2.2)),
                (0.08, Vec3(-0.9, -0.3, 2.2)),
                (0.12, Vec3(0.0, 0.0, 2.6)),
                (0.28, Vec3(1.8, -1.6, 0.8)),
                (0.34, Vec3(-2.0, 1.4, 0.8)),
                (0.52, Vec3(0.0, 0.4, 0.4)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=14.0,
        ),
        # It is split from top to bottom, and the core drops out between the halves
        WreckSequence(
            (
                Break(0.16, _right(0.3), _toward(4.8, 1.8, 0.8), Vec3(0.1, 0.5, 1.0), -1.6),
                Break(0.16, _left(0.3), _toward(-4.8, 1.8, 0.8), Vec3(0.1, -0.5, 1.0), 1.6),
                Break(0.30, _rest, _toward(0.0, 0.0, 1.6), Vec3(1.0, 0.0, 0.1), 2.0),
            ),
            blasts=(
                *((0.03 + 0.04 * i, Vec3(0.3 * (-1) ** i, 3.2 - 2.1 * i, 2.0)) for i in range(4)),
                (0.34, Vec3(2.6, 1.0, 1.2)),
                (0.42, Vec3(-2.6, 1.0, 1.2)),
                (0.56, Vec3(0.0, -1.2, 2.4)),
            ),
            pace=BOSS_WRECK_PACE,
            slowdown=BOSS_WRECK_SLOWDOWN,
            fall=14.0,
        ),
    ),
}

# --- Pieces and their motion ---


def _mean(points: list[Vec3]) -> Vec3:
    total = Vec3(0.0, 0.0, 0.0)
    for point in points:
        total += point
    return total * (1.0 / len(points))


def build_wreck_parts(model: SolidModel, sequence: WreckSequence) -> list[WreckPart]:
    """Sort the pieces of a wreck model, each a part of its own, into groups that move as one."""
    groups: dict[tuple[int, int], tuple[Break | None, list[Vec3], list[int]]] = {}
    for number, (first, count) in enumerate(model.parts.values()):
        indices = model.indices[first : first + count]
        corners = {model.positions[i * 3 : i * 3 + 3] for i in indices}
        center = _mean([Vec3(*corner) for corner in sorted(corners)])
        material = model.palette[model.slots[indices[0]]].name
        order, release = next(((i, b) for i, b in enumerate(sequence.breaks) if b.chosen(material, center)), (-1, None))
        alone = release is not None and not release.together
        group = groups.setdefault((order, number if alone else -1), (release, [], []))
        group[1].append(center)
        group[2].extend(indices)
    return [
        WreckPart(pick_triangles(model, indices), _mean(centers), release)
        for release, centers, indices in groups.values()
    ]


def wreck_part_matrix(sequence: WreckSequence, part: WreckPart, clock: float, down: Vec3 | None = None) -> Mat4:
    """Return the place of a part relative to the intact enemy. Pieces fall toward its -Y, unless told otherwise."""
    release = part.release
    whole = Mat4.from_rotation(
        sequence.spin * (clock if release is None else min(clock, release.start)), sequence.axis.normalize()
    )
    if release is None or clock <= release.start:
        return whole
    since = clock - release.start
    spin = -release.spin if release.mirrored and part.pivot.y < 0.0 else release.spin
    return (
        Mat4.from_translation((down or Vec3(0.0, -1.0, 0.0)) * (0.5 * sequence.fall * since * since))
        @ whole
        @ Mat4.from_translation(part.pivot + release.drift(part.pivot) * since)
        @ Mat4.from_rotation(spin * since, release.axis.normalize())
        @ Mat4.from_translation(part.pivot * -1.0)
    )


# The player faces -Z. Keep the whole nose, including both shells, the canopy and its visor, together.
_PLAYER_WING = 0.48
_PLAYER_ENGINE = 0.21
_PLAYER_SPLIT = WreckSequence(
    breaks=(
        Break(
            0.22,
            lambda _, c: c.z < 0 and abs(c.x) < _PLAYER_ENGINE,
            lambda _: Vec3(-1.65, 0.65, 0),
            Vec3(0.25, 1, 0.35),
            1.35,
        ),
        Break(0.08, lambda _, c: c.x > _PLAYER_WING, lambda _: Vec3(4, 1.3, 1), Vec3(1, 1, 2), 6),
        Break(0.08, lambda _, c: c.x < -_PLAYER_WING, lambda _: Vec3(-4, -1, 1), Vec3(1, 1, 2), -5),
        Break(0.13, lambda _, c: c.x > _PLAYER_ENGINE, lambda _: Vec3(2, -1, 1), Vec3(2, 1, 0), 4),
        Break(0.13, lambda _, c: c.x < -_PLAYER_ENGINE, lambda _: Vec3(-2, 1.8, 1), Vec3(1, 1, 0), -4),
        Break(0.06, lambda _m, _c: True, lambda c: Vec3(c.x * 9 + 1, c.y * 8 - 1, 2), Vec3(1, 2, 1), 8, together=False),
    ),
)

# Keep the same seams for every sequence. Only the timing and motion change.
_nose, _right_wing, _left_wing, _right_engine, _left_engine, _tail = _PLAYER_SPLIT.breaks
_PLAYER_ROLL = WreckSequence(
    axis=Vec3(0, 0, 1),
    spin=-2.4,
    breaks=(
        replace(_nose, start=0.32, drift=lambda _: Vec3(1.45, -0.8, 0), spin=-1.6),
        replace(_right_wing, start=0.05, drift=lambda _: Vec3(3, -3, 1), spin=-8),
        replace(_left_wing, start=0.26, drift=lambda _: Vec3(-3, 2, 0), spin=4),
        replace(_right_engine, start=0.11, drift=lambda _: Vec3(2.5, 1, 2)),
        replace(_left_engine, start=0.21, drift=lambda _: Vec3(-2, -2, 1)),
        replace(_tail, start=0.16, drift=lambda c: Vec3(c.x * 12 - 1, c.y * 7 + 1, 2)),
    ),
)
_PLAYER_ENGINE_BURST = WreckSequence(
    axis=Vec3(1, 0, 0),
    spin=1.6,
    breaks=(
        replace(_nose, start=0.29, drift=lambda _: Vec3(0.7, 1.9, 0), axis=Vec3(1, 0.6, 0.1), spin=1.1),
        replace(_right_wing, start=0.19, drift=lambda _: Vec3(3.5, -2, 0), spin=3),
        replace(_left_wing, start=0.19, drift=lambda _: Vec3(-3.5, -2, 0), spin=-3),
        replace(_right_engine, start=0.04, drift=lambda _: Vec3(3, 2.4, 2), spin=9),
        replace(_left_engine, start=0.04, drift=lambda _: Vec3(-3, 2.4, 2), spin=-9),
        replace(_tail, drift=lambda c: Vec3(c.x * 14, c.y * 6 - 2.5, 1)),
    ),
)
PLAYER_WRECK_SEQUENCES = (_PLAYER_SPLIT, _PLAYER_ROLL, _PLAYER_ENGINE_BURST)
