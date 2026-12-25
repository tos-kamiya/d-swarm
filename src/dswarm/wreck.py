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

from pyglet.math import Mat4, Vec3

if TYPE_CHECKING:
    from dswarm.models import SolidModel

SEQUENCE_TIME = 1.1  # Length of the sequences below, on their own clock
WRECK_PACE = 0.6  # Share of that time in which they are played
WRECK_TIME = SEQUENCE_TIME * WRECK_PACE
SEQUENCE_FADE_TIME = 0.25  # At the end of SEQUENCE_TIME
WRECK_MAX_SPEED = 25.0  # That a wreck keeps of the flight of the enemy
WRECK_SLOWDOWN = 2.5  # Per second
FLASH_TIME = 0.13  # This and the following are on the clock of the sequences
LAMP_FLICKER_START = 0.2
LAMP_OUT = 0.6  # Dark from then on, so that no wreck looks like an enemy shot
# Enemies with models of their own that do not break up yet. All others not named in WRECK_SEQUENCES look like fighters
WHOLE_KINDS = frozenset(("crab", "repair_bot", "hatch_drone", "sentry", "bomber", "howitzer"))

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


@dataclass(frozen=True, slots=True)
class WreckPart:
    """Pieces that move as one, and the break that takes them off, if any."""

    model: SolidModel
    pivot: Vec3
    release: Break | None


@dataclass(slots=True)
class Wreck:
    """An enemy that comes apart where it was shot down."""

    shape: str  # A key of WRECK_SEQUENCES
    variant: int
    position: Vec3
    facing: Vec3
    spin_angle: float = 0.0
    velocity: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    age: float = 0.0

    @property
    def sequence(self) -> WreckSequence:
        return WRECK_SEQUENCES[self.shape][self.variant]

    @property
    def clock(self) -> float:
        """Return the time within the sequence."""
        return self.age / WRECK_PACE

    @property
    def opacity(self) -> float:
        return max(0.0, min(1.0, (SEQUENCE_TIME - self.clock) / SEQUENCE_FADE_TIME))

    @property
    def lamp(self) -> float:
        """Return the brightness of the lamps, which flicker and go out."""
        if self.clock >= LAMP_OUT:
            return 0.0
        return 0.0 if self.clock > LAMP_FLICKER_START and int(self.clock * 20.0) % 3 == 0 else 1.0

    def advance(self, dt: float) -> None:
        self.age += dt
        self.position += self.velocity * dt
        self.velocity *= math.exp(-WRECK_SLOWDOWN * dt)


def wreck_shape(kind: str) -> str | None:
    """Return the shape that an enemy of some kind breaks up as, or None if it does not."""
    if kind in WHOLE_KINDS:
        return None
    return kind if kind in WRECK_SEQUENCES else "fighter"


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


def _apart(speed: float, forward: float) -> Drift:
    """Drift up or down, away from the seam in the middle."""
    return lambda center: Vec3(0.0, math.copysign(speed, center.y), forward)


def _shells(material: str, _center: Vec3) -> bool:
    return material == "ceramic"


def _middle_shells(width: float) -> Callable[[str, Vec3], bool]:
    return lambda material, center: material == "ceramic" and abs(center.x) < width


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


X, Y, Z = Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), Vec3(0.0, 0.0, 1.0)

WRECK_SEQUENCES: dict[str, tuple[WreckSequence, ...]] = {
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
        WreckPart(_pick_triangles(model, indices), _mean(centers), release)
        for release, centers, indices in groups.values()
    ]


def _pick_triangles(model: SolidModel, indices: list[int]) -> SolidModel:
    used = sorted(set(indices))
    place = {old: new for new, old in enumerate(used)}
    return replace(
        model,
        positions=tuple(c for i in used for c in model.positions[i * 3 : i * 3 + 3]),
        normals=tuple(c for i in used for c in model.normals[i * 3 : i * 3 + 3]),
        slots=tuple(model.slots[i] for i in used),
        openness=tuple(model.openness[i] for i in used),
        indices=tuple(place[i] for i in indices),
        parts={"hull": (0, len(indices))},
    )


def wreck_part_matrix(sequence: WreckSequence, part: WreckPart, clock: float) -> Mat4:
    """Return the place of a part relative to the intact enemy."""
    release = part.release
    whole = Mat4.from_rotation(
        sequence.spin * (clock if release is None else min(clock, release.start)), sequence.axis.normalize()
    )
    if release is None or clock <= release.start:
        return whole
    since = clock - release.start
    spin = -release.spin if release.mirrored and part.pivot.y < 0.0 else release.spin
    return (
        whole
        @ Mat4.from_translation(part.pivot + release.drift(part.pivot) * since)
        @ Mat4.from_rotation(spin * since, release.axis.normalize())
        @ Mat4.from_translation(part.pivot * -1.0)
    )
