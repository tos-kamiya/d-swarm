# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, replace

from pyglet.math import Vec3

EPSILON = 1e-6


@dataclass(frozen=True, slots=True)
class RailNode:
    """Control point along a shallowly descending 3D orbit-to-planet rail."""

    position: Vec3
    u_half: float = 11.5
    v_half: float = 6.8
    section_name: str = "HIGH ORBIT"


@dataclass(frozen=True, slots=True)
class RailFrame:
    """Orthonormal coordinate frame at arc-length s along the descent rail."""

    s: float
    position: Vec3
    forward: Vec3  # Shallow downward travel direction (forward -Z and down -Y)
    right: Vec3  # Screen right (+u)
    up: Vec3  # Screen up (+v)
    u_half: float
    v_half: float
    section_name: str = "HIGH ORBIT"

    def to_world(self, u: float, v: float) -> Vec3:
        """Convert screen-plane offset (u, v) into world coordinates."""
        return self.position + self.right * u + self.up * v


def _catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: float) -> Vec3:
    t2 = t * t
    t3 = t2 * t
    return Vec3(
        0.5
        * (
            (2.0 * p1.x)
            + (-p0.x + p2.x) * t
            + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2
            + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3
        ),
        0.5
        * (
            (2.0 * p1.y)
            + (-p0.y + p2.y) * t
            + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2
            + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3
        ),
        0.5
        * (
            (2.0 * p1.z)
            + (-p0.z + p2.z) * t
            + (2.0 * p0.z - 5.0 * p1.z + 4.0 * p2.z - p3.z) * t2
            + (-p0.z + 3.0 * p1.z - 3.0 * p2.z + p3.z) * t3
        ),
    )


def _normalize_or(vec: Vec3, fallback: Vec3) -> Vec3:
    length = vec.length()
    if length < EPSILON:
        return fallback
    return vec * (1.0 / length)


def _rotate_vector_between(v: Vec3, from_dir: Vec3, to_dir: Vec3) -> Vec3:
    """Rotate vector v by the minimal rotation aligning from_dir to to_dir (Parallel Transport)."""
    dot = max(-1.0, min(1.0, from_dir.dot(to_dir)))
    if dot > 1.0 - EPSILON:
        return v
    axis = from_dir.cross(to_dir)
    axis_len = axis.length()
    if axis_len < EPSILON:
        return v
    k = axis * (1.0 / axis_len)
    angle = math.acos(dot)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return v * cos_a + k.cross(v) * sin_a + k * (k.dot(v) * (1.0 - cos_a))


class RailPath:
    """3D Catmull-Rom spline rail with arc-length sampling and twist-free frames."""

    def __init__(
        self,
        nodes: list[RailNode],
        *,
        closed: bool = False,
        samples_per_segment: int = 20,
    ) -> None:
        min_nodes = 2
        if len(nodes) < min_nodes:
            msg = "RailPath requires at least 2 control nodes."
            raise ValueError(msg)

        self.closed = closed
        self._frames: list[RailFrame] = []
        self._arc_lengths: list[float] = []
        self._build_samples(nodes, samples_per_segment)

    def _build_samples(self, nodes: list[RailNode], samples_per_segment: int) -> None:
        n = len(nodes)
        seg_count = n if self.closed else n - 1

        raw_positions: list[Vec3] = []
        raw_u_half: list[float] = []
        raw_v_half: list[float] = []
        raw_sections: list[str] = []

        for seg in range(seg_count):
            if self.closed:
                n0 = nodes[(seg - 1) % n]
                n1 = nodes[seg % n]
                n2 = nodes[(seg + 1) % n]
                n3 = nodes[(seg + 2) % n]
            else:
                n0 = nodes[max(0, seg - 1)]
                n1 = nodes[seg]
                n2 = nodes[min(n - 1, seg + 1)]
                n3 = nodes[min(n - 1, seg + 2)]

            steps = samples_per_segment if seg < seg_count - 1 or self.closed else samples_per_segment + 1
            for step in range(steps):
                t = step / samples_per_segment
                raw_positions.append(_catmull_rom(n0.position, n1.position, n2.position, n3.position, t))
                raw_u_half.append(n1.u_half + (n2.u_half - n1.u_half) * t)
                raw_v_half.append(n1.v_half + (n2.v_half - n1.v_half) * t)
                raw_sections.append(n1.section_name if t < 0.5 else n2.section_name)  # noqa: PLR2004

        if self.closed:
            raw_positions.append(raw_positions[0])
            raw_u_half.append(raw_u_half[0])
            raw_v_half.append(raw_v_half[0])
            raw_sections.append(raw_sections[0])

        total_samples = len(raw_positions)
        distance = 0.0
        prev_forward = _normalize_or(raw_positions[1] - raw_positions[0], Vec3(0.0, -0.5, -0.866))

        init_right = Vec3(1.0, 0.0, 0.0)
        init_right = _normalize_or(init_right - prev_forward * init_right.dot(prev_forward), Vec3(1.0, 0.0, 0.0))
        prev_right = init_right

        for i in range(total_samples):
            pos = raw_positions[i]
            if i > 0:
                distance += (pos - raw_positions[i - 1]).length()

            if i == 0:
                forward = prev_forward
            elif i == total_samples - 1:
                forward = _normalize_or(raw_positions[i] - raw_positions[i - 1], prev_forward)
            else:
                forward = _normalize_or(raw_positions[i + 1] - raw_positions[i - 1], prev_forward)

            right = _rotate_vector_between(prev_right, prev_forward, forward)
            horiz_right = Vec3(right.x, 0.0, right.z)
            if horiz_right.length() > 0.35:  # noqa: PLR2004
                right = _normalize_or(right * 0.88 + horiz_right.normalize() * 0.12, right)
            right = _normalize_or(right - forward * right.dot(forward), prev_right)
            up = _normalize_or(right.cross(forward), Vec3(0.0, 1.0, 0.0))
            right = _normalize_or(forward.cross(up), right)

            self._arc_lengths.append(distance)
            self._frames.append(
                RailFrame(
                    s=distance,
                    position=pos,
                    forward=forward,
                    right=right,
                    up=up,
                    u_half=raw_u_half[i],
                    v_half=raw_v_half[i],
                    section_name=raw_sections[i],
                )
            )
            prev_forward = forward
            prev_right = right

    @property
    def total_length(self) -> float:
        return self._arc_lengths[-1]

    @property
    def sample_frames(self) -> tuple[RailFrame, ...]:
        return tuple(self._frames)

    def normalize_s(self, s: float) -> float:
        total = self.total_length
        if total <= EPSILON:
            return 0.0
        if self.closed:
            return s % total
        return max(0.0, min(total, s))

    def s_behind(self, s: float, distance: float) -> float:
        """Return the arc-length distance of the place that lies some meters of flight behind s."""
        return max(0.0, s - distance)

    def sample(self, s: float) -> RailFrame:
        """Sample an interpolated orthonormal frame at arc-length distance s."""
        target_s = self.normalize_s(s)
        idx = bisect.bisect_right(self._arc_lengths, target_s) - 1
        idx = max(0, min(idx, len(self._frames) - 2))

        f0 = self._frames[idx]
        f1 = self._frames[idx + 1]
        span = f1.s - f0.s
        t = 0.0 if span <= EPSILON else (target_s - f0.s) / span

        pos = f0.position + (f1.position - f0.position) * t
        forward = _normalize_or(f0.forward + (f1.forward - f0.forward) * t, f0.forward)
        right = _normalize_or(f0.right + (f1.right - f0.right) * t, f0.right)
        up = _normalize_or(right.cross(forward), f0.up)
        right = _normalize_or(forward.cross(up), right)

        return RailFrame(
            s=target_s,
            position=pos,
            forward=forward,
            right=right,
            up=up,
            u_half=f0.u_half + (f1.u_half - f0.u_half) * t,
            v_half=f0.v_half + (f1.v_half - f0.v_half) * t,
            section_name=f0.section_name if t < 0.5 else f1.section_name,  # noqa: PLR2004
        )


def build_asteroid_rail() -> RailPath:
    """Create a winding deep-space asteroid belt course with quiet pauses, infested rocks, and shielded chains."""
    nodes = [
        RailNode(Vec3(0.0, 22.0, 45.0), u_half=12.5, v_half=7.5, section_name="BELT APPROACH"),
        RailNode(Vec3(0.0, 16.0, 0.0), u_half=12.5, v_half=7.5, section_name="BELT APPROACH"),
        RailNode(Vec3(-10.0, 12.0, -85.0), u_half=12.5, v_half=7.5, section_name="BELT APPROACH"),
        RailNode(Vec3(-20.0, 6.0, -175.0), u_half=12.0, v_half=7.2, section_name="OUTER DRIFT"),
        RailNode(Vec3(-14.0, -2.0, -265.0), u_half=12.0, v_half=7.2, section_name="OUTER DRIFT"),
        RailNode(Vec3(6.0, -10.0, -355.0), u_half=11.5, v_half=7.0, section_name="OUTER DRIFT"),
        RailNode(Vec3(26.0, -16.0, -445.0), u_half=11.0, v_half=6.8, section_name="DENSE FIELD"),
        RailNode(Vec3(12.0, -12.0, -535.0), u_half=11.0, v_half=6.8, section_name="DENSE FIELD"),
        RailNode(Vec3(-18.0, -2.0, -625.0), u_half=11.5, v_half=7.0, section_name="CROSSING STREAM"),
        RailNode(Vec3(-34.0, 10.0, -715.0), u_half=11.0, v_half=6.8, section_name="CROSSING STREAM"),
        RailNode(Vec3(-12.0, 6.0, -805.0), u_half=11.5, v_half=7.0, section_name="CROSSING STREAM"),
        RailNode(Vec3(16.0, -4.0, -895.0), u_half=12.0, v_half=7.2, section_name="DENSE FIELD"),
        RailNode(Vec3(22.0, -10.0, -985.0), u_half=12.5, v_half=7.5, section_name="QUIET DRIFT"),
        RailNode(Vec3(10.0, -8.0, -1075.0), u_half=12.5, v_half=7.5, section_name="QUIET DRIFT"),
        RailNode(Vec3(-14.0, 0.0, -1165.0), u_half=12.0, v_half=7.2, section_name="INFESTED FIELD"),
        RailNode(Vec3(-30.0, 10.0, -1255.0), u_half=11.0, v_half=6.8, section_name="INFESTED FIELD"),
        RailNode(Vec3(-6.0, 4.0, -1345.0), u_half=11.0, v_half=6.8, section_name="INFESTED FIELD"),
        RailNode(Vec3(24.0, -8.0, -1435.0), u_half=11.5, v_half=7.0, section_name="INFESTED FIELD"),
        RailNode(Vec3(32.0, -14.0, -1525.0), u_half=11.5, v_half=7.0, section_name="INFESTED FIELD"),
        RailNode(Vec3(16.0, -12.0, -1615.0), u_half=12.5, v_half=7.5, section_name="QUIET DRIFT"),
        RailNode(Vec3(-4.0, -6.0, -1705.0), u_half=12.5, v_half=7.5, section_name="QUIET DRIFT"),
        RailNode(Vec3(-24.0, 2.0, -1795.0), u_half=12.0, v_half=7.2, section_name="SHIELDED STREAM"),
        RailNode(Vec3(-28.0, 12.0, -1885.0), u_half=11.5, v_half=7.0, section_name="SHIELDED STREAM"),
        RailNode(Vec3(-4.0, 6.0, -1975.0), u_half=11.5, v_half=7.0, section_name="SHIELDED STREAM"),
        RailNode(Vec3(24.0, -6.0, -2065.0), u_half=11.5, v_half=7.0, section_name="CORE DRIFT"),
        RailNode(Vec3(28.0, -12.0, -2155.0), u_half=12.0, v_half=7.4, section_name="CORE DRIFT"),
        RailNode(Vec3(8.0, -8.0, -2245.0), u_half=12.0, v_half=7.4, section_name="CORE DRIFT"),
        RailNode(Vec3(-16.0, 2.0, -2335.0), u_half=12.0, v_half=7.4, section_name="CORE DRIFT"),
        RailNode(Vec3(-10.0, -4.0, -2425.0), u_half=12.5, v_half=7.5, section_name="APPROACH VECTOR"),
        RailNode(Vec3(-10.0, -4.0, -2565.0), u_half=12.5, v_half=7.5, section_name="APPROACH VECTOR"),
        RailNode(Vec3(-10.0, -4.0, -2710.0), u_half=12.5, v_half=7.5, section_name="BOSS: MINING ASTEROID"),
        RailNode(Vec3(-10.0, -4.0, -2855.0), u_half=12.5, v_half=7.5, section_name="BOSS: MINING ASTEROID"),
        RailNode(Vec3(-10.0, -4.0, -3000.0), u_half=12.5, v_half=7.5, section_name="BOSS: MINING ASTEROID"),
    ]
    return RailPath(nodes, closed=False, samples_per_segment=18)


class _MoonRail(RailPath):
    """Approach the city on a tangent and pull out along a circular arc above the rooftops.

    The tangent is stretched toward its start, so that the ships come from high up, fast at first, and reach the arc
    at the speed of the level flight.
    """

    LEVEL_S = 147.0
    RADIUS = 80.0
    PITCH = math.radians(32)
    STRETCH = 0.019  # Extra meters per square meter of the tangent before the arc

    def s_behind(self, s: float, distance: float) -> float:
        tangent = self.LEVEL_S - s - self.RADIUS * self.PITCH  # Negative after the start of the arc
        flown = tangent + self.STRETCH * max(0.0, tangent) ** 2 + distance
        if flown > 0.0:
            flown = (math.sqrt(1.0 + 4.0 * self.STRETCH * flown) - 1.0) / (2.0 * self.STRETCH)
        return max(0.0, self.LEVEL_S - self.RADIUS * self.PITCH - flown)

    def sample(self, s: float) -> RailFrame:
        return self._approach(super().sample(s))

    @property
    def sample_frames(self) -> tuple[RailFrame, ...]:
        return tuple(self._approach(frame) for frame in super().sample_frames)

    @classmethod
    def _approach(cls, frame: RailFrame) -> RailFrame:
        # Measure backwards from level flight so the crater positions and wave timings stay unchanged.
        remaining = cls.LEVEL_S - frame.s
        if remaining <= 0:
            return frame
        radius = cls.RADIUS
        pitch = min(cls.PITCH, remaining / radius)
        straight = remaining - radius * pitch
        straight += cls.STRETCH * straight**2
        sine, cosine = math.sin(pitch), math.cos(pitch)
        rise = radius * (1 - cosine) + straight * sine
        run = radius * sine + straight * cosine
        return replace(
            frame,
            position=frame.position + Vec3(0, rise, run - remaining),
            forward=Vec3(0, -sine, -cosine),
            up=Vec3(0, cosine, -sine),
        )


def build_moon_rail() -> RailPath:
    """Create a two-wave low-altitude lunar approach with an inter-wave pause toward the laser tower."""
    step = 120.0
    quiet_step = 80.0  # The nodes of the quiet mare are closer together, which keeps it short
    sections = (
        "WAVE 1: MARE BASIN",
        "WAVE 1: CRATER 1",
        "WAVE 1: CRATER 2",
        "WAVE 1: CRATER 3",
        "WAVE 1: CRATER 3",
        "QUIET MARE",
        "QUIET MARE",
        "WAVE 2: OUTER RIM 1",
        "WAVE 2: CRATER 2",
        "WAVE 2: CRATER 3",
        "WAVE 2: DEEP BASIN 4",
        "WAVE 2: INNER RIDGE 5",
        "BASE PERIMETER",
        "LASER TOWER",
        "LASER TOWER",
    )
    nodes: list[RailNode] = []
    z = 40.0
    for section in sections:
        nodes.append(RailNode(Vec3(0.0, 10.6, z), u_half=13.0, v_half=7.4, section_name=section))
        z -= quiet_step if section == "QUIET MARE" else step
    return _MoonRail(nodes, closed=False, samples_per_segment=12)


def _station_section_name(s: float) -> str:
    """Map arc-length s along the Wave 0 + 3-wave alien fleet run to its HUD section label."""
    sections: tuple[tuple[float, str], ...] = (
        (440.0, "WAVE 0: APPROACH"),
        (635.0, "WAVE 1: LOWER WARSHIP"),
        (790.0, "WAVE 1: TRANSIT A"),
        (985.0, "WAVE 1: REPAIR SHIP"),
        (1140.0, "WAVE 1: TRANSIT B"),
        (1335.0, "WAVE 1: MINING MOTHERSHIP"),
        (1625.0, "QUIET DRIFT"),
        (1820.0, "WAVE 2: UPPER-LEFT WARSHIP"),
        (1975.0, "WAVE 2: TRANSIT A"),
        (2195.0, "WAVE 2: TWIN WARSHIPS"),
        (2485.0, "QUIET DRIFT"),
        (2680.0, "WAVE 3: UPPER-RIGHT WARSHIP"),
        (2835.0, "WAVE 3: TRANSIT A"),
        (3030.0, "WAVE 3: UPPER-LEFT WARSHIP"),
        (3185.0, "WAVE 3: TRANSIT B"),
        (3380.0, "WAVE 3: TWIN WARSHIPS"),
    )
    for limit_s, name in sections:
        if s < limit_s:
            return name
    return "EXIT CORRIDOR"


def build_station_rail() -> RailPath:
    """Create a straight run parallel to Wave 0 approach and 3 waves of 3 rotating alien warships."""
    # Straight rail along (0, -0.22, -0.975) spanning ~3520m: Wave 0 approach + 3 waves x 3 cylinders + quiet pauses
    step_y = -17.6
    step_z = -78.0
    step_len = math.hypot(step_y, step_z)
    node_count = 45
    nodes = [
        RailNode(
            Vec3(0.0, 24.0 + i * step_y, 40.0 + i * step_z),
            u_half=13.5,
            v_half=8.5,
            section_name=_station_section_name(i * step_len),
        )
        for i in range(node_count)
    ]
    return RailPath(nodes, closed=False, samples_per_segment=12)


def build_space_rail() -> RailPath:
    """Create a sweeping deep-space course with quiet intervals and a straight boss arena corridor."""
    nodes = [
        RailNode(Vec3(0.0, 20.0, 45.0), u_half=13.0, v_half=8.0, section_name="BORDERLINE"),
        RailNode(Vec3(0.0, 12.0, 0.0), u_half=13.0, v_half=8.0, section_name="BORDERLINE"),
        RailNode(Vec3(22.0, 4.0, -85.0), u_half=13.0, v_half=8.0, section_name="BEACON SECTOR A"),
        RailNode(Vec3(38.0, -14.0, -175.0), u_half=13.0, v_half=8.0, section_name="BEACON SECTOR A"),
        RailNode(Vec3(12.0, -24.0, -275.0), u_half=13.0, v_half=8.0, section_name="QUIET DRIFT"),
        RailNode(Vec3(-28.0, -10.0, -375.0), u_half=13.0, v_half=8.0, section_name="BEACON SECTOR B"),
        RailNode(Vec3(-42.0, 8.0, -475.0), u_half=13.0, v_half=8.0, section_name="BEACON SECTOR B"),
        RailNode(Vec3(-16.0, 4.0, -575.0), u_half=13.0, v_half=8.0, section_name="QUIET DRIFT"),
        RailNode(Vec3(14.0, -8.0, -685.0), u_half=13.0, v_half=8.0, section_name="BEACON SECTOR C"),
        RailNode(Vec3(24.0, -16.0, -795.0), u_half=13.0, v_half=8.0, section_name="BEACON SECTOR C"),
        RailNode(Vec3(16.0, -18.0, -920.0), u_half=13.0, v_half=8.0, section_name="APPROACH VECTOR"),
        RailNode(Vec3(16.0, -18.0, -1050.0), u_half=13.0, v_half=8.0, section_name="BOSS: BEACON CARRIER"),
        RailNode(Vec3(16.0, -18.0, -1190.0), u_half=13.0, v_half=8.0, section_name="BOSS: BEACON CARRIER"),
        RailNode(Vec3(16.0, -18.0, -1330.0), u_half=13.0, v_half=8.0, section_name="BOSS: BEACON CARRIER"),
    ]
    return RailPath(nodes, closed=False, samples_per_segment=18)


PLANET_COURSE_LENGTH = 1674.85  # Fractions of the course below refer to this length, counted back from its end


def planet_course_s(rail: RailPath, fraction: float) -> float:
    """Return the distance of a fraction of the planet course, whatever the length of the descent before it."""
    return rail.total_length - (1.0 - fraction) * PLANET_COURSE_LENGTH


def build_prototype_rail() -> RailPath:
    """Create the Target Planet rail: turbulent atmospheric entry, plains battle, and underground base dive.

    1) High Orbit & Atmospheric Entry (from y ~ 4500m through the turbulent atmosphere, first shallow and then steep)
    2) Vast Planetary Plains (low-altitude cruise: air defense zone, then ground defense line)
    3) Fortress Approach & Underground Base (diving into the central subterranean shaft at z = -760)
    """
    course: tuple[tuple[float, float, float, float, float, str], ...] = (
        # (x, y, z, u_half, v_half, section); the first node leads in for a smooth initial camera tangent
        (0.0, 4640.0, 6700.0, 12.0, 7.0, "HIGH ORBIT"),
        (0.0, 4500.0, 6300.0, 12.0, 7.0, "HIGH ORBIT"),
        (0.0, 4060.0, 5300.0, 12.0, 7.0, "HIGH ORBIT"),
        (0.0, 3480.0, 4300.0, 12.0, 7.0, "ATMOSPHERE ENTRY"),
        (-20.0, 2780.0, 3350.0, 12.0, 7.0, "ATMOSPHERE ENTRY"),
        (-30.0, 2010.0, 2480.0, 12.0, 7.0, "ATMOSPHERE ENTRY"),
        (0.0, 1250.0, 1720.0, 12.0, 7.0, "ATMOSPHERE ENTRY"),
        (20.0, 640.0, 1100.0, 12.0, 7.0, "ATMOSPHERE ENTRY"),
        (20.0, 300.0, 760.0, 11.5, 6.8, "ATMOSPHERE ENTRY"),
        (14.0, 150.0, 600.0, 11.0, 6.6, "ATMOSPHERE ENTRY"),
        (4.0, 98.0, 515.0, 11.0, 6.4, "ATMOSPHERE ENTRY"),
        (-8.0, 54.0, 425.0, 11.0, 6.2, "LOWER ATMOSPHERE"),
        (-10.0, 28.0, 330.0, 11.5, 6.2, "AIR DEFENSE ZONE"),
        (-18.0, 20.0, 230.0, 11.5, 6.2, "AIR DEFENSE ZONE"),
        (6.0, 17.0, 120.0, 11.5, 6.2, "AIR DEFENSE ZONE"),
        (18.0, 15.0, 10.0, 11.5, 6.2, "AIR DEFENSE ZONE"),
        (8.0, 14.0, -100.0, 11.0, 6.0, "GROUND DEFENSE LINE"),
        (-14.0, 14.0, -210.0, 11.0, 6.0, "GROUND DEFENSE LINE"),
        (-16.0, 14.0, -320.0, 11.0, 6.0, "GROUND DEFENSE LINE"),
        (8.0, 15.0, -430.0, 11.0, 6.0, "GROUND DEFENSE LINE"),
        (12.0, 16.0, -530.0, 11.0, 6.0, "FORTRESS APPROACH"),
        (0.0, 17.0, -620.0, 11.0, 6.4, "FORTRESS APPROACH"),
        (0.0, 17.0, -694.0, 11.0, 6.4, "FORTRESS APPROACH"),
        (0.0, 4.0, -736.0, 6.8, 4.6, "UNDERGROUND BASE"),
        (0.0, -24.0, -764.0, 6.8, 4.6, "UNDERGROUND BASE"),
    )
    nodes = [
        RailNode(Vec3(x, y, z), u_half=u_half, v_half=v_half, section_name=section)
        for x, y, z, u_half, v_half, section in course
    ]
    return RailPath(nodes, closed=False, samples_per_segment=18)
