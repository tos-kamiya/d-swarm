# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""The first lunar camp, the city built around it and the ruins left by the raid."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from pyglet.math import Vec3

from dswarm.geometry import moon_terrain_height
from dswarm.models import BlockModel, Material, SolidModel
from dswarm.tuning import MOON_BUILDING_SCALE, MOON_ROOF

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from dswarm.geometry import CraterRidge

# Burnt and dulled, with faded blue markings
RUIN_BLUE = (0.022, 0.095, 0.14)
PALETTE = (
    Material("concrete", (0.20, 0.196, 0.188), 0.05, 0.95, 0),
    Material("stained", (0.115, 0.11, 0.105), 0.05, 0.95, 0),
    Material("broken", (0.33, 0.32, 0.305), 0.0, 0.95, 0),  # Fresh edges, where the walls snapped
    Material("rubble", (0.125, 0.12, 0.115), 0.0, 0.95, 0),
    Material("dust", (0.075, 0.075, 0.077), 0.0, 0.95, 0),  # Like the ground
    Material("shell", (0.8, 0.79, 0.76), 0.0, 0.32, 0),
    Material("steel", (0.27, 0.28, 0.295), 0.4, 0.5, 0),
    Material("sheet", (0.18, 0.175, 0.165), 0.45, 0.55, 0),
    Material("armor", (0.17, 0.185, 0.21), 0.2, 0.5, 0),
    Material("rust", (0.12, 0.062, 0.036), 0.3, 0.8, 0),
    Material("soot", (0.009, 0.008, 0.008), 0, 1, 0),
    Material("road", (0.085, 0.085, 0.095), 0.1, 0.8, 0),
    Material("char", (0.045, 0.04, 0.04), 0.1, 0.9, 0),
    Material("glass", (0.035, 0.095, 0.15), 0.55, 0.3, 0),
    Material("paint", RUIN_BLUE, 0.1, 0.85, 0),
)

STOREY = 0.85  # Height of a floor
SLAB = 0.28 * MOON_BUILDING_SCALE  # Thickness of a floor
# Storeys to choose from, up to each distance of the lot from the junction: the city gets lower toward its outskirts
SKYLINE = ((15.0, (5, 6, 7)), (22.0, (3, 3, 4)), (math.inf, (1, 2, 2, 3)))
# Lots at the outskirts with storage tanks in place of a building: side, distance along the street, and lane
TANK_LOTS = ((-1, 10, 25), (1, -22, 17), (1, 22, 17))


def _quad(city: BlockModel, material: str, a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> None:
    """Add a flat face whose corners run counterclockwise."""
    city.triangle(material, a, b, c)
    city.triangle(material, a, c, d)


def _chunk(city: BlockModel, material: str, center: Vec3, size: float, rng: random.Random) -> None:
    """Add a broken piece with eight uneven faces."""
    turn = rng.uniform(0, math.tau)
    tips = []
    for x, y, z in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        reach = size * rng.uniform(0.45, 1.0) * (0.6 if y else 1.0)
        way = Vec3(x + rng.uniform(-0.4, 0.4), y + rng.uniform(-0.3, 0.3), z + rng.uniform(-0.4, 0.4)) * reach
        c, s = math.cos(turn), math.sin(turn)
        tips.append(center + Vec3(way.x * c + way.z * s, way.y, way.z * c - way.x * s))
    for x in (0, 1):
        for y in (2, 3):
            for z in (4, 5):
                corners = (tips[x], tips[y], tips[z]) if (x + y + z) % 2 == 0 else (tips[x], tips[z], tips[y])
                city.triangle(material, *corners)


def _heap(
    city: BlockModel,
    center: Vec3,
    radius: float,
    height: float,
    ground: Callable[[float, float], float],
    rng: random.Random,
) -> None:
    """Pile up rubble that runs out into the dust, with single chunks on and around it."""
    step = 0.42
    cells = math.ceil(1.3 * radius / step)
    lobes = [(k, rng.uniform(0, math.tau), rng.uniform(0.04, 0.13)) for k in (2, 3, 5)]
    points: dict[tuple[int, int], tuple[Vec3, float]] = {}
    for i in range(-cells, cells + 1):
        for k in range(-cells, cells + 1):
            dx, dz = (n * step + rng.uniform(-0.17, 0.17) for n in (i, k))
            angle = math.atan2(dz, dx)
            reach = radius * (1.0 + sum(size * math.sin(n * angle + phase) for n, phase, size in lobes))
            slope = 1.0 - math.hypot(dx, dz) / reach
            x, z = center.x + dx, center.z + dz
            rise = height * max(slope, 0.0) ** 1.3 * rng.uniform(0.55, 1.35) if slope > 0 else -0.35
            points[i, k] = Vec3(x, ground(x, z) + rise + 0.04, z), slope
    for i in range(-cells, cells):
        for k in range(-cells, cells):
            corners = [points[spot] for spot in ((i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k))]
            slope = max(s for _, s in corners)
            if slope <= 0:
                continue
            a, b, c, d = (corner for corner, _ in corners)
            kinds = (
                ("rubble", "stained", "char", "soot") if slope > rng.uniform(0.15, 0.6) else ("dust", "dust", "rubble")
            )
            city.triangle(rng.choice(kinds), a, b, c)
            city.triangle(rng.choice(kinds), a, c, d)
    for _ in range(int(9 * radius)):
        angle, share = rng.uniform(0, math.tau), math.sqrt(rng.random()) * 1.35
        x, z = center.x + math.cos(angle) * radius * share, center.z + math.sin(angle) * radius * share
        size = 0.13 + 0.5 * rng.random() ** 3
        y = ground(x, z) + height * max(0.0, 0.95 - share) + size * 0.2
        piece = rng.choice(("rubble", "rubble", "stained", "concrete", "broken", "char", "sheet"))
        _chunk(city, piece, Vec3(x, y, z), size, rng)


def _bar(city: BlockModel, material: str, start: Vec3, end: Vec3, width: float) -> None:
    """Add a thin beam with three sides."""
    along = (end - start).normalize()
    side = along.cross(Vec3(0.3, 0.2, 1.0)).normalize()
    other = along.cross(side)
    ring = [(side * math.cos(a) + other * math.sin(a)) * (width / 2) for a in (0.0, math.tau / 3, 2 * math.tau / 3)]
    for i, offset in enumerate(ring):
        after = ring[(i + 1) % 3]
        _quad(city, material, start + offset, start + after, end + after, end + offset)


def _building(
    city: BlockModel,
    place: tuple[float, float, float],
    half: tuple[float, float],
    storeys: int,
    bite: tuple[float, float, int],
    rng: random.Random,
) -> None:
    """Add a building that still stands, with a front corner torn open and many of its windows blown out.

    The place is the middle of its roof. The bite is given as its storey, its depth, and the side of the corner.
    """
    x, roof, z = place
    half_w, half_d = half
    level, depth, hand = bite
    tall = storeys * STOREY
    foot = roof - SLAB - tall
    reach = max(1.6, 0.243 * storeys)

    def torn_at(storey: int) -> float:
        return depth * max(0.0, 1.0 - abs(storey - level) / reach)

    city.box("soot", (x - hand * 0.15 * half_w, foot + tall / 2, z - 0.25), (1.3 * half_w, tall, 1.6 * half_d))
    back = half_d * 0.9
    for storey in range(1, storeys + 1):
        low = foot + storey * STOREY + (SLAB / 2 if storey == storeys else 0.0)
        share = torn_at(storey)
        lost = 2 * half_w * share * rng.uniform(0.50, 0.68)
        if storey == storeys and not lost:
            # A single cap. Coplanar trim would flicker from above.
            city.box("steel", (x, low, z), (2 * half_w, SLAB, 2 * half_d))
            continue
        kind = "steel" if storey == storeys else rng.choice(("steel", "sheet", "stained"))
        city.box(kind, (x - hand * lost / 2, low, z + half_d - back / 2), (2 * half_w - lost, SLAB, back))
        rest = 2 * half_d - back if storey == storeys else back
        city.box("steel" if storey == storeys else "stained", (x, low, z - half_d + rest / 2), (2 * half_w, SLAB, rest))
        for _ in range(2 if lost else 0):
            root = Vec3(x + hand * (half_w - lost), low, z + half_d - rng.uniform(0.1, 1.6))
            tip = root + Vec3(hand * rng.uniform(0.3, 0.9), rng.uniform(-0.6, 0.0), rng.uniform(-0.2, 0.4))
            _bar(city, "rust", root, tip, 0.07)
    bays = max(3, round(2 * half_w / 0.86))
    for storey in range(storeys):
        low = foot + storey * STOREY + (SLAB / 2 if storey else 0.0)
        room = STOREY - SLAB * (0.5 if storey in {0, storeys - 1} else 1.0)
        share = torn_at(storey)
        for side in (0, 1, -1):  # Front, right, and left; the back is never seen
            for bay in range(bays):
                spot = (bay + 0.5) / bays * 2 - 1
                torn = (side == 0 and spot * hand > 1 - 1.2 * share) or (side == hand and spot < 2 * share - 1)
                if (torn and share) or rng.random() < 0.28:  # noqa: PLR2004
                    continue
                kind = rng.choice(("glass", "glass", "char", "sheet", "stained", "soot"))
                pane = room * (1.0 if rng.random() < 0.7 else rng.uniform(0.3, 0.7))  # noqa: PLR2004
                y = low + pane / 2
                if side == 0:
                    size = (2 * half_w / bays - 0.06, pane, 0.1)
                    city.box(kind, (x + spot * half_w * 0.96, y, z + half_d - 0.18), size)
                else:
                    size = (0.1, pane, 2 * half_d / bays - 0.06)
                    city.box(kind, (x + side * (half_w - 0.18), y, z - spot * half_d * 0.96), size)
    for dx in (-1, 1):
        for dz in (-1, 1):
            # The column at the torn corner has snapped below the bite
            snapped = depth > 0 and (dx, dz) == (hand, 1)
            column = min(tall, max(0.4, (level - reach * 0.8) * STOREY)) if snapped else tall
            spot_x, spot_z = x + dx * (half_w - 0.14), z + dz * (half_d - 0.14)
            city.box("sheet", (spot_x, foot + column / 2, spot_z), (0.26, column, 0.26))
    city.box("paint", (x - hand * (half_w - 0.5), foot + tall / 2, z + half_d - 0.1), (0.5, tall, 0.1))


def _rooftop(
    city: BlockModel, place: tuple[float, float, float], half: tuple[float, float], hand: int, rng: random.Random
) -> None:
    """Add machines at the back of a roof, away from the torn corner, and a scorched patch."""
    x, roof, z = place
    half_w, half_d = half
    tall = rng.uniform(0.25, 0.5)
    spot = (x - hand * half_w * 0.45, roof + tall / 2, z - half_d * rng.uniform(0.35, 0.6))
    city.box(rng.choice(("sheet", "stained")), spot, (half_w * rng.uniform(0.5, 0.8), tall, half_d * 0.4))
    for _ in range(rng.randint(1, 3)):
        spot = (x - hand * half_w * rng.uniform(0.0, 0.8), roof + 0.1, z + half_d * rng.uniform(0.0, 0.7))
        city.box(rng.choice(("char", "armor", "sheet")), spot, (0.4, 0.2, 0.5))
    if rng.random() < 0.6:  # noqa: PLR2004
        city.box("char", (x + hand * half_w * 0.4, roof + 0.01, z - half_d * 0.45), (half_w * 0.9, 0.04, half_d * 0.7))


def _burnt_rover(city: BlockModel, x: float, y: float, z: float, roll: float) -> None:
    """Add the wreck of a truck."""
    city.box("char", (x, y + 0.42, z), (1.1, 0.3, 2.4), roll)
    city.box("stained", (x, y + 0.85, z + 0.7), (1.0, 0.6, 0.8), roll)
    city.box("rust", (x + 0.1, y + 0.62, z - 0.5), (1.0, 0.12, 1.3), roll + 0.14)
    for dx in (-0.55, 0.55):
        for dz in (-0.8, 0.8):
            city.box("soot", (x + dx, y + 0.26, z + dz), (0.24, 0.52, 0.52), roll)


def _bombed_pavement(city: BlockModel, z: float) -> None:
    """Replace one square of pavement with a scorched bowl and a jagged raised lip."""
    rng = random.Random(311)  # noqa: S311
    center = Vec3(2.5, 0.16, z)
    spokes = []
    sectors = 24
    for i in range(sectors):
        angle = math.tau * i / sectors
        direction = Vec3(math.cos(angle), 0, -math.sin(angle))
        # The blast tore through the right kerb. Stop the pavement at the lip on that side.
        reach = 4 / max(abs(direction.x), abs(direction.z))
        edge = Vec3(center.x, 0.23, z) + direction * reach
        foot = center + direction * rng.uniform(1.1, 1.6)
        rim = center + direction * rng.uniform(1.95, 2.5) + Vec3(0, rng.uniform(0.4, 1.05), 0)
        outer = center + direction * rng.uniform(2.8, 3.3) + Vec3(0, 0.07, 0)
        if direction.x > abs(direction.z) + 1e-6:
            edge = outer
        elif edge.x > 4:  # noqa: PLR2004
            edge = Vec3(max(4.0, outer.x), edge.y, edge.z)
        spokes.append((foot, rim, outer, edge))
    for i, (foot, rim, outer, edge) in enumerate(spokes):
        last_foot, last_rim, last_outer, last_edge = spokes[i - 1]
        city.triangle("soot", center, last_foot, foot)
        city.triangle("soot", last_foot, last_rim, foot)
        city.triangle("char", foot, last_rim, rim)
        city.triangle(rng.choice(("sheet", "char", "armor")), last_rim, last_outer, rim)
        city.triangle("char", rim, last_outer, outer)
        if last_edge != last_outer:
            city.triangle("road", last_outer, last_edge, outer)
        if edge != outer:
            city.triangle("road", outer, last_edge, edge)
    for _ in range(18):
        x = center.x + rng.uniform(-3.4, 3.4)
        dz = rng.choice((-1, 1)) * rng.uniform(3, 5.5)
        city.box(
            rng.choice(("char", "sheet")), (x, 0.28, z + dz), (rng.uniform(0.2, 0.85), 0.18, 0.36), rng.uniform(-1, 1)
        )


def _pressure_cabin(city: BlockModel, x: float, y: float, z: float, *, breached: int = 0) -> None:
    """Add a white ribbed cabin like a tank lying on its side. A breached one has lost its shell toward that side."""
    scale = MOON_BUILDING_SCALE

    def box(
        material: str, offset: tuple[float, float, float], size: tuple[float, float, float], roll: float = 0.0
    ) -> None:
        dx, dy, dz = offset
        center = (x + dx * scale, y + dy * scale, z + dz * scale)
        city.box(material, center, (size[0] * scale, size[1] * scale, size[2] * scale), roll)

    if breached:
        box("char", (0, 0, 0), (4.5, 1.2, 8))
        for dz, roll in ((-3.0, -0.6), (-1.0, 0.3), (1.0, -0.2), (3.0, 0.7)):
            box("paint", (breached, 1, dz), (0.2, 2.6, 0.22), roll)
        box("shell", (-breached, 0.8, 0), (3, 0.24, 6), breached * 0.65)
        return
    box("concrete", (0, 0, 0), (4.5, 1.5, 8))
    box("shell", (0, 1, 0), (3.8, 1.5, 7.6))
    box("glass", (0, 1.1, 0), (3.86, 0.48, 7.66))
    box("shell", (0, 1.84, 0), (3, 0.4, 7.6))
    for dz in (-3.5, 0, 3.5):
        box("paint", (0, 1.1, dz), (4, 2.1, 0.28))


def _storage_tank(city: BlockModel, foot: Vec3, radius: float, height: float, *, holed: bool) -> None:
    """Add an upright white tank for liquids, with blue bands and a domed top. A holed one is burnt open on its front."""
    sectors = 16

    def ring(share: float, y: float) -> list[Vec3]:
        angles = (math.tau * i / sectors for i in range(sectors))
        return [foot + Vec3(math.cos(a) * radius * share, y, -math.sin(a) * radius * share) for a in angles]

    # Material, and the share of the radius and the height at the top of each band
    bands = (
        ("concrete", 1.12, 0.15),
        ("concrete", 1.0, 0.15),
        ("shell", 1.0, 0.36 * height),
        ("paint", 1.0, 0.46 * height),
        ("shell", 1.0, 0.86 * height),
        ("sheet", 1.0, 0.92 * height),
        ("shell", 0.72, 0.92 * height + 0.25 * radius),
        ("shell", 0.3, 0.92 * height + 0.36 * radius),
    )
    low = ring(1.12, -0.6)
    for band, (material, share, top) in enumerate(bands):
        high = ring(share, top)
        for i in range(sectors):
            j = (i + 1) % sectors
            burnt = holed and (band, i) in {(4, 11), (4, 12), (4, 13), (3, 12), (6, 12), (6, 13)}
            _quad(city, "soot" if burnt else material, low[i], low[j], high[j], high[i])
        low = high
    cap = foot + Vec3(0, bands[-1][2], 0)
    for i in range(sectors):
        city.triangle("sheet", cap, low[i], low[(i + 1) % sectors])


def _tank_group(
    city: BlockModel, x: float, z: float, ground: Callable[[float, float], float], rng: random.Random
) -> None:
    """Add two large tanks and a small one, joined by pipes."""
    feet = []
    for dx, dz, radius, height, holed in (
        (-1.7, 1.5, 1.6, 2.6, False),
        (1.8, 0.9, 1.5, 2.2, True),
        (0.1, -2.2, 1.2, 3.1, False),
    ):
        foot = Vec3(x + dx, ground(x + dx, z + dz) + 0.1, z + dz)
        _storage_tank(city, foot, radius, height, holed=holed)
        feet.append(foot)
    for start, end in ((feet[0], feet[1]), (feet[1], feet[2]), (feet[2], feet[0])):
        _bar(city, "steel", start + Vec3(0, 0.6, 0), end + Vec3(0, 0.6, 0), 0.24)
    _heap(city, feet[1] + Vec3(0.3, 0, 1.8), 1.0, 0.35, ground, rng)


def _pressure_cabins(city: BlockModel, junction: float, ground: Callable[[float, float], float]) -> None:
    """Line up the cabins and their narrow passageways along the original landing strip."""
    scale = MOON_BUILDING_SCALE
    for side in (-1, 1):
        x = side * 9.0
        for z in (junction + 22, junction + 10):
            y = ground(x, z)
            _pressure_cabin(city, x, y, z, breached=side if side == 1 and z == junction + 10 else 0)
            if z == junction + 22:
                length = 12 - 7 * scale
                city.box("concrete", (x, y + 0.36 * scale, z - 6), (1.8 * scale, 1.5 * scale, length))


def _scatter_debris(
    city: BlockModel, junction: float, radius: float, ground: Callable[[float, float], float], rng: random.Random
) -> None:
    """Strew chunks and bent beams between the buildings, and a few over the street."""
    street = 4.0
    for _ in range(420):
        angle, away = rng.uniform(0, math.tau), radius * 1.12 * math.sqrt(rng.random())
        x, z = math.cos(angle) * away, junction + math.sin(angle) * away
        paved = abs(x) < street
        if paved and rng.random() < 0.45:  # noqa: PLR2004
            continue
        size = 0.1 + 0.55 * rng.random() ** 4
        y = 0.23 if paved else ground(x, z)
        _chunk(city, rng.choice(("rubble", "rubble", "stained", "char", "concrete", "sheet")), Vec3(x, y, z), size, rng)
        if not paved and rng.random() < 0.12:  # noqa: PLR2004
            way = Vec3(rng.uniform(-1, 1), rng.uniform(0.05, 0.7), rng.uniform(-1, 1)).normalize()
            _bar(city, rng.choice(("rust", "steel")), Vec3(x, y, z), Vec3(x, y, z) + way * rng.uniform(1, 2.6), 0.12)


def build_moon_city(ridges: Sequence[CraterRidge]) -> SolidModel:
    """Bake the whole settlement into one draw, leaving a low corridor down the middle."""
    city = BlockModel(PALETTE)
    rng = random.Random(73)  # noqa: S311

    # Only the main street is paved. Leave gaps in the kerbs for traffic crossing the dust.
    junction = MOON_ROOF[2] + 10
    radius = 29.0
    impact = junction + 10
    _bombed_pavement(city, impact)
    city.box("road", (-2.75, 0.08, impact), (2.5, 0.3, 8))
    for start, end in ((junction - 28, impact - 4), (impact + 4, junction + 28)):
        city.box("road", (0, 0.08, (start + end) / 2), (8, 0.3, end - start))
    for side in (-1, 1):
        for edge in (-3.8, 3.8):
            if side > 0 and edge > 0:
                city.box("concrete", (edge, 0.23, impact - 5), (0.32, 0.18, 2))
                city.box("concrete", (edge, 0.23, impact + 11), (0.32, 0.18, 14))
                continue
            city.box("concrete", (edge, 0.23, junction + side * 16), (0.32, 0.18, 24))
        for offset in range(2, 28, 4):
            mark_z = junction + side * offset
            if mark_z != impact:
                city.box("paint", (0, 0.24, mark_z), (0.18, 0.04, 2))

    def ground(x: float, z: float) -> float:
        return moon_terrain_height(x, z, ridges)

    _pressure_cabins(city, junction, ground)
    storeys = round((MOON_ROOF[1] - SLAB) / STOREY)
    _building(city, MOON_ROOF, (2.7 * MOON_BUILDING_SCALE, 3 * MOON_BUILDING_SCALE), storeys, (8, 1.0, 1), rng)
    _heap(city, Vec3(MOON_ROOF[0] + 2.6, 0, MOON_ROOF[2] + 3.2), 1.9, 0.9, ground, rng)

    for side in (-1, 1):
        for block in (-22, -10, 10, 22):
            for lane in (9, 17, 25):
                if math.hypot(lane, block) > radius:
                    continue
                x, z = side * float(lane), junction + block
                if lane == abs(MOON_ROOF[0]) and (block > 0 or (x, z) == (MOON_ROOF[0], MOON_ROOF[2])):
                    continue  # The pressure cabins and the surviving tower occupy these lots.
                x += rng.uniform(-0.5, 0.5)
                z += rng.uniform(-0.8, 0.8)
                if (side, block, lane) in TANK_LOTS:
                    _tank_group(city, x, z, ground, rng)
                    continue
                half = (rng.uniform(1.7, 2.7), rng.uniform(1.9, 3.4))
                storeys = rng.choice(next(choices for limit, choices in SKYLINE if math.hypot(lane, block) < limit))
                hand = rng.choice((-1, 1))
                corners = [ground(x + dx * half[0], z + dz * half[1]) for dx in (-1, 1) for dz in (-1, 1)]
                foot, base = min(corners) - 0.3, min(min(corners) + 0.6, max(corners) + 0.1)  # Dug into a slope
                city.box("stained", (x, (foot + base) / 2, z), (2 * half[0] + 0.3, base - foot, 2 * half[1] + 0.3))
                place = (x, base + storeys * STOREY + SLAB, z)
                depth = rng.choice((0.0, 0.7, 0.9, 1.0))  # Some have only lost their windows
                _building(city, place, half, storeys, (rng.randint(storeys // 2, storeys), depth, hand), rng)
                _rooftop(city, place, half, hand, rng)
                if depth:
                    spill = Vec3(x + hand * half[0], 0, z + half[1])
                    _heap(city, spill, rng.uniform(1.2, 1.8), rng.uniform(0.4, 0.8), ground, rng)

    for x, z, roll in (
        (-2.3, junction - 5.0, 0.0),
        (1.9, junction + 21.0, 0.1),
        (13.0, junction + 1.5, -0.2),
        (-15.0, junction, 0.9),
    ):
        _burnt_rover(city, x, max(0.2, ground(x, z)), z, roll)
    _scatter_debris(city, junction, radius, ground, rng)
    return city.build()
