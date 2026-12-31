# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools
import math

from pyglet.math import Vec3

from dswarm.far_fleet import (
    CRAFT_PER_GROUP,
    FAR_GROUPS,
    SLOTS,
    build_far_group_mesh,
    craft_place,
    far_fleet_view,
    group_place,
)
from dswarm.world import GameWorld

VIEW_FAR = 2200.0  # Of the camera in the fleet stage


def test_formations_are_like_that_of_the_first_warship() -> None:
    world = GameWorld(stage="fleet")
    lead = world.station_cylinders[0]
    ships = {
        (round(c.center_u - lead.center_u), round(c.center_v - lead.center_v)) for c in (lead, *world.fleet_formation)
    }
    assert {(round(slot.x), round(slot.y)) for slot in SLOTS} == ships


def test_formations_are_scattered_far_away_and_clear_of_the_middle_even_in_a_long_fight() -> None:
    distances = sorted(group.ahead for group in FAR_GROUPS)
    assert distances[0] >= 10000.0
    assert distances[-1] > 1.8 * distances[0]
    for time in range(0, 900, 20):
        for group in FAR_GROUPS:
            place = group_place(group, float(time))
            assert place.z > 2500.0
            assert math.hypot(place.x, place.y) / place.z > 0.15


def test_formations_move_slowly_but_do_not_stand_still() -> None:
    for group in FAR_GROUPS:
        places = [group_place(group, float(time)) for time in range(0, 180, 10)]
        views = [(p.x / p.z, p.y / p.z) for p in places]
        assert math.dist(views[0], views[-1]) > 0.02
        assert all(math.dist(a, b) < 0.06 for a, b in itertools.pairwise(views))


def test_small_craft_never_jump_while_they_are_lit() -> None:
    for group in range(len(FAR_GROUPS)):
        for craft in range(CRAFT_PER_GROUP):
            flight = [craft_place(group, craft, frame / 30.0) for frame in range(1200)]
            for (before, light_before), (place, light) in itertools.pairwise(flight):
                if min(light, light_before) > 0.05:
                    assert (place - before).length() < 10.0


def test_everything_keeps_its_place_around_the_eye_and_within_the_view() -> None:
    course = Vec3(0.0, -0.22, -0.975).normalize()
    shift = Vec3(10.0, -500.0, -2000.0)
    near = far_fleet_view(30.0, Vec3(0.0, 0.0, 0.0), course)
    far = far_fleet_view(30.0, shift, course)
    assert len(near.groups) == len(far.groups) == len(FAR_GROUPS)
    for (a, _), (b, _) in zip(near.groups, far.groups, strict=True):
        middle = Vec3(*a.column(3)[:3])
        assert (Vec3(*b.column(3)[:3]) - middle - shift).length() < 0.01
        assert 0.0 < middle.dot(course) < VIEW_FAR - 100.0
    for flash, moved in zip(near.lights.flashes, far.lights.flashes, strict=True):
        assert (moved.position - flash.position - shift).length() < 0.01


def test_faces_of_a_ship_are_few_and_turned_outward() -> None:
    mesh = build_far_group_mesh()
    assert mesh.vertex_count == len(SLOTS) * 12 * 3
    points = [Vec3(*mesh.positions[i : i + 3]) for i in range(0, 12 * 9, 3)]
    middle = SLOTS[0] + Vec3(0.0, 0.0, -50.0)
    for a, b, c in zip(points[::3], points[1::3], points[2::3], strict=True):
        assert (b - a).cross(c - a).dot(a - middle) > 0.0
