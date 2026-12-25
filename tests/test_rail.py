# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

from pyglet.math import Vec3

from dswarm.rail import RailNode, RailPath, build_asteroid_rail, build_prototype_rail, build_space_rail, planet_course_s


def test_space_and_asteroid_rails_are_smooth_and_orthonormal() -> None:
    for rail in (build_space_rail(), build_asteroid_rail()):
        assert rail.total_length > 600.0
        for step in range(20):
            s = (step / 19.0) * rail.total_length
            frame = rail.sample(s)
            assert math.isclose(frame.forward.length(), 1.0, abs_tol=1e-4)
            assert abs(frame.forward.dot(frame.right)) < 1e-4
            assert abs(frame.forward.dot(frame.up)) < 1e-4


def test_rail_frames_are_orthonormal_and_three_act_profile() -> None:
    rail = build_prototype_rail()
    assert rail.total_length > 750.0

    for step in range(25):
        s = (step / 24.0) * rail.total_length
        frame = rail.sample(s)
        assert math.isclose(frame.forward.length(), 1.0, abs_tol=1e-4)
        assert math.isclose(frame.right.length(), 1.0, abs_tol=1e-4)
        assert math.isclose(frame.up.length(), 1.0, abs_tol=1e-4)
        assert abs(frame.forward.dot(frame.right)) < 1e-4
        assert abs(frame.forward.dot(frame.up)) < 1e-4
        assert frame.forward.z < -0.45

    # Act 1: Atmospheric entry descends steeply from high orbit
    entry = rail.sample(planet_course_s(rail, 0.05))
    assert entry.forward.y < -0.35

    # Act 2: Extended cruise across the vast near-flat planetary plains is nearly level
    plains_mid = rail.sample(planet_course_s(rail, 0.62))
    assert abs(plains_mid.forward.y) < 0.12
    assert 12.0 < plains_mid.position.y < 26.0

    # Act 3: Final plunge dives down into the underground base shaft
    dive = rail.sample(planet_course_s(rail, 0.985))
    assert dive.forward.y < -0.35


def test_rail_vertical_plunge_stays_twist_free() -> None:
    rail = RailPath(
        [
            RailNode(Vec3(0.0, 200.0, 0.0)),
            RailNode(Vec3(0.0, 100.0, -2.0)),
            RailNode(Vec3(0.0, 0.0, -4.0)),
        ],
        closed=False,
    )
    frame = rail.sample(100.0)
    assert frame.forward.y < -0.99
    assert math.isclose(frame.right.x, 1.0, abs_tol=1e-2)
    assert abs(frame.forward.dot(frame.up)) < 1e-4


def test_prototype_rail_descends_from_orbit_to_planet_pit() -> None:
    rail = build_prototype_rail()
    first = rail.sample(0.0)
    last = rail.sample(rail.total_length)
    assert first.position.y > 4000.0
    assert last.position.y < -15.0
    assert last.position.z < -700.0
    u_halves = [f.u_half for f in rail.sample_frames]
    assert min(u_halves) < 7.5
    assert max(u_halves) > 11.0
