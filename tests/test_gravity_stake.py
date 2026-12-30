# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import random

import pytest
from pyglet.math import Vec3, Vec4

from dswarm.geometry import ROCK_PERCHES, STAKE_FACES, choose_stake_face, compute_rock_face_pose
from dswarm.gravity_stake import (
    HALO_LEVELS,
    HALO_OPACITY,
    STAKE_SIZE_RANGE,
    build_gravity_halo,
    build_gravity_stake,
    gravity_stake_matrix,
    halo_level,
)
from dswarm.world import GameWorld


def test_stake_is_a_closed_low_solid_with_outward_faces() -> None:
    model = build_gravity_stake()
    points = [Vec3(*model.positions[i : i + 3]) for i in range(0, len(model.positions), 3)]
    volume = sum(
        points[a].dot(points[b].cross(points[c])) / 6.0 for a, b, c in zip(*[iter(model.indices)] * 3, strict=True)
    )
    assert volume > 0.0
    for i in range(0, len(model.indices), 3):
        a, b, c = (points[j] for j in model.indices[i : i + 3])
        center = (a + b + c) * (1.0 / 3.0)
        normal = (b - a).cross(c - a)
        side = Vec3(center.x, 0.0, center.z)
        flat = max(abs(a.y - b.y), abs(b.y - c.y)) < 1e-6
        assert flat or normal.dot(side) > 0.0
    assert max(p.y for p in points) < 0.6


def test_halo_is_faint_and_surrounds_the_stake_without_touching_it() -> None:
    positions, colors = build_gravity_halo()
    assert len(positions) // 3 == len(colors) // 4
    assert max(colors[3::4]) < HALO_OPACITY / 2
    stake = build_gravity_stake().positions
    stake_radius = max(math.hypot(stake[i], stake[i + 2]) for i in range(0, len(stake), 3))
    assert min(math.hypot(positions[i], positions[i + 2]) for i in range(0, len(positions), 3)) > stake_radius
    levels = [halo_level(t * 0.1, 0.0) for t in range(100)]
    assert HALO_LEVELS[0] <= min(levels) < max(levels) <= HALO_LEVELS[1]


def test_stake_turns_with_its_rock_and_keeps_a_modest_size() -> None:
    face = choose_stake_face(random.Random(1))
    scale = Vec3(9.0, 8.0, 8.5)
    for rot_x, rot_y in ((0.0, 0.0), (1.2, -2.0)):
        matrix = gravity_stake_matrix(Vec3(1, 2, 3), rot_x, rot_y, scale, 8.5, face)
        foot, normal, _ = compute_rock_face_pose(Vec3(1, 2, 3), rot_x, rot_y, scale, face)
        base = matrix @ Vec4(0.0, 0.0, 0.0, 1.0)
        tip = matrix @ Vec4(0.0, 1.0, 0.0, 1.0)
        assert (Vec3(base.x, base.y, base.z) - foot).length() < 1e-4
        up = Vec3(tip.x - base.x, tip.y - base.y, tip.z - base.z)
        assert up.length() == pytest.approx(STAKE_SIZE_RANGE[1], abs=1e-4)
        assert up.normalize().dot(normal) == pytest.approx(1.0, abs=1e-4)


def test_every_floating_rock_has_a_stake_away_from_the_crabs() -> None:
    assert not set(STAKE_FACES) & set(ROCK_PERCHES)
    asteroid = [m.stake_face for m in GameWorld(stage="asteroid").meteors]
    planet = [o.stake_face for o in GameWorld(stage="planet").obstacles if o.kind == "rock"]
    stronghold = GameWorld(stage="stronghold")
    stronghold.stronghold_stage.spawn_descent_gauntlet(1)
    shaft = [o.stake_face for o in stronghold.obstacles if o.kind == "rock"]
    for faces in (asteroid, planet, shaft):
        assert faces
        assert all(face in STAKE_FACES for face in faces)
        assert len(set(faces)) > 1
