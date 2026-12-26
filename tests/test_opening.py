# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from unittest.mock import patch

from pyglet.math import Mat4, Vec3, Vec4

from dswarm import opening
from dswarm.main import main
from dswarm.world import GameWorld


def test_explicit_stage_bypasses_the_opening() -> None:
    with patch("dswarm.main.GameWindow") as window, patch("pyglet.app.run"):
        main([])
        window.assert_called_with(stage="space", play_opening=True)
        main(["--stage", "space"])
        window.assert_called_with(stage="space", play_opening=False)
        main(["--stage", "moon"])
        window.assert_called_with(stage="moon", play_opening=False)


def _position(matrix: Mat4) -> Vec3:
    return Vec3(*matrix[12:15])


def test_six_ships_ride_their_lifts_then_pass_through_the_coils() -> None:
    world = GameWorld(stage="space")
    for t in (0, opening.DECK_CUT, 4.4):
        frame = opening.launch_frame(world, t)
        assert len(frame.ships) == 6
        for i, matrix in enumerate(frame.ships):
            lift = frame.part(f"lift_{(-i) % 6 + 1:02}")
            angle = -math.tau * i / 6
            local = Vec4(19.35 * math.sin(angle), 19.35 * math.cos(angle), 35, 1)
            assert (_position(matrix) - Vec3(*(lift @ local)[:3])).length() < 1e-5
    for rail_z in (5, -12, -27, -36.5):
        t = opening.LAUNCH + opening.RAIL_TIME * math.sqrt((24 - rail_z) / opening.RAIL_LENGTH)
        frame = opening.launch_frame(world, t)
        assert frame.clamp == 1
        for matrix in frame.ships:
            x, y, z, _ = (~frame.carrier) @ Vec4(*_position(matrix), 1)
            assert math.isclose(z, rail_z, abs_tol=1e-4)
            assert 16.5 < math.hypot(x, y) < 19.5


def test_opening_joins_the_initial_camera_and_formation_without_simulating_combat() -> None:
    world = GameWorld(stage="space")
    before = world.squadron_after_stage()
    for i in range(int(opening.DURATION * 30)):
        frame = opening.launch_frame(world, i / 30)
        assert (frame.target - frame.eye).cross(frame.up).length() > 0
    end = opening.launch_frame(world, opening.DURATION)
    assert world.elapsed == 0
    assert world.squadron_after_stage() == before
    assert (end.eye - world.camera.position).length() < 1e-5
    assert (end.target - world.camera.target).length() < 1e-5
    for matrix, destination in zip(
        end.ships, [world.player.world_pos, *(wm.position for wm in world.wingmen)], strict=True
    ):
        assert (_position(matrix) - destination).length() < 1e-5
