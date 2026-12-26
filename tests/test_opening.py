# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from unittest.mock import patch

from pyglet.math import Mat4, Vec3, Vec4

from dswarm import opening
from dswarm.input import InputState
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


def _on_carrier(frame: opening.LaunchFrame, matrix: Mat4) -> Vec3:
    return Vec3(*((~frame.carrier) @ Vec4(*_position(matrix), 1))[:3])


def test_six_ships_come_out_of_their_lifts_level_with_the_deck() -> None:
    world = GameWorld(stage="space")
    for t in (0, opening.DECK_CUT, 4.4):
        frame = opening.launch_frame(world, t)
        assert len(frame.ships) == 6
        for i, matrix in enumerate(frame.ships):
            lift = frame.part(f"lift_{(-i) % 6 + 1:02}")
            angle = -math.tau * i / 6
            local = Vec4(opening.DECK_RADIUS * math.sin(angle), opening.DECK_RADIUS * math.cos(angle), 35, 1)
            assert (_position(matrix) - Vec3(*(lift @ local)[:3])).length() < 1e-5
    moved = False
    for step in range(200):
        frame = opening.launch_frame(world, opening.DECK_CUT + step * (opening.LAUNCH - opening.DECK_CUT) / 200)
        for matrix in frame.ships:
            x, y, z = _on_carrier(frame, matrix)
            if z < 35 - 1e-3:
                # Neither climbs nor sinks on the way to the shuttle
                assert math.isclose(math.hypot(x, y), opening.DECK_RADIUS, abs_tol=1e-3)
            if 30 < z < 34:
                moved = True
                assert frame.lift == 0
                assert frame.door > 0.75  # The gap is wider than the wings
    assert moved


def test_clamps_carry_the_ships_to_the_lip_and_stay_there() -> None:
    world = GameWorld(stage="space")
    rest = opening.launch_frame(world, opening.LAUNCH)
    assert rest.clamp == 0
    for step in range(300):
        t = opening.LAUNCH + step / 100
        frame = opening.launch_frame(world, t)
        distance = opening.travel(t)
        ship = _on_carrier(frame, frame.ships[0])
        if t <= opening.BOW_CUT:
            assert math.isclose(ship.z, 24 - distance, abs_tol=1e-3)
        if distance <= opening.RELEASE_START:
            assert frame.clamp == 0
        if distance <= opening.BRAKE_START:
            assert math.isclose(frame.carriage, distance)
        else:
            assert frame.clamp == 1  # Open before the carriage falls behind the wings
            assert frame.carriage <= opening.CLAMP_STOP
    assert frame.carriage == opening.CLAMP_STOP
    # The carriages come to rest on the deck
    clamp = (~frame.carrier) @ frame.part("clamp_01_port") @ Vec4(0, 16.4, 24 - 0.96, 1)
    assert -36.5 < clamp.z < -34


def test_opening_ends_with_the_squadron_flying_away_without_simulating_combat() -> None:
    world = GameWorld(stage="space")
    before = world.squadron_after_stage()
    for i in range(int(opening.DURATION * 30)):
        frame = opening.launch_frame(world, i / 30)
        assert (frame.target - frame.eye).cross(frame.up).length() > 0
    dash, end = (opening.launch_frame(world, t) for t in (opening.DASH, opening.DURATION))
    assert world.elapsed == 0
    assert world.squadron_after_stage() == before
    for near, far in zip(dash.ships, end.ships, strict=True):
        assert (_position(far) - end.eye).length() > (_position(near) - dash.eye).length() + 100


def test_ships_arrive_in_the_first_stage_from_behind_the_camera() -> None:
    world = GameWorld(stage="space")
    camera_back = (world.player.world_pos - world.camera.position).dot(world.player.forward)
    for index in range(opening.SHIP_COUNT):
        offsets = [opening.arrival_offset(step * opening.ARRIVAL / 100, index) for step in range(101)]
        assert offsets[0] > camera_back + 5
        assert offsets == sorted(offsets, reverse=True)
        assert math.isclose(offsets[-1], 0, abs_tol=1e-9)


def test_no_fight_starts_while_the_ships_arrive() -> None:
    world = GameWorld(stage="space")
    while world.elapsed < opening.ARRIVAL:
        world.update(1 / 60, InputState())
        assert not world.projectiles
        assert not world.lasers
        near = [enemy.position for enemy in world.enemies if enemy.active] + [b.position for b in world.beacons]
        assert all((position - world.player.world_pos).length() > 10 for position in near)
    assert not world.damage_log
