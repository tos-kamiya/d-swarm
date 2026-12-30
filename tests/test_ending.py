# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING
from unittest.mock import patch

from pyglet.math import Mat4, Vec3

from dswarm import ending
from dswarm.entities import Beacon, Enemy, StationTurret
from dswarm.main import SAMPLE_RESULTS, main
from dswarm.squadron import SquadronState, StageResult
from dswarm.tuning import STAGE_ORDER
from dswarm.world import GameWorld

ALL = (1, 2, 3, 4, 5)

if TYPE_CHECKING:
    from pathlib import Path


def _position(matrix: Mat4) -> Vec3:
    return Vec3(*matrix[12:15])


def _nose(matrix: Mat4) -> Vec3:
    return Vec3(*matrix[8:11]) * -1.0


def test_the_movies_can_be_played_alone(settings_file: Path) -> None:
    with patch("dswarm.main.GameWindow") as window, patch("pyglet.app.run"):
        sound = {"volume": 100, "settings_file": settings_file}
        main(["--opening"])
        window.assert_called_with(
            stage="space", play_opening=False, debug=False, movie="opening", movie_wingmen=5, **sound
        )
        main(["--ending", "--wingmen", "2"])
        window.assert_called_with(
            stage="space", play_opening=False, debug=False, movie="ending", movie_wingmen=2, **sound
        )


def test_every_instant_has_a_valid_view_and_all_ships_that_are_left() -> None:
    for slots in ((), (3,), (1, 2, 4, 5), ALL):
        for step in range(round(ending.duration(slots) * 30)):
            t = step / 30
            frame = ending.ending_frame(t, slots)
            assert (frame.target - frame.eye).normalize().cross(frame.up.normalize()).length() > 0.01
            assert 0 <= frame.white <= 1
            assert 0 <= frame.black <= 1
            assert all(0 < blast.age < 1 for blast in frame.blasts)
            if t >= ending.TURN_CUT:
                assert [slot for slot, _ in frame.ships] == [0, *slots]


def test_lost_wingmen_leave_gaps_in_the_ring() -> None:
    whole = dict(ending.ending_frame(31.0, ALL).ships)
    rest = dict(ending.ending_frame(31.0, (2, 5)).ships)
    for slot, matrix in rest.items():
        assert (_position(matrix) - _position(whole[slot])).length() < 1e-6


def test_the_ships_pull_up_and_then_climb_until_they_are_in_orbit() -> None:
    start = ending.ending_frame(ending.TURN_CUT, ALL)
    assert all(abs(_nose(matrix).y) < 1e-6 for _, matrix in start.ships)
    cuts = (*(ending.SHAFT_CUT, ending.DOME_CUT, ending.HALL_CUT, ending.PLAIN_CUT), ending.CLIMB_CUT, ending.ORBIT_CUT)
    for begin, end in pairwise(cuts):
        heights = []
        for step in range(50):
            _, player = ending.ending_frame(begin + (end - begin) * step / 50, ALL).ships[0]
            assert _nose(player).y > 0.7
            heights.append(_position(player).y)
        assert heights == sorted(heights)


def test_the_way_home_leads_to_the_left_and_then_into_the_screen() -> None:
    def on_screen(t: float) -> tuple[float, float]:
        frame = ending.ending_frame(t, ALL)
        view = (frame.target - frame.eye).normalize()
        nose = _nose(frame.ships[0][1])
        assert abs(nose.y) < 0.1  # Level
        return nose.dot(view.cross(frame.up).normalize()), nose.dot(view)

    aside, _ = on_screen(ending.ORBIT_CUT + 1.0)
    assert aside < -0.9
    aside, ahead = on_screen(ending.orbit_time(ALL))
    assert abs(aside) < 0.05
    assert ahead > 0.9
    for t in (ending.orbit_time(ALL), ending.duration(ALL)):
        frame = ending.ending_frame(t, ALL)
        assert (frame.target - frame.eye).normalize().dot(frame.sun_dir) < -0.8  # The sun is behind the camera


def test_the_other_squadrons_head_home_in_rings_of_their_own() -> None:
    assert not ending.ending_frame(ending.ORBIT_CUT - 0.1, ALL).allies
    leave = ending.orbit_time(ALL)
    departures = [squadron.departure for squadron in ending.HOMEWARD_SQUADRONS]
    assert len(set(departures)) == len(departures)
    for t in (ending.ORBIT_CUT, leave, leave + 2.0):
        frame = ending.ending_frame(t, ALL)
        player = _position(frame.ships[0][1])
        rest = list(frame.allies)
        for squadron in ending.HOMEWARD_SQUADRONS:
            ships, rest = rest[: squadron.ships], rest[squadron.ships :]
            places = [_position(matrix) for matrix, _ in ships]
            assert all(_nose(matrix).dot(ending.HOME) > 0.999 for matrix, _ in ships)
            assert len({burn for _, burn in ships}) == 1  # All engines at once
            assert max(abs((place - places[0]).dot(ending.HOME)) for place in places) < 0.01
            # The corners of a hexagon are as far from their neighbors as from its middle
            nearest = min((a - b).length() for a, b in pairwise(places))
            assert math.isclose(nearest, max((a - b).length() for a, b in pairwise(places)), abs_tol=0.01)
            assert 9.9 < nearest < 14.1
            assert min((place - player).length() for place in places) > 60
        assert not rest


def test_the_sun_rises_and_the_squadron_leaves_the_camera_behind() -> None:
    assert ending.ending_frame(ending.PLAIN_CUT, ALL).sun_dir.y < 0
    assert ending.ending_frame(ending.CLIMB_CUT, ALL).sun_dir.y > 0
    leave, end = ending.orbit_time(ALL), ending.duration(ALL)
    near, far = (ending.ending_frame(t, ALL) for t in (leave, end - 0.01))
    for (_, a), (_, b) in zip(near.ships, far.ships, strict=True):
        assert (_position(b) - far.eye).length() > (_position(a) - near.eye).length() + 100
    assert math.isclose(far.black, 1, abs_tol=1e-6)
    assert ending.duration(()) > ending.duration(ALL)


def test_the_towers_stand_where_they_were_in_the_game_and_fall_clear_of_the_ships() -> None:
    fought_between = [pillar.base for pillar in GameWorld(stage="stronghold").cover_pillars]
    assert len(fought_between) == len(ending.TOWERS) + 4
    assert all(min((a - b).length() for b in fought_between) < 1e-6 for a in ending.TOWERS)
    assert min(math.hypot(base.x, base.z) for base in ending.TOWERS) > 35
    start = ending.ending_frame(ending.HALL_CUT, ALL).towers
    assert all(matrix[5] > 0.999 for matrix in start)  # Upright
    for step in range(40):
        towers = ending.ending_frame(ending.HALL_CUT + step * 0.07, ALL).towers
        for matrix in towers:
            top = _position(matrix) + Vec3(*matrix[4:7]) * 34.0
            assert math.hypot(top.x, top.z) > 20
    assert any(matrix[5] < 0.5 for matrix in towers)
    assert any(matrix[5] > 0.999 for matrix in towers)


def test_the_result_of_a_stage_counts_every_kind_of_target_once() -> None:
    kinds = set()
    for stage in STAGE_ORDER:
        world = GameWorld(stage=stage, squadron=SquadronState(score=5000))
        assert world.stage_result == StageResult(stage, 0, 0)
        targets: list[Enemy | Beacon | StationTurret] = [*world.enemies[:3], *world.beacons[:1], *world.turrets[:1]]
        targets += [enemy for enemy in world.enemies if enemy.kind == "tank"][:1]
        targets = list({id(target): target for target in targets}.values())
        for number, target in enumerate(targets, start=1):
            kinds.add(target.kind if isinstance(target, Enemy) else type(target).__name__)
            world.damage.damage_target(target, damage=1000, from_wingman=number % 2 == 0)
            assert world.stage_result.destroyed == number
        assert world.stage_result.score == world.player.score - 5000
    assert {"tank", "Beacon", "StationTurret"} <= kinds


def test_the_sample_of_the_result_has_all_stages() -> None:
    assert [result.stage for result in SAMPLE_RESULTS] == list(STAGE_ORDER)
