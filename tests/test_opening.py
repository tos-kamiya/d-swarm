# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from itertools import combinations, pairwise
from typing import TYPE_CHECKING
from unittest.mock import patch

from pyglet.math import Mat4, Vec3, Vec4

from dswarm import opening
from dswarm.graphics import NEAR_LIGHTS, build_mars_mesh, build_phobos_mesh
from dswarm.input import InputState
from dswarm.main import main, stage_title
from dswarm.tuning import STAGE_ORDER
from dswarm.world import GameWorld

if TYPE_CHECKING:
    from pathlib import Path


def test_explicit_stage_bypasses_the_opening(settings_file: Path) -> None:
    with patch("dswarm.main.GameWindow") as window, patch("pyglet.app.run"):
        main([])
        plain = {"debug": False, "movie": None, "movie_wingmen": 5, "volume": 100, "settings_file": settings_file}
        window.assert_called_with(stage="space", play_opening=True, **plain)
        main(["--stage", "space"])
        window.assert_called_with(stage="space", play_opening=False, **plain)
        main(["--stage", "moon"])
        window.assert_called_with(stage="moon", play_opening=False, **plain)
        main(["--stage", "moon", "--debug"])
        window.assert_called_with(stage="moon", play_opening=False, **{**plain, "debug": True})


def _position(matrix: Mat4) -> Vec3:
    return Vec3(*matrix[12:15])


def _on_carrier(frame: opening.LaunchFrame, matrix: Mat4) -> Vec3:
    return Vec3(*((~frame.carrier) @ Vec4(*_position(matrix), 1))[:3])


def test_static_carrier_parts_share_the_carrier_transform() -> None:
    frame = opening.launch_frame(GameWorld(stage="space"), 1.0)
    origin = Vec4(0.0, 0.0, 0.0, 1.0)
    carrier_origin = frame.carrier @ origin
    for part in ("hull_00", "hull_05", "hatch_01_port"):
        assert frame.part(part) @ origin == carrier_origin


def test_both_waves_come_out_of_the_lifts_level_with_the_deck() -> None:
    world = GameWorld(stage="space")
    for wave in range(2):
        later = wave * opening.WAVE_INTERVAL
        ships = range(3 * wave, 3 * wave + 3)
        for t in (opening.DECK_CUT + later, 4.45 + later):
            frame = opening.launch_frame(world, t)
            assert len(frame.ships) == 6
            for i in ships:
                lift = frame.part(f"lift_{(-i) % 3 + 1:02}")
                angle = -math.tau * (i % 3) / 3
                local = Vec4(opening.DECK_RADIUS * math.sin(angle), opening.DECK_RADIUS * math.cos(angle), 35, 1)
                assert (_position(frame.ships[i]) - Vec3(*(lift @ local)[:3])).length() < 1e-4
        moved = False
        for step in range(200):
            start = opening.DECK_CUT + later
            frame = opening.launch_frame(world, start + step * (opening.LAUNCHES[wave] - start) / 200)
            for i in ships:
                x, y, z = _on_carrier(frame, frame.ships[i])
                if z < 35 - 1e-3:
                    # Neither climbs nor sinks on the way to the shuttle
                    assert math.isclose(math.hypot(x, y), opening.DECK_RADIUS, abs_tol=1e-3)
                if 30 < z < 34:
                    moved = True
                    assert abs(frame.lift) < 1e-9
        assert moved


def test_the_second_wave_stays_out_of_sight_until_the_lifts_are_down_again() -> None:
    world = GameWorld(stage="space")
    for step in range(100):
        frame = opening.launch_frame(world, step * 7.5 / 100)
        for matrix in frame.ships[3:]:
            x, y, _ = _on_carrier(frame, matrix)
            assert math.hypot(x, y) < 12.5  # Below the deck, at 16


def test_the_clamps_are_back_and_open_before_they_grip_the_second_wave() -> None:
    world = GameWorld(stage="space")
    for step in range(100):
        t = opening.CRUISE_CUT + step * (opening.LAUNCHES[1] - opening.CRUISE_CUT) / 100
        frame = opening.launch_frame(world, t)
        if frame.carriage > 1e-9:
            assert math.isclose(frame.clamp, 1)


def test_the_second_wave_is_first_shown_on_its_way_along_the_rails() -> None:
    assert opening.CRUISE_CUT < opening.LAUNCHES[1] < opening.SECOND_CHASE_CUT < opening.CLEARS[1]
    # Still behind the first coil frame, 19 m from the shuttle
    assert 5 < opening.travel(opening.SECOND_CHASE_CUT, 1) < 19


def test_lights_close_to_the_decks_fit_the_shader_and_follow_the_launch() -> None:
    world = GameWorld(stage="space")
    most = 0
    for step in range(round(opening.DURATION * 50)):
        t = step / 50
        frame = opening.launch_frame(world, t)
        lights = opening.near_lights(t, frame)
        most = max(most, len(lights))
        assert all(light.reach > 0 and min(light.color) >= 0 for light in lights)
        if t < opening.LAUNCHES[0] - 1.3:
            assert not lights
    assert opening.DECK_COUNT < most <= NEAR_LIGHTS


def test_the_camera_rides_along_the_first_deck_only_during_both_launches() -> None:
    world = GameWorld(stage="space")
    for step in range(round(opening.DURATION * 20)):
        t = step / 20
        frame = opening.launch_frame(world, t)
        eye = (~frame.carrier) @ Vec4(*frame.eye, 1)
        is_close = abs(eye.x) < 0.5 and 16 < eye.y < 19.5
        assert opening.rides_along(t) == is_close


def test_coil_frames_flash_one_after_the_other_as_each_wave_passes() -> None:
    for wave, launch in enumerate(opening.LAUNCHES):
        peaks = []
        for i, place in enumerate(opening.COIL_FRAMES):
            # The launch goes evenly faster along the rails
            t = launch + opening.RAIL_TIMES[wave] * math.sqrt(place / opening.RAIL_LENGTH)
            flashes = opening.coil_flashes(t)
            assert math.isclose(flashes[i], 1, abs_tol=1e-6)
            assert flashes.index(max(flashes)) == i
            peaks.append(t)
        assert peaks == sorted(peaks)
    assert not any(opening.coil_flashes(opening.LAUNCHES[0]))
    assert not any(opening.coil_flashes(opening.DURATION))


def test_sparks_fly_behind_the_carriages_only_while_they_carry_ships() -> None:
    for t in (opening.LAUNCHES[0], opening.CRUISE_CUT + 0.5, opening.LAUNCHES[1] - 0.01, opening.DURATION):
        assert not opening.launch_sparks(t)
    for wave, clear in enumerate(opening.CLEARS):
        t = clear  # While they brake
        sparks = opening.launch_sparks(t)
        assert sparks
        assert sparks == opening.launch_sparks(t)
        assert len(sparks) > len(opening.launch_sparks(opening.LAUNCHES[wave] + 0.5))
        carriages = 24 - opening.carriage_distance(t)
        for spark in sparks:
            assert 0 <= spark.heat <= 1
            assert spark.head.z > carriages
            assert spark.head.y > 16


def test_clamps_carry_both_waves_to_the_lip_and_stay_on_the_deck() -> None:
    world = GameWorld(stage="space")
    for wave, launch in enumerate(opening.LAUNCHES):
        rest = opening.launch_frame(world, launch)
        assert math.isclose(rest.clamp, 0, abs_tol=1e-9)
        assert math.isclose(rest.carriage, 0, abs_tol=1e-9)
        for step in range(round((opening.CLEARS[wave] + 0.3 - launch) * 100)):
            t = launch + step / 100
            frame = opening.launch_frame(world, t)
            distance = opening.travel(t, wave)
            if t <= opening.CLEARS[wave]:
                assert math.isclose(_on_carrier(frame, frame.ships[3 * wave]).z, 24 - distance, abs_tol=1e-3)
            if distance <= opening.RELEASE_START:
                assert math.isclose(frame.clamp, 0, abs_tol=1e-9)
            if distance <= opening.BRAKE_START:
                assert math.isclose(frame.carriage, distance, abs_tol=1e-9)
            else:
                assert math.isclose(frame.clamp, 1)  # Open before the carriage falls behind the wings
                assert frame.carriage <= opening.CLAMP_STOP
        assert frame.carriage == opening.CLAMP_STOP
        # The carriages come to rest on the deck
        clamp = (~frame.carrier) @ frame.part("clamp_01_port") @ Vec4(0, 16.4, 24 - 0.96, 1)
        assert -36.5 < clamp.z < -34


def test_the_first_wave_cruises_slowly_and_the_second_one_catches_up_into_the_gaps() -> None:
    def speed(t: float, wave: int) -> float:
        return (opening.travel(t + 1e-4, wave) - opening.travel(t - 1e-4, wave)) / 2e-4

    before_second = opening.LAUNCHES[1]
    assert speed(before_second, 0) < 0.3 * speed(opening.CLEARS[0] - 0.01, 0)
    assert speed(opening.CLEARS[1] + 0.3, 1) > 4 * speed(opening.CLEARS[1] + 0.3, 0)
    times = [opening.CLEARS[1] + (opening.JOIN - opening.CLEARS[1]) * i / 100 for i in range(101)]
    leads = [opening.travel(t) - opening.travel(t, 1) for t in times]
    assert leads == sorted(leads, reverse=True)  # Never overshoots
    assert math.isclose(leads[-1], 0, abs_tol=1e-6)

    world = GameWorld(stage="space")
    frame = opening.launch_frame(world, opening.JOIN)
    spots = [_on_carrier(frame, matrix) for matrix in frame.ships]
    angles = sorted(math.degrees(math.atan2(p.x, p.y)) % 360 for p in spots)
    assert all(math.isclose(b - a, 60, abs_tol=0.1) for a, b in pairwise(angles))
    assert max(p.z for p in spots) - min(p.z for p in spots) < 1e-3
    for step in range(round(opening.DURATION * 20)):
        ships = [_position(m) for m in opening.launch_frame(world, step / 20).ships]
        if step / 20 > opening.CLEARS[1]:
            assert min((a - b).length() for a, b in combinations(ships, 2)) > 4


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


def test_phobos_looms_behind_the_carrier_and_hides_most_of_mars() -> None:
    mars, phobos = opening.body_direction(opening.MARS), opening.body_direction(opening.PHOBOS)
    frame = opening.launch_frame(GameWorld(stage="space"), 0)
    view = (frame.target - frame.eye).normalize()
    assert view.dot(phobos) > math.cos(math.radians(opening.PHOBOS[2]))
    apart = math.degrees(math.acos(mars.dot(phobos)))
    # The moon is flatter than a ball. The middle of Mars is behind it, but the rim is not
    assert apart < 0.8 * opening.PHOBOS[2]
    assert apart + opening.MARS[2] > 0.9 * opening.PHOBOS[2]
    for body, direction in ((opening.MARS, mars), (opening.PHOBOS, phobos)):
        matrix = opening.body_matrix(body, frame.eye, tilt=0.3, nod=0.2)
        assert (_position(matrix) - frame.eye - direction * opening.BODY_DISTANCE).length() < 1e-2


def test_mars_is_a_smooth_sphere_and_phobos_a_closed_lump() -> None:
    mars, phobos = build_mars_mesh(), build_phobos_mesh()
    assert mars.normals == mars.positions
    for mesh, low, high in ((mars, 0.999, 1.001), (phobos, 0.55, 1.15)):
        points = [Vec3(*mesh.positions[i : i + 3]) for i in range(0, len(mesh.positions), 3)]
        assert all(low < p.length() < high for p in points)
        for i in range(0, len(points), 3):
            a, b, c = points[i : i + 3]
            assert (b - a).cross(c - a).dot(a + b + c) > 0


def test_the_sun_lights_the_visible_ships_and_moves_its_shadow_map_by_whole_texels() -> None:
    world = GameWorld(stage="space")
    for step in range(round(opening.DURATION * 10)):
        frame = opening.launch_frame(world, step / 10)
        projection, view = opening.shadow_view(frame)
        x, y, z, w = projection @ view @ Vec4(*frame.focus, 1)
        assert w == 1
        assert max(abs(x), abs(y), abs(z)) < 1e-3  # The focus is in the middle of the map
        origin = projection @ view @ Vec4(0, 0, 0, 1)
        for value in (origin.x, origin.y):
            texels = value * opening.SHADOW_MAP_SIZE / 2
            assert math.isclose(texels, round(texels), abs_tol=0.01)
        if opening.CHASE_CUT <= step / 10 < opening.CLEARS[0]:
            spot = projection @ view @ Vec4(*_position(frame.ships[0]), 1)
            assert max(abs(spot.x), abs(spot.y), abs(spot.z)) < 1


def test_every_stage_has_a_numbered_title() -> None:
    titles = [stage_title(stage) for stage in STAGE_ORDER]
    assert titles[0] == "01    /    B O R D E R L I N E"
    assert titles[1] == "02    /    A S T E R O I D S"
    assert titles[3] == "04    /    F L E E T"
    assert titles[4] == "05    /    D A W N"
    assert [title[:2] for title in titles] == ["01", "02", "03", "04", "05", "06"]
