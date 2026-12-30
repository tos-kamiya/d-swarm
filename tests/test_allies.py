# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools
import math

from pyglet.math import Vec3

from dswarm.allies import (
    BLAST_COLOR,
    ENEMY_FIRE_COLOR,
    FADE_OUT_DISTANCES,
    FAR_SQUADRONS,
    FORMATION,
    LASER_COLOR,
    AlliedView,
    Flash,
    Streak,
    allied_view,
    allied_visibility,
    build_light_triangles,
    far_position,
    haze_clearness,
    ship_position,
)
from dswarm.geometry import PLANET_CENTER_X, PLANET_CENTER_Z
from dswarm.input import InputState
from dswarm.world import GameWorld

SHAFT = Vec3(PLANET_CENTER_X, 0.0, PLANET_CENTER_Z)

HIGH_UP = Vec3(0.0, 3000.0, 3000.0)


def _away(position: Vec3) -> float:
    return math.hypot(position.x - SHAFT.x, position.z - SHAFT.z)


def test_squadrons_are_down_on_the_plains_and_head_for_the_shaft_from_all_around() -> None:
    quadrants = set()
    for squadron in FAR_SQUADRONS:
        places = [far_position(squadron, t) for t in range(31)]
        distances = [_away(p) for p in places]
        assert all(b < a for a, b in itertools.pairwise(distances))
        assert all(60.0 < p.y < 160.0 for p in places)
        quadrants.add((places[0].x > SHAFT.x, places[0].z > SHAFT.z))
    assert len(quadrants) == 4


def test_wingmen_follow_their_leader_instead_of_moving_as_one_board() -> None:
    assert len(FORMATION) == 6
    for squadron in FAR_SQUADRONS:
        for index in range(1, squadron.ships):
            gaps = []
            for step in range(60):
                leader, wingman = (ship_position(squadron, i, step * 0.5) for i in (0, index))
                gaps.append((wingman - leader).length())
                assert _away(wingman) > _away(leader) - 40.0
            assert max(gaps) < 230.0
            assert max(gaps) - min(gaps) > 10.0


def test_both_sides_fire_during_the_entry() -> None:
    colors = [{s.color for s in allied_view(t * 0.5, -1000.0, HIGH_UP).streaks} for t in range(4, 40)]
    assert sum(LASER_COLOR in c for c in colors) > 30
    assert sum(ENEMY_FIRE_COLOR in c for c in colors) > 30


def test_view_depends_only_on_the_time() -> None:
    assert allied_view(21.3, -100.0, HIGH_UP) == allied_view(21.3, -100.0, HIGH_UP)


def test_squadrons_have_four_to_six_ships() -> None:
    assert {squadron.ships for squadron in FAR_SQUADRONS} == {4, 5, 6}


def test_no_two_squadrons_swerve_in_step() -> None:
    for a, b in itertools.combinations(FAR_SQUADRONS, 2):
        assert abs(math.remainder(a.phase - b.phase, math.tau)) > 0.5


def test_squadrons_stay_far_from_the_player() -> None:
    world = GameWorld(stage="planet")
    world.invincible = True
    while world.player.s < world.entry_end_s + FADE_OUT_DISTANCES[1]:
        world.update(1.0 / 30.0, InputState())
        for squadron in FAR_SQUADRONS:
            assert (far_position(squadron, world.elapsed) - world.player.world_pos).length() > 1000.0


def test_first_fights_of_the_player_begin_in_sight_of_the_other_squadrons() -> None:
    world = GameWorld(stage="planet")
    first, second = sorted({e.trigger_s for e in world.enemies})[:2]
    assert first < world.entry_end_s
    assert all(allied_visibility(25.0, s - world.entry_end_s) == 1.0 for s in (first, second + 40.0))


def _lights(view: AlliedView) -> list[tuple[tuple[float, float, float], float]]:
    return [(f.color, f.alpha) for f in view.flashes] + [(s.color, s.head_alpha) for s in view.streaks]


def test_haze_hides_the_furthest_squadrons_first() -> None:
    world = GameWorld(stage="planet")
    world.invincible = True
    seen: dict[int, list[float]] = {}
    for second in range(1, 35):
        for _ in range(30):
            world.update(1.0 / 30.0, InputState())
        eye = world.camera.position
        seen[second] = [haze_clearness((far_position(q, second) - eye).length(), eye.y) for q in FAR_SQUADRONS]
    near = [i for i, q in enumerate(FAR_SQUADRONS) if q.distance < 4000.0]
    far = [i for i, q in enumerate(FAR_SQUADRONS) if q.distance > 4000.0]
    assert min(seen[16]) > 0.8
    # The first fights of the player begin in sight of the nearer ones
    assert all(seen[27][i] > 0.5 for i in near)
    assert all(seen[34][i] < 0.1 for i in far)
    assert all(0.1 < seen[34][i] < 0.7 for i in near)


def test_explosions_glow_through_the_haze() -> None:
    def brightest(eye: Vec3, color: tuple[float, float, float]) -> float:
        views = [allied_view(30.0 + 0.1 * i, 0.0, eye) for i in range(20)]
        return max(light[1] for view in views for light in _lights(view) if light[0] == color)

    low = Vec3(0.0, 27.0, 200.0)  # The camera on the plains
    lasers, blasts = (brightest(low, color) / brightest(HIGH_UP, color) for color in (LASER_COLOR, BLAST_COLOR))
    assert lasers < 0.7
    assert blasts > lasers + 0.1


def test_lights_go_out_once_the_player_is_beyond_the_entry() -> None:
    assert allied_view(40.0, FADE_OUT_DISTANCES[1], HIGH_UP) == AlliedView()


def test_light_triangles_face_the_eye_and_keep_a_least_width() -> None:
    eye = Vec3(0.0, 0.0, 1000.0)
    streak = Streak(Vec3(-10.0, 0.0, 0.0), Vec3(10.0, 0.0, 0.0), 0.1, LASER_COLOR, 0.0, 1.0)
    positions, colors = build_light_triangles([streak], [Flash(Vec3(0.0, 0.0, 0.0), 5.0, LASER_COLOR, 1.0)], eye, 0.002)
    assert len(positions) // 3 == len(colors) // 4 == 12 + 24
    assert max(positions[1:36:3]) > 1.9
    assert all(abs(z) < 1e-6 for z in positions[2::3])
