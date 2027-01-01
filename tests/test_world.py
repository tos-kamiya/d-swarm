# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from pyglet.math import Mat4, Vec3

from dswarm.cover import arc_ahead, point_hits_cover
from dswarm.enemies import repair_bot_shift
from dswarm.entities import Missile, MoonTank, Projectile, RoomSweep, SpringTrap, StageId
from dswarm.geometry import compute_rock_surface_pose, moon_terrain_height
from dswarm.input import InputState
from dswarm.main import compute_edge_warning, compute_ring_projection_segment, enemy_lamp_level
from dswarm.placement import (
    closest_point_to_split_piece,
    compute_hatch_drone_pose,
    fleet_arrival_time,
    fleet_cruise_speed,
    sample_chain_path,
)
from dswarm.rail import planet_course_s
from dswarm.squadron import ATTACK_DAMAGE
from dswarm.stages.moon import compute_moon_beam_geometry
from dswarm.stages.space import compute_beacon_carrier_horn_positions
from dswarm.tuning import (
    ASTEROID_BOSS_TRIGGER_S,
    BASE_SPEED,
    CHAIN_SPACING_T,
    CHARGER_HOLD_DIST,
    CROSSFIRE_GUN_GROUP,
    CROSSFIRE_START_AHEAD,
    FLEET_GUN_BEAM_RADIUS,
    FLEET_ROW_OFFSETS,
    FLEET_SLOW_SPEED,
    LOCKON_FRAME_DIST,
    LOCKON_MAX_DIST,
    LOCKON_RADIUS,
    METEOR_CONTACT_RADIUS,
    MOON_BOSS_SEARCHLIGHT_SPEED,
    MOON_BOSS_STANDOFF_S,
    MOON_BOSS_TRIGGER_S,
    MOON_WAVE2_TRIGGER_S,
    OVERMIND_POD_MIN_ROUND,
    OVERMIND_POD_TURN_PAUSE,
    OVERMIND_WHIP_SHOTS,
    OVERMIND_WHIPS,
    PLAYER_MAX_PLANAR_OFFSET,
    PLAYER_RADIUS,
    SPACE_BOSS_AHEAD,
    SPACE_BOSS_ENTRY_AHEAD,
    SPACE_BOSS_TRIGGER_FRAC,
    SPACE_RING_RADIUS,
    SPACE_WINGMAN_COUNT,
    SPRINGER_COLUMNS,
    SPRINGER_HP,
    SPRINGER_ROWS,
    SPRINGER_SPACING,
    SPRINGER_TRIGGER_U,
    STAGE_ORDER,
    STATION_HULL_CLEARANCE,
    STATION_RADIUS,
    STATION_SPLIT_ROAD_HALF_WIDTH,
    STATION_TURRET_HEIGHT,
    STRONGHOLD_CORRIDOR_U_HALF,
    STRONGHOLD_OCULUS_RADIUS,
    STRONGHOLD_VAULT_HEIGHT,
    STRONGHOLD_WALL_HEIGHT,
    WHIP_CLAWS,
    WHIP_SHOTS,
    WINGMAN_MAX_PLANAR_OFFSET,
)
from dswarm.weapons import compute_lockon_frame, is_inside_lockon_cone, is_inside_lockon_cylinder
from dswarm.world import GameWorld, compute_outward_ship_frame

if TYPE_CHECKING:
    from collections.abc import Callable


def test_world_descends_toward_planet() -> None:
    world = GameWorld()
    initial_y = world.player.world_pos.y
    initial_z = world.player.world_pos.z
    world.update(0.5, InputState(move_x=0.5, move_y=0.25))

    assert world.player.world_pos.y < initial_y
    assert world.player.world_pos.z < initial_z
    assert world.altitude < initial_y
    assert world.player.u > 0.0
    assert world.player.v > 0.0


def test_world_projects_shadow_onto_planet_at_mid_altitude() -> None:
    world = GameWorld()
    world.player.s = planet_course_s(world.rail, 0.72)
    world.update(0.05, InputState())
    assert world.player.shadow_hit is not None
    assert world.below_distance is not None
    assert world.below_distance > 0.0


def test_world_diagonal_aim_fires_instant_laser() -> None:
    world = GameWorld(stage="space")
    for _ in range(15):
        world.update(0.05, InputState(aim_x=1.0, aim_y=0.5, fire=False))

    # Holding fire with no target in the laser sight does not emit empty laser lines
    world.update(0.05, InputState(aim_x=1.0, aim_y=0.5, fire=True))
    assert len(world.lasers) == 0

    # When a target sits inside the diagonal laser sight while fire is held, an instant line connects directly to it
    beacon = world.beacons[0]
    beacon.alive = True
    beacon.hp = 2
    beacon.position = world.player.world_pos + world.player.aim_dir * 42.0
    world.update(0.05, InputState(aim_x=1.0, aim_y=0.5, fire=True))

    assert len(world.lasers) == 1
    beam = world.lasers[-1]
    assert beam.hit_target is True
    assert (beam.end - beacon.position).length() < 1e-4
    beam_dir = (beam.end - beam.start).normalize()
    assert beam_dir.dot(world.player.forward) > 0.75
    assert beam_dir.dot(world.player.right) > 0.25


def test_single_button_hold_auto_laser_and_release_missile() -> None:
    world = GameWorld(stage="space")
    for b in world.beacons:
        b.alive = False
    # Start holding fire continuously before any target enters the lock-on cylinder
    world.update(0.05, InputState(fire=True))
    assert len(world.missiles) == 0

    # Place a beacon inside the lock-on cylinder (offset off the central laser sight)
    beacon = world.beacons[0]
    beacon.alive = True
    beacon.hp = 3
    beacon.position = world.player.world_pos + world.player.lock_forward * 40.0 + world.player.lock_right * 3.8

    # Still holding fire -> target locks on, but missiles do NOT launch while holding
    world.update(0.05, InputState(fire=True))
    assert any(t.target_kind == "beacon" and t.target_id == beacon.beacon_id for t in world.locked_targets)
    assert len(world.missiles) == 0

    # 1) Release edge (True -> False) launches homing missiles immediately when locked on!
    beacon.position = world.player.world_pos + world.player.lock_forward * 40.0 + world.player.lock_right * 3.8
    world.update(0.05, InputState(fire=False))
    assert len(world.missiles) >= 1

    assert not world.locked_targets

    # A fresh press locks without launching, even with the cooldown reset.
    world.missiles.clear()
    world.player.missile_cooldown = 0.0
    beacon.alive = True
    beacon.position = world.player.world_pos + world.player.lock_forward * 40.0 + world.player.lock_right * 3.8
    world.update(0.05, InputState(fire=True))
    assert not world.missiles
    assert world.locked_targets

    beacon.position += world.player.lock_right * 100.0
    world.update(0.05, InputState(fire=True))
    assert not world.locked_targets
    beacon.position = world.player.world_pos + world.player.lock_forward * 40.0
    world.update(0.05, InputState())
    assert not world.missiles
    assert not world.locked_targets


def test_instant_laser_hits_enemy_in_single_tick() -> None:
    world = GameWorld(stage="space")
    enemy = world.enemies[0]
    enemy.active = True
    enemy.alive = True
    enemy.hp = 1
    # Place enemy directly along the player's forward laser line
    enemy.s = world.player.s + 35.0
    enemy.position = world.player.world_pos + world.player.aim_dir * 35.0
    enemy.spawn_u = world.player.u
    enemy.target_u = world.player.u
    enemy.spawn_v = world.player.v
    enemy.target_v = world.player.v
    enemy.close_speed = 0.0

    # Keep enemy pinned right on laser line during the tick
    world.weapons._fire_instant_laser()  # noqa: SLF001
    assert enemy.alive is False
    assert world.player.kills == 1
    assert world.lasers[-1].hit_target is True


def _aim_circle_at(world: GameWorld, target: Vec3) -> None:
    """Aim so that the lock-on circle, rather than the reticle, is centered on the target on the screen."""
    p, eye = world.player, world.camera.position
    ray = (target - eye).normalize()
    to_player = p.world_pos - eye
    along = to_player.dot(ray)
    off_axis = (to_player - ray * along).length()
    center = eye + ray * (along + math.sqrt(LOCKON_FRAME_DIST**2 - off_axis**2))
    p.aim_dir = (center - p.world_pos).normalize()
    p.lock_right, p.lock_up, p.lock_forward = compute_lockon_frame(p.aim_dir, p.up, bank_angle=0.0)


def test_lockon_cone_holds_what_appears_in_the_circle() -> None:
    eye, origin, fwd = Vec3(0.0, 7.0, 26.0), Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -1.0)
    center = fwd * LOCKON_FRAME_DIST
    for reach in (1.0, 2.0, 3.0):  # Along the line of sight, near and far
        for side in (Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), Vec3(0.0, -1.0, 0.0)):
            inside = eye + (center + side * (LOCKON_RADIUS - 0.05) - eye) * reach
            outside = eye + (center + side * (LOCKON_RADIUS + 0.05) - eye) * reach
            assert is_inside_lockon_cone(eye, origin, fwd, inside) is not None
            assert is_inside_lockon_cone(eye, origin, fwd, outside) is None
            assert is_inside_lockon_cone(eye, origin, fwd, outside, 0.5) is not None  # Touches the circle
    line = (center - eye) * (1.0 / (center - eye).dot(fwd))
    assert is_inside_lockon_cone(eye, origin, fwd, eye + line * (26.0 + LOCKON_MAX_DIST - 1.0)) is not None
    assert is_inside_lockon_cone(eye, origin, fwd, eye + line * (26.0 + LOCKON_MAX_DIST + 1.0)) is None
    assert is_inside_lockon_cone(eye, origin, fwd, Vec3(0.0, 0.0, 5.0)) is None  # Behind the player


def test_lockon_cylinder_respects_range_limit_and_bank_tilt() -> None:
    origin = Vec3(0.0, 0.0, 0.0)
    fwd = Vec3(0.0, 0.0, -1.0)
    up = Vec3(0.0, 1.0, 0.0)

    for angle in (0.0, math.pi / 4, math.pi / 2):
        frame = compute_lockon_frame(fwd, up, bank_angle=angle)
        edge = LOCKON_RADIUS - 0.01
        assert is_inside_lockon_cylinder(origin, *frame, Vec3(edge, 0.0, -40.0)) is not None
        assert is_inside_lockon_cylinder(origin, *frame, Vec3(0.0, edge, -40.0)) is not None
        assert is_inside_lockon_cylinder(origin, *frame, Vec3(5.0, 4.0, -40.0)) is None
        assert is_inside_lockon_cylinder(origin, *frame, Vec3(0.0, 0.0, -LOCKON_MAX_DIST - 1)) is None


def test_homing_missile_salvo_locks_and_destroys_target() -> None:
    world = GameWorld(stage="space")
    beacon = world.beacons[0]
    beacon.alive = True
    beacon.hp = 2
    beacon.s = world.player.s + 38.0
    beacon.position = world.player.world_pos + world.player.lock_forward * 38.0

    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert any(t.target_kind == "beacon" and t.target_id == beacon.beacon_id for t in world.locked_targets)

    world.weapons._fire_missile_salvo()  # noqa: SLF001
    assert len(world.missiles) >= 1

    # Advance missiles until impact (1/3 missile speed takes longer to travel)
    for _ in range(70):
        world.weapons.update_missiles(0.05)
        if not beacon.alive:
            break
    assert beacon.alive is False
    assert world.player.beacons_destroyed == 1


def test_enemy_formations_multi_lock_and_salvo_wipeout() -> None:
    world = GameWorld(stage="space")
    # Every flank/swoop space wave is a cohesive multi-ship formation (3 to 6 ships sharing formation_id, trigger_s, phase)
    formations: dict[int, list[int]] = {}
    for enemy in world.enemies:
        if enemy.kind not in ("flank", "swoop"):
            continue
        assert enemy.formation_id > 0
        formations.setdefault(enemy.formation_id, []).append(enemy.enemy_id)
    assert len(formations) >= 6
    assert all(len(members) >= 3 for members in formations.values())

    # Pick the second formation (4-ship echelon) and verify Stage 1 formations escalate in ship count (3 -> ... -> 6)
    formation_sizes = [len(formations[fid]) for fid in sorted(formations)]
    assert formation_sizes[0] == 3
    assert formation_sizes[-1] >= 6
    assert formation_sizes[0] < formation_sizes[-1]

    squad = [e for e in world.enemies if e.formation_id == 2]
    assert len(squad) >= 4
    assert len({e.trigger_s for e in squad}) == 1
    assert len({e.phase for e in squad}) == 1

    # Position player just past trigger and step until squad enters lock-on range in front of player
    world.player.s = squad[0].trigger_s + 1.0
    for _ in range(28):
        world.update(0.05, InputState())
    assert all(e.active and e.alive for e in squad)

    # Center player aim directly toward the formation centroid and update lock-on cylinder
    centroid = Vec3(
        sum(e.position.x for e in squad) / len(squad),
        sum(e.position.y for e in squad) / len(squad),
        sum(e.position.z for e in squad) / len(squad),
    )
    aim_dir = (centroid - world.player.world_pos).normalize()
    world.player.aim_dir = aim_dir
    world.player.lock_right, world.player.lock_up, world.player.lock_forward = compute_lockon_frame(
        aim_dir, world.player.up, bank_angle=0.0
    )
    world.weapons._update_lockon_targets()  # noqa: SLF001

    locked_ids = {t.target_id for t in world.locked_targets if t.target_kind == "enemy"}
    squad_ids = {e.enemy_id for e in squad}
    # All (or nearly all) members of the tight formation fit inside the cylinder at once
    assert len(locked_ids & squad_ids) == len(squad)

    # Single missile salvo wipes out every locked enemy in the formation cleanly
    world.weapons._fire_missile_salvo()  # noqa: SLF001
    assert len(world.missiles) >= len(squad)
    for _ in range(110):
        world.weapons.update_missiles(0.04)
        if all(not e.alive for e in squad):
            break
    assert all(not e.alive for e in squad)


def test_missile_disappears_when_target_lost_or_overshot() -> None:
    world = GameWorld(stage="space")
    beacon = world.beacons[0]
    beacon.alive = True
    beacon.position = world.player.world_pos + world.player.forward * 40.0

    # Case 1: Locked target is destroyed mid-flight -> missile disappears immediately
    world.missiles.append(
        Missile(
            position=world.player.world_pos + world.player.forward * 10.0,
            prev_position=world.player.world_pos + world.player.forward * 9.0,
            velocity=world.player.forward * 27.0,
            target_kind="beacon",
            target_id=beacon.beacon_id,
        )
    )
    beacon.alive = False
    world.weapons.update_missiles(0.05)
    assert len(world.missiles) == 0

    # Case 2: Missile has flown past its live target (overshot) -> missile disappears immediately
    beacon.alive = True
    world.missiles.append(
        Missile(
            position=beacon.position + world.player.forward * 12.0,
            prev_position=beacon.position + world.player.forward * 10.0,
            velocity=world.player.forward * 27.0,
            target_kind="beacon",
            target_id=beacon.beacon_id,
            age=0.5,
            min_target_dist=4.0,
        )
    )
    world.weapons.update_missiles(0.05)
    assert len(world.missiles) == 0


def test_world_offscreen_enemies_activate_and_swoop_inward() -> None:
    world = GameWorld()
    flankers = [e for e in world.enemies if e.kind == "flank"]
    assert flankers
    enemy = flankers[0]
    assert enemy.active is False
    initial_abs_u = abs(enemy.spawn_u)
    assert initial_abs_u > world.rail.sample(enemy.s).u_half * 2.0

    # Advance player past trigger point and step simulation so enemy swoops inward toward combat lane
    world.player.s = enemy.trigger_s + 2.0
    for _ in range(15):
        world.update(0.05, InputState())
    assert enemy.active is True
    assert abs(enemy.u) < initial_abs_u
    assert enemy.s < enemy.base_s


@pytest.mark.parametrize("stage", ["space", "asteroid", "fleet"])
def test_ships_stay_level_while_strafing_in_open_space(stage: StageId) -> None:
    world = GameWorld(stage=stage)
    world.player.invuln_timer = 60.0
    start_u = world.player.u
    for _ in range(20):
        world.update(0.05, InputState(move_x=1.0, move_y=1.0))
        assert world.player.bank_angle == 0.0
        assert all(wm.bank_angle == 0.0 for wm in world.wingmen)
        assert world.player.outward_dir.dot(world.player.right) == pytest.approx(0.0, abs=1e-6)
        for wm in world.wingmen:
            place = world.player.right * math.cos(wm.angle_rad) + world.player.up * math.sin(wm.angle_rad)
            assert wm.outward_dir.dot(place) == pytest.approx(1.0, abs=1e-6)
    assert world.player.u > start_u
    # The nose still follows the guns
    assert world.player.pitch_angle == pytest.approx(world.player.aim_v * 0.20, abs=0.01)
    for _ in range(20):
        world.update(0.05, InputState(aim_x=1.0, aim_y=1.0))
    assert world.player.bank_angle == 0.0
    assert world.player.pitch_angle > 0.05
    assert world.player.aim_yaw < -0.1


@pytest.mark.parametrize("stage", ["moon", "planet", "stronghold"])
def test_the_player_leans_into_a_strafe_over_ground(stage: StageId) -> None:
    world = GameWorld(stage=stage)
    for _ in range(10):
        world.update(0.05, InputState(move_x=1.0))
    assert world.player.bank_angle < -0.2


def test_planet_stage_uses_v_chevron_formation_with_player_in_front() -> None:
    world = GameWorld(stage="planet")
    assert len(world.wingmen) == SPACE_WINGMAN_COUNT
    assert world.ring_radius == 0.0

    for _ in range(20):
        world.update(0.05, InputState(move_x=0.4))

    # Every wingman trails behind the leading player in a gentle V (2 left, 3 right)
    left_count = 0
    right_count = 0
    for wm in world.wingmen:
        rel = wm.position - world.player.world_pos
        assert rel.dot(world.player.forward) < -1.5
        if wm.v_offset_u < 0.0:
            left_count += 1
        else:
            right_count += 1
    assert left_count == 2
    assert right_count == 3


def test_planet_stage_mounts_destructible_turrets_atop_selected_towers() -> None:
    world = GameWorld(stage="planet")
    towers = [o for o in world.obstacles if o.kind == "tower"]
    turreted_towers = [o for o in towers if o.has_turret]
    assert len(towers) >= 12
    assert 3 <= len(turreted_towers) < len(towers) // 2
    assert len(world.turrets) == len(turreted_towers)

    # Every turret sits squarely atop its rectangular tower pointing upward (+Y)
    for turret, tower in zip(world.turrets, turreted_towers, strict=True):
        assert turret.cylinder_id == 0
        expected_y = tower.position.y + tower.half_extents.y + STATION_TURRET_HEIGHT
        assert math.isclose(turret.position.x, tower.position.x, abs_tol=1e-4)
        assert math.isclose(turret.position.y, expected_y, abs_tol=1e-4)
        assert math.isclose(turret.position.z, tower.position.z, abs_tol=1e-4)
        assert turret.normal == Vec3(0.0, 1.0, 0.0)

    # Approaching a tower turret lets the player lock on and destroy it with a missile salvo
    target = world.turrets[0]
    world.player.s = max(50.0, target.s - 45.0)
    world.update(0.05, InputState())
    aim_dir = (target.position - world.player.world_pos).normalize()
    world.player.aim_dir = aim_dir
    world.player.lock_right, world.player.lock_up, world.player.lock_forward = compute_lockon_frame(
        aim_dir, world.player.up, bank_angle=0.0
    )
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert any(t.target_kind == "turret" and t.target_id == target.turret_id for t in world.locked_targets)

    world.weapons._fire_missile_salvo()  # noqa: SLF001
    for _ in range(90):
        world.weapons.update_missiles(0.04)
        if not target.alive:
            break
    assert target.alive is False
    assert world.player.turrets_destroyed >= 1


def test_space_stage_in_plane_ring_offsets() -> None:
    world = GameWorld(stage="space")
    assert len(world.wingmen) == SPACE_WINGMAN_COUNT
    assert math.isclose(world.ring_radius, SPACE_RING_RADIUS)

    # Player starts directly on the 12 o'clock (1/6) base point of the fixed 2x circle
    player_dist = math.hypot(world.player.u - world.ring_center_u, world.player.v - world.ring_center_v)
    assert math.isclose(player_dist, world.ring_radius, abs_tol=1e-3)

    # Steer player off their 12 o'clock base point and let wingmen drift within the circle plane
    for _ in range(25):
        world.update(0.05, InputState(move_x=0.8, move_y=-0.5))

    frame = world.rail.sample(world.player.s)
    ring_center = world.ring_center_world

    # Player shifts off the base point while staying strictly in the circle plane (dot with forward == 0)
    p_offset = math.hypot(world.player.offset_u, world.player.offset_v)
    assert 0.5 < p_offset <= PLAYER_MAX_PLANAR_OFFSET + 1e-4
    assert abs((world.player.world_pos - ring_center).dot(frame.forward)) < 1e-4

    # All wingmen drift off their 1/6 base points within WINGMAN_MAX_PLANAR_OFFSET, strictly in the circle plane
    for wm in world.wingmen:
        wm_offset = math.hypot(wm.offset_u, wm.offset_v)
        assert 0.1 < wm_offset <= WINGMAN_MAX_PLANAR_OFFSET + 1e-4
        assert abs((wm.position - ring_center).dot(frame.forward)) < 1e-4
        assert abs(wm.outward_dir.dot(frame.forward)) < 1e-3


def test_outward_ship_frame_angles_travel_diagonally_below_nose() -> None:
    travel = Vec3(0.0, 0.0, -1.0)
    outward = Vec3(1.0, 0.0, 0.0)
    r, u, f = compute_outward_ship_frame(travel, outward, flare_rad=math.radians(35.0))
    # Orthonormal right-handed basis
    assert math.isclose(r.length(), 1.0, abs_tol=1e-4)
    assert math.isclose(u.length(), 1.0, abs_tol=1e-4)
    assert math.isclose(f.length(), 1.0, abs_tol=1e-4)
    # Travel direction is forward (+f) AND below the ship's belly (-u)
    assert travel.dot(f) > 0.7
    assert travel.dot(u * -1.0) > 0.5
    # Nose angles outward from the ring center
    assert f.dot(outward) > 0.5


def test_space_stage_has_fixed_double_ring_and_destructible_beacons() -> None:
    world = GameWorld(stage="space")
    assert world.stage == "space"
    assert world.planet is None
    assert len(world.obstacles) == 0
    assert 5 <= len(world.beacons) <= 8
    assert len(world.enemies) >= 24
    assert math.isclose(world.ring_radius, SPACE_RING_RADIUS)

    # Ring stays fixed at SPACE_RING_RADIUS as player flies along the space course
    for _ in range(30):
        world.update(0.05, InputState())
    assert math.isclose(world.ring_radius, SPACE_RING_RADIUS)

    # Shooting a beacon destroys it and increments beacons_destroyed & score
    target = world.beacons[0]
    target.hp = 1
    world.projectiles.append(
        Projectile(
            position=target.position - Vec3(0.0, 0.0, -0.5),
            velocity=Vec3(0.0, 0.0, -10.0),
            friendly=True,
            ttl=1.0,
            radius=0.5,
        )
    )
    world.update(0.05, InputState())
    assert target.alive is False
    assert world.player.beacons_destroyed == 1
    assert world.player.score >= 200
    assert len(world.bursts) >= 1


def test_asteroid_stage_crossing_meteors_and_edge_warnings() -> None:
    world = GameWorld(stage="asteroid")
    assert world.stage == "asteroid"
    assert world.planet is None
    assert len(world.meteors) >= 6

    first_meteor = world.meteors[0]
    assert first_meteor.active is False

    # Advance player past first meteor's trigger point so it activates and crosses inward
    world.player.s = first_meteor.trigger_s + 2.0
    initial_u = first_meteor.u
    for _ in range(10):
        world.update(0.05, InputState())
    assert first_meteor.active is True
    assert abs(first_meteor.u) < abs(initial_u)

    # Verify compute_edge_warning: off-screen meteors yield translucent size-scaled triangles, on-screen yields None
    proj = Mat4.perspective_projection(16.0 / 9.0, z_near=0.2, z_far=500.0, fov=62.0)
    view = Mat4.look_at(Vec3(0.0, 0.0, 20.0), Vec3(0.0, 0.0, -30.0), Vec3(0.0, 1.0, 0.0))

    on_screen = compute_edge_warning(Vec3(0.0, 0.0, -10.0), 4.0, proj, view, 1280, 720)
    assert on_screen is None

    small_off = compute_edge_warning(Vec3(-60.0, 0.0, -10.0), 2.6, proj, view, 1280, 720)
    large_off = compute_edge_warning(Vec3(-60.0, 0.0, -10.0), 9.8, proj, view, 1280, 720)
    assert small_off is not None
    assert large_off is not None
    assert large_off.size > small_off.size * 2.0
    # Both warnings are semi-transparent (alpha strictly below opaque 255)
    assert 60 <= small_off.color[3] <= 180
    assert 60 <= large_off.color[3] <= 180
    # Left-side off-screen meteor places warning tip near the left border
    assert small_off.x1 < 50.0


def test_player_touches_the_surface_of_a_meteor_instead_of_its_bounding_sphere() -> None:
    for gap, hit in ((METEOR_CONTACT_RADIUS + 0.1, False), (METEOR_CONTACT_RADIUS - 0.1, True)):
        world = GameWorld(stage="asteroid")
        meteor = next(m for m in world.meteors if m.radius > 8.0)
        for other in world.meteors:
            other.active = other is meteor
        surface, normal, _ = compute_rock_surface_pose(meteor.position, 0.0, 0.0, meteor.scale, 0)
        meteor.rot_x = meteor.rot_y = 0.0
        meteor.position = meteor.position + world.player.world_pos - (surface + normal * gap)
        assert (world.player.world_pos - meteor.position).length() < meteor.radius + PLAYER_RADIUS
        hp = world.player.hp
        world._check_player_collisions(world.rail.sample(world.player.s))  # noqa: SLF001
        assert (world.player.hp < hp) is hit


def test_asteroid_stage_opening_pacing_small_meteors_solo_spiral_then_attacks() -> None:
    world = GameWorld(stage="asteroid")

    # Stage 2 features exactly one spiral carrier, preceded by small foreshadowing asteroids and no enemies
    spirals = [e for e in world.enemies if e.kind == "spiral"]
    attackers = [e for e in world.enemies if e.kind != "spiral"]
    assert len(spirals) == 1
    assert len(attackers) >= 18
    spiral = spirals[0]

    small_meteors = [m for m in world.meteors if m.radius <= 2.2]
    large_meteors = [m for m in world.meteors if m.radius >= 3.5]
    assert len(small_meteors) == 2
    assert len(large_meteors) >= 4
    # Small foreshadowing asteroids cross more slowly than the main heavy meteors
    assert all(m.trigger_s < spiral.trigger_s for m in small_meteors)
    assert all(abs(m.vel_u) < 14.0 for m in small_meteors)
    assert all(m.vel_s > BASE_SPEED * 0.75 for m in small_meteors)

    # Phase 1 (first 5.0 seconds): small asteroids drift slowly across while NO enemies appear
    for _ in range(100):  # 5.0s
        world.update(0.05, InputState())
    assert any(m.active for m in small_meteors)
    assert all(not e.active for e in world.enemies)

    # Phase 2: the solo spiral carrier activates while main attack formations remain inactive
    spiral_activated = False
    for _ in range(60):  # up to +3.0s
        world.update(0.05, InputState())
        if spiral.active:
            spiral_activated = True
            break
    assert spiral_activated is True
    assert all(not e.active for e in attackers)

    # Phase 3: main enemy attacks trigger right around the time the solo spiral sweeps past/exits
    first_attack_ahead: float | None = None
    for _ in range(260):  # up to +13.0s
        world.update(0.05, InputState())
        if any(e.active for e in attackers):
            first_attack_ahead = spiral.s - world.player.s
            break
    assert first_attack_ahead is not None
    # Spiral is right near the player plane / exiting when the first enemy attack wave triggers
    assert -15.0 <= first_attack_ahead <= 14.0


def test_asteroid_stage_crabs_perch_on_meteors_leap_in_zero_g_and_ram_without_shooting() -> None:
    world = GameWorld(stage="asteroid")
    crabs = [e for e in world.enemies if e.kind == "crab"]
    assert len(crabs) >= 8

    # First 5 non-small asteroids have NO crabs; after Pause #1, 4 infested asteroids arrive (plus 2 hybrid in Act 4)
    intro_meteors = [m for m in world.meteors if m.radius <= 2.2]
    non_small_meteors = [m for m in world.meteors if m.radius > 2.2]
    crab_free_meteors = [m for m in non_small_meteors if not m.has_crabs and not m.has_chain]
    act3_infested = [m for m in non_small_meteors if m.has_crabs and not m.has_chain]
    infested_meteors = [m for m in non_small_meteors if m.has_crabs]
    assert len(crab_free_meteors) == 5
    assert len(act3_infested) == 4
    assert len(infested_meteors) == 6

    infested_ids = {m.meteor_id for m in infested_meteors}
    intro_ids = {m.meteor_id for m in intro_meteors}
    assert all(c.host_meteor_id in infested_ids and c.host_meteor_id not in intro_ids for c in crabs)
    assert all(c.radius < 1.0 and c.hp == 1 and c.crab_state == "perched" for c in crabs)

    # Distinct quiet pause ("間") between the last crab-free asteroid crossing and the first infested asteroid
    last_clean_cross = max(m.cross_s for m in crab_free_meteors)
    first_infested_trig = min(m.trigger_s for m in infested_meteors)
    assert first_infested_trig - last_clean_cross >= 120.0
    # No regular enemy formations trigger during that quiet pause
    regular_triggers = [e.trigger_s for e in world.enemies if e.kind not in ("spiral", "crab")]
    assert not any(last_clean_cross <= ts <= first_infested_trig for ts in regular_triggers)

    # Isolate crabs so we can inspect perched tracking, zero-G leaping, and ramming cleanly
    for enemy in world.enemies:
        if enemy.kind != "crab":
            enemy.alive = False

    first_crab = crabs[0]
    host = next(m for m in world.meteors if m.meteor_id == first_crab.host_meteor_id)

    # Advance to just after host meteor activates: crab activates perched flush on its spinning rock facet
    world.player.s = host.trigger_s + 0.5
    world.update(0.05, InputState())
    assert host.active is True
    assert first_crab.active is True
    assert first_crab.crab_state == "perched"
    expected_pos, expected_n, _ = compute_rock_surface_pose(
        host.position, host.rot_x, host.rot_y, host.scale, first_crab.host_face_index
    )
    assert (first_crab.position - expected_pos).length() < 1e-4
    assert (first_crab.surface_normal - expected_n).length() < 1e-4

    # Continue approaching: crab stays perched until clearly ON-SCREEN, then leaps in zero-G without shooting
    leap_vel: Vec3 | None = None
    leap_on_screen = False
    for _ in range(110):
        world.update(0.05, InputState())
        if first_crab.crab_state == "leaping" and leap_vel is None:
            leap_vel = first_crab.crab_velocity
            leap_on_screen = world.enemy_motion.is_point_on_screen(first_crab.position, max_ndc_x=0.84, max_ndc_y=0.82)
            break
    assert leap_vel is not None
    assert leap_on_screen is True
    assert leap_vel.length() > 10.0

    # Pure inertial zero-G flight: velocity stays constant and position advances linearly by leap_vel * dt
    pos_before = first_crab.position
    world.update(0.05, InputState())
    assert first_crab.crab_velocity == leap_vel
    assert (first_crab.position - (pos_before + leap_vel * 0.05)).length() < 1e-4
    # Crabs never shoot enemy projectiles
    assert not any(not p.friendly for p in world.projectiles)

    # If the player stays in the crab's path, the leaping crab rams and damages the player
    ram_world = GameWorld(stage="asteroid")
    for enemy in ram_world.enemies:
        if enemy.kind != "crab":
            enemy.alive = False
    ram_crab = next(e for e in ram_world.enemies if e.kind == "crab")
    ram_host = next(m for m in ram_world.meteors if m.meteor_id == ram_crab.host_meteor_id)
    # Remove host meteor collision once the crab has launched so damage is strictly from the crab's ram
    ram_world.player.s = ram_host.trigger_s + 0.5
    hp_before = ram_world.player.hp
    rammed = False
    for _ in range(140):
        ram_world.update(0.05, InputState())
        if ram_crab.crab_state == "leaping":
            ram_host.passed = True
        if ram_world.player.hp < hp_before:
            rammed = True
            break
    assert rammed is True
    assert not any(not p.friendly for p in ram_world.projectiles)


def test_asteroid_stage_second_pause_and_asteroid_shielded_chains() -> None:
    world = GameWorld(stage="asteroid")
    act3_infested = [m for m in world.meteors if m.has_crabs and not m.has_chain]
    shielded_meteors = [m for m in world.meteors if m.has_chain]
    assert len(shielded_meteors) == 4
    # First two shielded asteroids introduce chains alone; the latter two combine chains AND crab hoppers!
    assert all(not m.has_crabs for m in shielded_meteors[:2])
    assert all(m.has_crabs for m in shielded_meteors[2:])
    for hybrid in shielded_meteors[2:]:
        hybrid_crabs = [e for e in world.enemies if e.kind == "crab" and e.host_meteor_id == hybrid.meteor_id]
        hybrid_chain = [e for e in world.enemies if e.kind == "chain" and e.host_meteor_id == hybrid.meteor_id]
        assert len(hybrid_crabs) >= 2
        assert len(hybrid_chain) >= 8

    # Distinct second quiet pause ("2度目の間") between Act 3 infested rocks and Act 4 shielded chains
    last_infested_cross = max(m.cross_s for m in act3_infested)
    first_shielded_trig = min(m.trigger_s for m in shielded_meteors)
    assert first_shielded_trig - last_infested_cross >= 120.0
    regular_triggers = [e.trigger_s for e in world.enemies if e.kind not in ("spiral", "crab", "chain")]
    assert not any(last_infested_cross <= ts <= first_shielded_trig for ts in regular_triggers)

    # Every shielded asteroid has a trailing chain of 1-HP drones following its exact trajectory
    host = shielded_meteors[0]
    chain = [e for e in world.enemies if e.kind == "chain" and e.host_meteor_id == host.meteor_id]
    assert len(chain) >= 8
    assert all(e.hp == 1 and e.chain_pattern == "meteor_trail" for e in chain)

    for enemy in world.enemies:
        if enemy not in chain:
            enemy.alive = False

    world.player.s = host.trigger_s
    world.update(0.05, InputState())
    # Shielded asteroid MUST enter smoothly from off-screen (never pop into view in front of the player!)
    assert host.active is True
    assert world.enemy_motion.is_point_on_screen(host.position, max_ndc_x=1.0, max_ndc_y=1.0) is False

    saw_occluded = False
    saw_lock_blocked = False
    saw_exposed = False
    for _ in range(150):  # 7.5s
        world.update(0.05, InputState())
        active_chain = [e for e in chain if e.active and e.alive]
        if not active_chain:
            continue
        # Every trailing drone stays strictly behind its host asteroid and tightly packed at 45 degrees behind drone 0
        for drone in active_chain:
            assert (drone.s - world.player.s) > (host.s - world.player.s) + 1.0
        if len(active_chain) >= 2:
            d0, d1 = active_chain[0], active_chain[1]
            assert (d1.position - d0.position).length() < 4.5
            d_ahead = d1.s - d0.s
            d_lat = math.hypot(d1.u - d0.u, d1.v - d0.v)
            assert math.isclose(d_lat, d_ahead, rel_tol=0.05)
        occluded = [e for e in active_chain if world.enemy_motion.is_enemy_occluded_by_meteor(e)]
        if occluded:
            saw_occluded = True
            # Aim straight through the asteroid at an occluded drone -> lock-on is blocked by the asteroid cover
            target = occluded[0]
            aim_dir = (target.position - world.player.world_pos).normalize()
            world.player.aim_dir = aim_dir
            world.player.lock_right, world.player.lock_up, world.player.lock_forward = compute_lockon_frame(
                aim_dir, world.player.up, bank_angle=0.0
            )
            world.weapons._update_lockon_targets()  # noqa: SLF001
            if all(t.target_id != target.enemy_id for t in world.locked_targets):
                saw_lock_blocked = True
        if len(occluded) < len(active_chain):
            saw_exposed = True

    assert saw_occluded is True
    assert saw_lock_blocked is True
    assert saw_exposed is True

    # Holding Fire straight ahead as the shield asteroid clears center shreds the entire trailing chain consecutively!
    kill_world = GameWorld(stage="asteroid")
    kill_host = next(m for m in kill_world.meteors if m.has_chain)
    kill_chain = [e for e in kill_world.enemies if e.kind == "chain" and e.host_meteor_id == kill_host.meteor_id]
    for enemy in kill_world.enemies:
        if enemy not in kill_chain:
            enemy.alive = False

    kill_world.player.s = kill_host.trigger_s
    for _ in range(230):  # 9.2s at 0.04s steps
        kill_world.update(0.04, InputState(fire=True))

    assert kill_world.player.kills == len(kill_chain)
    assert all(not e.alive for e in kill_chain)
    assert kill_world.player.hp == kill_world.player.max_hp


def test_rocks_of_the_mass_driver_speed_up_only_in_a_long_fight() -> None:
    world = GameWorld(stage="asteroid", seed=0)
    world.invincible = True
    world.player.s = ASTEROID_BOSS_TRIGGER_S + 1.0
    speeds: dict[bool, dict[int, float]] = {False: {}, True: {}}
    while world.active_boss is None or world.active_boss.approach_age < 130.0:
        world.update(0.05, InputState())
        assert world.active_boss is not None
        age = world.active_boss.approach_age
        for rock in world.boss_rocks:
            relative = rock.velocity - world.player.forward * world.player.speed
            speeds[rock.fast].setdefault(int(age // 10.0), relative.length())
    slow, fast = speeds[False], speeds[True]
    assert max(slow.values()) < min(slow.values()) * 1.1
    assert all(abs(fast[span] - fast[2]) < 2.0 for span in range(2, 6))
    assert fast[6] < fast[8] < fast[10]
    assert abs(fast[12] - 2.0 * fast[2]) < 3.0


def test_asteroid_stage_mining_boss_offscreen_entry_rocks_and_pyramid_barrier() -> None:
    world = GameWorld(stage="asteroid")
    world.invincible = True  # Nobody dodges in this test
    assert world.active_boss is None
    assert world.asteroid_boss_spawned is False

    # Pre-boss quiet interval after the final Act 4 meteor
    last_meteor_cross = max(m.cross_s for m in world.meteors)
    assert ASTEROID_BOSS_TRIGGER_S - last_meteor_cross >= 120.0
    # Three chargers are the last enemies in it, and set off before the boss appears
    last_chain_trigger = max(e.trigger_s for e in world.enemies if e.kind == "chain")
    chargers = [e for e in world.enemies if e.kind == "charger"]
    assert len(chargers) == 3
    assert all(last_chain_trigger < e.trigger_s < ASTEROID_BOSS_TRIGGER_S for e in chargers)

    # Trigger Stage 2 Boss -> giant asteroid spawns off-screen right and glides slowly into combat station
    world.player.s = ASTEROID_BOSS_TRIGGER_S + 1.0
    world.update(0.05, InputState())
    assert world.asteroid_boss_spawned is True
    boss = world.active_boss
    assert boss is not None
    assert boss.alive is True
    assert boss.kind == "asteroid_mining"
    assert boss.is_approaching is True
    assert boss.has_active_barrier is True
    assert world.enemy_motion.is_point_on_screen(boss.asteroid_pos, max_ndc_x=1.0, max_ndc_y=1.0) is False

    # 2 separate boss installations (Mining Robot & Mass Driver), each wrapped in a 5-vertex pyramid barrier (10 total)
    robot = next(p for p in boss.pods if p.pod_kind == "mining_robot")
    driver = next(p for p in boss.pods if p.pod_kind == "mass_driver")
    robot_gens = [p for p in boss.pods if p.pod_kind == "barrier_gen" and p.barrier_group == robot.barrier_group]
    driver_gens = [p for p in boss.pods if p.pod_kind == "barrier_gen" and p.barrier_group == driver.barrier_group]
    assert len(robot_gens) == 5
    assert len(driver_gens) == 5
    assert (robot.position - driver.position).length() > 30.0
    assert boss.is_pod_shielded(robot) is True
    assert boss.is_pod_shielded(driver) is True

    # Wait for the giant asteroid to finish gliding smoothly into station
    for _ in range(140):  # 7.0s
        world.update(0.05, InputState())
    assert boss.is_approaching is False

    # As the giant asteroid slowly orbits in a circle on screen, BOTH the Mining Robot and Mass Driver
    # periodically sweep right into the player's direct movement disk (u^2 + v^2 <= PLAYER_MAX_PLANAR_OFFSET^2)
    # while throwing slow (robot) and high-speed (mass driver) rocks!
    robot_min_uv = float("inf")
    driver_min_uv = float("inf")
    saw_slow = False
    saw_fast = False
    slow_rel_speed = 0.0
    fast_rel_speed = 0.0
    for _ in range(320):  # 16.0s covers a full circular orbit
        world.update(0.05, InputState())
        frame = world.rail.sample(world.player.s)
        for unit_kind, unit_pos in (("robot", robot.position), ("driver", driver.position)):
            rel_f = unit_pos - frame.position
            uv_dist = math.hypot(rel_f.dot(frame.right), rel_f.dot(frame.up))
            if unit_kind == "robot":
                robot_min_uv = min(robot_min_uv, uv_dist)
            else:
                driver_min_uv = min(driver_min_uv, uv_dist)
        for rock in world.boss_rocks:
            rel_v = (rock.velocity - world.player.forward * world.player.speed).length()
            if rock.fast:
                saw_fast = True
                fast_rel_speed = max(fast_rel_speed, rel_v)
            else:
                saw_slow = True
                slow_rel_speed = max(slow_rel_speed, rel_v)
    assert robot_min_uv <= PLAYER_MAX_PLANAR_OFFSET * 0.5
    assert driver_min_uv <= PLAYER_MAX_PLANAR_OFFSET * 0.5
    assert saw_slow is True
    assert saw_fast is True
    assert fast_rel_speed > slow_rel_speed * 2.5

    # Mining Robot is shielded while any of its 5 pyramid generators survives
    robot_hp0 = robot.hp
    world.damage.apply_damage_to_boss_pod(robot, damage=5, from_wingman=False)
    assert robot.hp == robot_hp0

    for gen in robot_gens[:4]:
        world.damage.apply_damage_to_boss_pod(gen, damage=gen.hp, from_wingman=False)
    assert boss.is_pod_shielded(robot) is True
    assert boss.is_pod_shielded(driver) is True

    # Destroying the 5th generator of Pyramid #1 exposes the Mining Robot while Mass Driver stays shielded!
    world.damage.apply_damage_to_boss_pod(robot_gens[4], damage=robot_gens[4].hp, from_wingman=False)
    assert boss.is_pod_shielded(robot) is False
    assert boss.is_pod_shielded(driver) is True

    crabs_before = sum(1 for e in world.enemies if e.kind == "crab" and e.host_meteor_id == 0)
    world.damage.apply_damage_to_boss_pod(robot, damage=robot.hp, from_wingman=False)
    assert robot.alive is False
    assert boss.alive is True
    assert world.asteroid_cleared is False
    # Destroying the giant Mining Crab Robot releases 4 normal-sized crab robots flying out from underneath!
    released_crabs = [e for e in world.enemies if e.kind == "crab" and e.host_meteor_id == 0]
    assert len(released_crabs) - crabs_before == 4
    assert all(c.alive and c.active and c.crab_state == "leaping" and c.hp == 1 for c in released_crabs)
    assert all(c.crab_velocity.length() > 10.0 for c in released_crabs)

    # Destroying all 5 generators of Pyramid #2 exposes the Mass Driver, and defeating it clears Stage 2!
    for gen in driver_gens:
        world.damage.apply_damage_to_boss_pod(gen, damage=gen.hp, from_wingman=False)
    assert boss.is_pod_shielded(driver) is False
    world.damage.apply_damage_to_boss_pod(driver, damage=driver.hp, from_wingman=False)
    assert driver.alive is False
    assert boss.alive is False
    assert world.asteroid_cleared is True
    # Giant boss asteroid remains in space while player & wingmen bank and veer around it!
    assert world.active_boss is boss

    for _ in range(56):  # ~2.8s into flyby (peak evasive course change)
        world.update(0.05, InputState())
    assert world.asteroid_evade_turn > 0.75
    assert abs(world.player.bank_angle) > 0.35
    assert all(abs(wm.bank_angle) > 0.35 for wm in world.wingmen)
    assert abs(world.ring_center_u) > 2.5

    # Continue flyby until the giant asteroid sweeps cleanly behind the formation and wings level back out
    for _ in range(70):  # +3.5s (total 6.3s > 5.6s flyby)
        world.update(0.05, InputState())
    assert world.asteroid_evade_turn == 0.0
    rel_after = boss.asteroid_pos - world.player.world_pos
    assert rel_after.dot(world.player.forward) < -100.0


def test_meteor_dodge_slip_assists_when_steering_away_from_giant_meteor() -> None:
    world = GameWorld(stage="asteroid")
    giant = max(world.meteors, key=lambda m: m.radius)
    assert giant.radius >= 9.0

    # Place giant meteor ahead and slightly left of player
    giant.active = True
    giant.passed = False
    giant.s = world.player.s + 18.0
    giant.u = world.player.u - 3.0
    giant.v = world.player.v
    giant.vel_u = 0.0
    giant.vel_v = 0.0
    giant.vel_s = 0.0

    # Steering right (away from meteor center on left) activates subtle backward dodge slip while meteor is ahead
    for _ in range(8):
        world.update(0.05, InputState(move_x=1.0))
    assert world.player.dodge_s_offset < -0.8

    # Once clear of the meteor, dodge slip relaxes back toward 0
    giant.passed = True
    for _ in range(40):
        world.update(0.05, InputState())
    assert abs(world.player.dodge_s_offset) < 0.15


def test_ring_projection_segment_omits_inner_radius() -> None:
    center = Vec3(0.0, 0.0, 0.0)
    right = Vec3(1.0, 0.0, 0.0)
    up = Vec3(0.0, 1.0, 0.0)
    radius = 10.0

    # Target projecting inside the circle returns None (inner segment [0, R] omitted)
    inside = compute_ring_projection_segment(Vec3(3.0, 4.0, -50.0), center, right, up, radius)
    assert inside is None

    # Target projecting outside the circle returns segment from rim (dist=R) to projection (dist=20)
    outside = compute_ring_projection_segment(Vec3(12.0, 16.0, -40.0), center, right, up, radius)
    assert outside is not None
    rim_pt, proj_pt = outside
    # Both points lie strictly in the ring plane (z == 0)
    assert math.isclose(rim_pt.z, 0.0, abs_tol=1e-5)
    assert math.isclose(proj_pt.z, 0.0, abs_tol=1e-5)
    # Start is on the circle rim (dist == 10), end is at projected center (dist == 20)
    assert math.isclose((rim_pt - center).length(), radius, abs_tol=1e-5)
    assert math.isclose(proj_pt.x, 12.0, abs_tol=1e-5)
    assert math.isclose(proj_pt.y, 16.0, abs_tol=1e-5)


def test_fleet_stage_rotates_cylinder_and_occludes_backside_turrets() -> None:
    world = GameWorld(stage="fleet")
    assert world.stage == "fleet"
    assert len(world.station_cylinders) == 10
    assert [c.wave_index for c in world.station_cylinders] == [1, 1, 1, 2, 2, 2, 3, 3, 3, 3]
    assert [c.lane for c in world.station_cylinders[:3]] == ["bottom", "upper_left", "upper_right"]
    for wave_idx in (1, 2, 3):
        wave_cyls = [c for c in world.station_cylinders if c.wave_index == wave_idx]
        assert len(wave_cyls) == (4 if wave_idx == 3 else 3)
        assert {c.lane for c in wave_cyls} == {"bottom", "upper_left", "upper_right"}
    assert math.isclose(STATION_RADIUS, 18.0)
    assert all(math.isclose(c.radius, STATION_RADIUS) for c in world.station_cylinders)
    assert len(world.turrets) >= 150

    # All 10 cylinder axes are strictly parallel to flight direction, clear of the player's
    # flight corridor (0, 0), and only the twin ships of Waves 2 and 3 are ever visible at the same time
    min_hull_dist = STATION_RADIUS + PLAYER_RADIUS + STATION_HULL_CLEARANCE
    for cyl in world.station_cylinders:
        assert math.isclose(cyl.axis_dir.dot(world.player.forward), 1.0, abs_tol=1e-4)
        assert math.hypot(cyl.center_u, cyl.center_v) > min_hull_dist + 5.0
    for sample_s in range(0, int(world.rail.total_length), 10):
        vis = world.fleet_stage.visible_station_cylinders(camera_s=float(sample_s))
        assert len(vis) <= 1 or [c.cylinder_id for c in vis] in ([5, 6], [9, 10])

    # Flying neutral past each station drum keeps the player centered on (0, 0) without hull pushback
    for cyl in world.station_cylinders:
        probe = GameWorld(stage="fleet")
        probe.player.s = 0.5 * (cyl.s_start + cyl.s_end)
        probe.update(0.05, InputState())
        assert math.isclose(probe.player.u, 0.0, abs_tol=1e-5)
        assert math.isclose(probe.player.v, 0.0, abs_tol=1e-5)

    # At stage start (Wave 0), no station cylinder pops in immediately — Cylinder 1 approaches from afar
    assert world.fleet_stage.visible_station_cylinders() == []
    assert world.player.section_name == "WAVE 0: APPROACH"

    # Hull drop shadow projects cleanly onto the bottom cylinder once flying over Cylinder 1
    cyl1 = world.station_cylinders[0]
    world.player.s = 0.5 * (cyl1.s_start + cyl1.s_end)
    world.update(0.05, InputState())
    assert world.player.shadow_hit is not None
    assert world.player.shadow_hit.distance < world.ring_radius

    # Place one turret on the top face (facing player) and one on the hidden bottom face of cylinder 1
    cyl1_turrets = [t for t in world.turrets if t.cylinder_id == cyl1.cylinder_id]
    top_t = cyl1_turrets[0]
    bot_t = cyl1_turrets[1]
    top_t.s = world.player.s + 38.0
    top_t.base_angle = math.pi * 0.5  # 12 o'clock (top face, visible)
    bot_t.s = world.player.s + 38.0
    bot_t.base_angle = -math.pi * 0.5  # 6 o'clock (bottom face, occluded by solid cylinder)

    world.fleet_stage.update_station_turrets(0.01)
    assert world.weapons.is_turret_visible_to_player(top_t) is True
    assert world.weapons.is_turret_visible_to_player(bot_t) is False

    # Rotating the station over time shifts every turret continuously around its cylinder axis
    start_pos = top_t.position
    for _ in range(40):
        world.update(0.05, InputState())
    assert cyl1.angle < -0.3
    assert (top_t.position - start_pos).length() > 2.0

    # Lock onto a visible top turret on cylinder 1 and destroy it with a homing missile
    target = cyl1_turrets[0]
    target.alive = True
    target.hp = 2
    target.s = world.player.s + 34.0
    target.base_angle = math.pi * 0.5 - cyl1.angle
    axis_pt = cyl1.axis_origin + cyl1.axis_dir * (target.s - cyl1.s_start)
    target.normal = cyl1.up
    target.position = axis_pt + target.normal * (STATION_RADIUS + STATION_TURRET_HEIGHT)

    aim_dir = (target.position - world.player.world_pos).normalize()
    world.player.aim_dir = aim_dir
    world.player.lock_right, world.player.lock_up, world.player.lock_forward = compute_lockon_frame(
        aim_dir, world.player.up, bank_angle=0.0
    )
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert any(t.target_kind == "turret" and t.target_id == target.turret_id for t in world.locked_targets)

    world.weapons._fire_missile_salvo()  # noqa: SLF001
    for _ in range(80):
        world.weapons.update_missiles(0.04)
        if not target.alive:
            break
    assert target.alive is False
    assert world.player.turrets_destroyed >= 1


def test_fleet_stage_has_three_waves_with_enemy_free_quiet_pauses() -> None:
    world = GameWorld(stage="fleet")
    world.invincible = True  # Nobody dodges in this test
    cyls = world.station_cylinders
    # Inter-wave quiet gaps: Wave 1 (cyl 2) -> Wave 2 (cyl 3) and Wave 2 (cyl 5) -> Wave 3 (cyl 6)
    pause_windows = (
        (cyls[2].s_end, cyls[3].s_start),
        (cyls[5].s_end, cyls[6].s_start),
    )

    for pause_start, pause_end in pause_windows:
        # Inter-wave gap is strictly wider than intra-wave gaps
        assert pause_end - pause_start >= 320.0
        # No enemy formation triggers during either inter-wave quiet pause
        assert all(not (pause_start <= e.trigger_s <= pause_end) for e in world.enemies)
        # Mid-pause section label reflects QUIET DRIFT
        mid_s = 0.5 * (pause_start + pause_end)
        assert world.rail.sample(mid_s).section_name == "QUIET DRIFT"

    # Simulate straight flight across Wave 0 -> Wave 1 -> Pause #1 -> Wave 2 -> Pause #2 -> Wave 3
    pause_samples = [0, 0]
    for _ in range(3200):
        prev_enemy_shots = sum(1 for p in world.projectiles if not p.friendly)
        world.update(0.05, InputState())
        s = world.player.s
        for idx, (pause_start, pause_end) in enumerate(pause_windows):
            # Core silent zone: previous cylinder has left camera (+25m) and next has not entered fog (-170m)
            if pause_start + 25.0 <= s <= pause_end - 170.0:
                pause_samples[idx] += 1
                assert world.fleet_stage.visible_station_cylinders() == []
                assert all(not (e.alive and e.active) for e in world.enemies)
                cur_enemy_shots = sum(1 for p in world.projectiles if not p.friendly)
                assert cur_enemy_shots <= prev_enemy_shots
        if world.player.s > cyls[8].s_start:
            break

    # Both inter-wave pauses sustain >= 5 seconds (>= 100 steps at 0.05s) of completely empty, enemy-free space
    assert pause_samples[0] >= 100
    assert pause_samples[1] >= 100


def test_fleet_stage_wave0_spiral_and_wave1_jumping_crabs() -> None:
    world = GameWorld(stage="fleet")
    cyl1, _cyl2, cyl3 = world.station_cylinders[:3]

    # Wave 0 opens with a solo spiral carrier before Cylinder 1 becomes visible
    spirals = [e for e in world.enemies if e.kind == "spiral"]
    assert len(spirals) == 1
    assert spirals[0].trigger_s < cyl1.s_start - 200.0

    # Wave 1 Cylinder 3 is a mining mothership crowded with hull crabs, alongside regular Stage 1 fighters
    station_crabs = [e for e in world.enemies if e.kind == "crab" and e.host_cylinder_id == cyl3.cylinder_id]
    assert len(station_crabs) == 36
    cyl3_fighters = [
        e
        for e in world.enemies
        if e.kind in ("flank", "swoop") and cyl3.s_start - 25.0 <= e.trigger_s <= cyl3.s_end - 30.0
    ]
    assert len(cyl3_fighters) >= 6

    spiral_active = False
    leaped_crab_ids: set[int] = set()
    crabs_near_player: set[int] = set()
    cyl3_fighter_active = False

    for _ in range(1300):
        world.update(0.05, InputState())
        if spirals[0].alive and spirals[0].active:
            spiral_active = True

        if any(e.alive and e.active for e in cyl3_fighters):
            cyl3_fighter_active = True

        for crab in station_crabs:
            if crab.crab_state == "leaping" and crab.enemy_id not in leaped_crab_ids:
                leaped_crab_ids.add(crab.enemy_id)
                # Crabs jump up off the hull: outward motion dominates and is only slightly bent toward the player
                assert crab.crab_velocity.normalize().dot(crab.surface_normal) > 0.8
            is_leaping = crab.alive and crab.crab_state == "leaping"
            if is_leaping and (crab.position - world.player.world_pos).length() < 8.0:
                crabs_near_player.add(crab.enemy_id)

        if world.player.s > cyl3.s_end + 30.0:
            break

    assert spiral_active is True
    # Most crabs rotate into view and jump, and plenty of them still cross the player's lane
    assert len(leaped_crab_ids) >= 24
    assert len(crabs_near_player) >= 6
    assert cyl3_fighter_active is True


def _check_helix_chains_wrap_ship(ship_idx: int, clearance: float, drone_count: int) -> None:
    world = GameWorld(stage="fleet")
    ship = world.station_cylinders[ship_idx]
    all_chains = [e for e in world.enemies if e.kind == "chain" and e.chain_pattern == "station_helix"]
    assert len(all_chains) == 48
    helix_chains = [e for e in all_chains if e.host_cylinder_id == ship.cylinder_id]
    assert len(helix_chains) == drone_count
    lead, second = helix_chains[:2]
    perched = [e for e in world.enemies if e.kind == "hatch_drone" and e.host_cylinder_id == ship.cylinder_id]

    world.invincible = True  # Nobody dodges in this test
    world.player.s = ship.s_start - 60.0
    world.player.speed = fleet_cruise_speed(world.player.s, world.station_cylinders)
    world.elapsed = fleet_arrival_time(world.player.s, world.station_cylinders)
    radii: list[float] = []
    spacings: list[float] = []
    occluded_states: set[bool] = set()
    perched_gap = math.inf
    # The Wave 3 finale ships keep pace with the squadron, so also stop once every chain has streamed past
    while world.player.s < ship.s_end and any(ch.alive for ch in helix_chains):
        world.update(0.05, InputState())
        for ch in helix_chains:
            if ch.alive and ch.active:
                radii.append(math.hypot(ch.u - ship.center_u, ch.v - ship.center_v))
                occluded_states.add(world.fleet_stage.is_enemy_occluded_by_station(ch))
                for e in perched:
                    if e.alive and e.active and not e.hatch_launched:
                        perched_gap = min(perched_gap, (e.position - ch.position).length())
        if lead.alive and lead.active and second.alive and second.active:
            spacings.append((lead.position - second.position).length())

    # Drones keep their clearance outside the hull, stay tightly spaced, and wrap from behind to the front
    assert radii
    assert all(math.isclose(r, STATION_RADIUS + clearance, abs_tol=0.15) for r in radii)
    assert spacings
    assert all(3.0 <= d <= 5.5 for d in spacings)
    assert occluded_states == {True, False}
    if perched:
        # The wide helix stays well clear of the fighters sitting on the hull
        assert 10.0 < perched_gap < math.inf


def test_fleet_stage_wave2_first_ship_wide_helix_chains() -> None:
    _check_helix_chains_wrap_ship(3, 10.5, 12)


def test_fleet_stage_wave2_helix_chain_can_be_shot_down_with_fixed_aim() -> None:
    world = GameWorld(stage="fleet")
    ship = world.station_cylinders[3]
    chain = [e for e in world.enemies if e.kind == "chain" and e.host_cylinder_id == ship.cylinder_id]
    world.enemies = chain
    world.turrets = []
    world.wingmen = []
    world.player.s = ship.s_start - 5.0
    world.player.speed = fleet_cruise_speed(world.player.s, world.station_cylinders)
    world.elapsed = fleet_arrival_time(world.player.s, world.station_cylinders)

    # Holding the laser on one spot, without steering, picks off nearly the whole chain as it streams past
    while world.player.s < ship.s_end:
        world.update(1.0 / 60.0, InputState(aim_x=0.15, aim_y=0.45, fire=True))
        world.missiles.clear()
    assert sum(e.hp <= 0 for e in chain) >= 10


def test_fleet_stage_wave3_first_ship_helix_chains() -> None:
    _check_helix_chains_wrap_ship(6, 7.2, 12)


def test_fleet_stage_wave3_last_ship_helix_chains() -> None:
    _check_helix_chains_wrap_ship(8, 7.2, 24)


def _fleet_world_at_finale() -> GameWorld:
    world = GameWorld(stage="fleet")
    world.invincible = True
    world.player.s = world.station_cylinders[8].s_start - 60.0
    world.player.speed = fleet_cruise_speed(world.player.s, world.station_cylinders)
    world.elapsed = fleet_arrival_time(world.player.s, world.station_cylinders)
    return world


def test_fleet_stage_finale_ships_keep_pace_until_boss_dies() -> None:
    world = _fleet_world_at_finale()
    host, escort = world.station_cylinders[8:]
    boss = world.active_boss
    assert boss is not None
    assert boss.kind == "hull_parasite"
    assert math.isclose(host.s_start, escort.s_start)
    assert host.lane != escort.lane

    # The ship rolls more and more slowly until it has brought the boss round from behind the horizon
    steps: list[float] = []
    exposed = [world.weapons.is_boss_core_targetable(boss)]
    while host.angle != 0.0 or not steps:
        before = host.angle
        world.update(0.05, InputState())
        exposed.append(world.weapons.is_boss_core_targetable(boss))
        if len(exposed) > 2:
            steps.append(abs(host.angle - before))
        assert boss.volley_count == 0
        assert len(exposed) < 600
    assert all(b <= a + 1e-6 for a, b in itertools.pairwise(steps))
    assert steps[-1] < 0.01 * steps[0]
    assert not all(exposed)
    assert exposed[-1]
    assert world.fleet_stage.fleet_boss_engaged
    assert world.player.speed < 1.0

    for _ in range(1000):
        world.update(0.05, InputState())
        # The boss stays on the side of its ship that faces the player, always in view
        rel = boss.position - host.axis_origin
        radial = rel - host.axis_dir * rel.dot(host.axis_dir)
        assert STATION_RADIUS < radial.length() < STATION_RADIUS + 6.0
        assert host.angle == 0.0
        assert world.weapons.is_boss_core_targetable(boss)
    # 50 seconds later both ships are still alongside
    assert host.s_start + 40.0 < world.player.s < host.s_start + 50.0
    assert world.fleet_stage.fleet_boss_engaged
    assert world.fleet_scroll > 900.0

    aim = (boss.position - world.player.world_pos).normalize()
    for enemy in world.enemies:
        enemy.alive = False
    for turret in world.turrets:
        turret.alive = False
    sighted = world.weapons._find_laser_sight_target(world.player.world_pos, aim)  # noqa: SLF001
    assert sighted is not None
    assert sighted[0] == "boss"

    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
    assert world.fleet_cleared
    for _ in range(400):
        world.update(0.05, InputState())
    # The ships fall behind, nothing regrows any more, and the squadron cruises on without a new lap
    assert world.player.s > host.s_end
    assert world.player.lap == 1
    assert not any(t.alive for t in world.turrets)
    world.reset()
    assert not world.fleet_cleared
    assert world.active_boss is not None
    assert world.active_boss.alive


def test_fleet_stage_finale_turrets_and_perched_drones_regrow_out_of_sight() -> None:
    world = _fleet_world_at_finale()
    for _ in range(200):
        world.update(0.05, InputState())
    turrets = [t for t in world.turrets if t.cylinder_id == 10]
    drones = [e for e in world.enemies if e.kind == "hatch_drone" and e.host_cylinder_id == 10]
    others = [t for t in world.turrets if t.cylinder_id != 10]
    assert len(turrets) == 24
    assert len(drones) == 20
    for _cycle in range(2):
        for turret in (*turrets, *others):
            turret.alive = False
        for drone in drones:
            drone.alive = False
        revived: set[int] = set()
        launched: set[int] = set()
        for _ in range(520):  # A little more than one full turn of the hull
            was_dead = [t for t in turrets if not t.alive]
            world.update(0.05, InputState())
            for t in was_dead:
                if t.alive:
                    revived.add(t.turret_id)
                    assert not world.weapons.is_turret_visible_to_player(t)
            launched.update(e.enemy_id for e in drones if e.alive and e.hatch_launched)
        assert len(revived) == len(turrets)
        assert len(launched) == len(drones)
        assert not any(t.alive for t in others)


def test_only_the_ship_beside_the_fleet_boss_carries_four_rows_of_guns() -> None:
    world = _fleet_world_at_finale()
    host, escort = world.station_cylinders[8:]
    assert not any(t.cylinder_id == host.cylinder_id for t in world.turrets)
    guns = [t for t in world.turrets if t.cylinder_id == escort.cylinder_id]
    assert set(Counter(t.base_angle for t in guns).values()) == {len(FLEET_ROW_OFFSETS)}
    rows = sorted({t.base_angle for t in guns})
    assert len(rows) == 4
    for a, b in itertools.pairwise(rows):
        assert math.isclose(b - a, math.pi / 2.0)


def test_the_player_can_stay_out_of_the_sight_of_the_rows_of_guns() -> None:
    def shots(*, dodges: bool) -> int:
        world = _fleet_world_at_finale()
        assert world.active_boss is not None
        world.active_boss.fire_timer = math.inf
        world.enemies = []
        stage = world.fleet_stage
        while world.player.speed > 0.1:
            world.update(1.0 / 30.0, InputState())
        count = 0
        start = world.elapsed
        while world.elapsed < start + 20.0:
            move = (0.0, 0.0)
            if dodges:

                def exposure(direction: tuple[float, float]) -> float:
                    cost = 0.01 * math.hypot(*direction)
                    for delay in (0.1, 0.25, 0.4, 0.6, 0.8, 1.0, 1.3):
                        u = world.player.u + direction[0] * 17.0 * delay
                        v = max(-5.0, world.player.v + direction[1] * 17.0 * delay)
                        off = max(1.0, math.hypot(u, v) / 6.5)
                        cost += sum(
                            stage.row_sees(ship, angle, u / off, v / off, delay)
                            for ship in stage.finale_ships()
                            for angle in {t.base_angle for t in world.turrets if t.cylinder_id == ship.cylinder_id}
                        )
                    return cost

                turns = [i * math.tau / 16 for i in range(16)]
                move = min([(0.0, 0.0), *((math.cos(a), math.sin(a)) for a in turns)], key=exposure)
            world.projectiles.clear()
            world.update(1.0 / 30.0, InputState(move_x=move[0], move_y=move[1]))
            count += sum(not p.friendly for p in world.projectiles)
        return count

    idle = shots(dodges=False)
    dodging = shots(dodges=True)
    assert idle >= 20
    assert dodging <= 0.25 * idle


def test_fleet_stage_repair_ship_is_unarmed_and_sweeps_pillars_across_lanes() -> None:
    world = GameWorld(stage="fleet")
    ship = world.station_cylinders[1]
    assert [c.is_repair_ship for c in world.station_cylinders] == [False, True] + [False] * 8
    assert all(t.cylinder_id != ship.cylinder_id for t in world.turrets)
    hosted = [e for e in world.enemies if e.host_cylinder_id == ship.cylinder_id]
    assert len(hosted) >= 20
    assert {e.kind for e in hosted} == {"repair_bot"}
    assert all(not (ship.s_start <= e.trigger_s <= ship.s_end) for e in world.enemies if e not in hosted)

    # Three growing squadrons fill the way there from the first ship, and have passed before the pillars begin
    first_pillar_s = ship.s_start + min(p.s_local for p in world.repair_pillars)
    first_ship = world.station_cylinders[0]
    on_the_way = [e for e in world.enemies if first_ship.s_end < e.trigger_s < ship.s_start and e not in hosted]
    sizes = Counter(e.formation_id for e in on_the_way)
    assert [sizes[fid] for fid in sorted(sizes)] == [3, 4, 5]
    for enemy in on_the_way:
        flight_time = (enemy.base_s - enemy.trigger_s) / (BASE_SPEED + enemy.close_speed)
        assert enemy.trigger_s + BASE_SPEED * flight_time < first_pillar_s

    # Robots cling around the middle of the long pillars, not near their tips
    workers = [p for p in world.repair_pillars if p.has_worker]
    assert len(workers) == len(hosted)
    for bot, pillar in zip(hosted, workers, strict=True):
        exposed = pillar.tip_radius - ship.radius
        assert 0.3 <= (bot.spiral_radius_u - ship.radius) / exposed <= 0.55

    # Fly straight from the stage start so the hull rotation matches real play
    world.player.score = 0
    crossed_player = crossed_wingman = 0
    wing_clearance = math.inf
    hits = 0
    saw_bot = False
    prev_side: dict[tuple[int, int], float] = {}
    while world.player.s < ship.s_end + 5.0:
        hp_before = world.player.hp
        world.update(1.0 / 60.0, InputState())
        if world.player.s < ship.s_start - 60.0:
            continue
        hits += world.player.hp < hp_before
        # No shots are fired anywhere along the ship
        if world.player.s > ship.s_start:
            assert all(p.friendly for p in world.projectiles)
        saw_bot = saw_bot or any(e.alive and e.active for e in hosted)
        crafts = [(0.0, 0.0), *((wm.u, wm.v) for wm in world.wingmen)]
        for p_idx, pillar in enumerate(world.repair_pillars):
            ahead = ship.s_start + pillar.s_local - world.player.s
            if not (-0.6 <= ahead <= 60.0):
                continue
            ang = pillar.base_angle + ship.angle
            for c_idx, (u, v) in enumerate(crafts):
                du, dv = u - ship.center_u, v - ship.center_v
                along = du * math.cos(ang) + dv * math.sin(ang)
                side = dv * math.cos(ang) - du * math.sin(ang)
                if not (0.0 < along < pillar.tip_radius):
                    continue
                if c_idx > 0 and abs(ahead) < 0.6:
                    wing_clearance = min(wing_clearance, abs(side))
                key = (p_idx, c_idx)
                if abs(side) < 3.0 and prev_side.get(key, side) * side < 0.0:
                    crossed_player += c_idx == 0
                    crossed_wingman += c_idx > 0
                prev_side[key] = side

    # Pillars sweep across both lanes ahead of the squadron, and an undodged course gets hit
    assert crossed_player >= 5
    assert crossed_wingman >= 5
    assert hits >= 1
    assert saw_bot
    # Wingmen slip between the pillars
    assert wing_clearance > 1.5


def test_fleet_stage_three_repair_bots_hurry_along_their_pillars() -> None:
    world = GameWorld(stage="fleet")
    ship = world.station_cylinders[1]
    bots = [e for e in world.enemies if e.kind == "repair_bot"]
    assert sum(bot.is_busy for bot in bots) == 3

    step = 1.0 / 60.0
    paths = [[repair_bot_shift(bot, i * step) for i in range(1200)] for bot in bots]
    travelled = [sum(abs(b - a) for a, b in itertools.pairwise(path)) for path in paths]
    slowest_busy = min(way for way, bot in zip(travelled, bots, strict=True) if bot.is_busy)
    assert slowest_busy > 1.5 * max(way for way, bot in zip(travelled, bots, strict=True) if not bot.is_busy)
    pillars = [p for p in world.repair_pillars if p.has_worker]
    for bot, pillar, path in zip(bots, pillars, paths, strict=True):
        assert max(abs(b - a) for a, b in itertools.pairwise(path)) < 0.15  # No jumps
        assert ship.radius + 2.0 < bot.spiral_radius_u + min(path)
        assert bot.spiral_radius_u + max(path) < pillar.tip_radius - 2.0


def test_fleet_stage_repair_bot_is_harmless_but_destructible() -> None:
    world = GameWorld(stage="fleet")
    bot = next(e for e in world.enemies if e.kind == "repair_bot")
    world.player.s = bot.base_s - 40.0
    world.update(0.05, InputState())
    assert bot.active is True
    hp_before = world.player.hp
    bot.position = world.player.world_pos
    world._check_player_collisions(world.rail.sample(world.player.s))  # noqa: SLF001
    assert bot.alive is True
    assert world.player.hp == hp_before
    world.damage.apply_damage_to_enemy(bot, damage=1, from_wingman=False)
    assert bot.alive is False


def test_fleet_stage_wave2_perched_drones_and_drum2_hatches() -> None:
    world = GameWorld(stage="fleet")
    world.invincible = True  # Nobody dodges in this test
    cyl4 = world.station_cylinders[3]
    cyl5 = world.station_cylinders[4]
    assert cyl4.wave_index == 2
    assert cyl5.wave_index == 2

    # Wave 2 Cylinder 1 (upper-left) has hull-perched mini-fighters (no hatches)
    perched_drones = [
        e
        for e in world.enemies
        if e.kind == "hatch_drone" and e.host_hatch_id == 0 and e.host_cylinder_id < 10 and e.cut_side == 0
    ]
    assert len(perched_drones) == 20
    assert all(e.host_cylinder_id == cyl4.cylinder_id for e in perched_drones)

    # Wave 2 Cylinder 2 (bottom) hosts 4 end-hinged hatches: #1 and #3 have 1x5=5 craft, #2 and #4 have 2x5=10 each
    assert len(world.station_hatches) == 4
    assert [h.rows for h in world.station_hatches] == [1, 2, 1, 2]
    assert all(h.cylinder_id == cyl5.cylinder_id for h in world.station_hatches)
    hatch_drones = [e for e in world.enemies if e.kind == "hatch_drone" and e.host_hatch_id > 0]
    assert len(hatch_drones) == 30
    # Initially all hatches are closed and all stowed mini-fighters remain hidden
    assert all(h.state == "closed" and math.isclose(h.open_angle, 0.0) for h in world.station_hatches)
    assert all(not e.active and not e.hatch_launched for e in hatch_drones)

    # Track Drum 1 perched takeoff and Drum 2 per-hatch clinging visibility + simultaneous launch ticks
    saw_perched_on_cyl4: set[int] = set()
    took_off_from_cyl4: set[int] = set()
    saw_clinging_row: set[int] = set()
    first_launch_tick: dict[int, int] = {}

    for step in range(3000):
        world.update(0.05, InputState())
        for e in perched_drones:
            if e.active and not e.hatch_launched:
                saw_perched_on_cyl4.add(e.enemy_id)
            if e.hatch_launched:
                took_off_from_cyl4.add(e.enemy_id)

        for h in world.station_hatches:
            group = [e for e in hatch_drones if e.host_hatch_id == h.hatch_id]
            if h.state in ("opening", "open") and all(e.active and not e.hatch_launched for e in group):
                front_row = group[:5]
                span = (front_row[-1].position - front_row[0].position).length()
                assert span > 6.5
                if h.rows == 2:
                    rear_row = group[5:]
                    row_gap = abs((rear_row[0].position - front_row[0].position).dot(cyl5.axis_dir))
                    assert row_gap > 2.5
                saw_clinging_row.add(h.hatch_id)
            for e in group:
                if e.hatch_launched and e.enemy_id not in first_launch_tick:
                    first_launch_tick[e.enemy_id] = step
        if world.player.s > cyl5.s_end + 30.0:
            break

    # Wave 2 Drum 1: mini-fighters sit visibly perched on the hull and take off on approach
    assert len(saw_perched_on_cyl4) >= 16
    assert len(took_off_from_cyl4) >= 16

    # Wave 2 Drum 2: hatches #1 and #3 launch 5 craft simultaneously; hatches #2 and #4 launch 2x5=10 simultaneously
    assert len(saw_clinging_row) == 4
    for h in world.station_hatches:
        assert h.state == "launched"
        assert h.open_angle > math.radians(90.0)
        group = [e for e in hatch_drones if e.host_hatch_id == h.hatch_id]
        assert len(group) == h.rows * 5
        assert all(e.enemy_id in first_launch_tick for e in group)
        assert len({first_launch_tick[e.enemy_id] for e in group}) == 1


def test_fleet_stage_wave2_slows_rail_speed_and_matches_arrival_time() -> None:
    world = GameWorld(stage="fleet")
    world.invincible = True
    cyl4 = world.station_cylinders[3]
    cyl6 = world.station_cylinders[5]

    saw_full_before = False
    saw_half_in_wave2 = False
    saw_full_after = False
    max_time_error = 0.0

    while world.player.s < cyl6.s_end + 80.0:
        world.update(0.05, InputState())
        expected = fleet_arrival_time(world.player.s, world.station_cylinders)
        max_time_error = max(max_time_error, abs(world.elapsed - expected))
        if world.player.s < cyl4.s_start - 130.0:
            saw_full_before = saw_full_before or math.isclose(world.player.speed, BASE_SPEED)
        elif cyl4.s_start <= world.player.s <= cyl6.s_end:
            assert math.isclose(world.player.speed, FLEET_SLOW_SPEED, abs_tol=1e-3)
            saw_half_in_wave2 = True
        elif world.player.s > cyl6.s_end + 50.0:
            saw_full_after = saw_full_after or math.isclose(world.player.speed, BASE_SPEED)

    assert saw_full_before
    assert saw_half_in_wave2
    assert saw_full_after
    assert max_time_error < 0.15
    assert world.fleet_scroll > 250.0


def test_fleet_stage_main_guns_graze_squadron_before_ship_is_visible() -> None:
    world = GameWorld(stage="fleet")
    assert [c.has_main_guns for c in world.station_cylinders] == [True] + [False] * 9
    first = world.station_cylinders[0]
    initial_hp = world.player.hp

    salvo_seen = False
    closest = [math.inf] * (1 + len(world.wingmen))
    while world.player.s < first.s_start - 150.0:
        world.update(1.0 / 60.0, InputState())
        if not world.fleet_gun_beams:
            continue
        salvo_seen = True
        # The lead ship and its 8 neighbors fire 4 guns each, all at the same moment
        assert len(world.fleet_gun_beams) == 9 * 4
        assert len({b.age for b in world.fleet_gun_beams}) == 1
        assert world.fleet_stage.visible_fleet_formation() == []
        # The whole salvo, including its trailing end, is gone before the ship emerges from the fog
        assert world.fleet_stage.visible_station_cylinders() == []
        for i, pos in enumerate((world.player.world_pos, *(wm.position for wm in world.wingmen))):
            for beam in world.fleet_gun_beams:
                along = (pos - beam.origin).dot(beam.direction)
                if (beam.tail - beam.origin).length() <= along <= (beam.head - beam.origin).length():
                    closest[i] = min(closest[i], (pos - beam.origin - beam.direction * along).length())

    assert salvo_seen
    assert world.fleet_gun_beams == []
    # Player and exactly three wingmen get a near miss; nobody is actually struck
    assert closest[0] < 6.0
    assert sum(d < 6.0 for d in closest) == 4
    # Both wingmen flanking the player on screen are among them
    assert closest[1] < 6.0
    assert closest[-1] < 6.0
    assert min(closest) > FLEET_GUN_BEAM_RADIUS + 0.5
    assert world.player.hp == initial_hp

    # The salvo is fired once per run and rearmed by a reset
    world.reset()
    while world.player.s < first.s_start - 200.0:
        world.update(0.05, InputState())
    assert len(world.fleet_gun_beams) == 9 * 4


def test_fleet_stage_first_ship_leads_five_by_five_formation() -> None:
    world = GameWorld(stage="fleet")
    lead = world.station_cylinders[0]
    ships = [lead, *world.fleet_formation]
    assert len(ships) == 25
    assert len({round(c.center_u, 3) for c in ships}) == 5
    assert len({round(c.center_v, 3) for c in ships}) == 5
    assert all(math.isclose(c.s_start, lead.s_start) and math.isclose(c.s_end, lead.s_end) for c in ships)
    # Hulls never touch, and no sister ship reaches into the player's flight corridor
    for a, b in itertools.combinations(ships, 2):
        assert math.hypot(a.center_u - b.center_u, a.center_v - b.center_v) > 2.0 * STATION_RADIUS + 90.0
    assert all(math.hypot(c.center_u, c.center_v) > STATION_RADIUS + 12.0 for c in world.fleet_formation)

    # Sister ships are solid: they stop shots and block sightlines
    world.player.s = lead.s_start + 40.0
    world.update(0.05, InputState())
    above = min(world.fleet_formation, key=lambda c: math.hypot(c.center_u, c.center_v))
    center = above.axis_origin + above.axis_dir * 40.0
    assert world.weapons._hits_obstacle(center, 0.1) is True  # noqa: SLF001
    origin = world.player.world_pos
    assert world.weapons._raycast_blocker_distance(origin, (center - origin).normalize(), 150.0) < 110.0  # noqa: SLF001


def test_fleet_stage_open_hatch_doors_do_not_overlap_on_screen() -> None:
    world = GameWorld(stage="fleet")
    cyl5 = world.station_cylinders[4]
    world.player.s = cyl5.s_start - 70.0
    world.player.speed = fleet_cruise_speed(world.player.s, world.station_cylinders)
    world.elapsed = fleet_arrival_time(world.player.s, world.station_cylinders)

    pairs_seen: set[tuple[int, int]] = set()
    while world.player.s < cyl5.s_end:
        world.update(0.05, InputState())
        cam = world.camera
        fwd = (cam.target - cam.position).normalize()
        right = fwd.cross(cam.up).normalize()
        up = right.cross(fwd)
        boxes: dict[int, tuple[float, float, float, float]] = {}
        for h in world.station_hatches:
            if h.open_angle < 1.0:
                continue
            rel = [compute_hatch_drone_pose(cyl5, h, k)[0] - cam.position for k in range(h.rows * 5)]
            if min(r.dot(fwd) for r in rel) < 8.0:
                continue
            xs = [r.dot(right) / r.dot(fwd) for r in rel]
            ys = [r.dot(up) / r.dot(fwd) for r in rel]
            boxes[h.hatch_id] = (min(xs), max(xs), min(ys), max(ys))
        for (id_a, a), (id_b, b) in itertools.combinations(boxes.items(), 2):
            pairs_seen.add((id_a, id_b))
            assert a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2]
    assert {(1, 2), (2, 3), (3, 4)} <= pairs_seen


def test_fleet_stage_wave2_drum3_arrives_just_after_drum2_with_exposed_heavy_turrets() -> None:
    world = GameWorld(stage="fleet")
    cyl6 = world.station_cylinders[5]
    assert cyl6.wave_index == 2
    assert cyl6.lane == "upper_right"
    # It flies beside the hatch carrier but slightly deeper, without their hulls touching
    cyl5 = world.station_cylinders[4]
    assert 15.0 <= cyl6.s_start - cyl5.s_start <= 40.0
    assert math.hypot(cyl5.center_u - cyl6.center_u, cyl5.center_v - cyl6.center_v) > 2.0 * STATION_RADIUS + 8.0

    heavies = [t for t in world.turrets if t.is_heavy and t.cylinder_id == cyl6.cylinder_id]
    # Four heavy turrets sit near the front and four at the very rear of Cylinder 6
    assert sorted(t.s - cyl6.s_start for t in heavies) == pytest.approx([30.0] * 4 + [140.0] * 4)
    # A quarter turn of the hull puts every gun in the place of another one of its kind
    guns = [t for t in world.turrets if t.cylinder_id == cyl6.cylinder_id]
    assert len(guns) == 32
    for gun in guns:
        turned = [
            t
            for t in guns
            if t.is_heavy == gun.is_heavy
            and t.s == gun.s
            and math.cos(t.base_angle - gun.base_angle - math.pi / 2.0) > 0.9999
        ]
        assert len(turned) == 1
    # One heavy turret of each end faces the squadron as it arrives
    face = math.atan2(-cyl6.center_v, -cyl6.center_u)
    for offset in (30.0, 140.0):
        arrival = fleet_arrival_time(cyl6.s_start + offset - 66.0, world.station_cylinders)
        ends = [t for t in heavies if t.s == cyl6.s_start + offset]
        assert max(math.cos(t.base_angle + cyl6.spin_rate * arrival - face) for t in ends) > 0.99

    h0 = heavies[0]
    # Position player far downrange (155m away!) and verify heavy turret opens fire with 3 bullets simultaneously
    world.player.s = h0.s - 155.0
    world.update_player_frame(world.rail.sample(world.player.s))
    h0.base_angle = math.atan2(-cyl6.center_v, -cyl6.center_u) - cyl6.angle
    h0.fire_timer = 0.01
    world.projectiles.clear()
    world.fleet_stage.update_station_turrets(0.05)
    enemy_shots = [p for p in world.projectiles if not p.friendly]
    assert len(enemy_shots) >= 3

    # No barrier protects the turret: every hit counts from the start
    hp_before = h0.hp
    world.damage.apply_damage_to_turret(h0, damage=1, from_wingman=False)
    assert h0.hp == hp_before - 1
    world.damage.apply_damage_to_turret(h0, damage=h0.hp, from_wingman=False)
    assert h0.alive is False


def test_fleet_stage_wave3_drum1_chargers_and_drum2_four_way_axial_split() -> None:
    world = GameWorld(stage="fleet")
    cyl7 = world.station_cylinders[6]
    cyl8 = world.station_cylinders[7]
    assert cyl7.wave_index == 3
    assert cyl7.lane == "upper_right"
    assert cyl7.is_splittable is False
    assert cyl8.wave_index == 3
    assert cyl8.lane == "upper_left"
    assert cyl8.is_splittable is True

    # Wave 3 Drum 1 has Stage-1 high-speed chargers triggering strictly after Drum 1 begins
    w3_chargers = [e for e in world.enemies if e.kind == "charger"]
    assert len(w3_chargers) == 5
    assert all(cyl7.s_start < e.trigger_s < cyl7.s_end for e in w3_chargers)

    # Fly through Wave 3 Drum 1 and verify chargers rush in, spin-brake into 'hold', then 'lunge'
    world.player.s = cyl7.s_start - 10.0
    world.update_player_frame(world.rail.sample(world.player.s))
    saw_hold = False
    saw_lunge = False
    for _ in range(180):
        world.update(0.05, InputState())
        if any(e.active and e.charger_state == "hold" for e in w3_chargers):
            saw_hold = True
        if any(e.active and e.charger_state == "lunge" for e in w3_chargers):
            saw_lunge = True
        if saw_hold and saw_lunge:
            break
    assert saw_hold is True
    assert saw_lunge is True

    # Wave 3 Drum 2 owns 4 solid axial pie-wedges strictly parallel to cyl8.axis_dir
    split_world = GameWorld(stage="fleet")
    split_cyl = split_world.station_cylinders[7]
    pieces = [p for p in split_world.station_split_pieces if p.cylinder_id == split_cyl.cylinder_id]
    assert len(pieces) == 4
    assert [p.slice_index for p in pieces] == [0, 1, 2, 3]
    assert all(math.isclose(p.inner_radius, 0.0) for p in pieces)
    assert all(math.isclose(p.axis_dir.dot(split_cyl.axis_dir), 1.0, abs_tol=1e-5) for p in pieces)
    assert all(math.isclose(p.s_start, split_cyl.s_start) and math.isclose(p.s_end, split_cyl.s_end) for p in pieces)

    # Before trigger, all 4 pieces remain assembled on the cylinder axis
    split_world.player.s = split_cyl.s_start - 140.0
    split_world.update(0.05, InputState())
    assert split_cyl.split_triggered is False
    assert all(
        math.isclose(p.center_u, split_cyl.center_u) and math.isclose(p.center_v, split_cyl.center_v) for p in pieces
    )

    # On approach, the drum cracks like firewood, and its pieces take their places around the flight path before the entry
    split_world.player.s = split_cyl.s_start - 120.0
    split_world.turrets = []
    split_world.enemies = []
    split_world.projectiles.clear()
    while split_world.player.s < split_cyl.s_start:
        split_world.update(0.05, InputState())
    for u, v in ((0.0, 0.0), (6.0, 0.0), (-6.0, 0.0), (0.0, 6.0), (0.0, -6.0)):
        wall_dist = min(closest_point_to_split_piece(p, u, v)[0] for p in pieces)
        middle = STATION_SPLIT_ROAD_HALF_WIDTH * (math.sqrt(2.0) if u == v == 0.0 else 1.0)
        assert math.isclose(wall_dist, middle, abs_tol=0.02)
    assert all(closest_point_to_split_piece(p, 0.0, 0.0)[0] > PLAYER_RADIUS for p in pieces)

    # The squadron passes at half speed, unhurt in the middle, and its wingmen stay outside of the hull
    while split_world.player.s < split_cyl.s_end:
        split_world.update(0.05, InputState())
        assert split_world.player.speed <= FLEET_SLOW_SPEED + 1e-6
        for wm in split_world.wingmen:
            assert min(closest_point_to_split_piece(p, wm.u, wm.v)[0] for p in pieces) > 0.0
    assert not split_world.damage_log

    # Whoever leaves the roads runs into a wall
    split_world.player.s = split_cyl.s_start + 20.0
    for _ in range(10):
        split_world.update(0.05, InputState(move_x=0.7, move_y=0.7))
    assert {e.source for e in split_world.damage_log} == {"hull"}

    assert split_cyl.split_triggered is True
    assert all(math.isclose(p.roll_rate, 0.0) for p in pieces)
    # All 4 pieces separated distinctly from the original cylinder axis and from each other
    assert all(math.hypot(p.center_u - split_cyl.center_u, p.center_v - split_cyl.center_v) > 3.0 for p in pieces)
    distinct_centers = {(round(p.center_u, 1), round(p.center_v, 1)) for p in pieces}
    assert len(distinct_centers) == 4

    # Respawning resets the split drum and all 4 pieces cleanly back to their assembled state
    split_world._respawn_stage_entities()  # noqa: SLF001
    assert split_cyl.split_triggered is False
    assert all(
        math.isclose(p.center_u, split_cyl.center_u)
        and math.isclose(p.center_v, split_cyl.center_v)
        and p.split_active is False
        for p in pieces
    )


def test_fleet_stage_wave3_drum2_cut_face_small_turret_formations() -> None:
    world = GameWorld(stage="fleet")
    cyl8 = world.station_cylinders[7]
    cut_turrets = [t for t in world.turrets if t.is_cut_turret and not t.is_crossfire]
    assert all(t.hp == 1 for t in cut_turrets)
    # Two rings of four, with one gun of each on every piece of the ship
    rings = Counter((t.cut_group, t.s) for t in cut_turrets)
    assert sorted(rings.values()) == [4, 4]
    assert len({(t.cut_group, t.cut_rel_slice) for t in cut_turrets}) == 8

    # Concealed inside the closed cylinder before split
    world.player.s = cyl8.s_start - 140.0
    world.update(0.05, InputState())
    assert cyl8.split_triggered is False
    assert all(world.weapons.is_turret_visible_to_player(t) is False for t in cut_turrets)

    # After splitting, every group becomes visible & laser-hittable from some place in the crossing
    world.player.s = cyl8.s_start - 120.0
    world.invincible = True
    seen_visible_groups: set[int] = set()
    seen_laser_groups: set[int] = set()
    places = ((0.0, 0.0), (5.0, 0.0), (0.0, 5.0), (-5.0, 0.0), (0.0, -5.0))
    for step in range(400):
        world.update(0.05, InputState())
        if world.player.s < cyl8.s_start:
            continue
        world.player.u, world.player.v = places[step % len(places)]
        world.player.offset_u = world.player.u - world.player.base_u
        world.player.offset_v = world.player.v - world.player.base_v
        world.update_player_frame(world.rail.sample(world.player.s))
        for t in cut_turrets:
            if 10.0 <= t.s - world.player.s <= 85.0 and world.weapons.is_turret_visible_to_player(t):
                seen_visible_groups.add(t.cut_group)
                aim_dir = (t.position - world.player.world_pos).normalize()
                hit = world.weapons._find_laser_sight_target(world.player.world_pos + aim_dir * 1.4, aim_dir)  # noqa: SLF001
                if hit is not None and hit[0] == "turret" and hit[1] == t.turret_id:
                    seen_laser_groups.add(t.cut_group)
    assert seen_visible_groups == {1, 2}
    assert seen_laser_groups == {1, 2}


def test_a_quarter_turn_of_the_split_ship_puts_all_units_in_the_place_of_others() -> None:
    world = GameWorld(stage="fleet")
    world.invincible = True
    ship = next(c for c in world.station_cylinders if c.is_splittable)

    def places() -> dict[str, list[tuple[float, float, float]]]:
        found: dict[str, list[tuple[float, float, float]]] = {}
        units = [
            *(
                ("crossfire" if t.is_crossfire else "gun", t.position)
                for t in world.turrets
                if t.cylinder_id == ship.cylinder_id
            ),
            *(("fighter", e.position) for e in world.enemies if e.cut_side != 0 and e.active),
        ]
        center = sum((p.axis_origin for p in world.station_split_pieces), Vec3()) * 0.25
        for kind, position in units:
            rel = position - center
            found.setdefault(kind, []).append((rel.dot(ship.right), rel.dot(ship.up), rel.dot(ship.axis_dir)))
        return found

    # Whole, and then open
    for ahead, count in ((130.0, 24), (10.0, 32)):
        world.player.s = ship.s_start - ahead
        world.update(1.0 / 60.0, InputState())
        found = places()
        if count == 32:
            assert {kind: len(spots) for kind, spots in found.items()} == {"gun": 32, "crossfire": 4, "fighter": 20}
        for kind, spots in found.items():
            if ahead > 100.0 and kind == "crossfire":
                continue
            for x, y, z in spots:
                assert min(math.dist((-y, x, z), other) for other in spots) < 0.05


def _world_in_the_crossing() -> GameWorld:
    """Return the fleet stage as the squadron enters the split ship, with nothing but the guns of the crossfire."""
    world = GameWorld(stage="fleet")
    ship = next(c for c in world.station_cylinders if c.is_splittable)
    world.enemies = []
    world.turrets = [t for t in world.turrets if t.is_crossfire]
    world.player.s = ship.s_start - 120.0
    while world.player.s < ship.s_start - CROSSFIRE_START_AHEAD:
        world.update(1.0 / 60.0, InputState())
    return world


def _move_player(world: GameWorld, u: float, v: float) -> None:
    world.player.offset_u = u - world.player.base_u
    world.player.offset_v = v - world.player.base_v


def test_the_guns_of_the_crossing_sweep_its_roads_in_turn_and_hit_whoever_they_see() -> None:
    def hit_turns(hide_from: Callable[[int], tuple[float, float]]) -> tuple[set[int], int]:
        world = _world_in_the_crossing()
        stage = world.fleet_stage
        hits: set[int] = set()
        turns: list[int] = []
        while stage.crossing is not None:
            if stage.crossfire_age >= 0.0:
                _move_player(world, *hide_from(stage.crossfire_turn % 2))
            before = len(world.damage_log)
            world.update(1.0 / 60.0, InputState())
            if stage.crossfire_age >= 0.0:
                turns.append(stage.crossfire_turn)
            if len(world.damage_log) > before:
                assert stage.crossfire_charge is None  # Never during the warning
                assert {e.source for e in world.damage_log} == {"crossfire"}
                hits.add(stage.crossfire_turn)
        assert sorted(set(turns)) == list(range(turns[-1] + 1))
        return hits, turns[-1]

    # In the other road, every sweep passes by. In the same one or in the middle, every full sweep hits
    hits, last = hit_turns(lambda road: (0.0, 5.5) if road == 0 else (5.5, 0.0))
    assert last >= 3
    assert not hits
    hits, _ = hit_turns(lambda _road: (0.0, 0.0))
    assert hits >= set(range(last))
    hits, _ = hit_turns(lambda _road: (5.5, 0.0))
    assert hits >= {0, 2}
    assert not any(turn % 2 for turn in hits)


def test_a_road_without_guns_left_is_safe() -> None:
    world = _world_in_the_crossing()
    for gun in world.turrets:
        if gun.cut_group == CROSSFIRE_GUN_GROUP:
            world.damage.apply_damage_to_turret(gun, damage=gun.hp, from_wingman=False)
    roads: set[int | None] = set()
    while world.fleet_stage.crossing is not None:
        _move_player(world, 5.5, 0.0)
        world.update(1.0 / 60.0, InputState())
        roads.add(world.fleet_stage.crossfire_road)
    assert roads == {None, 1}
    assert not world.damage_log


def test_the_beams_of_the_crossfire_end_at_the_corner_behind_which_the_player_hides() -> None:
    world = _world_in_the_crossing()
    stage = world.fleet_stage
    while stage.crossfire_road is None or stage.crossfire_charge is not None:
        world.update(1.0 / 60.0, InputState())
    beams = stage.crossfire_beams()
    assert len(beams) == 2
    assert all(_line_distance(world.player.world_pos, b.start, b.end) < 0.6 for b in beams)
    _move_player(world, 0.0, 5.5)
    world.update(1.0 / 60.0, InputState())
    assert stage.is_hidden_in_crossing(world.player.u, world.player.v, 0)
    assert all(_line_distance(world.player.world_pos, b.start, b.end) > PLAYER_RADIUS for b in stage.crossfire_beams())


def _line_distance(point: Vec3, start: Vec3, end: Vec3) -> float:
    way = (end - start).normalize()
    rel = point - start
    return (rel - way * rel.dot(way)).length()


def test_moon_stage_crater_cover_and_sweeping_tower_laser() -> None:
    world = GameWorld(stage="moon")
    assert world.stage == "moon"
    assert len(world.crater_ridges) == 8
    # Crater rim walls are spaced widely along depth with a broad quiet pause before Wave 2
    for r0, r1 in itertools.pairwise(world.crater_ridges):
        assert r1.s - r0.s >= 150.0
    wave1_ridges = [r for r in world.crater_ridges if r.s < MOON_WAVE2_TRIGGER_S]
    wave2_ridges = [r for r in world.crater_ridges if r.s >= MOON_WAVE2_TRIGGER_S]
    assert len(wave1_ridges) == 3
    assert len(wave2_ridges) == 5
    assert wave2_ridges[0].s - wave1_ridges[-1].s >= 250.0
    # Consecutive crater walls vary their peak left and right instead of all centering at x=0
    assert any(r.peak_offset_x < -10.0 for r in world.crater_ridges)
    assert any(r.peak_offset_x > 10.0 for r in world.crater_ridges)
    assert world.ring_radius == 0.0
    assert len(world.wingmen) == SPACE_WINGMAN_COUNT
    # At stage start, moon uses a V-formation with 2 wingmen on the left and 3 on the right (none blocking center)
    assert sum(1 for wm in world.wingmen if wm.v_offset_u < 0.0) == 2
    assert sum(1 for wm in world.wingmen if wm.v_offset_u > 0.0) == 3

    # Wave 1 starts with the distant tower silent and NO aerial enemies until partway through Wave 1
    assert world.moon_tower_active is False
    assert world.moon_blade_laser is None
    assert len(world.tower_strikes) == 0
    for _ in range(95):  # 4.75s (s ~ 27 -> 141): approaching Ridge 1, still no tower beams and no aerial enemies
        world.update(0.05, InputState())
    assert world.moon_tower_active is False
    assert world.moon_blade_laser is None
    assert len(world.tower_strikes) == 0
    aerial = [e for e in world.enemies if e.kind not in ("tank", "infantry", "springer")]
    assert all(not e.active for e in aerial)

    # Continuing into mid-Wave 1 activates the first aerial enemy formation while the tower stays silent
    for _ in range(85):  # +4.25s (s ~ 141 -> 243)
        world.update(0.05, InputState())
    assert world.moon_tower_active is False
    assert world.moon_blade_laser is None
    assert len(world.tower_strikes) == 0
    assert any(e.active for e in aerial)

    # No aerial formations trigger during the quiet inter-wave mare pause between Wave 1 and Wave 2
    wave1_end_s = wave1_ridges[-1].s
    assert not any(wave1_end_s <= e.trigger_s <= MOON_WAVE2_TRIGGER_S for e in aerial if e.kind != "spiral")
    # In Wave 2 they keep coming, all the way to the tower
    triggers = sorted({e.trigger_s for e in aerial if e.trigger_s > MOON_WAVE2_TRIGGER_S})
    assert all(s1 - s0 <= BASE_SPEED * 4.5 for s0, s1 in itertools.pairwise([*triggers, MOON_BOSS_TRIGGER_S]))

    # Entering Wave 2 activates the distant tower's continuous sweeping laser blade
    blade_world = GameWorld(stage="moon")
    blade_world.player.s = MOON_WAVE2_TRIGGER_S
    blade_world.update(0.05, InputState())
    assert blade_world.moon_tower_active is True
    blade = blade_world.moon_blade_laser
    assert blade is not None
    u_samples: list[float] = []
    saw_slash = False
    max_trail_len = 0
    for _ in range(70):
        blade_world.update(0.05, InputState())
        u_samples.append(blade.u)
        saw_slash = saw_slash or blade.is_slashing
        max_trail_len = max(max_trail_len, len(blade.trail_uv))
        assert math.isclose(
            (blade.target_pos - blade_world.player.world_pos).dot(blade_world.player.forward),
            0.0,
            abs_tol=1e-4,
        )
    assert saw_slash is True
    assert min(u_samples) < -18.0
    assert max(u_samples) > 18.0
    assert max_trail_len >= 2

    # Flying low behind the first Wave 2 crater wall shelters the player from the active laser tower
    first_w2_ridge = wave2_ridges[0]
    world.player.s = first_w2_ridge.s - 28.0
    world.player.offset_v = -2.5  # Low altitude inside crater basin (~5.7m < ridge height 10.8m)
    world.update(0.05, InputState())
    assert world.moon_tower_active is True
    assert world.player_in_crater_cover is True

    # Climbing high above the crater ridge exposes the player to the distant tower's line of sight
    world.player.offset_v = 7.5
    world.update(0.05, InputState())
    assert world.player_in_crater_cover is False

    # The tower only sweeps its continuous beam, and never fires a telegraphed strike on the way
    run_world = GameWorld(stage="moon")
    run_world.invincible = True
    run_world.player.s = MOON_WAVE2_TRIGGER_S
    while run_world.player.s < MOON_BOSS_TRIGGER_S - 5.0:
        run_world.player.offset_v = 5.0
        run_world.update(0.05, InputState())
        assert run_world.moon_blade_laser is not None
        assert run_world.tower_strikes == []

    # Laser aimed into a Wave 2 crater wall stops at the wall before reaching the player plane;
    # laser clearing the wall stops cleanly at the lunar floor or a rear crater wall behind the player
    clip_world = GameWorld(stage="moon")
    w2_ridges = [r for r in clip_world.crater_ridges if r.s >= MOON_WAVE2_TRIGGER_S]
    ridge1 = w2_ridges[0]
    clip_world.player.s = ridge1.s - 30.0
    clip_world.update(0.05, InputState())
    p_pos = clip_world.player.world_pos
    p_fwd = clip_world.player.forward

    blocked_geom = compute_moon_beam_geometry(
        clip_world.moon_tower_emitter,
        Vec3(0.0, 4.0, ridge1.position.z),
        p_pos,
        p_fwd,
        clip_world.crater_ridges,
    )
    assert blocked_geom is not None
    assert blocked_geom.reaches_player_plane is False
    assert blocked_geom.plane_hit is None
    assert blocked_geom.terrain_hit is not None
    assert blocked_geom.beam_end.z <= ridge1.position.z

    ridge2 = w2_ridges[1]
    clip_world.player.s = ridge2.s - 30.0
    clip_world.update(0.05, InputState())
    p2_pos = clip_world.player.world_pos
    p2_fwd = clip_world.player.forward
    clear_geom = compute_moon_beam_geometry(
        clip_world.moon_tower_emitter,
        Vec3(0.0, ridge2.height + 2.5, ridge2.position.z),
        p2_pos,
        p2_fwd,
        clip_world.crater_ridges,
    )
    assert clear_geom is not None
    assert clear_geom.reaches_player_plane is True
    assert clear_geom.plane_hit is not None
    assert clear_geom.terrain_hit is not None
    # Terminates cleanly at the rear crater wall or lunar ground behind the player
    assert clear_geom.beam_end.y >= -0.05
    assert clear_geom.beam_end.z <= ridge1.position.z + ridge1.depth


def test_moon_stage_enemies_fly_high_above_walls_on_overlook_trajectory() -> None:
    world = GameWorld(stage="moon")
    assert len(world.enemies) >= 12

    # Position player just before the first lunar enemy formation triggers
    first_squad = [e for e in world.enemies if e.formation_id == 1]
    assert first_squad
    world.player.s = max(0.0, first_squad[0].trigger_s - 2.0)

    saw_active = False
    saw_high_entry = False
    saw_descent_overlook = False
    saw_downward_facing = False
    saw_overhead_pullup = False
    min_y_over_mid = float("inf")
    pullup_max_y = 0.0

    for _ in range(95):  # 4.75s covers entry, overlook glide, and overhead pull-up
        world.update(0.05, InputState())
        for enemy in first_squad:
            if not enemy.active or not enemy.alive:
                continue
            saw_active = True
            terrain_y = moon_terrain_height(enemy.position.x, enemy.position.z, world.crater_ridges)
            # Never clips crater walls or lunar ridges, and always stays above the player
            assert enemy.position.y >= terrain_y + 5.0
            assert enemy.position.y >= world.player.world_pos.y + 5.0

            ahead = enemy.s - world.player.s
            if ahead > 65.0 and enemy.position.y > 26.0:
                saw_high_entry = True
            if 22.0 <= ahead <= 55.0:
                min_y_over_mid = min(min_y_over_mid, enemy.position.y)
                if enemy.position.y < 25.0:
                    saw_descent_overlook = True
                if enemy.facing.y < -0.10:
                    saw_downward_facing = True
            if ahead < 10.0:
                pullup_max_y = max(pullup_max_y, enemy.position.y)
                if pullup_max_y > min_y_over_mid + 2.0:
                    saw_overhead_pullup = True

    assert saw_active is True
    assert saw_high_entry is True
    assert saw_descent_overlook is True
    assert saw_downward_facing is True
    assert saw_overhead_pullup is True


def test_moon_stage_valley_plants_are_grounded_and_unarmed() -> None:
    world = GameWorld(stage="moon")
    assert len(world.moon_plants) >= 16
    # The opening plants and the entire patrol circle of each escort clear the city on opposite sides.
    outskirts = [p for p in world.moon_plants if p.s < world.crater_ridges[0].s]
    assert len(outskirts) == 2
    for side, plant in zip((-1, 1), outskirts, strict=True):
        assert side * plant.position.x > 30
        escort = next(t for t in _moon_tanks(world) if t.plant_id == plant.plant_id)
        assert side * escort.anchor_x - escort.orbit_radius > 30
    # At least one plant sits in every intra-wave valley, while the wide inter-wave pause stays clear
    for r0, r1 in itertools.pairwise(world.crater_ridges):
        if r1.s - r0.s > 240.0:
            assert not any(r0.s < p.s < r1.s for p in world.moon_plants)
        else:
            assert any(r0.s < p.s < r1.s for p in world.moon_plants)
    for plant in world.moon_plants:
        ground_y = moon_terrain_height(plant.position.x, plant.position.z, world.crater_ridges)
        assert math.isclose(plant.position.y, ground_y, abs_tol=1e-4)

    # Disable enemies, escort tanks, and tower hazards; the plants themselves never fire
    for enemy in world.enemies:
        enemy.alive = False
    world.moon_blade_laser = None
    first_valley_plant = next(p for p in world.moon_plants if world.crater_ridges[0].s < p.s < world.crater_ridges[1].s)
    world.player.s = max(0.0, first_valley_plant.s - 30.0)
    world.player.offset_v = -2.0
    for _ in range(40):
        world.update(0.05, InputState())
    assert not any(not proj.friendly for proj in world.projectiles)


def _moon_tanks(world: GameWorld) -> list[MoonTank]:
    return [e for e in world.enemies if isinstance(e, MoonTank) and e.kind == "tank"]


def test_moon_approach_passes_the_rooftop_then_levels_out_before_the_crater() -> None:
    world = GameWorld(stage="moon")
    guard = next(e for e in world.enemies if e.kind == "infantry")
    player = world.player
    assert math.isclose(guard.position.y, 12.16)
    assert 115 < player.world_pos.y < 125
    assert player.forward.y < 0
    for _ in range(74):
        previous = player.world_pos
        world.update(0.05, InputState())
        # The camera keeps its distance, however fast the dive is
        assert 24 < (world.camera.position - player.world_pos).length() < 30
        assert player.world_pos.y <= previous.y
        assert player.world_pos.z < previous.z
    assert abs(player.world_pos.z - guard.position.z) < 1
    assert 3 < player.world_pos.y - guard.center.y < 4
    for _ in range(26):
        world.update(0.05, InputState())
    assert player.s < world.crater_ridges[0].s
    # Its course is level by now, apart from what the slope of the first rim may already push the ship up
    assert math.isclose(player.world_pos.y - player.offset_v, 10.6)
    assert player.forward == Vec3(0, 0, -1)


def test_rooftop_infantry_stands_fires_and_falls_to_one_laser() -> None:
    world = GameWorld(stage="moon")
    guard = next(e for e in world.enemies if e.kind == "infantry")
    start = guard.position
    for _ in range(36):
        world.update(0.05, InputState())
    assert guard.position == start
    assert sum(1 for p in world.projectiles if not p.friendly and p.damage == 0) >= 2
    _aim_circle_at(world, guard.center)
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert any(t.target_id == guard.enemy_id for t in world.locked_targets)
    world.player.aim_dir = (guard.center - world.player.world_pos).normalize()
    assert world.weapons._fire_instant_laser()  # noqa: SLF001
    assert not guard.alive
    assert world.wrecks[-1].shape == "infantry"


def test_moon_stage_mini_tanks_patrol_near_plants_and_jolt_ship_harmlessly() -> None:
    world = GameWorld(stage="moon")
    tanks = _moon_tanks(world)
    assert len(tanks) >= len(world.moon_plants)
    plants_by_id = {p.plant_id: p for p in world.moon_plants}

    # Plant-escort tanks spawn near their assigned plant, plus exactly 1 lone scout in the quiet mare pause
    lone_tanks = [t for t in tanks if t.plant_id == 0]
    assert len(lone_tanks) == 1
    wave1_end_z = world.crater_ridges[2].position.z
    wave2_start_z = world.crater_ridges[3].position.z
    assert wave2_start_z < lone_tanks[0].position.z < wave1_end_z
    for tank in tanks:
        if tank.plant_id > 0:
            plant = plants_by_id[tank.plant_id]
            horiz_dist = math.hypot(tank.position.x - plant.position.x, tank.position.z - plant.position.z)
            assert 3.5 <= horiz_dist <= 8.0
        ground_y = moon_terrain_height(tank.position.x, tank.position.z, world.crater_ridges)
        assert math.isclose(tank.position.y, ground_y, abs_tol=0.12)

    # Isolate tanks in the first valley to verify slow movement and rapid harmless autocannon bursts
    for enemy in world.enemies:
        enemy.alive = enemy.kind == "tank"
    world.moon_blade_laser = None
    valley_plant = next(p for p in world.moon_plants if world.crater_ridges[0].s < p.s < world.crater_ridges[1].s)
    tank = next(t for t in tanks if t.plant_id == valley_plant.plant_id)
    start_pos = tank.position

    world.player.s = max(0.0, valley_plant.s - 60.0)
    world.player.offset_v = 1.5
    tank.fire_timer = 0.05

    weak_shots_seen = 0
    for _ in range(28):  # 1.4s
        world.update(0.05, InputState())
        weak_shots_seen = max(weak_shots_seen, sum(1 for p in world.projectiles if not p.friendly and p.damage == 0))

    moved_dist = (tank.position - start_pos).length()
    assert 0.5 < moved_dist < 5.0  # Slow patrol movement (~2.1 m/s over 1.4s)
    assert weak_shots_seen >= 2  # Fires rapid autocannon bursts of harmless (damage=0) rounds

    # Direct hit from a weak tank round deals zero HP damage, yet jolts the ship & disrupts aim
    hp_before = world.player.hp
    aim_before = world.player.aim_dir
    bank_before = world.player.bank_angle
    world.projectiles.append(
        Projectile(
            position=world.player.world_pos + world.player.right * 0.4,
            velocity=world.player.right * -40.0,
            friendly=False,
            ttl=1.0,
            radius=0.22,
            damage=0,
        )
    )
    world.weapons.update_projectiles(0.01)
    assert world.player.hp == hp_before
    assert world.player.invuln_timer == 0.0
    assert world.hit_flash_timer == 0.0
    assert world.player.jolt_amp > 0.3
    assert abs(world.player.bank_angle - bank_before) > 0.08
    assert (world.player.aim_dir - aim_before).length() > 0.05

    # Aiming directly at a tiny tank lets the player destroy it with the forward laser
    aim_to_tank = (tank.position + tank.surface_normal * 0.55 - world.player.world_pos).normalize()
    world.player.aim_dir = aim_to_tank
    assert world.weapons._fire_instant_laser() is True  # noqa: SLF001
    assert tank.alive is False

    # Tiny lunar tanks can also be locked onto and destroyed by homing missiles
    missile_world = GameWorld(stage="moon")
    for enemy in missile_world.enemies:
        enemy.alive = enemy.kind == "tank"
    missile_world.moon_blade_laser = None
    target_plant = next(
        p
        for p in missile_world.moon_plants
        if missile_world.crater_ridges[0].s < p.s < missile_world.crater_ridges[1].s
    )
    target_tank = next(t for t in _moon_tanks(missile_world) if t.plant_id == target_plant.plant_id)
    missile_world.player.s = max(0.0, target_plant.s - 44.0)
    missile_world.player.offset_v = 1.5
    missile_world.update(0.05, InputState())

    _aim_circle_at(missile_world, target_tank.center)  # The tank may be far aside, depending on the terrain
    missile_world.weapons._update_lockon_targets()  # noqa: SLF001
    assert any(t.target_kind == "enemy" and t.target_id == target_tank.enemy_id for t in missile_world.locked_targets)

    missile_world.weapons._fire_missile_salvo()  # noqa: SLF001
    assert any(m.target_kind == "enemy" and m.target_id == target_tank.enemy_id for m in missile_world.missiles)
    for _ in range(90):
        missile_world.weapons.update_missiles(0.04)
        if not target_tank.alive:
            break
    assert target_tank.alive is False


def test_held_lock_stacks_to_remaining_hp_and_launches_in_order() -> None:
    world = GameWorld(stage="space")
    world.enemies.clear()
    world.turrets.clear()
    world.beacons = world.beacons[:2]
    heavy, light = world.beacons
    heavy.hp, light.hp = 7, 3
    heavy.position = world.player.world_pos + world.player.lock_forward * 40.0
    light.position = world.player.world_pos + world.player.lock_forward * 50.0
    world.weapons._update_lockon_targets()  # noqa: SLF001
    world.weapons._update_lockon_targets(0.29)  # noqa: SLF001
    assert len(world.locked_targets) == 2
    world.weapons._update_lockon_targets(0.01)  # noqa: SLF001
    assert len(world.locked_targets) == 3
    world.weapons._update_lockon_targets(1.0)  # noqa: SLF001
    assert len(world.locked_targets) == 4
    heavy.hp = 6
    world.weapons._update_lockon_targets(acquire=False)  # noqa: SLF001
    world.weapons._fire_missile_salvo()  # noqa: SLF001
    assert [m.target_id for m in world.missiles] == [heavy.beacon_id, light.beacon_id, heavy.beacon_id]


def test_multi_lock_caps_at_six_and_resets_outside_sight() -> None:
    world = GameWorld(stage="space")
    world.enemies.clear()
    world.turrets.clear()
    world.beacons = world.beacons[:1]
    target = world.beacons[0]
    target.hp = 100
    point = world.player.world_pos + world.player.lock_forward * 40.0
    target.position = point
    world.weapons._update_lockon_targets()  # noqa: SLF001
    world.weapons._update_lockon_targets(2.0)  # noqa: SLF001
    assert len(world.locked_targets) == 6
    target.position = point + world.player.lock_right * 50.0
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert not world.locked_targets
    target.position = point
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert len(world.locked_targets) == 1


def test_lockon_preserves_acquisition_order_over_distance() -> None:
    world = GameWorld(stage="space")
    for enemy in world.enemies:
        enemy.alive = False
    for b in world.beacons:
        b.alive = False

    far_beacon = world.beacons[0]
    near_beacon = world.beacons[1]
    far_beacon.alive = True
    near_beacon.alive = False
    far_beacon.position = world.player.world_pos + world.player.lock_forward * 72.0

    # Acquire the farther target first
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert [(t.target_kind, t.target_id) for t in world.locked_targets] == [("beacon", far_beacon.beacon_id)]

    # Later a much nearer target enters the lock-on cylinder -> original target stays first in acquisition order
    near_beacon.alive = True
    near_beacon.position = world.player.world_pos + world.player.lock_forward * 24.0
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert [(t.target_kind, t.target_id) for t in world.locked_targets] == [
        ("beacon", far_beacon.beacon_id),
        ("beacon", near_beacon.beacon_id),
    ]


def test_moon_tower_boss_barrier_pillar_and_armor_panel_routes() -> None:
    # --- Route A: Destroy 4 lower barrier generators -> expose lower pillar -> destroy boss ---
    w_a = GameWorld(stage="moon")
    w_a.invincible = True  # Nobody dodges in this test
    assert w_a.active_boss is not None
    assert w_a.active_boss.kind == "moon_tower"
    assert w_a.moon_boss_engaged is False

    # Approaching the tower engages the standoff hover with gentle lateral sway
    w_a.player.s = MOON_BOSS_TRIGGER_S + 2.0
    sway_xs: list[float] = []
    for _ in range(90):  # 4.5s
        w_a.update(0.05, InputState())
        sway_xs.append(w_a.player.world_pos.x)
    assert w_a.moon_boss_engaged is True
    assert math.isclose(w_a.player.s, MOON_BOSS_STANDOFF_S, abs_tol=1.5)
    assert max(sway_xs) - min(sway_xs) > 2.0

    # Boss searchlight beam rotates smoothly at a constant speed through a full 360-degree circle,
    # staying active even while pointing behind the tower and sweeping across the player plane in front
    blade = w_a.moon_blade_laser
    assert blade is not None
    assert blade.is_rotary is True
    prev_ang = blade.sweep_angle
    total_rot = 0.0
    saw_front_plane_hit = False
    saw_rear_sweep = False
    for _ in range(180):  # 9.0s (> 1 full 360-degree revolution at 0.72 rad/s)
        w_a.update(0.05, InputState())
        step_ang = (blade.sweep_angle - prev_ang) % math.tau
        assert math.isclose(step_ang, MOON_BOSS_SEARCHLIGHT_SPEED * 0.05, abs_tol=1e-4)
        total_rot += step_ang
        prev_ang = blade.sweep_angle
        geom = compute_moon_beam_geometry(
            blade.origin,
            blade.target_pos,
            w_a.player.world_pos,
            w_a.player.forward,
            w_a.crater_ridges,
            allow_away_from_plane=True,
        )
        assert geom is not None
        if geom.reaches_player_plane:
            saw_front_plane_hit = True
        else:
            saw_rear_sweep = True
    assert total_rot >= math.tau
    assert saw_front_plane_hit is True
    assert saw_rear_sweep is True

    boss_a = w_a.active_boss
    assert boss_a is not None
    gens_a = [p for p in boss_a.pods if p.pod_kind == "barrier_gen"]
    panels_a = [p for p in boss_a.pods if p.pod_kind == "tower_panel"]
    lower_pillar = next(p for p in boss_a.pods if p.pod_kind == "tower_pillar" and p.barrier_group == 0)
    # 5-vertex square-pyramid barrier (front apex + 4 base corners) enclosing the lower opening
    assert len(gens_a) == 5
    apex_gen = next(g for g in gens_a if g.vertex_index == 0)
    base_gens = [g for g in gens_a if g.vertex_index != 0]
    assert len(base_gens) == 4
    assert all(apex_gen.position.z > bg.position.z + 6.0 for bg in base_gens)
    assert len(panels_a) == 6
    assert boss_a.has_active_barrier is True
    assert boss_a.is_pod_shielded(lower_pillar) is True

    # Wingmen break away from the player and encircle the tower with the player from 6 distinct directions (~60 deg)
    assert len(w_a.wingmen) == SPACE_WINGMAN_COUNT
    tower = w_a.moon_tower_base
    surround_angles = [
        math.degrees(math.atan2(pos.x - tower.x, pos.z - tower.z)) % 360.0
        for pos in [w_a.player.world_pos, *(wm.position for wm in w_a.wingmen)]
    ]
    surround_angles.sort()
    gaps = [
        (surround_angles[(i + 1) % len(surround_angles)] - surround_angles[i]) % 360.0
        for i in range(len(surround_angles))
    ]
    assert all(38.0 <= gap <= 82.0 for gap in gaps)
    assert all((wm.position - w_a.player.world_pos).length() > 35.0 for wm in w_a.wingmen)

    # Dozens of tiny 4-legged tanks spawn in an outer 360-degree ring around the boss, player, and wingmen,
    # scaled to 3/4 density (21 tanks) to make room for the 4 NSEW ground laser cannons
    boss_ring_tanks = [t for t in _moon_tanks(w_a) if t.is_boss_escort]
    assert len(boss_ring_tanks) == 21
    ring_quadrants = {(t.position.x >= tower.x, t.position.z >= tower.z) for t in boss_ring_tanks}
    assert len(ring_quadrants) == 4
    assert any(t.aim_player for t in boss_ring_tanks)
    assert any(not t.aim_player for t in boss_ring_tanks)
    # Pause tower & ground laser cannons briefly to verify boss-ring tanks pepper & jolt harmlessly
    w_a.moon_blade_laser = None
    w_a.tower_strikes.clear()
    for cannon in boss_a.pods:
        if cannon.pod_kind == "laser_cannon":
            cannon.fire_timer = 999.0
    hp_before_pepper = w_a.player.hp
    saw_weak_volley = False
    saw_jolt_disruption = False
    for _ in range(70):
        w_a.update(0.05, InputState())
        if any(not p.friendly and p.damage == 0 for p in w_a.projectiles):
            saw_weak_volley = True
        if w_a.player.jolt_amp > 0.25:
            saw_jolt_disruption = True
    assert saw_weak_volley is True
    assert saw_jolt_disruption is True
    assert w_a.player.hp == hp_before_pepper

    # Lower pillar resists damage while pyramid barrier is active
    hp0 = boss_a.hp
    w_a.damage.apply_damage_to_boss_pod(lower_pillar, damage=5, from_wingman=False)
    assert boss_a.hp == hp0

    # Destroy all 5 pyramid barrier generators -> barrier drops and lower pillar becomes vulnerable
    for gen in gens_a:
        w_a.damage.apply_damage_to_boss_pod(gen, damage=gen.hp, from_wingman=False)
    assert boss_a.has_active_barrier is False
    assert boss_a.is_pod_shielded(lower_pillar) is False

    # Attacking the exposed lower pillar destroys the tower boss and clears the stage
    w_a.damage.apply_damage_to_boss_pod(lower_pillar, damage=boss_a.hp, from_wingman=False)
    assert boss_a.alive is False
    assert w_a.moon_cleared is True
    assert w_a.moon_blade_laser is None
    assert len(w_a.tower_strikes) == 0

    # --- Route B: Strip an upper armor panel with laser + homing missiles -> expose internal pillar -> destroy boss ---
    w_b = GameWorld(stage="moon")
    w_b.invincible = True  # Nobody dodges in this test
    w_b.player.s = MOON_BOSS_STANDOFF_S
    w_b.update(0.05, InputState())
    boss_b = w_b.active_boss
    assert boss_b is not None
    panel = max((p for p in boss_b.pods if p.pod_kind == "tower_panel"), key=lambda p: p.position.y)
    hidden_pillar = next(
        p for p in boss_b.pods if p.pod_kind == "tower_pillar" and p.barrier_group == panel.barrier_group
    )
    assert boss_b.is_pod_shielded(hidden_pillar) is True

    # Panel takes normal laser damage (1) AND heavy homing missile damage (3 per missile)
    panel_hp0 = panel.hp
    w_b.player.aim_dir = (panel.position - w_b.player.world_pos).normalize()
    assert w_b.weapons._fire_instant_laser() is True  # noqa: SLF001
    assert panel.hp == panel_hp0 - 1

    # Lock onto the panel and pelt it with multiple homing missile salvos until it blows off
    _aim_circle_at(w_b, panel.position)
    w_b.weapons._update_lockon_targets()  # noqa: SLF001
    assert any(t.target_kind == "boss_pod" and t.target_id == panel.pod_id for t in w_b.locked_targets)
    # Hidden pillar is NOT lockable until its covering armor panel is destroyed
    assert all(t.target_id != hidden_pillar.pod_id for t in w_b.locked_targets)

    for _ in range(5):
        if not panel.alive:
            break
        w_b.locked_targets = [t for t in w_b.locked_targets if t.target_id == panel.pod_id]
        if not w_b.locked_targets:
            w_b.weapons._update_lockon_targets()  # noqa: SLF001
        w_b.weapons._fire_missile_salvo()  # noqa: SLF001
        for _ in range(90):
            w_b.weapons.update_missiles(0.04)
            if not w_b.missiles or not panel.alive:
                break

    assert panel.alive is False
    assert boss_b.is_pod_shielded(hidden_pillar) is False
    # Lower barrier is still intact, yet the newly exposed upper pillar behind the stripped panel can kill the boss!
    assert boss_b.has_active_barrier is True
    w_b.damage.apply_damage_to_boss_pod(hidden_pillar, damage=boss_b.hp, from_wingman=False)
    assert boss_b.alive is False
    assert w_b.moon_cleared is True


def test_moon_boss_destructible_top_and_nsew_ground_laser_cannons() -> None:
    world = GameWorld(stage="moon")
    world.player.s = MOON_BOSS_STANDOFF_S
    world.update(0.05, InputState())
    boss = world.active_boss
    assert boss is not None
    assert world.moon_boss_engaged is True

    cannons = [p for p in boss.pods if p.pod_kind == "laser_cannon"]
    assert len(cannons) == 5
    top_cannon = next(c for c in cannons if c.vertex_index == 0)
    ground_cannons = [c for c in cannons if c.vertex_index > 0]
    assert len(ground_cannons) == 4

    # Verify NSEW placement around moon_tower_base and terrain grounding
    tb = world.moon_tower_base
    cardinal_signs = {
        (
            round((c.position.x - tb.x) / 28.0),
            round((c.position.z - tb.z) / 28.0),
        )
        for c in ground_cannons
    }
    assert cardinal_signs == {(0, 1), (1, 0), (0, -1), (-1, 0)}
    for gc in ground_cannons:
        ground_y = moon_terrain_height(gc.position.x, gc.position.z, world.crater_ridges)
        assert math.isclose(gc.position.y - ground_y, 2.4, abs_tol=0.05)

    # All 4 NSEW ground cannons fire intermittent telegraphed laser strikes concentrated on the player,
    # while the top cannon only sweeps its continuous beam
    fired_pod_ids: set[int] = set()
    for _ in range(90):  # 4.5s covers all 4 staggered ground cannons firing
        world.update(0.05, InputState())
        for strike in world.tower_strikes:
            fired_pod_ids.add(strike.source_pod_id)
            geom = compute_moon_beam_geometry(
                strike.origin,
                strike.target_pos,
                world.player.world_pos,
                world.player.forward,
                world.crater_ridges,
            )
            assert geom is not None
            assert geom.reaches_player_plane is True
    assert fired_pod_ids == {gc.pod_id for gc in ground_cannons}

    # Destroying a ground cannon with forward laser + homing missiles silences it immediately
    south_cannon = next(c for c in ground_cannons if c.vertex_index == 1)
    assert south_cannon.alive is True
    world.player.aim_dir = (south_cannon.position - world.player.world_pos).normalize()
    world.player.lock_right, world.player.lock_up, world.player.lock_forward = compute_lockon_frame(
        world.player.aim_dir, world.player.up, bank_angle=0.0
    )
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert any(t.target_kind == "boss_pod" and t.target_id == south_cannon.pod_id for t in world.locked_targets)
    world.damage.apply_damage_to_boss_pod(south_cannon, damage=south_cannon.hp, from_wingman=False)
    assert south_cannon.alive is False
    assert all(s.source_pod_id != south_cannon.pod_id for s in world.tower_strikes)

    # Destroying the top laser cannon immediately shuts down the 360-degree rotating searchlight beam
    assert world.moon_blade_laser is not None
    assert top_cannon.alive is True
    world.damage.apply_damage_to_boss_pod(top_cannon, damage=top_cannon.hp, from_wingman=False)
    assert top_cannon.alive is False
    assert world.moon_blade_laser is None
    for _ in range(30):
        world.update(0.05, InputState())
    assert world.moon_blade_laser is None
    assert all(s.source_pod_id != top_cannon.pod_id for s in world.tower_strikes)
    assert all(s.source_pod_id != south_cannon.pod_id for s in world.tower_strikes)
    # Boss itself remains alive until its core pillar is destroyed
    assert boss.alive is True


def _stronghold_on_track(layer_idx: int = 0) -> GameWorld:
    """Return the stronghold stage just after the dive into the given room."""
    world = GameWorld(stage="stronghold")
    world.invincible = layer_idx > 0
    while world.stronghold_phase == "descent" or world.stronghold_layer_idx < layer_idx:
        boss = world.active_boss
        if world.stronghold_phase == "orbit" and boss is not None:
            world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
        world.update(1.0 / 30.0, InputState())
        assert world.elapsed < 40.0
    return world


def test_stronghold_starts_with_a_dive_through_the_roof_hatch() -> None:
    world = GameWorld(stage="stronghold")
    for _ in range(2):  # The second round checks a restart of the stage
        layer = world.stronghold_layers[0]
        ceiling_y = layer.floor_y + STRONGHOLD_WALL_HEIGHT + STRONGHOLD_VAULT_HEIGHT
        assert world.stronghold_phase == "descent"
        assert world.player.world_pos.y > ceiling_y + 10.0
        assert world.cover_pillars  # The towers stand before the squadron arrives
        assert not any(world.weapons.is_turret_visible_to_player(t) for t in world.turrets)
        turrets = world.turrets
        passed_hatch = False
        while world.stronghold_phase == "descent":
            before = world.player.world_pos
            world.update(1.0 / 30.0, InputState())
            after = world.player.world_pos
            assert (after - before).length() < 2.5  # No jump, not even on arrival
            if before.y >= ceiling_y > after.y:
                passed_hatch = True
                assert math.hypot(after.x, after.z) < STRONGHOLD_OCULUS_RADIUS - PLAYER_RADIUS
            assert point_hits_cover(after, PLAYER_RADIUS, world.cover_pillars) is None
            assert world.elapsed < 15.0
        assert passed_hatch
        assert not world.damage_log
        assert world.turrets is turrets
        assert world.active_boss is not None
        # The arrival point on the track is clear, whatever the exact angle flown
        assert all(
            abs(arc_ahead(world.stronghold_angle, p, layer.orbit_radius)) > 20.0
            for p in world.cover_pillars
            if abs(p.u) < STRONGHOLD_CORRIDOR_U_HALF
        )
        world.reset()


def test_stronghold_multi_layer_dome_boss_rush_and_descent() -> None:
    world = _stronghold_on_track()
    assert world.stage == "stronghold"
    assert len(world.stronghold_layers) == 3
    assert math.isclose(STRONGHOLD_OCULUS_RADIUS, 14.0)
    # Drums and orbit radii start wide on Layer 1 and narrow step-by-step on deeper layers
    radii = [layer.dome_radius for layer in world.stronghold_layers]
    orbit_radii = [layer.orbit_radius for layer in world.stronghold_layers]
    assert radii[0] > radii[1] > radii[2]
    assert radii[0] <= 100.0  # Basement rooms, not open caverns
    assert orbit_radii[0] > orbit_radii[1] > orbit_radii[2]
    assert math.isclose(world.stronghold_radius, orbit_radii[0])
    assert world.stronghold_layer_idx == 0
    assert world.stronghold_phase == "orbit"
    assert world.active_boss is not None
    assert world.active_boss.alive is True
    assert len(world.active_boss.pods) == 3

    # In orbit phase, player moves smoothly along a gentle horizontal circle at constant layer altitude
    start_angle = world.stronghold_angle
    start_y = world.stronghold_y
    for _ in range(20):
        world.update(0.05, InputState())
    assert world.stronghold_angle < start_angle - 0.15
    assert math.isclose(world.stronghold_y, start_y, abs_tol=0.1)

    # Lock onto Layer 1 boss + its orbiting pods simultaneously
    boss = world.active_boss
    assert boss is not None
    aim_dir = (boss.position - world.player.world_pos).normalize()
    world.player.aim_dir = aim_dir
    world.player.lock_right, world.player.lock_up, world.player.lock_forward = compute_lockon_frame(
        aim_dir, world.player.up, bank_angle=0.0
    )
    world.weapons._update_lockon_targets()  # noqa: SLF001
    kinds = {t.target_kind for t in world.locked_targets}
    assert "boss" in kinds

    # Defeating Layer 1 boss triggers the short normal-stage descent gauntlet to Layer 2
    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
    assert world.stronghold_phase == "descent"
    assert world.stronghold_layer_idx == 1
    assert len(world.obstacles) >= 4
    assert len(world.enemies) >= 3

    # Advancing through the descent smoothly lowers altitude through the tighter R=14 opening into Layer 2
    min_descent_r = world.stronghold_radius
    for _ in range(260):
        world.update(0.05, InputState())
        min_descent_r = min(min_descent_r, world.stronghold_radius)
        if world.stronghold_phase == "orbit":
            break
    assert min_descent_r < STRONGHOLD_OCULUS_RADIUS
    assert world.stronghold_phase == "orbit"
    assert math.isclose(world.stronghold_y, world.stronghold_layers[1].orbit_y, abs_tol=1.0)
    assert math.isclose(world.stronghold_radius, world.stronghold_layers[1].orbit_radius, abs_tol=1.0)
    assert world.active_boss is not None
    assert world.active_boss.layer_index == 1
    assert len(world.active_boss.pods) == 4

    # Defeating Boss 2 descends to Layer 3 Final Boss, and defeating Final Boss clears the stage
    world.damage.apply_damage_to_boss(world.active_boss, damage=world.active_boss.hp, from_wingman=False)
    assert world.stronghold_layer_idx == 2
    assert world.stronghold_phase == "descent"
    for _ in range(260):
        world.update(0.05, InputState())
        if world.stronghold_phase == "orbit":
            break
    assert world.active_boss is not None
    assert world.active_boss.layer_index == 2
    assert len(world.active_boss.pods) == 5
    assert math.isclose(world.stronghold_radius, world.stronghold_layers[2].orbit_radius, abs_tol=1.0)

    # Layer 3 Final Boss laser projects onto the plane perpendicular to travel containing the player
    # and extends toward the near (camera) side for translucent rendering
    world.active_boss.laser_timer = 0.01
    world.update(0.05, InputState())
    assert len(world.tower_strikes) == 1
    boss_strike = world.tower_strikes[0]
    boss_geom = compute_moon_beam_geometry(
        boss_strike.origin,
        boss_strike.target_pos,
        world.player.world_pos,
        world.player.forward,
        clip_terrain=False,
    )
    assert boss_geom is not None
    assert boss_geom.reaches_player_plane is True
    assert boss_geom.plane_hit is not None
    assert math.isclose((boss_geom.plane_hit - world.player.world_pos).dot(world.player.forward), 0.0, abs_tol=1e-4)
    assert (boss_geom.beam_end - world.player.world_pos).dot(world.player.forward) < -50.0

    world.damage.apply_damage_to_boss(world.active_boss, damage=world.active_boss.hp, from_wingman=False)
    assert world.stronghold_cleared is True
    assert world.stronghold_phase == "cleared"


def test_only_ramming_enemies_flicker() -> None:
    world = GameWorld(stage="space")
    for kind in ("flank", "swoop", "chain", "spiral"):
        assert enemy_lamp_level(next(e for e in world.enemies if e.kind == kind), 1.0) == 1.0
    charger = next(e for e in world.enemies if e.kind == "charger")
    crab = next(e for e in GameWorld(stage="asteroid").enemies if e.kind == "crab")
    assert enemy_lamp_level(crab, 1.0) == 1.0
    charger.charger_state, crab.crab_state = "lunge", "leaping"
    for enemy in (charger, crab):
        assert len({enemy_lamp_level(enemy, t * 0.1) for t in range(5)}) > 1


def test_space_stage_spiral_carrier_approaches_slowly_in_helix() -> None:
    world = GameWorld(stage="space")
    spirals = [e for e in world.enemies if e.kind == "spiral"]
    assert len(spirals) == 1

    carrier = spirals[0]
    assert carrier.active is False
    # Activates first and completely alone at the opening of Stage 1, orbiting the formation ring's central axis
    other_triggers = [e.trigger_s for e in world.enemies if e.kind != "spiral"]
    assert carrier.trigger_s < min(other_triggers) - 40.0
    assert carrier.trigger_s < world.rail.total_length * 0.15
    assert carrier.base_s - carrier.trigger_s > 80.0
    assert math.isclose(carrier.target_u, world.ring_center_u, abs_tol=1e-4)
    assert math.isclose(carrier.target_v, world.ring_center_v, abs_tol=1e-4)

    world.player.s = carrier.trigger_s + 0.5
    u_samples: list[float] = []
    v_samples: list[float] = []
    initial_ahead = carrier.s - world.player.s
    initial_proj_count = len(world.projectiles)

    for _ in range(80):  # 4.0 seconds
        world.update(0.05, InputState())
        if carrier.active and carrier.alive:
            u_samples.append(carrier.u)
            v_samples.append(carrier.v)

    assert carrier.active is True
    assert carrier.alive is True
    # Closes slowly compared to normal enemies (still ahead of the player after 4 seconds)
    current_ahead = carrier.s - world.player.s
    assert 20.0 < current_ahead < initial_ahead - 15.0
    # Traces a slow graceful spiral sweeping across both U and V axes without firing at the player
    assert max(u_samples) - min(u_samples) > 4.5
    assert max(v_samples) - min(v_samples) > 4.0
    assert abs(carrier.spin_angle) > 4.0
    assert not any(not p.friendly and p.ttl > 3.7 for p in world.projectiles[initial_proj_count:])

    # Locking onto the live moving spiral carrier and pressing fire launches a missile that reliably hits it
    aim_dir = (carrier.position - world.player.world_pos).normalize()
    world.player.aim_dir = aim_dir
    world.player.lock_right, world.player.lock_up, world.player.lock_forward = compute_lockon_frame(
        aim_dir, world.player.up, bank_angle=0.0
    )
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert any(t.target_kind == "enemy" and t.target_id == carrier.enemy_id for t in world.locked_targets)

    score_before = world.player.score
    world.weapons._fire_missile_salvo()  # noqa: SLF001
    for _ in range(80):
        world.update(0.05, InputState())
        if not carrier.alive:
            break
    assert carrier.alive is False
    assert world.player.score >= score_before + 300


def test_space_stage_charger_rushes_brakes_hovers_and_lunges() -> None:
    world = GameWorld(stage="space")
    chargers = [e for e in world.enemies if e.kind == "charger"]
    assert len(chargers) >= 4
    # Chargers appear after Stage 1 progresses (mid-to-late stage)
    assert all(c.trigger_s >= world.rail.total_length * 0.35 for c in chargers)

    charger = chargers[0]
    assert charger.charger_state == "rush"
    world.player.s = charger.trigger_s + 0.5
    world.update(0.05, InputState())
    assert charger.active is True

    # Phase 1: High-speed rush quickly closes gap from ~108m down to hold_dist
    start_ahead = charger.s - world.player.s
    assert start_ahead > 80.0
    reached_hold = False
    for _ in range(55):  # up to 2.75s
        world.update(0.05, InputState())
        if charger.charger_state == "hold":
            reached_hold = True
            break
    assert reached_hold is True
    assert abs((charger.s - world.player.s) - charger.hold_dist) < 3.0

    # Phase 2: Lingers at close range on screen ahead of the player for > 2 seconds, spread across the viewport
    hold_aheads: list[float] = []
    for _ in range(45):  # 2.25s while holding
        world.update(0.05, InputState())
        if charger.charger_state == "hold":
            hold_aheads.append(charger.s - world.player.s)
    assert len(hold_aheads) >= 35
    assert all(CHARGER_HOLD_DIST - 4.5 <= d <= CHARGER_HOLD_DIST + 5.0 for d in hold_aheads)
    # Second charger of the same wave holds well separated laterally from the first
    mate = chargers[1]
    assert mate.active is True
    assert math.hypot(charger.u - mate.u, charger.v - mate.v) > 10.0

    # Phase 3: Eventually transitions to final lunge past the player
    reached_lunge = False
    for _ in range(50):
        world.update(0.05, InputState())
        if charger.charger_state == "lunge" or not charger.alive:
            reached_lunge = True
            break
    assert reached_lunge is True


def test_space_stage_beacon_carrier_boss_octahedral_barrier_and_kinetic_beacons() -> None:
    world = GameWorld(stage="space")
    assert world.active_boss is None
    assert world.space_boss_spawned is False

    # Stage 1 has deliberate quiet intervals ("間") between acts and before the boss trigger
    distinct_triggers = sorted({e.trigger_s for e in world.enemies})
    gaps = [b - a for a, b in itertools.pairwise(distinct_triggers)]
    boss_trigger_s = world.rail.total_length * SPACE_BOSS_TRIGGER_FRAC
    pre_boss_gap = boss_trigger_s - distinct_triggers[-1]
    assert sum(1 for g in gaps if g >= 120.0) >= 2
    assert pre_boss_gap >= 120.0

    # Advance to the Stage 1 boss trigger corridor -> Beacon Carrier spawns deep in distance fog and glides closer
    world.player.s = boss_trigger_s + 1.0
    world.update(0.05, InputState())
    assert world.space_boss_spawned is True
    boss = world.active_boss
    assert boss is not None
    assert boss.alive is True
    assert boss.kind == "beacon_carrier"
    assert len(boss.pods) == 6
    assert boss.has_active_barrier is True
    assert boss.is_approaching is True
    assert boss.approach_ahead > SPACE_BOSS_ENTRY_AHEAD - 15.0

    # Let the Beacon Carrier glide smoothly out of deep space fog down to combat station (SPACE_BOSS_AHEAD)
    for _ in range(130):  # 6.5s approach
        world.update(0.05, InputState())
    assert boss.is_approaching is False
    assert math.isclose(boss.approach_ahead, SPACE_BOSS_AHEAD, abs_tol=0.5)

    # Each generator sits at distance barrier_radius from boss.position (octahedron vertices)
    for pod in boss.pods:
        assert math.isclose((pod.position - boss.position).length(), boss.barrier_radius, abs_tol=0.15)

    # Phase 1 attacks fire coordinated 3-shot lined-up bursts from the mothership's 4 horns (2 horns x 3 = 6 shots)
    world.projectiles.clear()
    boss.horn_burst_left = 0
    boss.fire_timer = 0.02
    frame = world.rail.sample(world.player.s)
    horns = compute_beacon_carrier_horn_positions(
        boss.position, boss.radius, boss.spin, frame.right, frame.up, frame.forward
    )
    assert len(horns) == 4
    for _ in range(10):  # 0.5s covers all 3 shots of the burst (0.0s, 0.095s, 0.19s)
        world.update(0.05, InputState())
    enemy_shots = [p for p in world.projectiles if not p.friendly]
    assert len(enemy_shots) == 6
    # Verify shots form two neat parallel/collinear 3-shot lines (only 2 distinct velocity directions)
    unique_dirs: list[Vec3] = []
    for shot in enemy_shots:
        d = shot.velocity.normalize()
        if not any(d.dot(u) > 0.999 for u in unique_dirs):
            unique_dirs.append(d)
    assert len(unique_dirs) == 2

    # Phase 1: Core is shielded by the octahedral barrier and cannot take damage while any generator lives
    initial_hp = boss.hp
    world.damage.apply_damage_to_boss(boss, damage=5, from_wingman=False)
    assert boss.hp == initial_hp

    # Lock-on skips the shielded core while barrier is active, and locks cleanly onto vertex generators
    core_dir = (boss.position - world.player.world_pos).normalize()
    world.player.aim_dir = core_dir
    world.player.lock_right, world.player.lock_up, world.player.lock_forward = compute_lockon_frame(
        core_dir, world.player.up, bank_angle=0.0
    )
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert all(t.target_kind != "boss" for t in world.locked_targets)

    pod_dir = (boss.pods[0].position - world.player.world_pos).normalize()
    world.player.aim_dir = pod_dir
    world.player.lock_right, world.player.lock_up, world.player.lock_forward = compute_lockon_frame(
        pod_dir, world.player.up, bank_angle=0.0
    )
    world.weapons._update_lockon_targets()  # noqa: SLF001
    assert any(t.target_kind == "boss_pod" and t.target_id == boss.pods[0].pod_id for t in world.locked_targets)

    # Destroying 5 generators keeps the barrier up; destroying the 6th shatters the barrier completely
    for pod in boss.pods[:5]:
        world.damage.apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)
    assert boss.has_active_barrier is True
    assert boss.hp == initial_hp

    world.damage.apply_damage_to_boss_pod(boss.pods[5], damage=boss.pods[5].hp, from_wingman=False)
    assert boss.has_active_barrier is False
    assert boss.barrier_broken is True

    # Phase 2: Once the barrier is gone, the mothership launches spinning beacons as kinetic mass weapons!
    launched_before = [b for b in world.beacons if b.is_launched]
    assert len(launched_before) == 0
    for _ in range(22):  # 1.1s (right after launch volley while both kinetic beacons are inbound)
        world.update(0.05, InputState())
    launched = [b for b in world.beacons if b.is_launched and b.alive]
    assert len(launched) >= 2
    assert all(b.velocity.length() > 30.0 for b in launched)

    # Core is now vulnerable and defeating it clears Stage 1
    world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
    assert boss.alive is False
    assert world.space_cleared is True


def test_space_stage_chains_have_the_screen_to_themselves_at_first() -> None:
    world = GameWorld(stage="space")
    world.invincible = True
    world.wingmen = []
    chains = {e.squad_key: e for e in world.enemies if e.kind == "chain"}  # The last ship of each
    others = [e for e in world.enemies if e.kind not in ("chain", "spiral")]
    alone = dict.fromkeys(chains, 0.0)
    while world.player.s < world.rail.total_length * 0.5:
        world.update(0.05, InputState())
        for key, last in chains.items():
            if last.active and last.alive and not any(e.active and e.alive for e in others):
                alone[key] += 0.05
    assert len(alone) == 2
    assert all(seconds > 2.5 for seconds in alone.values())


def test_space_stage_chain_enemies_follow_same_path_and_allow_consecutive_laser_kills() -> None:
    world = GameWorld(stage="space")
    chains = [e for e in world.enemies if e.kind == "chain"]
    assert len(chains) >= 16

    # Pick the 12-ship figure-8 chain wave and verify wide screen-spanning horizontal & vertical sweeps
    fig8 = [e for e in chains if e.chain_pattern == "figure8"]
    assert len(fig8) == 12
    assert all(e.hp == 1 for e in fig8)
    for pattern in ("s_sweep", "figure8"):
        pts = [sample_chain_path(pattern, i / 40.0) for i in range(41)]
        us = [p[1] for p in pts]
        vs = [p[2] for p in pts]
        assert max(us) - min(us) > 70.0
        assert max(vs) - min(vs) > 34.0

    # Disable unrelated enemies/beacons so only the chain wave is tested
    for enemy in world.enemies:
        if enemy not in fig8:
            enemy.alive = False
    for beacon in world.beacons:
        beacon.alive = False

    # 1) Verify consecutive drones follow the exact same (ahead, u, v) curve staggered by CHAIN_SPACING_T
    world.player.s = fig8[0].trigger_s + 0.5
    # Advance so drone 0 reaches mid-curve (t = 0.50 -> center crossing of figure-8)
    target_tau = fig8[0].chain_duration * 0.50
    steps_to_mid = round(target_tau / 0.04)
    for _ in range(steps_to_mid):
        world.update(0.04, InputState())
    d0_u, d0_v = fig8[0].u, fig8[0].v

    # Advance by CHAIN_SPACING_T -> drone 1 arrives at the exact same (u, v) spot drone 0 just passed!
    steps_spacing = round(CHAIN_SPACING_T / 0.04)
    for _ in range(steps_spacing):
        world.update(0.04, InputState())
    assert math.isclose(fig8[1].u, d0_u, abs_tol=0.6)
    assert math.isclose(fig8[1].v, d0_v, abs_tol=0.6)

    # 2) Pin the player's laser aim on ONE fixed spot (center of the figure-8) and hold fire=True:
    # every single drone in the 12-ship chain is destroyed consecutively as it streams through that spot!
    kill_world = GameWorld(stage="space")
    kill_fig8 = [e for e in kill_world.enemies if e.kind == "chain" and e.chain_pattern == "figure8"]
    for enemy in kill_world.enemies:
        if enemy not in kill_fig8:
            enemy.alive = False
    for beacon in kill_world.beacons:
        beacon.alive = False

    kill_world.player.s = kill_fig8[0].trigger_s + 0.5
    # Aim at the exact figure-8 crossing point (t=0.50) in the player's frame: (ahead=42, u=0, v=center_v)
    spot_ahead, spot_u, spot_v = sample_chain_path("figure8", 0.50)
    fixed_aim_u = spot_u / spot_ahead
    fixed_aim_v = spot_v / spot_ahead

    # Hold fire continuously without moving the fixed aim spot
    for _ in range(210):  # 8.4 seconds (covers all 12 drones passing the fixed laser spot)
        kill_world.player.aim_u = fixed_aim_u
        kill_world.player.aim_v = fixed_aim_v
        kill_world.update(0.04, InputState(fire=True))

    assert kill_world.player.kills == len(kill_fig8)
    assert all(not e.alive for e in kill_fig8)


def test_v_formation_wingmen_turn_see_through_behind_the_player() -> None:
    v_stages: tuple[StageId, ...] = ("moon", "planet", "stronghold")
    for stage in v_stages:
        world = GameWorld(stage=stage)
        world.invincible = True
        for _ in range(30):
            world.update(1.0 / 30.0, InputState())
        assert all(world.wingman_ghosting(wm) == 1.0 for wm in world.wingmen)
        # Beside or ahead of the player, as around the lunar tower or while docking, they are solid
        world.wingmen[0].position = world.player.world_pos + world.player.right * 3.0
        assert world.wingman_ghosting(world.wingmen[0]) == 0.0
    ring_stages: tuple[StageId, ...] = ("space", "asteroid", "fleet")
    for stage in ring_stages:
        ring = GameWorld(stage=stage)
        ring.update(1.0 / 30.0, InputState())
        assert all(ring.wingman_ghosting(wm) == 0.0 for wm in ring.wingmen)


def _surround_gaps(world: GameWorld) -> list[float]:
    """Return the angles between neighboring crafts as seen from the boss, in degrees."""
    boss = world.active_boss
    assert boss is not None
    crafts = [world.player.world_pos, *(wm.position for wm in world.wingmen)]
    angles = sorted(math.degrees(math.atan2(p.x - boss.position.x, p.z - boss.position.z)) % 360.0 for p in crafts)
    return [(b - a) % 360.0 for a, b in zip(angles, [*angles[1:], angles[0]], strict=True)]


def test_wingmen_surround_the_planet_boss_and_rejoin_afterwards() -> None:
    world = GameWorld(stage="planet")
    world.invincible = True
    world.player.s = world.siege_hold_s - 70.0
    previous = [wm.position for wm in world.wingmen]
    largest_step = 0.0
    for step in range(300):
        world.update(1.0 / 30.0, InputState())
        if step > 0:
            steps = [(wm.position - old).length() for wm, old in zip(world.wingmen, previous, strict=True)]
            largest_step = max(largest_step, *steps)
        previous = [wm.position for wm in world.wingmen]
    assert world.boss_surrounded
    assert len(world.wingmen) == SPACE_WINGMAN_COUNT
    assert all(45.0 <= gap <= 75.0 for gap in _surround_gaps(world))
    assert largest_step < 4.0  # No jump when the formation changes

    boss = world.active_boss
    assert boss is not None
    boss.alive = False
    for _ in range(100):
        world.update(1.0 / 30.0, InputState())
    assert not world.boss_surrounded
    assert all((wm.position - world.player.world_pos).dot(world.player.forward) < -1.5 for wm in world.wingmen)


def test_wingmen_surround_the_last_stronghold_boss_while_it_circles_the_shaft() -> None:
    world = _stronghold_on_track(2)
    layer = world.stronghold_layers[2]
    for step in range(600):
        world.update(1.0 / 30.0, InputState())
        assert world.active_boss is not None
        world.active_boss.hp = world.active_boss.max_hp
        if step < 150:
            continue
        assert world.boss_surrounded
        assert all(25.0 <= gap <= 100.0 for gap in _surround_gaps(world))
        for wm in world.wingmen:
            assert math.hypot(wm.position.x, wm.position.z) < layer.dome_radius - 1.5


def test_wingmen_chase_the_first_two_stronghold_bosses_in_v_formation() -> None:
    for layer_idx in (0, 1):
        world = _stronghold_on_track(layer_idx)
        world.invincible = True
        layer = world.stronghold_layers[layer_idx]
        inside = checked = 0
        for step in range(900):
            world.update(1.0 / 30.0, InputState(move_x=math.sin(step * 0.03)))
            boss = world.active_boss
            assert boss is not None
            boss.hp = boss.max_hp
            assert not world.boss_surrounded
            # The boss stays ahead on the circular track, and nobody overtakes the player
            p = world.player
            assert (boss.position - p.world_pos).dot(p.forward) > 20.0
            assert abs(math.hypot(boss.position.x, boss.position.z) - layer.orbit_radius) < 14.0
            # except on the way to a pillar ahead that shields it from a sweep
            assert all(wm.is_hiding or (wm.position - p.world_pos).dot(p.forward) < 0.0 for wm in world.wingmen)
            for wm in world.wingmen:
                checked += 1
                inside += point_hits_cover(wm.position, 0.0, world.cover_pillars) is not None
                if layer.shape == "square":
                    assert max(abs(wm.position.x), abs(wm.position.z)) < layer.dome_radius - 2.0
                else:
                    assert math.hypot(wm.position.x, wm.position.z) < layer.dome_radius - 2.0
        assert inside <= checked * 0.01
        # Two arms that spread out toward the rear
        world.stronghold_stage._sweep_timer = 99.0  # noqa: SLF001
        while world.room_sweep is not None or any(wm.is_hiding for wm in world.wingmen):
            world.update(1.0 / 30.0, InputState())
            assert world.elapsed < 90.0
        rel = [wm.position - world.player.world_pos for wm in world.wingmen]
        sides = [r.dot(world.player.right) for r in rel]
        assert min(sides) < -4.0
        assert max(sides) > 4.0


def test_first_stronghold_boss_alternates_level_and_upright_bursts() -> None:
    for layer_idx, expected in ((0, [False, True, False, True]), (2, [False] * 4)):
        world = _stronghold_on_track(layer_idx)
        world.invincible = True
        boss = world.active_boss
        assert boss is not None
        upright = []
        for _ in expected:
            world.stronghold_stage._sweep_timer = 99.0  # noqa: SLF001
            world.projectiles.clear()
            boss.fire_timer = 0.0
            world.update(0.001, InputState())
            shots = [p.velocity.normalize() for p in world.projectiles if p.source == "boss shot"]
            assert len(shots) == 3
            spread = shots[2] - shots[0]
            assert spread.length() > 0.25
            upright.append(abs(spread.y) > 0.9 * spread.length())
            assert upright[-1] or abs(spread.y) < 0.1 * spread.length()
        assert upright == expected


def test_second_stronghold_boss_lashes_out_with_a_whip_of_shots_from_each_claw() -> None:
    world = _stronghold_on_track(1)
    boss = world.active_boss
    assert boss is not None
    world.stronghold_stage._sweep_timer = 99.0  # noqa: SLF001
    world.cover_pillars.clear()
    world.projectiles.clear()
    p = world.player
    aim = (p.u, p.v)
    boss.fire_timer = 0.0
    boss.whip_shots_left = 0
    fired: dict[int, Projectile] = {}
    passed: dict[int, tuple[float, float]] = {}
    for _ in range(300):
        boss.hp = boss.max_hp
        world.update(1.0 / 60.0, InputState())
        for shot in world.projectiles:
            if shot.source != "boss shot" or (shot.shot_id not in fired and len(fired) == WHIP_CLAWS * WHIP_SHOTS):
                continue
            fired.setdefault(shot.shot_id, shot)
            rel = shot.position - p.world_pos
            if shot.shot_id not in passed and rel.dot(p.forward) <= 0.0:
                passed[shot.shot_id] = (p.u + rel.dot(p.right) - aim[0], p.v + rel.dot(p.up) - aim[1])
    ids = sorted(fired)
    assert len(ids) == WHIP_CLAWS * WHIP_SHOTS
    turns = []
    for claw in range(WHIP_CLAWS):
        # Nearly all of them reach the player, further and further out and around in one direction
        chain = [passed[i] for i in ids[claw::WHIP_CLAWS] if i in passed]
        assert len(chain) >= WHIP_SHOTS - 2
        reaches = [math.hypot(u, v) for u, v in chain]
        assert all(b > a for a, b in itertools.pairwise(reaches[1:]))
        assert reaches[2] > 4.0  # They part early
        assert reaches[-1] > 12.0
        angles = [math.atan2(v, u) for u, v in chain[2:]]
        steps = [(b - a + math.pi) % math.tau - math.pi for a, b in itertools.pairwise(angles)]
        assert all(step > 0.0 for step in steps)
        turns.append(sum(steps))
    assert all(0.8 < turn < 2.6 for turn in turns)


def _last_boss_pod_shots(dead: tuple[int, ...] = (), seconds: float = 10.0) -> list[tuple[int, float, Projectile]]:
    """Return the pod, the time, and the shot for all pod shots of the last boss, some pods of which are destroyed."""
    world = _stronghold_on_track(2)
    world.invincible = True
    boss = world.active_boss
    assert boss is not None
    boss.pod_turn, boss.pod_turn_timer, boss.pod_salvos_left = -1, 0.5, 0
    for idx in dead:
        boss.pods[idx].alive = False
    world.projectiles.clear()
    seen: set[int] = set()
    shots = []
    for frame in range(int(seconds * 60.0)):
        boss.hp = boss.max_hp
        for pod in boss.pods:
            pod.hp = pod.max_hp
        world.update(1.0 / 60.0, InputState())
        for shot in world.projectiles:
            if shot.source == "pod shot" and shot.shot_id not in seen:
                seen.add(shot.shot_id)
                shots.append((boss.pod_turn, frame / 60.0, shot))
                distances = [(pod.position - shot.position).length() for pod in boss.pods]
                assert distances.index(min(distances)) == boss.pod_turn
    return shots


def test_pods_of_the_last_stronghold_boss_take_turns_with_their_own_salvos() -> None:
    shots = _last_boss_pod_shots()
    turns = [(idx, list(group)) for idx, group in itertools.groupby(shots, key=lambda shot: shot[0])]
    assert [idx for idx, _ in turns[:6]] == [0, 1, 2, 3, 4, 0]
    whip_count = OVERMIND_WHIPS * OVERMIND_WHIP_SHOTS
    assert [len(group) for _, group in turns[:5]] == [1, 2, 3, 3, whip_count]
    assert whip_count < WHIP_CLAWS * WHIP_SHOTS / 3
    # A turn begins only after the one before it is over
    for (_, before), (_, after) in itertools.pairwise(turns):
        assert after[0][1] - before[-1][1] == pytest.approx(OVERMIND_POD_TURN_PAUSE, abs=0.04)


def test_turns_skip_destroyed_pods_of_the_last_stronghold_boss() -> None:
    shots = _last_boss_pod_shots(dead=(0, 2, 3))
    order = [idx for idx, _ in itertools.groupby(shots, key=lambda shot: shot[0])]
    assert order[:4] == [1, 4, 1, 4]
    # A pod left alone does not fire without a break
    times = [time for _, time, _ in _last_boss_pod_shots(dead=(1, 2, 3, 4))]
    assert all(b - a > OVERMIND_POD_MIN_ROUND - 0.04 for a, b in itertools.pairwise(times))
    assert len(times) >= 2


def test_pod_of_the_last_stronghold_boss_stops_firing_when_destroyed_in_its_turn() -> None:
    world = _stronghold_on_track(2)
    boss = world.active_boss
    assert boss is not None
    boss.pod_turn, boss.pod_salvos_left, boss.pod_turn_timer = 4, 3, 0.0
    boss.pods[4].alive = False
    world.projectiles.clear()
    world.update(1.0 / 60.0, InputState())
    assert boss.pod_salvos_left == 0
    assert not any(shot.source == "pod shot" for shot in world.projectiles)


def test_room_sweep_cuts_a_lash_of_the_second_stronghold_boss_short() -> None:
    world = _stronghold_on_track(1)
    boss = world.active_boss
    assert boss is not None
    boss.whip_shots_left = 5
    world.room_sweep = RoomSweep()
    world.projectiles.clear()
    world.update(1.0 / 60.0, InputState())
    assert boss.whip_shots_left == 0
    assert not any(shot.source == "boss shot" for shot in world.projectiles)


def test_stronghold_bosses_wait_in_their_rooms_and_cannot_be_hurt_before_the_fight() -> None:
    world = GameWorld(stage="stronghold")
    world.invincible = True
    for layer_idx in range(3):
        # There from the first moment of the dive, and never replaced or moved abruptly
        boss = world.active_boss
        assert world.stronghold_phase == "descent"
        assert boss is not None
        assert boss.layer_index == layer_idx
        assert boss.waiting
        world.damage.apply_damage_to_boss(boss, damage=50, from_wingman=False)
        world.damage.apply_damage_to_boss_pod(boss.pods[0], damage=50, from_wingman=False)
        fight_steps = 0
        while fight_steps < 90:
            before = boss.position
            diving = world.stronghold_phase == "descent"
            world.update(1.0 / 30.0, InputState())
            assert world.active_boss is boss
            # Later on, it may move quickly to dodge a tower
            assert (boss.position - before).length() < (1.2 if diving else 2.5)
            if world.stronghold_phase == "descent":
                assert boss.hp == boss.max_hp
                assert all(pod.hp == pod.max_hp for pod in boss.pods)
                assert all(t.target_kind not in ("boss", "boss_pod") for t in world.locked_targets)
                assert not any(p.source in ("boss shot", "pod shot") for p in world.projectiles)
            elif diving:
                assert not boss.waiting
                rel = boss.position - world.player.world_pos
                assert 15.0 < rel.dot(world.player.forward) < 45.0
            fight_steps += world.stronghold_phase == "orbit"
        world.damage.apply_damage_to_boss(boss, damage=boss.hp, from_wingman=False)
        assert not boss.alive
        world.projectiles.clear()  # The last shots of this boss are still in the air


def test_view_glides_between_far_and_close_and_survives_a_reset() -> None:
    world = GameWorld(stage="planet")

    def distance() -> float:
        return (world.camera.position - world.player.world_pos).length()

    far = distance()
    world.close_view = True
    steps = [far]
    for _ in range(30):
        world.update(1 / 60, InputState())
        steps.append(distance())
    assert steps[-1] < 0.7 * far
    assert max(abs(b - a) for a, b in itertools.pairwise(steps)) < 2.0
    world.reset()
    assert distance() < 0.7 * far
    world.close_view = False
    for _ in range(30):
        world.update(1 / 60, InputState())
    assert math.isclose(distance(), far, rel_tol=0.05)


def test_close_view_widens_the_lock_on_cone() -> None:
    held = []
    for close in (False, True):
        world = GameWorld(stage="space", close_view=close)
        p = world.player
        spots = [p.world_pos + p.lock_forward * 80.0 + p.lock_right * (0.5 * i) for i in range(80)]
        held.append(sum(world.weapons._lock_depth(spot, 0.0) is not None for spot in spots))  # noqa: SLF001
    assert held[1] > held[0] > 0


def test_player_stays_on_the_screen_in_the_close_view() -> None:
    half_height = math.tan(math.radians(31.0))
    for stage in STAGE_ORDER:
        world = GameWorld(stage=stage, close_view=True, seed=1)
        world.invincible = True
        for move_x, move_y in ((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)):
            for _ in range(50):
                world.update(1 / 30, InputState(move_x=move_x, move_y=move_y))
                cam = world.camera
                forward = (cam.target - cam.position).normalize()
                right = forward.cross(cam.up).normalize()
                rel = world.player.world_pos - cam.position
                depth = rel.dot(forward)
                assert depth > 0.0
                assert abs(rel.dot(right.cross(forward))) < 0.95 * half_height * depth
                assert abs(rel.dot(right)) < 0.95 * half_height * depth * 16.0 / 9.0


def test_close_view_keeps_its_distance_in_the_shafts_of_the_stronghold() -> None:
    world = GameWorld(stage="stronghold", close_view=True, seed=1)
    world.invincible = True
    assert world.stronghold_phase == "descent"
    for _ in range(60):
        world.update(1 / 30, InputState())
        assert (world.camera.position - world.player.world_pos).length() > 5.0


def _run_over_trap(*, aside: float = 0.0, dodge: float = 0.0) -> tuple[GameWorld, SpringTrap, set[str]]:
    """Fly past the first trap, aside of it all the time, and by another distance as soon as it jumps.

    The distances count toward the middle of the course, where there is room.
    """
    world = GameWorld(stage="moon", seed=3)
    trap = next(e for e in world.enemies if isinstance(e, SpringTrap))
    world.enemies = [trap]
    world.player.s = trap.base_s - 45.0
    states: set[str] = set()
    for _ in range(300):
        offset = aside + (dodge if trap.trap_state == "leaping" else 0.0)
        world.player.offset_u = trap.u - math.copysign(offset, trap.u)
        world.player.offset_v = -1.0
        world.update(1.0 / 60.0, InputState())
        states.add(trap.trap_state)
        if not trap.alive:
            break
    return world, trap, states


def test_moon_is_the_same_in_every_play_and_after_a_restart() -> None:
    def places(world: GameWorld) -> list[object]:
        return [world.crater_ridges, world.moon_plants, [(e.kind, e.position) for e in world.enemies]]

    world = GameWorld(stage="moon")
    first = places(world)
    assert places(GameWorld(stage="moon", seed=1)) == first
    world.reset()
    assert places(world) == first


def test_spring_traps_lie_in_rows_with_gaps_on_the_valley_floors() -> None:
    for seed in range(8):  # Other terrains too, in case it is changed
        with patch("dswarm.world.MOON_TERRAIN_SEED", seed):
            world = GameWorld(stage="moon")
        traps = [e for e in world.enemies if isinstance(e, SpringTrap)]
        assert len({e.enemy_id for e in world.enemies}) == len(world.enemies)
        for trap in traps:
            assert trap.active  # Seen from the start
            assert trap.base_s > MOON_WAVE2_TRIGGER_S
            ground = moon_terrain_height(trap.position.x, trap.position.z, world.crater_ridges)
            assert math.isclose(trap.position.y, ground, abs_tol=1e-4)
            assert all((trap.position - plant.position).length() > 4.0 for plant in world.moon_plants)
        rows = [[t.u for t in row] for _, row in itertools.groupby(traps, key=lambda t: t.base_s)]
        assert len(rows) == sum(SPRINGER_ROWS)
        end = (SPRINGER_COLUMNS - 1) / 2.0 * SPRINGER_SPACING
        for row in rows:
            assert len(row) >= 3
            # Somewhere the player can pass without setting off a trap
            lanes = [u / 4.0 for u in range(int(-end * 4.0), int(end * 4.0) + 1)]
            assert any(all(abs(u - lane) > SPRINGER_TRIGGER_U for u in row) for lane in lanes)


def test_gap_in_a_row_of_spring_traps_is_safe_and_the_row_is_not() -> None:
    for in_gap in (True, False):
        world = GameWorld(stage="moon", seed=3)
        first = next(e for e in world.enemies if isinstance(e, SpringTrap))
        row = [e for e in world.enemies if isinstance(e, SpringTrap) and e.base_s == first.base_s]
        world.enemies = [*row]
        lanes = [u / 4.0 for u in range(-44, 45)]
        lane = max(lanes, key=lambda u: min(abs(u - t.u) for t in row)) if in_gap else row[2].u
        world.player.s = first.base_s - 40.0
        while world.player.s < first.base_s + 12.0:
            world.player.offset_u, world.player.offset_v = lane, -1.0
            world.update(1.0 / 60.0, InputState())
        assert all(t.trap_state == "folded" for t in row) == in_gap
        assert any(event.source == "springer ram" for event in world.damage_log) != in_gap


def test_spring_trap_jumps_at_the_player_who_passes_over_it() -> None:
    world, trap, states = _run_over_trap()
    assert states == {"folded", "inflating", "leaping"}
    assert not trap.alive
    assert [(event.source, event.amount) for event in world.damage_log] == [("springer ram", ATTACK_DAMAGE)]


def test_spring_trap_is_avoided_by_flying_past_or_swerving() -> None:
    world, trap, states = _run_over_trap(aside=SPRINGER_TRIGGER_U + 1.0)
    assert states == {"folded"}
    assert all(event.source != "springer ram" for event in world.damage_log)
    world, trap, states = _run_over_trap(dodge=4.0)
    assert "leaping" in states
    assert not trap.alive  # Came down again
    assert all(event.source != "springer ram" for event in world.damage_log)


def test_spring_trap_fills_up_with_gas_and_can_be_shot() -> None:
    world = GameWorld(stage="moon", seed=3)
    trap = next(e for e in world.enemies if isinstance(e, SpringTrap))
    assert trap.stretch < 0.4  # Pressed flat
    assert trap.girth > 1.0
    assert enemy_lamp_level(trap, 1.0) == 1.0
    trap.trap_state, trap.state_age = "leaping", 0.22
    assert trap.stretch > 1.2
    kills = world.player.kills
    world.damage.apply_damage_to_enemy(trap, damage=SPRINGER_HP - 1, from_wingman=False)
    assert trap.alive
    assert world.bursts == []  # Nothing to see until it bursts
    world.damage.apply_damage_to_enemy(trap, damage=1, from_wingman=False)
    assert not trap.alive
    assert world.player.kills == kills + 1
    assert [wreck.shape for wreck in world.wrecks] == ["springer"]
    trap.rearm()
    assert trap.alive
    assert trap.hp == SPRINGER_HP
    assert trap.position == trap.home
