# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools
import math
import random
from dataclasses import replace
from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3

from dswarm.cover import (
    COVER_RISE_TIME,
    arc_ahead,
    build_cover_towers,
    build_first_columns,
    build_gun_column,
    cover_between,
    find_clear_offset,
    point_hits_cover,
    raycast_cover,
    tower_exit_shift,
)
from dswarm.entities import (
    Beacon,
    BossPod,
    BossRock,
    BurstEffect,
    CameraState,
    CameraView,
    DomeBoss,
    Enemy,
    FallingGun,
    FleetGunBeam,
    LaserBeam,
    LockedTarget,
    Missile,
    MoonTank,
    PlayerState,
    Projectile,
    RoomSweep,
    StationTurret,
    StrikeBeamGeometry,
    TowerBladeLaser,
    TowerLaserStrike,
    VoxelBurst,
)
from dswarm.geometry import (
    DEBRIS_CLOSING_SPEED,
    MOON_RIDGE_WALL_THRESHOLD,
    WARSHIP_CORE_RATIO,
    Obstacle,
    PlanetSurface,
    RayHit,
    build_moon_crater_ridges,
    build_moon_plants,
    build_prototype_obstacles,
    closest_point_on_annular_sector_2d,
    compute_rock_surface_pose,
    moon_floor_height,
    moon_ridge_crest_height,
    moon_ridges_elevation,
    moon_terrain_height,
    moon_terrain_normal,
    point_hits_obstacle,
    ray_aabb_intersect,
    ray_annular_sector_prism_intersect,
    ray_cylinder_intersect,
    ray_sphere_intersect,
    raycast_moon_terrain,
    rock_surface_distance,
)
from dswarm.placement import (
    angle_diff_abs,
    build_asteroid_enemies,
    build_asteroid_meteors,
    build_asteroid_mining_boss,
    build_dome_boss,
    build_fleet_boss,
    build_fleet_formation,
    build_moon_enemies,
    build_moon_tanks,
    build_moon_tower_boss,
    build_planet_enemies,
    build_planet_turrets,
    build_repair_pillars,
    build_shaft_lasers,
    build_siege_mortar_boss,
    build_space_beacon_carrier,
    build_space_beacons,
    build_space_enemies,
    build_space_wingmen,
    build_station_cylinders,
    build_station_enemies,
    build_station_hatches,
    build_station_split_pieces,
    build_station_turrets,
    build_stronghold_layers,
    build_tower_turrets,
    build_v_wingmen,
    compute_barrier_basis,
    compute_hatch_drone_pose,
    fleet_boss_base_angle,
    sample_chain_path,
    station_hull_radius_at,
)
from dswarm.planet import (
    ENTRY_AIM_SHAKE,
    ENTRY_STEER_LAG,
    ENTRY_STEER_LOSS,
    PLANET_GRAVITY,
    entry_buffet_velocity,
    entry_speed,
    entry_turbulence,
    free_fall_time,
    siege_curtain_rows,
    solve_ballistic_velocity,
)
from dswarm.rail import (
    RailFrame,
    build_asteroid_rail,
    build_moon_rail,
    build_prototype_rail,
    build_space_rail,
    build_station_rail,
    planet_course_s,
)
from dswarm.squadron import (
    ATTACK_DAMAGE,
    ATTACK_INVULN_TIME,
    COLLISION_DAMAGE,
    COLLISION_INVULN_TIME,
    REPAIR_ABSORB_START,
    SUPPLY_FIRST_KILLS,
    SUPPLY_HEAL,
    SUPPLY_HEAL_SMALL,
    SUPPLY_INTERVAL,
    SUPPLY_KILLS,
    DamageEvent,
    SquadronState,
    StageDebrief,
    needs_wingman_repair,
)
from dswarm.tuning import (
    AIM_AHEAD_DIST,
    AIM_MOVE_LEAD_X,
    AIM_MOVE_LEAD_Y,
    AIM_RETURN_TIME,
    AIM_STICK_DEFLECT_X,
    AIM_STICK_DEFLECT_Y,
    ASTEROID_BOSS_APPROACH_TIME,
    ASTEROID_BOSS_CENTER_AHEAD,
    ASTEROID_BOSS_DRIVER_CHARGE_TIME,
    ASTEROID_BOSS_DRIVER_OFFSET,
    ASTEROID_BOSS_ENTRY_U,
    ASTEROID_BOSS_FAST_ROCK_INTERVAL,
    ASTEROID_BOSS_FAST_ROCK_REL_SPEED,
    ASTEROID_BOSS_FLYBY_DURATION,
    ASTEROID_BOSS_LOOP_S,
    ASTEROID_BOSS_ORBIT_RADIUS,
    ASTEROID_BOSS_ORBIT_SPEED,
    ASTEROID_BOSS_ROBOT_OFFSET,
    ASTEROID_BOSS_SLOW_ROCK_INTERVAL,
    ASTEROID_BOSS_SLOW_ROCK_REL_SPEED,
    ASTEROID_BOSS_TRIGGER_S,
    BALLISTIC_EXTRA_TTL,
    BASE_SPEED,
    BOMBER_BOMB_INTERVAL,
    BOMBER_HOLD_AHEAD,
    BOMBER_HOLD_TIME,
    BOSS_SURROUND_DELAY,
    BOSS_SURROUND_MOVE_TIME,
    BOSS_SURROUND_PLANET,
    BOSS_SURROUND_STRONGHOLD,
    BOSSES_WITHOUT_CORE,
    CAMERA_ABOVE_OFFSET,
    CAMERA_BACK_DIST,
    CAMERA_LOOK_AHEAD,
    CAMERA_LOOK_DOWN_OFFSET,
    CHARGER_BRAKE_BAND,
    CHARGER_HOLD_DIST,
    CHARGER_LUNGE_SPEED,
    CHOKE_WIDTH_THRESHOLD,
    CRAB_LEAP_CLOSING_SPEED,
    CRAB_LEAP_TTL,
    CRAB_MIN_SEPARATION_SPEED,
    CRAB_ONSCREEN_NDC_X,
    CRAB_ONSCREEN_NDC_Y,
    CRAB_RADIUS,
    END_MARGIN_S,
    ENEMY_DESPAWN_BEHIND,
    ENEMY_FORMATIONS,
    ENEMY_SHOT_SPEED,
    FALLING_GUN_GRAVITY,
    FLEET_BOSS_BRAKE_RATE,
    FLEET_BOSS_BURST_SPEEDS,
    FLEET_BOSS_FAN_STEP_RAD,
    FLEET_BOSS_FIRE_INTERVAL,
    FLEET_BOSS_HOLD_OFFSET,
    FLEET_BOSS_MODEL_SCALE,
    FLEET_BOSS_MOUNT_HEIGHT,
    FLEET_BOSS_OFFSET,
    FLEET_BOSS_RELEASE_ACCEL,
    FLEET_GUN_BEAM_SPEED,
    FLEET_GUN_COUNT,
    FLEET_GUN_FIRE_AHEAD,
    FLEET_GUN_GRAZE_DIST,
    FLEET_GUN_MOUNT_RADIUS,
    FLEET_GUN_PORT_DEPTH,
    FLEET_GUN_SQUADRON_RANGE,
    FLEET_RESPAWN_FACING,
    GUN_COLUMN_FIRST_ARC,
    GUN_COLUMN_GUN_HP,
    GUN_COLUMN_GUN_SIDE,
    GUN_COLUMN_MIN_GAP_ARC,
    GUN_COLUMN_OFFSETS,
    GUN_COLUMN_RETRACT_TIME,
    GUN_COLUMN_SPACING_ARC,
    GUN_COLUMN_WAVE_SIZE,
    GUN_COLUMN_WAVES,
    HOWITZER_INTERVAL,
    HOWITZER_MUZZLE_HEIGHT,
    HOWITZER_RANGE,
    HOWITZER_SHELL_TIME,
    LASER_RANGE,
    LASER_SIGHT_CONE_TAN,
    LASER_SIGHT_MAX_PAD,
    LASER_SIGHT_PADDING,
    LAUNCHED_BEACON_TINT,
    LOCKON_FRAME_DIST,
    LOCKON_MAX_DIST,
    LOCKON_MIN_DIST,
    LOCKON_RADIUS,
    MANUAL_AIM_DEADBAND,
    MAX_LOCKONS,
    METEOR_CHAIN_DIAG_STEP,
    METEOR_CONTACT_RADIUS,
    METEOR_DODGE_SLIP_MAX,
    METEOR_SOLID_CORE_RATIO,
    MISSILE_CAPACITY,
    MISSILE_COOLDOWN,
    MISSILE_DAMAGE,
    MISSILE_HIT_MARGIN,
    MISSILE_HIT_MARGINS,
    MISSILE_RELOAD_TIME,
    MISSILE_SPEED,
    MOON_BOSS_GROUND_CANNON_INTERVAL,
    MOON_BOSS_GROUND_CANNON_MUZZLE_Y,
    MOON_BOSS_SEARCHLIGHT_SPEED,
    MOON_BOSS_STANDOFF_S,
    MOON_BOSS_STRIKE_INTERVAL,
    MOON_BOSS_SURROUND_RADIUS,
    MOON_BOSS_SWAY_AMP,
    MOON_BOSS_SWAY_SPEED,
    MOON_BOSS_TANK_BURST_COUNT,
    MOON_BOSS_TANK_COOLDOWN_MAX,
    MOON_BOSS_TANK_COOLDOWN_MIN,
    MOON_BOSS_TANK_FIRE_RANGE,
    MOON_BOSS_TRIGGER_S,
    MOON_CAMERA_CLEARANCE,
    MOON_ENEMY_MIN_ALTITUDE,
    MOON_ENEMY_OVERLOOK_OFFSET,
    MOON_ENEMY_PULLUP_AHEAD,
    MOON_ENEMY_TERRAIN_CLEARANCE,
    MOON_FLOOR_CLEARANCE,
    MOON_GENERATOR_SPIN,
    MOON_TANK_BURST_COUNT,
    MOON_TANK_BURST_INTERVAL,
    MOON_TANK_COOLDOWN_MAX,
    MOON_TANK_COOLDOWN_MIN,
    MOON_TANK_FIRE_RANGE,
    MOON_TANK_MIN_AHEAD,
    MOON_TANK_MIN_FIRE_DIST,
    MOON_TANK_SHOT_SPEED,
    MOON_TOWER_COVER_RADIUS,
    MOON_TOWER_EMITTER_HEIGHT,
    MOON_WAVE2_TRIGGER_S,
    MULTI_LOCK_INTERVAL,
    OUTWARD_FLARE_RAD,
    PLANET_ENTRY_END,
    PLAYER_FIRE_INTERVAL,
    PLAYER_MAX_PLANAR_OFFSET,
    PLAYER_RADIUS,
    PLAYER_STRAFE_SPEED,
    REPAIR_BOT_ACTIVE_AHEAD,
    REPAIR_DOCK_OFFSET,
    REPAIR_PILLAR_RADIUS,
    SENTRY_FIRE_INTERVAL,
    SENTRY_HP,
    SENTRY_RANGE,
    SHAFT_LASER_BEAM_SCALE,
    SHAFT_LASER_BEARING,
    SHAFT_LASER_EMERGE_TIME,
    SHAFT_LASER_INTERVAL,
    SHAFT_LASER_RADIUS,
    SHAFT_LASER_RESPAWN_TIME,
    SHAFT_LASER_SPREAD,
    SHAFT_LASER_STAGGER,
    SHAFT_LASER_VOLLEY,
    SHELL_RADIUS,
    SHOT_TARGET_ORDER,
    SIEGE_ARMOR_SINK_TIME,
    SIEGE_BOSS_CORE_HEIGHT,
    SIEGE_CORE_INTERVAL,
    SIEGE_CURTAIN_FIRST_DELAY,
    SIEGE_CURTAIN_PAUSE,
    SIEGE_CURTAIN_ROW_DELAY,
    SIEGE_CURTAIN_SPACING,
    SIEGE_DECK_HEIGHT,
    SIEGE_ENGAGE_AHEAD,
    SIEGE_MORTAR_INTERVAL,
    SIEGE_RESERVE_DEPTH,
    SIEGE_RESERVE_RISE_TIME,
    SIEGE_SHELL_TIME,
    SIEGE_STANDOFF_Z,
    SPACE_BOSS_AHEAD,
    SPACE_BOSS_APPROACH_TIME,
    SPACE_BOSS_BEACON_SPEED,
    SPACE_BOSS_ENTRY_AHEAD,
    SPACE_BOSS_HORN_BURST_COUNT,
    SPACE_BOSS_HORN_BURST_STEP,
    SPACE_BOSS_HORN_INTERVAL,
    SPACE_BOSS_LOOP_FRAC,
    SPACE_BOSS_TRIGGER_FRAC,
    SPACE_CAMERA_ABOVE_OFFSET,
    SPACE_CAMERA_BACK_DIST,
    SPACE_CAMERA_LOOK_DOWN_OFFSET,
    SPACE_RING_RADIUS,
    SPIRAL_EXPAND_TIME,
    STAGE_ORDER,
    START_S,
    STATION_CHAIN_CLEARANCE,
    STATION_CRAB_DRIFT_SPEED,
    STATION_CRAB_HOMING,
    STATION_CRAB_JUMP_SPEED,
    STATION_CRAB_LEAP_AHEAD,
    STATION_HATCH_HOLD_BEFORE_LAUNCH,
    STATION_HATCH_OPEN_AHEAD,
    STATION_HATCH_OPEN_ANGLE,
    STATION_HATCH_OPEN_DURATION,
    STATION_HEAVY_SHOT_SPEED,
    STATION_HEAVY_TURRET_RANGE,
    STATION_HEAVY_TURRET_SPREAD_RAD,
    STATION_HULL_CLEARANCE,
    STATION_PERCHED_DRONE_TAKEOFF_AHEAD,
    STATION_SMALL_TURRET_HEIGHT,
    STATION_SPLIT_CANYON_OFFSET,
    STATION_SPLIT_CENTER_TIME,
    STATION_SPLIT_ENTRY_TIME,
    STATION_SPLIT_PERP_TAU,
    STATION_SPLIT_PHASE,
    STATION_SPLIT_RADIAL_BURST,
    STATION_SPLIT_RADIAL_SPEED,
    STATION_SPLIT_RADIAL_TAU,
    STATION_SPLIT_SLICE_COUNT,
    STATION_SPLIT_TRIGGER_AHEAD,
    STATION_TURRET_HEIGHT,
    STATION_VIS_RANGE,
    STRONGHOLD_BOSS_ARC_RATIO,
    STRONGHOLD_BOSS_SHAPES,
    STRONGHOLD_BOSS_START_TIME,
    STRONGHOLD_CHASE_FORM_TIME,
    STRONGHOLD_CHASE_U_LIMITS,
    STRONGHOLD_CHASE_V_SCALE,
    STRONGHOLD_CORRIDOR_U_HALF,
    STRONGHOLD_DESCENT_DELAY,
    STRONGHOLD_DESCENT_PITCH,
    STRONGHOLD_DESCENT_SPEED,
    STRONGHOLD_DROP_TURNS,
    STRONGHOLD_ENTRY_ANGLE,
    STRONGHOLD_ENTRY_HEIGHT,
    STRONGHOLD_ENTRY_RADIUS,
    STRONGHOLD_ENTRY_TURN,
    STRONGHOLD_FLOOR_CLEARANCE,
    STRONGHOLD_JOIN_SPEED,
    STRONGHOLD_ORBIT_HEIGHT,
    STRONGHOLD_ORBIT_RADIUS,
    STRONGHOLD_POD_TURN,
    STRONGHOLD_SHAFT_RADIUS,
    STRONGHOLD_SHOT_SPEED,
    STRONGHOLD_SPIRAL_DROP,
    STRONGHOLD_WALL_HEIGHT,
    SUPPLY_MARK_AHEAD,
    SUPPLY_MARK_ASIDE,
    SUPPLY_MARK_DELAY,
    SUPPLY_NEW_MARK_AHEAD,
    SWEEP_BEAM_RANGE,
    SWEEP_COOLDOWNS,
    SWEEP_COVER_ARC,
    SWEEP_PAUSE_LOOK_AHEAD,
    SWEEP_PAUSE_MARGIN,
    SWEEP_PAUSE_TIMES,
    TOUGH_TURRET_TINT,
    TOWER_BEAM_NEAR_EXTENSION,
    TOWER_BLADE_CYCLE_TIME,
    TOWER_BLADE_SLASH_TIME,
    TOWER_BLADE_TRAIL_LEN,
    TOWER_BLADE_WINDUP_TIME,
    TOWER_TURRET_INTERVAL,
    TOWER_TURRET_RANGE,
    VIEW_SWITCH_TIME,
    WINGMAN_ENGAGE_DIST,
    WINGMAN_GHOST_BEHIND,
    WINGMAN_HIDE_GAP,
    WINGMAN_HIDE_REACH,
    WINGMAN_HIDE_SLOTS,
    WINGMAN_HIDE_SPEED,
    WINGMAN_HIDE_TIME,
    WINGMAN_MAX_PLANAR_OFFSET,
    WINGMAN_REJOIN_TIME,
    WINGMAN_SHOT_SPEED,
    WORN_TINT,
    WRECK_BLAST_COLOR,
    WRECK_BLAST_TIME,
)
from dswarm.wreck import (
    WRECK_MAX_SPEED,
    WRECK_SEQUENCES,
    WRECK_SLOWDOWN,
    HullMount,
    Wreck,
    basis_orientation,
    beacon_orientation,
    carrier_orientation,
    facing_orientation,
    flying_orientation,
    generator_orientation,
    leech_orientation,
    mining_orientation,
    mounted_orientation,
    perched_orientation,
    wreck_shape,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from dswarm.cover import CoverPillar
    from dswarm.entities import (
        CrossingMeteor,
        RepairPillar,
        StageId,
        StationCylinder,
        StationHatch,
        StationSplitPiece,
        StrongholdLayer,
        StrongholdPhase,
        SupplyCarrier,
        Target,
        TargetKind,
        Wingman,
    )
    from dswarm.geometry import CraterRidge, MoonPlant
    from dswarm.input import InputState
    from dswarm.rail import RailPath
    from dswarm.squadron import DamageCause


def target_center(target: Target) -> Vec3:
    """Return the point to aim at."""
    return target.center if isinstance(target, MoonTank) else target.position


def _point_to_segment_distance(point: Vec3, seg_a: Vec3, seg_b: Vec3) -> float:
    """Return shortest Euclidean distance from point to segment [seg_a, seg_b]."""
    ab = seg_b - seg_a
    ab_len_sq = ab.dot(ab)
    if ab_len_sq <= 1e-8:  # noqa: PLR2004
        return (point - seg_a).length()
    t = max(0.0, min(1.0, (point - seg_a).dot(ab) / ab_len_sq))
    closest = seg_a + ab * t
    return (point - closest).length()


def compute_moon_beam_geometry(
    origin: Vec3,
    target_pos: Vec3,
    plane_origin: Vec3,
    plane_normal: Vec3,
    crater_ridges: list[CraterRidge] | None = None,
    *,
    near_extension: float = TOWER_BEAM_NEAR_EXTENSION,
    clip_terrain: bool = True,
    allow_away_from_plane: bool = False,
) -> StrikeBeamGeometry | None:
    """Compute a tower laser's intersection with the player plane and clipping against lunar terrain."""
    delta = target_pos - origin
    target_dist = delta.length()
    if target_dist < 1e-4:  # noqa: PLR2004
        return None
    ray_dir = delta * (1.0 / target_dist)
    denom = ray_dir.dot(plane_normal)
    t_plane = (plane_origin - origin).dot(plane_normal) / denom if abs(denom) >= 1e-4 else -1.0  # noqa: PLR2004
    if t_plane <= 1e-4 or (allow_away_from_plane and t_plane > 460.0):  # noqa: PLR2004
        if not allow_away_from_plane:
            return None
        max_away_dist = 420.0
        terrain_hit = (
            raycast_moon_terrain(origin, ray_dir, crater_ridges or [], max_distance=max_away_dist)
            if clip_terrain
            else None
        )
        beam_end = terrain_hit.point if terrain_hit is not None else origin + ray_dir * max_away_dist
        return StrikeBeamGeometry(
            plane_hit=None,
            beam_end=beam_end,
            terrain_hit=terrain_hit,
            reaches_player_plane=False,
        )
    plane_hit = origin + ray_dir * t_plane
    max_beam_dist = max(t_plane, target_dist) + near_extension

    terrain_hit = (
        raycast_moon_terrain(origin, ray_dir, crater_ridges or [], max_distance=max_beam_dist) if clip_terrain else None
    )
    if terrain_hit is not None:
        if terrain_hit.distance < t_plane - 1e-3:
            return StrikeBeamGeometry(
                plane_hit=None,
                beam_end=terrain_hit.point,
                terrain_hit=terrain_hit,
                reaches_player_plane=False,
            )
        return StrikeBeamGeometry(
            plane_hit=plane_hit,
            beam_end=terrain_hit.point,
            terrain_hit=terrain_hit,
            reaches_player_plane=True,
        )

    return StrikeBeamGeometry(
        plane_hit=plane_hit,
        beam_end=origin + ray_dir * max_beam_dist,
        terrain_hit=None,
        reaches_player_plane=True,
    )


# The far view shows more of the surroundings; the close one widens the lock-on cone, whose tip is the camera
FAR_VIEW = CameraView(CAMERA_BACK_DIST, CAMERA_ABOVE_OFFSET, 0.42, 0.36, 0.22, 0.18)
CLOSE_VIEW = CameraView(16.0, 4.0, 0.65, 0.65, 0.36, 0.33)
OPEN_FAR_VIEW = CameraView(SPACE_CAMERA_BACK_DIST, SPACE_CAMERA_ABOVE_OFFSET, 0.45, 0.40, 0.25, 0.22)
OPEN_CLOSE_VIEW = CameraView(13.0, 2.0, 0.65, 0.75, 0.36, 0.45)
# The camera looks at the tower. look_u and look_v shift that point; the camera also rises by a height of its own
MOON_BOSS_FAR_VIEW = CameraView(CAMERA_BACK_DIST, CAMERA_ABOVE_OFFSET + 5.4, 0.42, 0.36, 0.16, 0.14)
MOON_BOSS_CLOSE_VIEW = CameraView(16.0, 6.0, 0.65, 0.75, 0.25, 0.25)


def compute_outward_ship_frame(
    travel_forward: Vec3,
    radial_outward: Vec3,
    flare_rad: float = OUTWARD_FLARE_RAD,
) -> tuple[Vec3, Vec3, Vec3]:
    """Compute (ship_right, ship_up, ship_forward) for a ship on the ring angled outward."""
    out = radial_outward - travel_forward * radial_outward.dot(travel_forward)
    out = out.normalize() if out.length() > 1e-4 else Vec3(0.0, 1.0, 0.0)  # noqa: PLR2004

    cos_a = math.cos(flare_rad)
    sin_a = math.sin(flare_rad)

    ship_forward = (travel_forward * cos_a + out * sin_a).normalize()
    ship_up = (travel_forward * -sin_a + out * cos_a).normalize()
    ship_right = ship_forward.cross(ship_up).normalize()
    ship_up = ship_right.cross(ship_forward).normalize()
    return (ship_right, ship_up, ship_forward)


def compute_lockon_frame(
    aim_forward: Vec3,
    ref_up: Vec3,
    bank_angle: float,
) -> tuple[Vec3, Vec3, Vec3]:
    """Compute (lock_right, lock_up, lock_forward) tilted by the player's bank_angle."""
    fwd = aim_forward.normalize()
    base_right = fwd.cross(ref_up)
    base_right = Vec3(1.0, 0.0, 0.0) if base_right.length() < 1e-4 else base_right.normalize()  # noqa: PLR2004
    base_up = base_right.cross(fwd).normalize()

    # Roll around local +Z (-fwd) by bank_angle so the lock-on circle tilts in unison with the ship's wings
    cos_b = math.cos(bank_angle)
    sin_b = math.sin(bank_angle)
    lock_right = (base_right * cos_b + base_up * sin_b).normalize()
    lock_up = (base_right * -sin_b + base_up * cos_b).normalize()
    return (lock_right, lock_up, fwd)


def is_inside_lockon_cylinder(
    origin: Vec3,
    lock_right: Vec3,
    lock_up: Vec3,
    lock_forward: Vec3,
    target_pos: Vec3,
    target_radius: float = 0.0,
    *,
    radius: float = LOCKON_RADIUS,
    min_dist: float = LOCKON_MIN_DIST,
    max_dist: float = LOCKON_MAX_DIST,
) -> float | None:
    """Return depth along lock_forward if target_pos lies inside the tilted cylinder, else None."""
    rel = target_pos - origin
    depth = rel.dot(lock_forward)
    if depth < min_dist or depth > max_dist:
        return None
    local_x = rel.dot(lock_right)
    local_y = rel.dot(lock_up)
    pad = target_radius * 0.5
    if local_x * local_x + local_y * local_y <= (radius + pad) ** 2:
        return depth
    return None


def is_inside_lockon_cone(
    eye: Vec3,
    origin: Vec3,
    lock_forward: Vec3,
    target_pos: Vec3,
    target_radius: float = 0.0,
) -> float | None:
    """Return depth along lock_forward if the target appears in the lock-on circle or touches it, else None.

    The cone has its tip at the camera (eye) and passes through the circle ahead of the player (origin).
    """
    depth = (target_pos - origin).dot(lock_forward)
    if not LOCKON_MIN_DIST <= depth <= LOCKON_MAX_DIST:
        return None
    ray = target_pos - eye
    along = ray.dot(lock_forward)
    center = origin + lock_forward * LOCKON_FRAME_DIST
    circle_along = (center - eye).dot(lock_forward)
    if along <= 1e-4 or circle_along <= 1e-4:  # noqa: PLR2004
        return None
    scale = circle_along / along  # From the target to the plane of the circle
    return depth if (eye + ray * scale - center).length() <= LOCKON_RADIUS + target_radius * scale else None


def _closest_point_to_split_piece(
    piece: StationSplitPiece,
    u: float,
    v: float,
) -> tuple[float, float, float, float, float]:
    """Return (signed_dist, qu, qv, nu, nv) from planar point (u, v) to a longitudinal split hull slab."""
    dx = u - piece.center_u
    dy = v - piece.center_v
    cos_a = math.cos(piece.angle)
    sin_a = math.sin(piece.angle)
    # Transform (dx, dy) into slice local coordinates where bisector is +X
    lx = dx * cos_a + dy * sin_a
    ly = -dx * sin_a + dy * cos_a
    signed_dist, lqx, lqy, lnx, lny = closest_point_on_annular_sector_2d(
        lx,
        ly,
        piece.inner_radius,
        piece.outer_radius,
        piece.half_arc,
    )
    qu = piece.center_u + (lqx * cos_a - lqy * sin_a)
    qv = piece.center_v + (lqx * sin_a + lqy * cos_a)
    nu = lnx * cos_a - lny * sin_a
    nv = lnx * sin_a + lny * cos_a
    return (signed_dist, qu, qv, nu, nv)


def sample_stronghold_frame(
    angle: float,
    y: float,
    pitch: float,
    section_name: str = "UPPER DOME",
    radius: float = STRONGHOLD_ORBIT_RADIUS,
    u_half: float = 12.5,
) -> RailFrame:
    """Compute an orthonormal frame along a horizontal circle / descending helix inside a dome."""
    ca = math.cos(angle)
    sa = math.sin(angle)
    pos = Vec3(radius * ca, y, radius * sa)
    # Decreasing angle moves clockwise looking down (at angle=0, forward = -Z, right = +X outward)
    t_horiz = Vec3(sa, 0.0, -ca)
    forward = (t_horiz * math.cos(pitch) + Vec3(0.0, 1.0, 0.0) * math.sin(pitch)).normalize()
    right = forward.cross(Vec3(0.0, 1.0, 0.0))
    right = Vec3(ca, 0.0, sa) if right.length() < 1e-4 else right.normalize()  # noqa: PLR2004
    up = right.cross(forward).normalize()
    return RailFrame(
        s=0.0,
        position=pos,
        forward=forward,
        right=right,
        up=up,
        u_half=u_half,
        v_half=7.5,
        section_name=section_name,
    )


def compute_beacon_carrier_horn_positions(
    boss_pos: Vec3,
    boss_radius: float,
    boss_spin: float,
    frame_right: Vec3,
    frame_up: Vec3,
    frame_forward: Vec3,
) -> tuple[Vec3, Vec3, Vec3, Vec3]:
    """Return world-space tip positions of the Beacon Carrier's 4 stabilizer horns (Right, Top, Left, Bottom)."""
    b_scale = boss_radius * 0.65
    roll = math.sin(boss_spin * 0.5) * 0.22
    horn_r = 2.15 * b_scale
    horn_fwd = 0.15 * b_scale
    tips: list[Vec3] = []
    for horn_idx in range(4):
        ang = roll + horn_idx * (math.pi * 0.5)
        tips.append(
            boss_pos
            + frame_right * (math.cos(ang) * horn_r)
            + frame_up * (math.sin(ang) * horn_r)
            + frame_forward * horn_fwd
        )
    return (tips[0], tips[1], tips[2], tips[3])


def enemy_orientation(enemy: Enemy) -> Mat4:
    """Return how the model of an enemy is turned, alive or as a wreck."""
    if (
        enemy.kind in ("repair_bot", "howitzer")
        or (enemy.kind == "crab" and enemy.crab_state == "perched")
        or (enemy.kind == "hatch_drone" and not enemy.hatch_launched)
    ):
        return perched_orientation(enemy.surface_normal, enemy.facing)
    rolls = enemy.kind in ("spiral", "charger", "chain", "hatch_drone", "crab")
    return flying_orientation(enemy.facing, enemy.spin_angle if rolls else 0.0)


def worn_tint(pod: BossPod) -> tuple[float, float, float]:
    """Return the color of a boss part, which turns redder with the damage it has taken."""
    wear = 1.0 - max(0.0, pod.hp / max(1, pod.max_hp))
    r, g, b = (1.0 + (worn - 1.0) * wear for worn in WORN_TINT)
    return (r, g, b)


def tower_part_placement(pod: BossPod) -> tuple[Vec3, Mat4]:
    """Return where the model of a removable part of the laser tower stands and how it is turned and scaled."""
    if pod.pod_kind == "laser_cannon" and pod.vertex_index == 0:  # A larger one on top of the tower
        return pod.position - Vec3(0.0, 0.8, 0.0), Mat4.from_scale(Vec3(1.08, 1.08, 1.08))
    return pod.position, Mat4()


def turret_placement(turret: StationTurret) -> tuple[str, Vec3, Mat4, tuple[float, float, float]]:
    """Return the shape of a gun, where its model stands, how it is turned and scaled, and its tint."""
    plain = (1.0, 1.0, 1.0)
    if turret.is_heavy:
        return "heavy_turret", turret.pillar_base, mounted_orientation(turret.normal), plain
    if turret.is_cut_turret:
        tint = TOUGH_TURRET_TINT if turret.max_hp > 1 else plain
        return "small_turret", turret.pillar_base, mounted_orientation(turret.normal), tint
    scale = 1.25 if turret.cylinder_id != 0 or turret.host_pillar_id != 0 else 1.65
    foot = turret.position - turret.normal * STATION_TURRET_HEIGHT
    return "turret", foot, mounted_orientation(turret.normal, scale), plain


def leech_placement(boss: DomeBoss) -> tuple[Vec3, Mat4]:
    """Return where the model of the boss of the fleet stands on the hull, and how it is turned and scaled."""
    foot = boss.position - boss.surface_normal * FLEET_BOSS_MOUNT_HEIGHT
    return foot, leech_orientation(boss.surface_normal, boss.surface_forward, FLEET_BOSS_MODEL_SCALE)


def _wreck_velocity(enemy: Enemy) -> Vec3:
    """Return the speed that the wreck of an enemy and its explosion start with."""
    speed = enemy.velocity.length()
    return enemy.velocity * (min(1.0, WRECK_MAX_SPEED / speed) if speed > 0.0 else 0.0)


def _supply_kind(source: SupplyCarrier) -> str:
    """Return the shape name of the voxels a supply carrier leaves."""
    if isinstance(source, Enemy):
        return source.kind
    if isinstance(source, Beacon):
        return "beacon"
    if isinstance(source, StationTurret):
        return "turret"
    return "tank" if isinstance(source, MoonTank) else "pod"


def _is_aiming(inp: InputState) -> bool:
    return abs(inp.aim_x) > MANUAL_AIM_DEADBAND or abs(inp.aim_y) > MANUAL_AIM_DEADBAND


class GameWorld:
    """Headless 3D rail-shooter simulation supporting Space, Asteroid, Station, Moon, and Planet demos."""

    def __init__(
        self,
        rail: RailPath | None = None,
        *,
        stage: StageId = "planet",
        squadron: SquadronState | None = None,
        seed: int | None = None,
        close_view: bool = False,
    ) -> None:
        self.close_view = close_view
        self._view_t = 1.0 if close_view else 0.0  # Goes to 1 for the close view and to 0 for the far one
        self.stage: StageId = stage
        self.squadron = squadron if squadron is not None else SquadronState()  # As it entered this stage
        self._rng = random.Random(seed)  # Lunar terrain; a fixed seed repeats it  # noqa: S311
        self._wreck_variants: dict[str, int] = {}  # Latest sequence of each shape
        self._wreck_rng = random.Random(0)  # noqa: S311  (Apart from the one that decides the course of the game)
        self.invincible = False  # Record damage without losing HP (difficulty tuning)
        if rail is not None:
            self.rail = rail
        elif stage == "space":
            self.rail = build_space_rail()
        elif stage == "asteroid":
            self.rail = build_asteroid_rail()
        elif stage == "fleet":
            self.rail = build_station_rail()
        elif stage == "moon":
            self.rail = build_moon_rail()
        else:
            self.rail = build_prototype_rail()
        self._start_s = min(START_S, self.rail.total_length * 0.12)
        self.planet: PlanetSurface | None = PlanetSurface() if stage == "planet" else None
        self.stronghold_layers: tuple[StrongholdLayer, ...] = build_stronghold_layers() if stage == "stronghold" else ()
        end_frame = self.rail.sample(self.rail.total_length)
        self.moon_tower_base: Vec3 = Vec3(end_frame.position.x, 0.0, end_frame.position.z - 42.0)
        self.moon_tower_emitter: Vec3 = Vec3(self.moon_tower_base.x, MOON_TOWER_EMITTER_HEIGHT, self.moon_tower_base.z)
        self.reset()

    def reset(self) -> None:
        """Start the stage from its beginning, with the squadron as it entered. The view stays as it is.

        The random numbers continue, so that the lunar terrain and the first supply carrier change with every try.
        """
        self.elapsed: float = 0.0
        self.hit_flash_timer: float = 0.0
        self._prev_fire: tuple[bool, frozenset[str]] = (False, frozenset())
        self.laser_sight_locked: bool = False
        self._reset_effects()
        self._reset_boss_progress()
        self._place_scenery()
        self._place_enemies()
        self._reset_mission_state()
        self._place_player()

    def _reset_effects(self) -> None:
        """Remove everything that is flying around."""
        self.projectiles: list[Projectile] = []
        self.lasers: list[LaserBeam] = []
        self.missiles: list[Missile] = []
        self.locked_targets: list[LockedTarget] = []
        self.bursts: list[BurstEffect] = []
        self.wrecks: list[Wreck] = []
        self.boss_rocks: list[BossRock] = []
        self.tower_strikes: list[TowerLaserStrike] = []
        self.fleet_gun_beams: list[FleetGunBeam] = []
        self._fleet_guns_fired = False
        self._next_beacon_id: int = 100
        self._next_boss_rock_id: int = 1

    def _reset_boss_progress(self) -> None:
        """Forget how far the squadron got in the boss fights of the stages."""
        self.space_boss_spawned: bool = False
        self.space_cleared: bool = False
        # Asteroid belt
        self.asteroid_boss_spawned: bool = False
        self.asteroid_cleared: bool = False
        self.asteroid_clear_age: float = 0.0
        self.asteroid_evade_sign: float = -1.0  # -1 = veer left around rock, +1 = veer right
        self.asteroid_evade_turn: float = 0.0
        self._asteroid_evade_start_u: float = 0.0
        self._asteroid_evade_start_v: float = 0.0
        # Moon
        self.moon_tower_active: bool = False
        self.moon_boss_engaged: bool = False
        self.moon_boss_tanks_spawned: bool = False
        self.moon_boss_age: float = 0.0
        self.moon_cleared: bool = False
        self.moon_blade_laser: TowerBladeLaser | None = None
        self.player_in_crater_cover: bool = False
        self._triggered_ridge_ids: set[int] = set()
        self._next_strike_id: int = 1
        self._exposed_strike_cooldown: float = 1.6
        # Fleet
        self.fleet_cleared: bool = False
        self.fleet_scroll: float = 0.0  # Distance flown while the ships keep pace, for the space dust
        # Enemy Stronghold
        first_layer = self.stronghold_layers[0] if self.stronghold_layers else None
        self.stronghold_layer_idx: int = 0
        self.stronghold_phase: StrongholdPhase = "orbit"
        self.stronghold_angle: float = 0.0
        self.stronghold_radius: float = first_layer.orbit_radius if first_layer else STRONGHOLD_ORBIT_RADIUS
        self.stronghold_y: float = first_layer.orbit_y if first_layer else STRONGHOLD_ORBIT_HEIGHT
        self.stronghold_pitch: float = 0.0
        self._descent_start_y: float = self.stronghold_y
        self._descent_delay = 0.0  # Seconds until the dive to the next room begins
        self._descent_start_radius: float = self.stronghold_radius
        self.stronghold_cleared: bool = False

    def _place_scenery(self) -> None:
        """Build the ships, rocks, and terrain of the stage. The lunar terrain takes the first random numbers."""
        stage = self.stage
        # Disjoint rotating cylindrical alien warships (bottom, upper-left, upper-right)
        self.station_cylinders: list[StationCylinder] = build_station_cylinders(self.rail) if stage == "fleet" else []
        self.fleet_formation: list[StationCylinder] = (
            build_fleet_formation(self.rail, self.station_cylinders) if stage == "fleet" else []
        )
        self.repair_pillars: list[RepairPillar] = [
            pillar for cyl in self.station_cylinders if cyl.is_repair_ship for pillar in build_repair_pillars(cyl)
        ]
        self._station_cyl_by_id: dict[int, StationCylinder] = {c.cylinder_id: c for c in self.station_cylinders}
        self.station_split_pieces: list[StationSplitPiece] = (
            build_station_split_pieces(self.station_cylinders) if stage == "fleet" else []
        )
        self._station_split_by_id: dict[int, StationSplitPiece] = {p.piece_id: p for p in self.station_split_pieces}
        self.station_hatches: list[StationHatch] = (
            build_station_hatches(self.station_cylinders) if stage == "fleet" else []
        )
        self._station_hatch_by_id: dict[int, StationHatch] = {h.hatch_id: h for h in self.station_hatches}

        # Lunar crater rim walls and unarmed valley plants
        self.crater_ridges: list[CraterRidge] = (
            build_moon_crater_ridges(self.rail, self._rng) if stage == "moon" else []
        )
        self.moon_plants: list[MoonPlant] = (
            build_moon_plants(self.rail, self.crater_ridges, self._rng) if stage == "moon" else []
        )

        self.obstacles: list[Obstacle] = build_prototype_obstacles(self.rail) if stage == "planet" else []
        self.meteors: list[CrossingMeteor] = build_asteroid_meteors(self.rail) if stage == "asteroid" else []
        self._meteor_by_id: dict[int, CrossingMeteor] = {m.meteor_id: m for m in self.meteors}

    def _place_enemies(self) -> None:
        """Place the enemies, guns, and bosses that wait in the scenery of the stage."""
        stage = self.stage
        self.beacons: list[Beacon] = build_space_beacons(self.rail) if stage == "space" else []
        self.moon_tanks: list[MoonTank] = (
            build_moon_tanks(self.rail, self.moon_plants, self.crater_ridges) if stage == "moon" else []
        )
        self.turrets: list[StationTurret] = []
        self.enemies: list[Enemy] = []
        self.active_boss: DomeBoss | None = None  # The planet's comes with the mission state
        if stage == "space":
            self.enemies = build_space_enemies(self.rail)
        elif stage == "asteroid":
            self.enemies = build_asteroid_enemies(self.rail, self.meteors)
        elif stage == "moon":
            self.enemies = build_moon_enemies(self.rail)
            self.active_boss = build_moon_tower_boss(self.moon_tower_base, self.crater_ridges)
        elif stage == "fleet":
            self.enemies = build_station_enemies(self.rail, self.station_cylinders, self.station_hatches)
            self.turrets = build_station_turrets(
                self.station_cylinders, self.station_hatches, self.station_split_pieces
            )
            self.active_boss = build_fleet_boss(self.station_cylinders)
        elif self.planet is not None:
            self.enemies = build_planet_enemies(self.rail, self.planet)
            self.turrets = build_planet_turrets(self.obstacles)

    def _place_player(self) -> None:
        """Put the player, the wingmen, and the camera at the start of the stage."""
        is_open_space = self.stage in ("space", "asteroid", "fleet")
        start_v = -2.4 if self.stage == "moon" else 0.0
        self.ring_radius = SPACE_RING_RADIUS if is_open_space else 0.0
        self.ring_center_u = 0.0
        self.ring_center_v = start_v - self.ring_radius
        start_frame = self.rail.sample(self._start_s)
        self._frame = start_frame
        if self.stage == "stronghold":
            self._begin_stronghold_entry()
            start_frame = sample_stronghold_frame(
                self.stronghold_angle,
                self.stronghold_y,
                self.stronghold_pitch,
                self.stronghold_layers[0].name,
                radius=self.stronghold_radius,
            )

        self.player = PlayerState(
            s=self._start_s,
            base_u=0.0,
            base_v=start_v,
            offset_u=0.0,
            offset_v=0.0,
            u=0.0,
            v=start_v,
            world_pos=start_frame.to_world(0.0, start_v),
            forward=start_frame.forward,
            right=start_frame.right,
            up=start_frame.up,
            outward_dir=start_frame.up,
            aim_dir=start_frame.forward,
            section_name=start_frame.section_name,
            hp=self.squadron.hp,
        )
        self._update_formation(start_frame, dt=0.0)
        self._update_player_frame(start_frame)
        self._update_moon_cover()
        # Only the smoothed offsets count, as the update sets the rest
        self.camera = CameraState(position=start_frame.position, target=start_frame.position, up=start_frame.up)
        self._update_camera(dt=1.0)

    def _reset_mission_state(self) -> None:
        """Clear damage records and launch only the wingmen the squadron still has."""
        self.damage_log: list[DamageEvent] = []
        self.mission_failed = False
        self.mission_failed_age = 0.0
        self.debrief: StageDebrief | None = None
        self.voxel_bursts: list[VoxelBurst] = []
        self.supplies_taken = 0
        self.supply_carrier: SupplyCarrier | None = None  # The marked enemy that repairs the player when destroyed
        self._supply_mark_delay = 0.0
        self._kills_until_supply = self._rng.randint(*SUPPLY_FIRST_KILLS)
        self.repair_wingman: Wingman | None = None  # The one falling apart next to the player
        self.wingmen_left = self.squadron.wingmen
        full_squadron = build_v_wingmen() if self.stage in ("planet", "moon", "stronghold") else build_space_wingmen()
        self.wingmen: list[Wingman] = full_squadron[: self.wingmen_left]
        self.boss_surrounded = False  # Planet and stronghold; the lunar tower has its own surround
        self.surround_center = Vec3(0.0, 0.0, 0.0)
        self._surround_timer = 0.0
        # Target Planet
        self.turbulence = 0.0  # Atmospheric entry intensity in [0, 1]
        self._entry_age = 0.0
        self._entry_end_s = planet_course_s(self.rail, PLANET_ENTRY_END) if self.planet is not None else 0.0
        self._steer_u = 0.0  # Actual strafe velocity, which lags behind the stick during the entry
        self._steer_v = 0.0
        self.planet_cleared = False
        self._siege_curtain_timer = SIEGE_CURTAIN_FIRST_DELAY
        self._siege_curtain_count = 0
        self._siege_curtain_rows: list[tuple[float, list[tuple[int, Vec3]]]] = []  # (launch time, (column, target))
        self.siege_hold_s = 0.0
        if self.planet is not None:
            self.active_boss = build_siege_mortar_boss(self.planet)
            self.active_boss.approach_ahead = 1.0
            frames = self.rail.sample_frames
            self.siege_hold_s = next(f.s for f in frames if f.position.z <= SIEGE_STANDOFF_Z)
        # Enemy Stronghold
        self.cover_pillars: list[CoverPillar] = []
        self.room_sweep: RoomSweep | None = None
        self.sweep_pause: float | None = None  # Time since the end of a sweep while the squadron still waits
        self.sheltering_pillar_id = 0  # Pillar currently between the boss and the player, or 0
        self._sweep_timer = SWEEP_COOLDOWNS[0]
        self._cover_layer_idx = -1  # Room that the current obstacles belong to
        self.falling_guns: list[FallingGun] = []
        self._shaft_laser_timer = 0.0
        self._gun_waves = 0
        self._gun_columns_built = 0
        self._room_age = 0.0  # Duration of the fight in the second room
        self._chase_weight = 0.0  # 1 in the wide V of a chase, 0 in the narrow one of the dives
        self._boss_wait_angle = 0.0  # Position of a waiting stronghold boss on the circular track
        self._boss_lag = 0.0  # Remaining angle between a boss that has just started moving and its usual position
        self._boss_u = 0.0  # Smoothed offset of the stronghold boss, which slips past the pillars

    @property
    def stage_cleared(self) -> bool:
        """Return True once the current stage's objective is complete."""
        return (
            self.space_cleared
            or self.asteroid_cleared
            or self.moon_cleared
            or self.fleet_cleared
            or self.planet_cleared
            or self.stronghold_cleared
        )

    @property
    def next_stage(self) -> StageId | None:
        """Return the stage that follows this one, or None after the last."""
        index = STAGE_ORDER.index(self.stage) + 1
        return STAGE_ORDER[index] if index < len(STAGE_ORDER) else None

    def squadron_after_stage(self) -> SquadronState:
        """Return the HP and wingmen to carry into the next stage."""
        return SquadronState(hp=self.player.hp, wingmen=self.wingmen_left)

    def _update_debrief(self, dt: float) -> None:
        """After a clear, spend one wingman to repair a badly damaged player before the next stage."""
        if not self.stage_cleared:
            return
        if self.debrief is None:
            self.debrief = StageDebrief(hp_at_clear=self.player.hp)
            if self.next_stage is not None and needs_wingman_repair(self.player.hp, self.wingmen_left):
                # Prefer the wingman closest to the player, whose approach is visible on screen
                docking = min(self.wingmen, key=lambda wm: (wm.position - self.player.world_pos).length())
                self.debrief.repairing_slot = docking.slot_index
        debrief = self.debrief
        debrief.age += dt
        if debrief.repairing_slot is None or debrief.repaired:
            return
        docking = self.repair_wingman or next(wm for wm in self.wingmen if wm.slot_index == debrief.repairing_slot)
        p = self.player
        if debrief.dock_side == 0.0:
            debrief.dock_side = 1.0 if (docking.position - p.world_pos).dot(p.right) >= 0.0 else -1.0
        dock_pos = p.world_pos + p.right * (debrief.dock_side * REPAIR_DOCK_OFFSET) + p.up * 0.6 + p.forward * 0.8
        t = debrief.dock_progress
        docking.position = docking.position + (dock_pos - docking.position) * (t * t * (3.0 - 2.0 * t))
        if t < 1.0:
            return
        if self.repair_wingman is None:
            # From here on the wingman is only a cloud of voxels that the player absorbs
            self.repair_wingman = docking
            self.wingmen = [wm for wm in self.wingmen if wm is not docking]
            self.wingmen_left -= 1
        absorbed = debrief.absorb_progress
        healed = max(0.0, absorbed - REPAIR_ABSORB_START) / (1.0 - REPAIR_ABSORB_START)
        p.hp = debrief.hp_at_clear + int((p.max_hp - debrief.hp_at_clear) * healed)
        if absorbed >= 1.0:
            debrief.repaired = True
            self.repair_wingman = None
            p.hp = p.max_hp
            self.bursts.append(
                BurstEffect(position=p.world_pos, duration=0.8, color=(0.45, 1.0, 0.72, 1.0), is_ring=True)
            )

    @property
    def aim_point(self) -> Vec3:
        """World-space aim point ahead/diagonally into depth for reticle projection."""
        return self.player.world_pos + self.player.aim_dir * AIM_AHEAD_DIST

    @property
    def lockon_circle_center(self) -> Vec3:
        """World-space center of the tilted 3D lock-on circle floating ahead of the craft."""
        return self.player.world_pos + self.player.lock_forward * LOCKON_FRAME_DIST

    @property
    def altitude(self) -> float:
        """Current altitude above y = 0 (meaningful for planet descent)."""
        return max(0.0, self.player.world_pos.y)

    @property
    def below_distance(self) -> float | None:
        """Distance to the surface or obstacle directly beneath/ahead of the craft."""
        if self.player.shadow_hit is not None:
            return self.player.shadow_hit.distance
        if self.player.obstacle_ahead_hit is not None:
            return self.player.obstacle_ahead_hit.distance
        return None

    @property
    def ring_center_world(self) -> Vec3:
        """Current world position of the circular formation center."""
        frame = self.rail.sample(self.player.s)
        return frame.to_world(self.ring_center_u, self.ring_center_v)

    def visible_station_cylinders(self, camera_s: float | None = None) -> list[StationCylinder]:
        """Return station cylinder segments currently within the camera's forward visibility window."""
        if not self.station_cylinders:
            return []
        cam_s = max(0.0, self.player.s - SPACE_CAMERA_BACK_DIST) if camera_s is None else camera_s
        return [c for c in self.station_cylinders if c.s_end > cam_s and c.s_start < cam_s + STATION_VIS_RANGE]

    def visible_fleet_formation(self) -> list[StationCylinder]:
        """Return the sister ships of the first warship while its formation is within visibility range."""
        cam_s = max(0.0, self.player.s - SPACE_CAMERA_BACK_DIST)
        return [c for c in self.fleet_formation if c.s_end > cam_s and c.s_start < cam_s + STATION_VIS_RANGE]

    def visible_station_split_pieces(self, camera_s: float | None = None) -> list[StationSplitPiece]:
        """Return longitudinal split hull slabs currently within the camera's forward visibility window."""
        if not self.station_split_pieces:
            return []
        cam_s = max(0.0, self.player.s - SPACE_CAMERA_BACK_DIST) if camera_s is None else camera_s
        return [p for p in self.station_split_pieces if p.s_end > cam_s and p.s_start < cam_s + STATION_VIS_RANGE]

    def update(self, dt: float, inp: InputState) -> None:
        """Advance the stage simulation by dt seconds."""
        if dt <= 0.0:
            return
        if self.mission_failed:
            self.mission_failed_age += dt
            self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
            self._update_bursts(dt)
            return

        self._update_timers(dt)
        self._update_speed(dt)
        frame = self._advance_along_course(dt)
        self.player.in_choke_zone = frame.u_half < CHOKE_WIDTH_THRESHOLD
        self.player.section_name = frame.section_name
        if self.fleet_boss_engaged and self.active_boss is not None:
            self.player.section_name = f"BOSS: {self.active_boss.name}"

        self._frame = frame
        self.turbulence = entry_turbulence(frame.position.y) if self.stage == "planet" else 0.0
        if self.stage == "planet" and self.player.s < self._entry_end_s:
            self._update_entry_debris()
        self._steer_player(dt, inp, frame)
        self._update_aim(dt, inp)
        self._update_attitude(dt, inp)

        self._update_meteors(dt)
        self._update_meteor_dodge_slip(dt, inp)
        self._update_formation(frame, dt)
        self._update_player_frame(frame)
        if self.fleet_boss_engaged:
            self._regrow_fleet_hull_units()  # Before the turret update, which moves them to their current spots
        self._update_station_turrets(dt)
        self._update_fleet_boss(dt)
        self._update_fleet_guns(dt)
        self._update_moon_stage(dt)
        self._update_siege_mortar(dt)
        self._update_stronghold_stage(dt, frame)
        self._update_space_boss(dt, frame)
        self._update_asteroid_boss(dt, frame)
        self._update_enemies(dt)
        self._measure_enemy_velocities(dt)
        self._update_beacons(dt)
        self._update_boss_rocks(dt)
        self._update_player_weapons(dt, inp)

        self._check_player_collisions(frame)
        self._update_debrief(dt)
        self._update_wingman_fire(dt)
        self._update_projectiles(dt)
        self._update_missiles(dt)
        self._update_lasers(dt)
        self._update_bursts(dt)
        for voxel_burst in self.voxel_bursts:
            voxel_burst.age += dt
        self.voxel_bursts = [voxel_burst for voxel_burst in self.voxel_bursts if voxel_burst.progress < 1.0]
        self._update_camera(dt)

    def _update_timers(self, dt: float) -> None:
        """Run down the timers of the player and load the missiles."""
        self.elapsed += dt
        self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
        self.player.invuln_timer = max(0.0, self.player.invuln_timer - dt)
        self.player.collision_timer = max(0.0, self.player.collision_timer - dt)
        self.player.fire_cooldown = max(0.0, self.player.fire_cooldown - dt)
        self.player.missile_cooldown = max(0.0, self.player.missile_cooldown - dt)
        self._reload_missiles(dt)

    def _update_speed(self, dt: float) -> None:
        """Bring the squadron to the speed that the stage calls for."""
        target_speed = BASE_SPEED
        if self.stage == "asteroid" and self.asteroid_cleared:
            target_speed = BASE_SPEED + 12.0 * self.asteroid_evade_turn
        if self.stage == "stronghold":
            if self.room_sweep is not None or self.sweep_pause is not None:
                target_speed = 0.0  # Hover behind the pillar until the sweep is over and the way is clear
            else:
                target_speed = (
                    STRONGHOLD_DESCENT_SPEED
                    if self.stronghold_phase == "descent"
                    else self.stronghold_layers[self.stronghold_layer_idx].flight_speed
                )
        if self.stage == "fleet":
            self._update_fleet_pace(dt)
        elif self.stage == "planet":
            self._update_planet_pace(dt)
        else:
            blend = min(1.0, dt * 6.0)
            self.player.speed += (target_speed - self.player.speed) * blend

    def _advance_along_course(self, dt: float) -> RailFrame:
        """Move the squadron along its course and return the frame there."""
        if self.stage == "stronghold":
            return self._advance_stronghold_path(dt)
        if self.stage == "moon" and (self.moon_boss_engaged or self.player.s >= MOON_BOSS_TRIGGER_S):
            return self._advance_to_moon_boss(dt)
        return self._advance_on_rail(dt)

    def _advance_to_moon_boss(self, dt: float) -> RailFrame:
        """Close in on the lunar tower, and hover in front of it."""
        self.moon_boss_engaged = True
        self.moon_boss_age += dt
        if not self.moon_boss_tanks_spawned:
            self.moon_boss_tanks_spawned = True
            self._spawn_moon_boss_tank_ring()
        if self.active_boss is not None and self.active_boss.kind == "moon_tower":
            self.active_boss.approach_ahead = 0.0
        remaining_s = max(0.0, MOON_BOSS_STANDOFF_S - self.player.s)
        if remaining_s > 0.05:  # noqa: PLR2004
            step_s = min(remaining_s, max(6.0, remaining_s * 1.4) * dt)
            self.player.s += step_s
        else:
            self.player.s = MOON_BOSS_STANDOFF_S
        base_frame = self.rail.sample(self.player.s)
        engage_t = min(1.0, self.moon_boss_age / 2.2)
        sway_u = math.sin(self.moon_boss_age * MOON_BOSS_SWAY_SPEED) * MOON_BOSS_SWAY_AMP * engage_t
        return RailFrame(
            s=base_frame.s,
            position=Vec3(
                base_frame.position.x + sway_u,
                base_frame.position.y + 5.4 * engage_t,
                base_frame.position.z,
            ),
            forward=base_frame.forward,
            right=base_frame.right,
            up=base_frame.up,
            u_half=base_frame.u_half + 3.0 * engage_t,
            v_half=base_frame.v_half + 4.1 * engage_t,
            section_name="STAGE 3 CLEARED" if self.moon_cleared else "BOSS: LASER TOWER",
        )

    def _advance_on_rail(self, dt: float) -> RailFrame:
        """Fly on, and start over at the end of the course or of the corridor of a boss."""
        next_s = self.player.s + self.player.speed * dt
        end_s = max(self._start_s + 10.0, self.rail.total_length - END_MARGIN_S)
        if self.stage == "planet" and next_s >= end_s:
            self.player.s = end_s
            self.planet_cleared = True  # Inside the underground base
        elif next_s >= end_s:
            in_space_boss = self.stage == "space" and (
                (self.active_boss is not None and self.active_boss.alive) or self.space_cleared
            )
            in_asteroid_boss = self.stage == "asteroid" and (
                (self.active_boss is not None and self.active_boss.alive) or self.asteroid_cleared
            )
            if in_space_boss:
                self._loop_boss_corridor(self.rail.total_length * SPACE_BOSS_LOOP_FRAC)
            elif in_asteroid_boss:
                self._loop_boss_corridor(min(self.rail.total_length - 120.0, ASTEROID_BOSS_LOOP_S))
            else:
                self._start_next_lap()
        else:
            self.player.s = next_s
        return self.rail.sample(self.player.s)

    def _loop_boss_corridor(self, loop_s: float) -> None:
        """Go back to loop_s inside the straight boss corridor, seamlessly and without resetting the boss."""
        old_frame = self.rail.sample(self.player.s)
        self.player.s = loop_s
        new_frame = self.rail.sample(loop_s)
        shift = new_frame.position - old_frame.position
        for proj in self.projectiles:
            proj.position = proj.position + shift
        for missile in self.missiles:
            missile.position = missile.position + shift
            missile.prev_position = missile.prev_position + shift
        for beam in self.lasers:
            beam.start = beam.start + shift
            beam.end = beam.end + shift
        for burst in self.bursts:
            burst.position = burst.position + shift
        for wreck in self.wrecks:
            wreck.position = wreck.position + shift
        for beacon in self.beacons:
            if beacon.is_launched and beacon.alive:
                beacon.position = beacon.position + shift
        for rock in self.boss_rocks:
            if rock.alive:
                rock.position = rock.position + shift
        for enemy in self.enemies:
            if enemy.alive and enemy.active:
                enemy.position = enemy.position + shift
        if self.active_boss is not None:
            self.active_boss.position = self.active_boss.position + shift
            self.active_boss.asteroid_pos = self.active_boss.asteroid_pos + shift
            for pod in self.active_boss.pods:
                pod.position = pod.position + shift

    def _start_next_lap(self) -> None:
        """Start the course over with everything back in its place."""
        self.player.lap += 1
        self.player.s = self._start_s
        self.projectiles.clear()
        self.lasers.clear()
        self.missiles.clear()
        self.locked_targets.clear()
        self.boss_rocks.clear()
        self.tower_strikes.clear()
        self._triggered_ridge_ids.clear()
        self._respawn_stage_entities()

    def _steer_player(self, dt: float, inp: InputState, frame: RailFrame) -> None:
        """Move the player strictly in the (u, v) plane, within the corridor and outside the ships."""
        steer_u = inp.move_x * PLAYER_STRAFE_SPEED
        steer_v = inp.move_y * PLAYER_STRAFE_SPEED
        if self.turbulence > 0.0:
            # Friction-heated air dulls the controls and pushes the craft around
            steer_scale = 1.0 - ENTRY_STEER_LOSS * self.turbulence
            answer = min(1.0, dt / max(dt, ENTRY_STEER_LAG * self.turbulence))
            self._steer_u += (steer_u * steer_scale - self._steer_u) * answer
            self._steer_v += (steer_v * steer_scale - self._steer_v) * answer
            buffet_u, buffet_v = entry_buffet_velocity(self.elapsed, self.turbulence)
            steer_u = self._steer_u + buffet_u
            steer_v = self._steer_v + buffet_v
        self.player.offset_u += steer_u * dt
        self.player.offset_v += steer_v * dt

        if self.stage in ("space", "asteroid", "fleet"):
            max_offset = min(PLAYER_MAX_PLANAR_OFFSET, frame.u_half - PLAYER_RADIUS)
            off_len = math.hypot(self.player.offset_u, self.player.offset_v)
            if off_len > max_offset and off_len > 1e-6:  # noqa: PLR2004
                scale = max_offset / off_len
                self.player.offset_u *= scale
                self.player.offset_v *= scale

        max_u = max(1.0, frame.u_half - PLAYER_RADIUS)
        max_v = max(1.0, frame.v_half - PLAYER_RADIUS)
        self.player.u = max(-max_u, min(max_u, self.player.base_u + self.player.offset_u))
        self.player.v = max(-max_v, min(max_v, self.player.base_v + self.player.offset_v))
        if self.stage == "fleet":
            # Keep player safely outside whichever intact rotating cylindrical drum overlaps player.s
            for cyl in self.station_cylinders:
                if cyl.is_splittable or not (cyl.s_start - 2.0 <= self.player.s <= cyl.s_end + 2.0):
                    continue
                du_c = self.player.u - cyl.center_u
                dv_c = self.player.v - cyl.center_v
                dist_c = math.hypot(du_c, dv_c)
                min_r = cyl.radius + PLAYER_RADIUS + STATION_HULL_CLEARANCE
                if dist_c < min_r and dist_c > 1e-6:  # noqa: PLR2004
                    self.player.u = cyl.center_u + (du_c / dist_c) * min_r
                    self.player.v = cyl.center_v + (dv_c / dist_c) * min_r
        self.player.offset_u = self.player.u - self.player.base_u
        self.player.offset_v = self.player.v - self.player.base_v

    def _update_aim(self, dt: float, inp: InputState) -> None:
        """Turn the aim to the stick, or let it lead the movement of the craft."""
        has_manual_aim = _is_aiming(inp)
        if has_manual_aim:
            target_aim_u = inp.aim_x * AIM_STICK_DEFLECT_X
            target_aim_v = inp.aim_y * AIM_STICK_DEFLECT_Y
        else:
            target_aim_u = inp.move_x * AIM_MOVE_LEAD_X
            target_aim_v = inp.move_y * AIM_MOVE_LEAD_Y
            if self.player.aim_return_remaining > 0.0:
                self.player.aim_return_remaining = max(0.0, self.player.aim_return_remaining - dt)
                # Ease out of the last visible aim so the thumb can reach the fire button.
                t = self.player.aim_return_remaining / AIM_RETURN_TIME
                weight = t * t * (3.0 - 2.0 * t)
                target_aim_u += (self.player.released_aim_u - target_aim_u) * weight
                target_aim_v += (self.player.released_aim_v - target_aim_v) * weight

        if self.turbulence > 0.0:
            shake = ENTRY_AIM_SHAKE * self.turbulence
            target_aim_u += shake * math.sin(self.elapsed * 7.3) * math.sin(self.elapsed * 2.1 + 0.5)
            target_aim_v += shake * math.sin(self.elapsed * 6.1 + 1.3) * math.sin(self.elapsed * 1.7)

        aim_blend = min(1.0, dt * 12.0)
        self.player.aim_u += (target_aim_u - self.player.aim_u) * aim_blend
        self.player.aim_v += (target_aim_v - self.player.aim_v) * aim_blend

        if has_manual_aim:
            self.player.aim_return_remaining = AIM_RETURN_TIME if inp.stick_aim else 0.0
            self.player.released_aim_u = self.player.aim_u
            self.player.released_aim_v = self.player.aim_v

    def _update_attitude(self, dt: float, inp: InputState) -> None:
        """Bank and pitch the craft with its movement, and shake it after a blow."""
        target_bank = -(inp.move_x * 0.35 + self.player.aim_u * 0.22)
        target_pitch = -inp.move_y * 0.14 + self.player.aim_v * 0.20
        if self.stage == "asteroid" and self.asteroid_cleared and self.asteroid_evade_turn > 1e-4:  # noqa: PLR2004
            target_bank = -self.asteroid_evade_sign * 0.62 * self.asteroid_evade_turn
            target_pitch = 0.22 * self.asteroid_evade_turn
        if self.turbulence > 0.0:
            target_bank += self.turbulence * (
                0.22 * math.sin(self.elapsed * 3.3) + 0.16 * math.sin(self.elapsed * 17.0)
            )
            target_pitch += self.turbulence * 0.10 * math.sin(self.elapsed * 19.0 + 0.8)
        att_blend = min(1.0, dt * 10.0)
        self.player.bank_angle += (target_bank - self.player.bank_angle) * att_blend
        self.player.pitch_angle += (target_pitch - self.player.pitch_angle) * att_blend
        if self.player.jolt_amp > 1e-3:  # noqa: PLR2004
            self.player.jolt_phase += dt
            self.player.jolt_amp *= math.exp(-dt * 6.5)
            shake_bank = math.sin(self.player.jolt_phase * 28.0) * 0.36 * self.player.jolt_amp * self.player.jolt_sign
            shake_pitch = math.cos(self.player.jolt_phase * 22.0) * 0.22 * self.player.jolt_amp
            self.player.bank_angle += shake_bank * min(1.0, dt * 18.0)
            self.player.pitch_angle += shake_pitch * min(1.0, dt * 18.0)
        else:
            self.player.jolt_amp = 0.0

    def _update_player_weapons(self, dt: float, inp: InputState) -> None:
        """Lock on to targets, and fire the laser or the missiles."""
        was_firing, previous_buttons = self._prev_fire
        released = (was_firing and not inp.fire) or bool(previous_buttons - inp.fire_buttons)
        self._prev_fire = (inp.fire, inp.fire_buttons)
        aiming_stick = _is_aiming(inp) and inp.stick_aim
        acquiring = inp.fire or aiming_stick
        # Keep valid locks during the thumb transfer, without scanning for new targets on return.
        retaining = not released and self.player.aim_return_remaining > 0.0 and bool(self.locked_targets)
        if acquiring or retaining or released:
            self._update_lockon_targets(dt, acquire=acquiring and not released)
        self._update_supply_carrier(dt)

        sight_origin = self.player.world_pos + self.player.aim_dir * 1.4
        sight_target = self._find_laser_sight_target(sight_origin, self.player.aim_dir)
        self.laser_sight_locked = sight_target is not None

        fired_missile = False
        if released and self.player.missile_cooldown <= 0.0 and self.player.missiles_ready > 0 and self.locked_targets:
            self._fire_missile_salvo()
            self.player.missile_cooldown = MISSILE_COOLDOWN
            fired_missile = True
        if not acquiring and not retaining:
            self.locked_targets.clear()

        if inp.fire and not fired_missile and self.player.fire_cooldown <= 0.0 and sight_target is not None:
            self._fire_instant_laser()
            self.player.fire_cooldown = PLAYER_FIRE_INTERVAL

    def _update_moon_boss_surround_formation(self, frame: RailFrame, dt: float) -> None:
        """Spread the 5 wingmen away from the player to encircle the lunar tower from 6 directions."""
        self.ring_radius = 0.0
        self.player.base_u = 0.0
        self.player.base_v = 0.0

        tower = self.moon_tower_base
        aim_center = tower + Vec3(0.0, 18.0, 0.0)
        move_blend = min(1.0, dt * 1.75) if dt > 0.0 else 1.0
        bank_blend = min(1.0, dt * 5.0) if dt > 0.0 else 1.0
        blade = self.moon_blade_laser
        rotary_beam = blade is not None and blade.is_rotary

        for wm in self.wingmen:
            sway_ang = math.sin(self.elapsed * 0.45 + wm.slot_index * 1.1) * 0.08
            angle = wm.angle_rad + sway_ang
            abs_deg = abs(math.degrees(wm.angle_rad))
            if abs_deg >= 170.0:  # noqa: PLR2004
                base_y = 38.0
            elif abs_deg >= 100.0:  # noqa: PLR2004
                base_y = 22.5
            else:
                base_y = 15.5
            bob_y = math.sin(self.elapsed * 1.35 + wm.slot_index * 1.3) * 1.6

            # Wingmen dip/climb and bank sharply whenever the boss's 360-deg searchlight sweeps past them
            dodge_y = 0.0
            dodge_bank = 0.0
            if rotary_beam and blade is not None:
                ang_diff = math.atan2(math.sin(angle - blade.sweep_angle), math.cos(angle - blade.sweep_angle))
                if abs(ang_diff) < 0.48:  # noqa: PLR2004
                    evade = (1.0 - abs(ang_diff) / 0.48) ** 1.4
                    dodge_sign = 1.0 if wm.slot_index % 2 == 0 else -1.0
                    dodge_y = dodge_sign * 5.8 * evade
                    dodge_bank = dodge_sign * 0.68 * evade

            target_pos = Vec3(
                tower.x + math.sin(angle) * MOON_BOSS_SURROUND_RADIUS,
                max(6.5, base_y + bob_y + dodge_y),
                tower.z + math.cos(angle) * MOON_BOSS_SURROUND_RADIUS,
            )
            if dt > 0.0:
                wm.position = wm.position + (target_pos - wm.position) * move_blend
            else:
                wm.position = target_pos
            rel_f = wm.position - frame.position
            wm.u = rel_f.dot(frame.right)
            wm.v = rel_f.dot(frame.up)
            wm.base_u = wm.u
            wm.base_v = wm.v
            wm.offset_u = 0.0
            wm.offset_v = 0.0
            to_boss = aim_center - wm.position
            wm.outward_dir = to_boss.normalize() if to_boss.length() > 1e-4 else frame.up  # noqa: PLR2004
            target_bank = math.sin(self.elapsed * 0.9 + wm.slot_index) * 0.18 + dodge_bank
            wm.bank_angle += (target_bank - wm.bank_angle) * bank_blend

    def _update_formation(self, frame: RailFrame, dt: float) -> None:
        """Update stage-specific formation: fixed 2x circle in space, gentle V-chevron, or 6-way boss surround."""
        if self.stage == "moon" and self.moon_boss_engaged:
            self._update_moon_boss_surround_formation(frame, dt)
            return
        if self.stage in ("planet", "moon", "stronghold"):
            previous = [wm.position for wm in self.wingmen]
            self._update_planet_v_formation(frame, dt)
            if self.stage != "moon" and dt > 0.0:
                self._update_boss_surround(frame, dt, previous)
                self._update_wingman_hiding(dt, previous)
            return

        self.ring_radius = SPACE_RING_RADIUS
        evade_turn = self.asteroid_evade_turn if (self.stage == "asteroid" and self.asteroid_cleared) else 0.0
        self.ring_center_u = self.asteroid_evade_sign * 5.2 * evade_turn
        self.ring_center_v = -self.ring_radius + 3.0 * evade_turn
        self.player.base_u = self.ring_center_u
        self.player.base_v = 3.0 * evade_turn

        for wm in self.wingmen:
            cos_a = math.cos(wm.angle_rad)
            sin_a = math.sin(wm.angle_rad)
            wm.base_u = self.ring_center_u + cos_a * self.ring_radius
            wm.base_v = self.ring_center_v + sin_a * self.ring_radius

            # Organic 2D planar patrol weave around each wingman's base point (strictly in the circle plane)
            phase = wm.slot_index * 1.35
            radial_drift = math.sin(self.elapsed * 1.45 + phase) * 1.55
            tangent_drift = math.cos(self.elapsed * 1.10 + phase * 1.4) * 1.85
            target_ou = cos_a * radial_drift - sin_a * tangent_drift
            target_ov = sin_a * radial_drift + cos_a * tangent_drift

            # Slight planar evasion away from nearby enemy projectiles and leaping crabs in the same (u, v) plane
            for proj in self.projectiles:
                if proj.friendly:
                    continue
                rel = proj.position - wm.position
                if abs(rel.dot(frame.forward)) < 16.0:  # noqa: PLR2004
                    du = rel.dot(frame.right)
                    dv = rel.dot(frame.up)
                    d = math.hypot(du, dv)
                    if 1e-3 < d < 6.0:  # noqa: PLR2004
                        evade = (6.0 - d) * 0.45
                        target_ou -= (du / d) * evade
                        target_ov -= (dv / d) * evade

            for enemy in self.enemies:
                if not enemy.alive or not enemy.active or enemy.kind != "crab" or enemy.crab_state != "leaping":
                    continue
                rel = enemy.position - wm.position
                if -4.0 < rel.dot(frame.forward) < 22.0:  # noqa: PLR2004
                    du = rel.dot(frame.right)
                    dv = rel.dot(frame.up)
                    d = math.hypot(du, dv)
                    if 1e-3 < d < 7.5:  # noqa: PLR2004
                        evade = (7.5 - d) * 0.55
                        target_ou -= (du / d) * evade
                        target_ov -= (dv / d) * evade

            if self.repair_pillars:
                shift_u, shift_v = self._repair_pillar_evasion(wm)
                target_ou += shift_u
                target_ov += shift_v

            off_mag = math.hypot(target_ou, target_ov)
            if off_mag > WINGMAN_MAX_PLANAR_OFFSET:
                s_clamp = WINGMAN_MAX_PLANAR_OFFSET / off_mag
                target_ou *= s_clamp
                target_ov *= s_clamp

            prev_ou = wm.offset_u
            w_blend = min(1.0, dt * 4.5) if dt > 0.0 else 1.0
            wm.offset_u += (target_ou - wm.offset_u) * w_blend
            wm.offset_v += (target_ov - wm.offset_v) * w_blend

            if evade_turn > 1e-4:  # noqa: PLR2004
                target_wm_bank = -self.asteroid_evade_sign * 0.62 * evade_turn
                wm.bank_angle += (target_wm_bank - wm.bank_angle) * min(1.0, dt * 8.0)
            elif dt > 1e-4:  # noqa: PLR2004
                lateral_vel = (wm.offset_u - prev_ou) / dt
                target_wm_bank = max(-0.45, min(0.45, -lateral_vel * 0.08))
                wm.bank_angle += (target_wm_bank - wm.bank_angle) * min(1.0, dt * 8.0)

            wm.u = wm.base_u + wm.offset_u
            wm.v = wm.base_v + wm.offset_v
            wm.position = frame.to_world(wm.u, wm.v)

            du_c = wm.u - self.ring_center_u
            dv_c = wm.v - self.ring_center_v
            c_dist = math.hypot(du_c, dv_c)
            if c_dist > 1e-3:  # noqa: PLR2004
                wm.outward_dir = (frame.right * (du_c / c_dist) + frame.up * (dv_c / c_dist)).normalize()
            else:
                wm.outward_dir = (frame.right * cos_a + frame.up * sin_a).normalize()

    def _is_boss_surroundable(self) -> bool:
        boss = self.active_boss
        if boss is None or not boss.alive:
            return False
        if self.stage == "planet":
            return self.siege_engaged
        return self.stronghold_phase == "orbit" and not self.stronghold_layers[self.stronghold_layer_idx].is_chase

    def _update_boss_surround(self, frame: RailFrame, dt: float, previous: list[Vec3]) -> None:
        """Fan the wingmen out of the V to encircle the boss with the player from 6 directions, and back again.

        The surround travels with the boss. Expects the V-formation positions of this step in the wingmen.
        """
        self._surround_timer = self._surround_timer + dt if self._is_boss_surroundable() else 0.0
        surrounding = self._surround_timer > BOSS_SURROUND_DELAY
        changed = surrounding != self.boss_surrounded
        self.boss_surrounded = surrounding
        if surrounding and self.active_boss is not None:
            self.surround_center = self.active_boss.position
        for wm, old_position in zip(self.wingmen, previous, strict=True):
            target = self._boss_surround_position(wm, frame) if surrounding else wm.position
            if changed:
                wm.move_offset = old_position - target
                wm.move_age = 0.0
            wm.move_age = min(BOSS_SURROUND_MOVE_TIME, wm.move_age + dt)
            t = wm.move_age / BOSS_SURROUND_MOVE_TIME
            left = 1.0 - t * t * (3.0 - 2.0 * t)
            wm.surround_weight = 1.0 - left if surrounding else min(wm.surround_weight, left)
            position = target + wm.move_offset * left
            if self.stage == "stronghold":
                position = self._steer_around_cover(wm, position, dt, surrounding=surrounding)
            wm.position = position

    def _boss_surround_position(self, wm: Wingman, frame: RailFrame) -> Vec3:
        center = self.surround_center
        radius, heights = BOSS_SURROUND_PLANET if self.stage == "planet" else BOSS_SURROUND_STRONGHOLD
        abs_deg = abs(math.degrees(wm.angle_rad))
        height = heights[2 if abs_deg >= 170.0 else 1 if abs_deg >= 100.0 else 0]  # noqa: PLR2004
        height += math.sin(self.elapsed * 1.35 + wm.slot_index * 1.3) * 1.2
        # Angles are measured from the side of the player's flight path
        to_path = frame.position - center
        toward = Vec3(to_path.x, 0.0, to_path.z).normalize()
        side = Vec3(toward.z, 0.0, -toward.x)
        angle = wm.angle_rad + math.sin(self.elapsed * 0.45 + wm.slot_index * 1.1) * 0.06
        return center + toward * (math.cos(angle) * radius) + side * (math.sin(angle) * radius) + Vec3(0.0, height, 0.0)

    def _steer_around_cover(self, wm: Wingman, position: Vec3, dt: float, *, surrounding: bool) -> Vec3:
        """Shift a wingman sideways past the pillars of the room, and keep it inside the walls."""
        layer = self.stronghold_layers[self.stronghold_layer_idx]
        dist = math.hypot(position.x, position.z)
        if dist < 1.0:
            return position
        wanted = 0.0
        if surrounding:
            u = min(dist, layer.dome_radius - 6.0) - layer.orbit_radius
            angle = math.atan2(position.z, position.x)
            wanted = find_clear_offset(self.cover_pillars, angle, layer.orbit_radius, u, 2.2, 12.0)
            wanted += layer.orbit_radius - dist
        wm.cover_shift += (wanted - wm.cover_shift) * min(1.0, dt * 5.0)
        return position + Vec3(position.x, 0.0, position.z) * (wm.cover_shift / dist)

    def _hiding_place(self, pillar: CoverPillar, slot: tuple[float, float], height: float) -> Vec3:
        """Return a place in the shadow that a pillar casts as seen from the boss."""
        boss = self.active_boss
        source = boss.position if boss is not None else Vec3(0.0, 0.0, 0.0)
        away = Vec3(pillar.base.x - source.x, 0.0, pillar.base.z - source.z).normalize()
        across = Vec3(away.z, 0.0, -away.x)
        back, side = slot
        spot = pillar.base + away * (pillar.outer_radius + back) + across * side
        return Vec3(spot.x, height, spot.z)

    def _assign_hiding_places(self, seekers: list[Wingman]) -> None:
        """Send wingmen to the nearest free places behind pillars, as far as there are any within their reach."""
        boss = self.active_boss
        if boss is None:
            return
        p = self.player
        by_id = {c.pillar_id: c for c in self.cover_pillars}
        taken = [
            self._hiding_place(by_id[wm.hide_pillar_id], wm.hide_slot, wm.position.y)
            for wm in self.wingmen
            if wm not in seekers and wm.hide_pillar_id in by_id
        ]
        for wm in seekers:
            wm.hide_pillar_id = 0
            best_dist = WINGMAN_HIDE_REACH
            best_spot: Vec3 | None = None
            for pillar in self.cover_pillars:
                if pillar.rise < 1.0 or pillar.retracting:
                    continue
                if (pillar.base - wm.position).length() > WINGMAN_HIDE_REACH + STRONGHOLD_WALL_HEIGHT:
                    continue
                for slot in WINGMAN_HIDE_SLOTS:
                    spot = self._hiding_place(pillar, slot, wm.position.y)
                    dist = (spot - wm.position).length()
                    # The player needs the shadow too, and still glides a little while braking
                    row_gap = (spot - p.world_pos).dot(p.forward) - p.speed / 6.0
                    if (
                        dist >= best_dist
                        or abs(row_gap) < WINGMAN_HIDE_GAP
                        or any((spot - other).length() < WINGMAN_HIDE_GAP for other in taken)
                        or point_hits_cover(spot, 1.5, self.cover_pillars) is not None
                        or cover_between(wm.position, spot, self.cover_pillars) is not None
                        or cover_between(boss.position, spot, self.cover_pillars) is None
                    ):
                        continue
                    best_dist, best_spot = dist, spot
                    wm.hide_pillar_id, wm.hide_slot = pillar.pillar_id, slot
            if best_spot is not None:
                taken.append(best_spot)

    def _update_wingman_hiding(self, dt: float, previous: list[Vec3]) -> None:
        """Move the wingmen behind pillars while the boss sweeps the room, and back into formation afterwards.

        Expects their formation positions of this step.
        """
        if self.stage != "stronghold":
            return
        sweep = self.room_sweep
        if sweep is not None and not sweep.wingmen_sent:
            sweep.wingmen_sent = True
            self._assign_hiding_places(self.wingmen)
        elif sweep is not None:
            # Look for another shield as soon as the current one starts to sink
            sinking = {c.pillar_id for c in self.cover_pillars if c.retracting}
            seekers = [wm for wm in self.wingmen if wm.hide_pillar_id in sinking]
            if seekers:
                self._assign_hiding_places(seekers)
        for wm, old_position in zip(self.wingmen, previous, strict=True):
            pillar = None
            if sweep is not None and wm.hide_pillar_id:
                pillar = next((c for c in self.cover_pillars if c.pillar_id == wm.hide_pillar_id), None)
            formation = wm.position
            if pillar is not None:
                wm.is_hiding = True
                wm.hide_offset = self._hiding_place(pillar, wm.hide_slot, formation.y) - formation
                wm.hide_weight = min(1.0, wm.hide_weight + dt / WINGMAN_HIDE_TIME)
            else:
                wm.hide_weight = max(0.0, wm.hide_weight - dt / WINGMAN_REJOIN_TIME)
            if not wm.is_hiding:
                continue
            t = wm.hide_weight * wm.hide_weight * (3.0 - 2.0 * wm.hide_weight)
            goal = self._pass_beside_cover(formation + wm.hide_offset * t, old_position, pillar)
            step = goal - old_position
            longest = (self.player.speed + WINGMAN_HIDE_SPEED) * dt
            if step.length() > longest:
                step = step.normalize() * longest
            wm.position = old_position + step
            if wm.hide_weight <= 0.0 and (wm.position - formation).length() < 0.3:  # noqa: PLR2004
                wm.is_hiding = False

    def _pass_beside_cover(self, position: Vec3, old_position: Vec3, shelter: CoverPillar | None) -> Vec3:
        """Lead a craft around the pillars other than its shelter, on the side where it already is."""
        orbit_r = self.stronghold_layers[self.stronghold_layer_idx].orbit_radius
        dist = math.hypot(position.x, position.z)
        if dist < 1.0:
            return position
        angle = math.atan2(position.z, position.x)
        u = dist - orbit_r
        old_u = math.hypot(old_position.x, old_position.z) - orbit_r
        for pillar in self.cover_pillars:
            if pillar is shelter:
                continue
            reach = pillar.outer_radius + 1.8
            # Full distance beside the pillar, easing in and out before and behind it
            beyond = (abs(arc_ahead(angle, pillar, dist)) - reach) / (reach * 1.2)
            if beyond >= 1.0:
                continue
            ease = 1.0 - max(0.0, beyond)
            clearance = reach * ease * ease * (3.0 - 2.0 * ease)
            side = 1.0 if old_u >= pillar.u else -1.0
            if (u - pillar.u) * side < clearance and abs(old_u - pillar.u) < reach * 2.0:
                u = pillar.u + side * clearance
        return Vec3(position.x * (orbit_r + u) / dist, position.y, position.z * (orbit_r + u) / dist)

    def _update_planet_v_formation(self, frame: RailFrame, dt: float) -> None:
        """Keep the wingmen in a gentle Blue-Impulse-style V (chevron) trailing behind the leading player."""
        self.ring_radius = 0.0
        self.player.base_u = 0.0
        self.player.base_v = 0.0

        # Gently tuck wingspan in narrow choke passages (e.g., orbital station pillar gates)
        spread = min(1.0, frame.u_half / 10.2)
        chasing = (
            self.stage == "stronghold"
            and self.stronghold_phase != "descent"
            and self.stronghold_layers[self.stronghold_layer_idx].is_chase
        )
        form_step = dt / STRONGHOLD_CHASE_FORM_TIME
        self._chase_weight = max(0.0, min(1.0, self._chase_weight + (form_step if chasing else -form_step)))
        chase = self._chase_weight * self._chase_weight * (3.0 - 2.0 * self._chase_weight)

        for wm in self.wingmen:
            if self.stage == "stronghold":
                ds_arc = wm.v_offset_s * (1.0 + (STRONGHOLD_CHASE_V_SCALE - 1.0) * chase)
                cur_r = max(12.0, self.stronghold_radius)
                wm_angle = self.stronghold_angle - (ds_arc * math.cos(self.stronghold_pitch)) / cur_r
                wm_y = self.stronghold_y + ds_arc * math.sin(self.stronghold_pitch)
                wm_frame = sample_stronghold_frame(wm_angle, wm_y, self.stronghold_pitch, radius=self.stronghold_radius)
            else:
                wm_s = max(0.0, self.player.s + wm.v_offset_s)
                wm_frame = self.rail.sample(wm_s)
            wm.base_u = self.player.u * 0.90 + wm.v_offset_u * spread
            wm.base_v = self.player.v * 0.90 + wm.v_offset_v
            if self.stage == "stronghold":
                # The basement leaves no room for the wide V: fly close behind the leader, each on its own course
                wm.base_u = self.player.u * 0.35 + max(-7.2, min(7.2, wm.v_offset_u * 0.24))
                wm.base_v = self.player.v * 0.60 + (1.4 if wm.slot_index % 2 == 0 else -0.6)
                # While chasing a boss through a wide room, spread out into a full V
                low, high = STRONGHOLD_CHASE_U_LIMITS
                chase_u = max(low, min(high, self.player.u * 0.90 + wm.v_offset_u * STRONGHOLD_CHASE_V_SCALE))
                chase_v = self.player.v * 0.90 + wm.v_offset_v
                wm.base_u += (chase_u - wm.base_u) * chase
                wm.base_v += (chase_v - wm.base_v) * chase

            # Subtle aerobatic hover micro-drift around each V-formation slot
            phase = wm.slot_index * 1.5
            target_ou = math.sin(self.elapsed * 1.5 + phase) * 0.55
            target_ov = math.cos(self.elapsed * 1.2 + phase) * 0.40

            if self.turbulence > 0.0:
                shake_t = self.elapsed + wm.slot_index * 2.7
                buffet_u, buffet_v = entry_buffet_velocity(shake_t, self.turbulence)
                target_ou += buffet_u * 0.35
                target_ov += buffet_v * 0.35
            if self.stage == "stronghold":
                # Pillar offsets are relative to the track, which a dive only joins at its end
                orbit_u = (
                    wm.base_u + self.stronghold_radius - self.stronghold_layers[self.stronghold_layer_idx].orbit_radius
                )
                target_ou += (
                    find_clear_offset(self.cover_pillars, wm_angle, self.stronghold_radius, orbit_u, 2.2, 13.0)
                    - orbit_u
                )

            # Wingmen dodge aside when the lunar tower's sweeping laser blade slices near them
            blade = self.moon_blade_laser
            if blade is not None:
                blade_v = blade.y - frame.position.y
                du_b = wm.base_u - blade.u
                dv_b = wm.base_v - blade_v
                dist_b = math.hypot(du_b, dv_b)
                evade_range = 8.5
                if 1e-3 < dist_b < evade_range:  # noqa: PLR2004
                    evade = (evade_range - dist_b) * 0.55
                    target_ou += (du_b / dist_b) * evade
                    target_ov += (dv_b / dist_b) * evade

            prev_ou = wm.offset_u
            w_blend = min(1.0, dt * 5.0) if dt > 0.0 else 1.0
            wm.offset_u += (target_ou - wm.offset_u) * w_blend
            wm.offset_v += (target_ov - wm.offset_v) * w_blend
            if blade is not None and dt > 1e-4:  # noqa: PLR2004
                lat_vel = (wm.offset_u - prev_ou) / dt
                wm.bank_angle += (max(-0.55, min(0.55, -lat_vel * 0.07)) - wm.bank_angle) * min(1.0, dt * 8.0)

            target_u = wm.base_u + wm.offset_u
            target_v = wm.base_v + wm.offset_v
            follow = min(1.0, dt * 5.2) if dt > 0.0 else 1.0
            wm.u += (target_u - wm.u) * follow
            wm.v += (target_v - wm.v) * follow
            wm.position = wm_frame.to_world(wm.u, wm.v)
            wm.outward_dir = wm_frame.up

            # Bank gracefully in unison with the flight leader
            bank_blend = min(1.0, dt * 6.0) if dt > 0.0 else 1.0
            wm.bank_angle += (self.player.bank_angle * 0.85 - wm.bank_angle) * bank_blend

    def _update_meteor_dodge_slip(self, dt: float, inp: InputState) -> None:
        """Subtle longitudinal dodge assist: steering away from a nearby meteor's center slips
        the craft slightly forward or back along the rail so huge meteors remain fairly dodgeable."""
        target_slip = 0.0
        input_mag = math.hypot(inp.move_x, inp.move_y)
        if self.meteors and input_mag > 0.15:  # noqa: PLR2004
            in_u = inp.move_x / input_mag
            in_v = inp.move_y / input_mag
            for meteor in self.meteors:
                if not meteor.active or meteor.passed:
                    continue
                ds = meteor.s - self.player.s
                if abs(ds) > meteor.radius + 18.0:
                    continue
                du = self.player.u - meteor.u
                dv = self.player.v - meteor.v
                planar_dist = math.hypot(du, dv)
                if planar_dist > meteor.radius + 9.0:
                    continue
                # Check if player is steering away from the meteor's center
                away_dot = (du / planar_dist) * in_u + (dv / planar_dist) * in_v if planar_dist > 1e-3 else 1.0  # noqa: PLR2004
                if away_dot > 0.15:  # noqa: PLR2004
                    # Slip gently behind if meteor is ahead, or slightly forward if meteor is behind
                    slip_dir = -1.0 if ds >= 0.0 else 1.0
                    urgency = max(0.25, 1.0 - abs(ds) / (meteor.radius + 18.0))
                    candidate = slip_dir * METEOR_DODGE_SLIP_MAX * away_dot * urgency
                    if abs(candidate) > abs(target_slip):
                        target_slip = candidate

        slip_rate = 7.5 if abs(target_slip) > abs(self.player.dodge_s_offset) else 3.2
        self.player.dodge_s_offset += (target_slip - self.player.dodge_s_offset) * min(1.0, dt * slip_rate)

    def _update_player_frame(self, frame: RailFrame) -> None:
        effective_s = self.rail.normalize_s(self.player.s + self.player.dodge_s_offset)
        p_frame = self.rail.sample(effective_s) if abs(self.player.dodge_s_offset) > 1e-3 else frame  # noqa: PLR2004
        self.player.world_pos = p_frame.to_world(self.player.u, self.player.v)
        self.player.forward = p_frame.forward
        self.player.right = p_frame.right
        self.player.up = p_frame.up

        if self.stage in ("space", "asteroid", "fleet"):
            du = self.player.u - self.ring_center_u
            dv = self.player.v - self.ring_center_v
            dist = math.hypot(du, dv)
            if dist > 0.45:  # noqa: PLR2004
                raw_out = frame.right * (du / dist) + frame.up * (dv / dist)
                weight = min(1.0, (dist - 0.45) / 1.4)
                self.player.outward_dir = (frame.up * (1.0 - weight) + raw_out * weight).normalize()
            else:
                self.player.outward_dir = frame.up
        else:
            self.player.outward_dir = frame.up

        jolt_aim_u = (
            math.sin(self.player.jolt_phase * 26.0) * 0.26 * self.player.jolt_amp * self.player.jolt_sign
            if self.player.jolt_amp > 1e-3  # noqa: PLR2004
            else 0.0
        )
        jolt_aim_v = (
            math.cos(self.player.jolt_phase * 21.0) * 0.22 * self.player.jolt_amp
            if self.player.jolt_amp > 1e-3  # noqa: PLR2004
            else 0.0
        )
        raw_aim = (
            p_frame.forward
            + p_frame.right * (self.player.aim_u + jolt_aim_u)
            + p_frame.up * (self.player.aim_v + jolt_aim_v)
        )
        self.player.aim_dir = raw_aim.normalize()
        jolt_bank = (
            math.sin(self.player.jolt_phase * 28.0) * 0.36 * self.player.jolt_amp * self.player.jolt_sign
            if self.player.jolt_amp > 1e-3  # noqa: PLR2004
            else 0.0
        )
        lock_r, lock_u, lock_f = compute_lockon_frame(
            self.player.aim_dir,
            p_frame.up,
            self.player.bank_angle + jolt_bank,
        )
        self.player.lock_right = lock_r
        self.player.lock_up = lock_u
        self.player.lock_forward = lock_f

        if self.planet is not None:
            self.player.shadow_hit = self.planet.raycast(
                self.player.world_pos,
                Vec3(0.0, -1.0, 0.0),
                obstacles=self.obstacles,
                max_distance=240.0,
            )
            ahead_hit = self.planet.raycast(
                self.player.world_pos,
                frame.forward,
                obstacles=self.obstacles,
                max_distance=110.0,
            )
            self.player.obstacle_ahead_hit = ahead_hit if (ahead_hit is not None and ahead_hit.is_obstacle) else None
        elif self.stage == "fleet":
            # Project drop-shadow marker radially onto the currently adjacent cylinder hull or split hull slab
            shadow_hit: RayHit | None = None
            for cyl in self.station_cylinders:
                if not (cyl.s_start <= self.player.s <= cyl.s_end):
                    continue
                if cyl.is_splittable:
                    best_dist = 26.0
                    for piece in self.station_split_pieces:
                        if piece.cylinder_id != cyl.cylinder_id:
                            continue
                        s_dist, qu, qv, nu, nv = _closest_point_to_split_piece(piece, self.player.u, self.player.v)
                        clamped_d = max(0.0, s_dist)
                        if clamped_d < best_dist:
                            best_dist = clamped_d
                            hit_pt = frame.to_world(qu, qv)
                            hit_n = (frame.right * nu + frame.up * nv).normalize()
                            shadow_hit = RayHit(point=hit_pt, normal=hit_n, distance=clamped_d, is_obstacle=True)
                    if shadow_hit is not None:
                        break
                    continue
                axis_pt = cyl.axis_origin + cyl.axis_dir * (self.player.s - cyl.s_start)
                to_axis = axis_pt - self.player.world_pos
                if to_axis.length() > 1e-4:  # noqa: PLR2004
                    shadow_hit = ray_cylinder_intersect(
                        self.player.world_pos,
                        to_axis.normalize(),
                        cyl.axis_origin,
                        cyl.axis_dir,
                        cyl.radius,
                        cyl.length,
                    )
                    if shadow_hit is not None:
                        break
            self.player.shadow_hit = shadow_hit
            self.player.obstacle_ahead_hit = None
        elif self.stage == "moon":
            # Cast downward onto unified lunar terrain (crater basins and raised crater-rim walls)
            p_pos = self.player.world_pos
            terrain_y = moon_terrain_height(p_pos.x, p_pos.z, self.crater_ridges)
            if p_pos.y > terrain_y + 0.01:
                terrain_n = moon_terrain_normal(p_pos.x, p_pos.z, self.crater_ridges)
                on_ridge = moon_ridges_elevation(p_pos.x, p_pos.z, self.crater_ridges) >= MOON_RIDGE_WALL_THRESHOLD
                self.player.shadow_hit = RayHit(
                    point=Vec3(p_pos.x, terrain_y, p_pos.z),
                    normal=terrain_n,
                    distance=p_pos.y - terrain_y,
                    is_obstacle=on_ridge,
                )
            else:
                self.player.shadow_hit = None

            # Cast ahead toward upcoming lunar terrain ridge so low-flying players see exact wall distance
            self.player.obstacle_ahead_hit = raycast_moon_terrain(
                p_pos,
                frame.forward,
                self.crater_ridges,
                max_distance=95.0,
            )
        elif self.stage == "stronghold" and self.stronghold_layers:
            layer = self.stronghold_layers[self.stronghold_layer_idx]
            height_above = self.player.world_pos.y - layer.floor_y
            if self.stronghold_phase != "descent" and layer.shape != "shaft" and height_above > 0.1:  # noqa: PLR2004
                self.player.shadow_hit = RayHit(
                    point=Vec3(self.player.world_pos.x, layer.floor_y, self.player.world_pos.z),
                    normal=Vec3(0.0, 1.0, 0.0),
                    distance=height_above,
                    is_obstacle=False,
                )
            else:
                self.player.shadow_hit = None
            self.player.obstacle_ahead_hit = None
        else:
            self.player.shadow_hit = None
            self.player.obstacle_ahead_hit = None

    def _raycast_blocker_distance(self, origin: Vec3, direction: Vec3, max_dist: float) -> float:
        """Return distance to the nearest solid obstacle, meteor, ridge, station hull, or planet."""
        nearest = max_dist
        for obs in self.obstacles:
            hit = (
                ray_sphere_intersect(origin, direction, obs.position, obs.radius)
                if obs.kind == "rock"
                else ray_aabb_intersect(origin, direction, obs.position, obs.half_extents)
            )
            if hit is not None and hit.distance < nearest:
                nearest = hit.distance
        if self.stage == "moon":
            moon_hit = raycast_moon_terrain(origin, direction, self.crater_ridges, max_distance=nearest)
            if moon_hit is not None and moon_hit.distance < nearest:
                nearest = moon_hit.distance
        else:
            for ridge in self.crater_ridges:
                r_hit = ray_aabb_intersect(origin, direction, ridge.aabb_center, ridge.half_extents)
                if r_hit is not None and r_hit.distance < nearest:
                    nearest = r_hit.distance
        for meteor in self.meteors:
            if not meteor.active or meteor.passed:
                continue
            hit = ray_sphere_intersect(origin, direction, meteor.position, meteor.radius * METEOR_SOLID_CORE_RATIO)
            if hit is not None and hit.distance < nearest:
                nearest = hit.distance
        for cyl in (*self.station_cylinders, *self.visible_fleet_formation()):
            if cyl.is_splittable:
                continue
            s_hit = ray_cylinder_intersect(
                origin,
                direction,
                cyl.axis_origin,
                cyl.axis_dir,
                cyl.radius * WARSHIP_CORE_RATIO,
                cyl.length,
            )
            if s_hit is not None and s_hit.distance < nearest:
                nearest = s_hit.distance
        for piece in self.station_split_pieces:
            p_hit = ray_annular_sector_prism_intersect(
                origin,
                direction,
                piece.axis_origin,
                piece.axis_dir,
                piece.right,
                piece.up,
                piece.angle,
                piece.inner_radius,
                piece.outer_radius * WARSHIP_CORE_RATIO,
                piece.half_arc,
                piece.length,
            )
            if p_hit is not None and p_hit.distance < nearest:
                nearest = p_hit.distance
        if self.cover_pillars:
            cover_hit = raycast_cover(origin, direction, self.cover_pillars, nearest)
            if cover_hit is not None:
                nearest = cover_hit[0]
        if self.planet is not None:
            p_hit = self.planet.raycast(origin, direction, max_distance=nearest)
            if p_hit is not None and p_hit.distance < nearest:
                nearest = p_hit.distance
        return nearest

    def is_turret_visible_to_player(self, turret: StationTurret) -> bool:
        """Return True when a hull or tower turret is in unobstructed line-of-sight of the player."""
        if self.stage == "stronghold":
            to_player = self.player.world_pos - turret.position
            ceiling_y = self.stronghold_layers[self.stronghold_layer_idx].ceiling_y
            host = self._gun_column_by_id(turret.host_pillar_id)
            return (
                self.player.world_pos.y < ceiling_y  # Not through the roof
                and (host is None or host.rise >= 1.0)
                and turret.emerge >= 1.0
                and turret.normal.dot(to_player) > 0.0
                and cover_between(turret.position, self.player.world_pos, self.cover_pillars) is None
            )
        if turret.cylinder_id == 0:
            return True
        cyl = self._station_cyl_by_id.get(turret.cylinder_id)
        if cyl is None:
            return False
        if turret.is_cut_turret and not cyl.split_triggered:
            return False
        to_player = self.player.world_pos - turret.position
        dist = to_player.length()
        if dist < 1e-4:  # noqa: PLR2004
            return True
        if turret.normal.dot(to_player * (1.0 / dist)) <= 0.02:  # noqa: PLR2004
            return False
        # Verify the solid cylinder or split hull slabs do not block the ray from player to turret
        ray_dir = (turret.position - self.player.world_pos) * (1.0 / dist)
        if cyl.is_splittable:
            for piece in self.station_split_pieces:
                if piece.cylinder_id != cyl.cylinder_id:
                    continue
                p_hit = ray_annular_sector_prism_intersect(
                    self.player.world_pos,
                    ray_dir,
                    piece.axis_origin,
                    piece.axis_dir,
                    piece.right,
                    piece.up,
                    piece.angle,
                    piece.inner_radius,
                    piece.outer_radius * WARSHIP_CORE_RATIO,
                    piece.half_arc,
                    piece.length,
                )
                if p_hit is not None and p_hit.distance < dist - 0.5:
                    return False
            return True
        hull_hit = ray_cylinder_intersect(
            self.player.world_pos,
            ray_dir,
            cyl.axis_origin,
            cyl.axis_dir,
            cyl.radius * WARSHIP_CORE_RATIO,
            cyl.length,
        )
        return hull_hit is None or hull_hit.distance >= dist - 0.5

    def _find_laser_sight_target(
        self,
        origin: Vec3,
        direction: Vec3,
    ) -> tuple[TargetKind, int, Vec3] | None:
        """Return the nearest unobstructed target inside the player's forward laser sight."""
        max_dist = self._raycast_blocker_distance(origin, direction, LASER_RANGE)
        best_dist = max_dist
        best_hit: tuple[TargetKind, int, Vec3] | None = None

        def check_candidate(
            kind: TargetKind,
            target_id: int,
            pos: Vec3,
            radius: float,
            *,
            limit_dist: float | None = None,
        ) -> None:
            nonlocal best_dist, best_hit
            rel = pos - origin
            depth = rel.dot(direction)
            cap = best_dist if limit_dist is None else min(best_dist, limit_dist)
            if depth <= 0.5 or depth >= cap:  # noqa: PLR2004
                return
            perp_sq = max(0.0, rel.dot(rel) - depth * depth)
            pad = min(LASER_SIGHT_MAX_PAD, max(LASER_SIGHT_PADDING, depth * LASER_SIGHT_CONE_TAN))
            sight_r = radius + pad
            if perp_sq <= sight_r * sight_r:
                best_dist = depth
                best_hit = (kind, target_id, pos)

        def check_grazing_candidate(kind: TargetKind, target_id: int, pos: Vec3, radius: float) -> None:
            """Accept a target already confirmed visible even if the hull right beneath it clips the sight line."""
            nonlocal best_dist, best_hit
            rel = pos - origin
            depth = rel.dot(direction)
            if 0.5 < depth < LASER_RANGE and (best_hit is None or depth < best_dist):  # noqa: PLR2004
                perp_sq = max(0.0, rel.dot(rel) - depth * depth)
                pad = min(LASER_SIGHT_MAX_PAD, max(LASER_SIGHT_PADDING, depth * LASER_SIGHT_CONE_TAN))
                sight_r = radius + pad
                if perp_sq <= sight_r * sight_r:
                    best_dist = depth
                    best_hit = (kind, target_id, pos)

        for enemy in self.enemies:
            if enemy.alive and enemy.active:
                check_candidate("enemy", enemy.enemy_id, enemy.position, enemy.radius)

        for beacon in self.beacons:
            if beacon.alive:
                check_candidate("beacon", beacon.beacon_id, beacon.position, beacon.radius)

        for turret in self.turrets:
            if turret.alive and self.is_turret_visible_to_player(turret):
                if turret.is_cut_turret:
                    check_grazing_candidate("turret", turret.turret_id, turret.position, turret.radius)
                else:
                    check_candidate("turret", turret.turret_id, turret.position, turret.radius)

        for rock in self.boss_rocks:
            if rock.alive:
                check_candidate("boss_rock", rock.rock_id, rock.position, rock.radius)

        for tank in self.moon_tanks:
            if tank.alive:
                check_candidate("moon_tank", tank.tank_id, tank.center, tank.radius)

        if self.active_boss is not None and self.active_boss.alive and not self.active_boss.is_approaching:
            boss = self.active_boss
            if self.is_boss_core_targetable(boss):
                check_boss = check_grazing_candidate if boss.kind == "hull_parasite" else check_candidate
                check_boss("boss", boss.boss_id, boss.position, boss.radius)
            for pod in boss.pods:
                if pod.alive and not boss.is_pod_shielded(pod):
                    check_candidate("boss_pod", pod.pod_id, pod.position, pod.radius)

        return best_hit

    def _fire_instant_laser(self) -> bool:
        """Fire an instant-hit laser line directly from the player ship to the sighted target."""
        origin = self.player.world_pos + self.player.aim_dir * 1.4
        direction = self.player.aim_dir
        target = self._find_laser_sight_target(origin, direction)
        if target is None:
            return False

        kind, target_id, target_pos = target
        hit = self._find_target(kind, target_id)
        if hit is not None:
            self._damage_target(hit, damage=1, from_wingman=False)
        self.lasers.append(LaserBeam(start=origin, end=target_pos, hit_target=True))
        return True

    def _is_enemy_occluded_by_station(self, enemy: Enemy) -> bool:
        """Return True if a station cylinder hull lies directly between the player and enemy."""
        return self._is_point_occluded_by_station(enemy.position)

    def _is_point_occluded_by_station(self, point: Vec3) -> bool:
        """Return True if a station cylinder hull lies directly between the player and a point."""
        if not self.station_cylinders:
            return False
        to_enemy = point - self.player.world_pos
        dist = to_enemy.length()
        if dist < 1e-4:  # noqa: PLR2004
            return False
        ray_dir = to_enemy * (1.0 / dist)
        for cyl in self.station_cylinders:
            if cyl.is_splittable:
                continue
            hit = ray_cylinder_intersect(
                self.player.world_pos,
                ray_dir,
                cyl.axis_origin,
                cyl.axis_dir,
                cyl.radius * WARSHIP_CORE_RATIO,
                cyl.length,
            )
            if hit is not None and hit.distance < dist - 0.6:
                return True
        for piece in self.station_split_pieces:
            p_hit = ray_annular_sector_prism_intersect(
                self.player.world_pos,
                ray_dir,
                piece.axis_origin,
                piece.axis_dir,
                piece.right,
                piece.up,
                piece.angle,
                piece.inner_radius,
                piece.outer_radius * WARSHIP_CORE_RATIO,
                piece.half_arc,
                piece.length,
            )
            if p_hit is not None and p_hit.distance < dist - 0.6:
                return True
        return False

    def _is_enemy_occluded_by_meteor(self, enemy: Enemy) -> bool:
        """Return True if an active asteroid core lies directly between the player and enemy."""
        to_enemy = enemy.position - self.player.world_pos
        dist = to_enemy.length()
        if dist < 1e-4:  # noqa: PLR2004
            return False
        ray_dir = to_enemy * (1.0 / dist)
        for meteor in self.meteors:
            if not meteor.active or meteor.passed:
                continue
            hit = ray_sphere_intersect(
                self.player.world_pos,
                ray_dir,
                meteor.position,
                meteor.radius * METEOR_SOLID_CORE_RATIO,
            )
            if hit is not None and hit.distance < dist - 0.5:
                return True
        return False

    def _lock_depth(self, point: Vec3, radius: float) -> float | None:
        p = self.player
        return is_inside_lockon_cone(self.camera.position, p.world_pos, p.lock_forward, point, radius)

    def _is_behind_moon_tower(self, point: Vec3) -> bool:
        if point.y >= MOON_TOWER_EMITTER_HEIGHT:
            return False  # On top of it
        axis, start, end = (Vec3(spot.x, 0.0, spot.z) for spot in (self.moon_tower_base, self.camera.position, point))
        return _point_to_segment_distance(axis, start, end) < MOON_TOWER_COVER_RADIUS

    def _update_lockon_targets(self, dt: float = 0.0, *, acquire: bool = True) -> None:
        """Scan visible enemies, beacons, and hull turrets that appear in the lock-on circle."""
        p = self.player
        candidates: list[LockedTarget] = []

        for enemy in self.enemies:
            if not enemy.alive or not enemy.active:
                continue
            if enemy.kind == "crab" and enemy.crab_state == "perched":
                to_p = p.world_pos - enemy.position
                if to_p.length() > 1e-4 and enemy.surface_normal.dot(to_p.normalize()) <= -0.05:  # noqa: PLR2004
                    continue
                if enemy.host_cylinder_id > 0 and self._is_enemy_occluded_by_station(enemy):
                    continue
            if enemy.kind == "hatch_drone" and not enemy.hatch_launched and self._is_enemy_occluded_by_station(enemy):
                continue
            if enemy.kind == "chain" and enemy.host_meteor_id > 0 and self._is_enemy_occluded_by_meteor(enemy):
                continue
            if enemy.kind == "chain" and enemy.host_cylinder_id > 0 and self._is_enemy_occluded_by_station(enemy):
                continue
            depth = self._lock_depth(enemy.position, enemy.radius)
            if depth is not None:
                candidates.append(LockedTarget("enemy", enemy.enemy_id, enemy.position, depth, enemy.hp))

        for beacon in self.beacons:
            if not beacon.alive:
                continue
            depth = self._lock_depth(beacon.position, beacon.radius)
            if depth is not None:
                candidates.append(LockedTarget("beacon", beacon.beacon_id, beacon.position, depth, beacon.hp))

        for turret in self.turrets:
            if not turret.alive:
                continue
            depth = self._lock_depth(turret.position, turret.radius)
            if depth is not None and self.is_turret_visible_to_player(turret):
                candidates.append(LockedTarget("turret", turret.turret_id, turret.position, depth, turret.hp))

        for rock in self.boss_rocks:
            if not rock.alive:
                continue
            r_depth = self._lock_depth(rock.position, rock.radius)
            if r_depth is not None:
                candidates.append(LockedTarget("boss_rock", rock.rock_id, rock.position, r_depth, rock.hp))

        for tank in self.moon_tanks:
            if not tank.alive:
                continue
            tank_center = tank.center
            t_depth = self._lock_depth(tank_center, tank.radius)
            if t_depth is not None:
                to_tank = tank_center - p.world_pos
                dist = to_tank.length()
                if dist > 1e-4:  # noqa: PLR2004
                    hit = raycast_moon_terrain(
                        p.world_pos,
                        to_tank * (1.0 / dist),
                        self.crater_ridges,
                        max_distance=dist,
                    )
                    if hit is not None and hit.distance < dist - 1.5:
                        continue
                candidates.append(LockedTarget("moon_tank", tank.tank_id, tank_center, t_depth, tank.hp))

        if self.active_boss is not None and self.active_boss.alive and not self.active_boss.is_approaching:
            boss = self.active_boss
            if self.is_boss_core_targetable(boss):
                b_depth = self._lock_depth(boss.position, boss.radius)
                if b_depth is not None:
                    candidates.append(LockedTarget("boss", boss.boss_id, boss.position, b_depth, boss.hp))
            for pod in boss.pods:
                if not pod.alive or boss.is_pod_shielded(pod):
                    continue
                if pod.pod_kind == "laser_cannon" and self._is_behind_moon_tower(pod.position):
                    p_depth = is_inside_lockon_cylinder(  # Out of sight: only by aiming straight at it
                        p.world_pos, p.lock_right, p.lock_up, p.lock_forward, pod.position, pod.radius
                    )
                else:
                    p_depth = self._lock_depth(pod.position, pod.radius)
                if p_depth is not None:
                    candidates.append(LockedTarget("boss_pod", pod.pod_id, pod.position, p_depth, pod.hp))

        if self.cover_pillars:
            candidates = [
                cand for cand in candidates if cover_between(p.world_pos, cand.position, self.cover_pillars) is None
            ]

        # Keep one entry per missile in launch order, trimming excess after laser damage.
        by_key = {candidate.key: candidate for candidate in candidates}
        counts: dict[tuple[TargetKind, int], int] = {}
        locks: list[LockedTarget] = []
        for prev in self.locked_targets:
            target = by_key.get(prev.key)
            if target is None:
                continue
            count = counts.get(prev.key, 0)
            if count >= target.missile_limit:
                continue
            if not count:
                target = replace(target, held=prev.held + dt if acquire else 0.0)
                by_key[prev.key] = target
            locks.append(target)
            counts[prev.key] = count + 1

        self.locked_targets = locks
        if not acquire or len(locks) >= MAX_LOCKONS:
            return

        # Give new targets their first lock before allocating additional rounds.
        new = sorted((t for t in candidates if t.key not in counts), key=lambda t: t.distance)
        locks.extend(new[: MAX_LOCKONS - len(locks)])
        for key, existing in counts.items():
            count = existing
            target = by_key[key]
            while (
                len(locks) < MAX_LOCKONS
                and count < target.missile_limit
                and target.held + 1e-9 >= count * MULTI_LOCK_INTERVAL
            ):
                locks.append(target)
                count += 1

    def _reload_missiles(self, dt: float) -> None:
        """Make missiles ready one at a time."""
        p = self.player
        if p.missiles_ready < MISSILE_CAPACITY:
            p.missile_reload += dt / MISSILE_RELOAD_TIME
            loaded = int(p.missile_reload)
            p.missiles_ready += loaded
            p.missile_reload -= loaded
        if p.missiles_ready >= MISSILE_CAPACITY:
            p.missiles_ready = MISSILE_CAPACITY
            p.missile_reload = 0.0

    def _fire_missile_salvo(self) -> None:
        """Launch homing missiles toward the locked targets, as many as are ready."""
        p = self.player
        targets = self.locked_targets[: p.missiles_ready]
        count = len(targets)
        p.missiles_ready -= count
        for idx, locked in enumerate(targets):
            spread = (idx - (count - 1) * 0.5) * 0.42
            side_sign = 1.0 if idx % 2 == 0 else -1.0
            up_kick = 0.28 if idx % 2 == 0 else 0.08
            spawn_pos = p.world_pos + p.lock_right * (side_sign * 1.1) + p.lock_forward * 1.2
            launch_dir = (p.lock_forward + p.lock_right * (spread * 0.60) + p.lock_up * up_kick).normalize()
            self.missiles.append(
                Missile(
                    position=spawn_pos,
                    prev_position=spawn_pos,
                    velocity=launch_dir * MISSILE_SPEED,
                    target_kind=locked.target_kind,
                    target_id=locked.target_id,
                )
            )

    def _targets_of_kind(self, kind: TargetKind) -> Iterator[tuple[int, Target]]:
        """Yield the ID and the object of everything of one kind that can be hit now."""
        boss = self.active_boss if self.active_boss is not None and self.active_boss.alive else None
        if kind == "enemy":
            yield from ((enemy.enemy_id, enemy) for enemy in self.enemies if enemy.alive and enemy.active)
        elif kind == "beacon":
            yield from ((beacon.beacon_id, beacon) for beacon in self.beacons if beacon.alive)
        elif kind == "turret":
            yield from ((turret.turret_id, turret) for turret in self.turrets if turret.alive)
        elif kind == "boss_rock":
            yield from ((rock.rock_id, rock) for rock in self.boss_rocks if rock.alive)
        elif kind == "moon_tank":
            yield from ((tank.tank_id, tank) for tank in self.moon_tanks if tank.alive)
        elif boss is None:
            return
        elif kind == "boss":
            yield boss.boss_id, boss
        else:
            yield from ((pod.pod_id, pod) for pod in boss.pods if pod.alive)

    def _find_target(self, kind: TargetKind, target_id: int) -> Target | None:
        return next((target for found_id, target in self._targets_of_kind(kind) if found_id == target_id), None)

    def _damage_target(self, target: Target, *, damage: int, from_wingman: bool) -> None:
        if isinstance(target, Enemy):
            self._apply_damage_to_enemy(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, Beacon):
            self._apply_damage_to_beacon(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, StationTurret):
            self._apply_damage_to_turret(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, BossRock):
            self._apply_damage_to_boss_rock(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, MoonTank):
            self._apply_damage_to_moon_tank(target, damage=damage)
        elif isinstance(target, DomeBoss):
            self._apply_damage_to_boss(target, damage=damage, from_wingman=from_wingman)
        else:
            self._apply_damage_to_boss_pod(target, damage=damage, from_wingman=from_wingman)

    def _missile_speed_boost(self, target: Target) -> float:
        """Return the extra speed a missile needs to catch up with a target that flies ahead."""
        p = self.player
        if isinstance(target, Enemy):
            if target.kind == "chain" or (target.kind == "charger" and target.charger_state == "hold"):
                return p.speed
            if target.kind != "crab":
                return max(0.0, -target.close_speed)
            if target.crab_state == "leaping":
                return max(0.0, target.crab_velocity.dot(p.forward))
            host = self._meteor_by_id.get(target.host_meteor_id)
            return max(0.0, host.vel_s) if host is not None else 0.0
        if isinstance(target, BossRock):
            return max(0.0, target.velocity.dot(p.forward))
        if isinstance(target, DomeBoss):
            return 0.0 if target.kind == "hull_parasite" else p.speed
        if isinstance(target, BossPod):
            return 0.0 if self.active_boss is not None and self.active_boss.kind == "moon_tower" else p.speed
        return 0.0

    def _update_missiles(self, dt: float) -> None:
        remaining: list[Missile] = []
        for missile in self.missiles:
            missile.ttl -= dt
            missile.age += dt
            if missile.ttl <= 0.0:
                continue

            target = self._find_target(missile.target_kind, missile.target_id)
            if target is None:
                # Target was destroyed or left the area; discard the stray missile
                continue

            target_pos = target_center(target)
            missile.prev_position = missile.position
            to_target = target_pos - missile.position
            dist = to_target.length()
            missile.min_target_dist = min(missile.min_target_dist, dist)

            if dist > 1e-3:  # noqa: PLR2004
                desired = to_target * (1.0 / dist)
                cur_dir = missile.velocity.normalize()
                # Discard missiles that overshot / flew past their target
                if missile.age >= 0.25 and desired.dot(cur_dir) < 0.0 and dist > missile.min_target_dist + 2.5:  # noqa: PLR2004
                    continue
                blended = (cur_dir + (desired - cur_dir) * min(1.0, dt * 9.5)).normalize()
                eff_speed = MISSILE_SPEED + min(26.0, self._missile_speed_boost(target))
                missile.velocity = blended * eff_speed

            missile.position = missile.position + missile.velocity * dt

            if self._try_missile_hit(missile, target):
                continue

            if self._hits_obstacle(missile.position, missile.radius):
                self.bursts.append(BurstEffect(position=missile.position, duration=0.28, color=(1.0, 0.55, 0.25, 1.0)))
                continue

            if (missile.position - self.player.world_pos).dot(self.player.forward) < -4.0:  # noqa: PLR2004
                continue

            remaining.append(missile)
        self.missiles = remaining

    def _try_missile_hit(self, missile: Missile, target: Target) -> bool:
        margin = MISSILE_HIT_MARGINS.get(missile.target_kind, MISSILE_HIT_MARGIN)
        distance = _point_to_segment_distance(target_center(target), missile.prev_position, missile.position)
        if distance > target.radius + missile.radius + margin:
            return False
        self._damage_target(target, damage=MISSILE_DAMAGE, from_wingman=False)
        return True

    def _apply_damage_to_turret(self, turret: StationTurret, *, damage: int, from_wingman: bool) -> None:
        turret.hp -= damage
        if turret.hp <= 0:
            turret.alive = False
            self.player.turrets_destroyed += 1
            pts = 340 if turret.is_heavy else 180
            self.player.score += pts if not from_wingman else pts // 2
            self.bursts.append(BurstEffect(position=turret.position, color=(1.0, 0.58, 0.22, 1.0)))
            # The supply carrier falls apart into voxels, and the guns of the shaft drop down it in one piece
            falls_down = self.stage == "stronghold" and self._cover_layer_idx == 2  # noqa: PLR2004
            if not falls_down and (turret is not self.supply_carrier or self.stage_cleared):
                shape, foot, orientation, tint = turret_placement(turret)
                self._add_wreck(shape, foot, orientation, Vec3(0.0, 0.0, 0.0), tint=tint)
                self._mount_last_wreck_on_hull(turret.cylinder_id, turret.split_piece_id)
            self._count_kill(turret, turret.normal)
        else:
            self.bursts.append(BurstEffect(position=turret.position, duration=0.18, color=(0.55, 0.95, 1.0, 1.0)))

    def _update_station_split_pieces(self, dt: float) -> None:
        """Crack Wave 3 Drum 2 gradually like firewood: enter the parallel trench, then pass through the 4-way center."""
        if not self.station_split_pieces:
            return
        sector_step = (2.0 * math.pi) / STATION_SPLIT_SLICE_COUNT
        perp_norm = 1.0 - math.exp(-STATION_SPLIT_ENTRY_TIME / STATION_SPLIT_PERP_TAU)

        for cyl in self.station_cylinders:
            if not cyl.is_splittable:
                continue
            cyl_pieces = [p for p in self.station_split_pieces if p.cylinder_id == cyl.cylinder_id]
            if not cyl.split_triggered:
                if cyl.s_start - STATION_SPLIT_TRIGGER_AHEAD <= self.player.s <= cyl.s_end:
                    cyl.split_triggered = True
                    cyl.split_age = 0.0
                    cyl.split_base_angle = cyl.angle
                    face_angle = math.atan2(-cyl.center_v, -cyl.center_u)
                    seam_base = cyl.split_base_angle + STATION_SPLIT_PHASE
                    best_k = min(
                        range(STATION_SPLIT_SLICE_COUNT),
                        key=lambda k: angle_diff_abs(seam_base + k * sector_step, face_angle),
                    )
                    seam_ang = seam_base + best_k * sector_step
                    cyl.split_seam_angle = seam_ang
                    cyl.split_seam_index = best_k
                    sux = math.cos(seam_ang)
                    suy = math.sin(seam_ang)
                    pux = -suy
                    puy = sux
                    goal_u = pux * STATION_SPLIT_CANYON_OFFSET
                    goal_v = puy * STATION_SPLIT_CANYON_OFFSET
                    du0 = goal_u - cyl.center_u
                    dv0 = goal_v - cyl.center_v
                    # Store (seam_distance, perp_distance) from initial cylinder center to the 4-way center goal
                    cyl.split_entry_du = du0 * sux + dv0 * suy
                    cyl.split_entry_dv = du0 * pux + dv0 * puy

                    for piece in cyl_pieces:
                        piece.vel_u = 0.0
                        piece.vel_v = 0.0
                        piece.roll_rate = 0.0
                        piece.split_active = True
                        piece.split_age = 0.0
                        seam_angle = seam_base + piece.slice_index * sector_step
                        seam_radial = cyl.right * math.cos(seam_angle) + cyl.up * math.sin(seam_angle)
                        spark_pos = cyl.axis_origin + seam_radial * (cyl.radius * 0.65) + cyl.axis_dir * 4.0
                        self.bursts.append(BurstEffect(position=spark_pos, duration=0.42, color=(1.0, 0.72, 0.28, 1.0)))
                else:
                    for piece in cyl_pieces:
                        piece.center_u = cyl.center_u
                        piece.center_v = cyl.center_v
                        piece.angle = cyl.angle + STATION_SPLIT_PHASE + (piece.slice_index + 0.5) * sector_step
                        piece.axis_origin = cyl.axis_origin
                    continue

            cyl.split_age += dt
            cyl.angle = cyl.split_base_angle
            t = cyl.split_age
            # Smoothly open a wide firing-friendly trench before entry, then keep separating bit by bit
            r_disp = (
                STATION_SPLIT_RADIAL_BURST * (1.0 - math.exp(-t / STATION_SPLIT_RADIAL_TAU))
                + STATION_SPLIT_RADIAL_SPEED * t
            )

            # Align laterally into the canyon mouth by entry, then glide the cluster center onto the corridor
            f_perp = min(1.0, (1.0 - math.exp(-t / STATION_SPLIT_PERP_TAU)) / perp_norm)
            u_prog = min(1.0, t / STATION_SPLIT_CENTER_TIME)
            f_seam = 1.0 - (1.0 - u_prog) ** 1.45
            sux = math.cos(cyl.split_seam_angle)
            suy = math.sin(cyl.split_seam_angle)
            pux = -suy
            puy = sux
            clu = cyl.center_u + sux * (cyl.split_entry_du * f_seam) + pux * (cyl.split_entry_dv * f_perp)
            clv = cyl.center_v + suy * (cyl.split_entry_du * f_seam) + puy * (cyl.split_entry_dv * f_perp)

            start_frame = self.rail.sample(cyl.s_start)
            for piece in cyl_pieces:
                mid = cyl.split_base_angle + STATION_SPLIT_PHASE + (piece.slice_index + 0.5) * sector_step
                piece.split_age = cyl.split_age
                piece.angle = mid
                piece.center_u = clu + math.cos(mid) * r_disp
                piece.center_v = clv + math.sin(mid) * r_disp
                piece.axis_origin = start_frame.to_world(piece.center_u, piece.center_v)

    def _update_tower_turrets(self, dt: float) -> None:
        """Fire the turrets on the stronghold towers at the approaching player."""
        if self.stronghold_phase == "descent" or self._cover_layer_idx == 2:  # noqa: PLR2004
            return  # The laser guns in the shaft fire on their own
        for turret in self.turrets:
            if not turret.alive:
                continue
            to_player = self.player.world_pos - turret.position
            ahead = -to_player.dot(self.player.forward)
            if not (TOWER_TURRET_RANGE[0] < ahead and to_player.length() < TOWER_TURRET_RANGE[1]):
                continue
            turret.fire_timer -= dt
            if turret.fire_timer > 0.0 or not self.is_turret_visible_to_player(turret):
                continue
            muzzle = turret.position + turret.normal * 2.2
            shot_dir = (self.player.world_pos + self.player.forward * 6.0 - muzzle).normalize()
            self.projectiles.append(
                Projectile(
                    position=muzzle,
                    velocity=shot_dir * STRONGHOLD_SHOT_SPEED,
                    friendly=False,
                    ttl=3.6,
                    radius=0.45,
                    source="turret shot",
                )
            )
            turret.fire_timer = TOWER_TURRET_INTERVAL

    def _update_station_turrets(self, dt: float) -> None:
        """Rotate station cylinder drums and fire visible hull, heavy 3-shot, or rooftop tower turrets."""
        if not self.turrets and not self.station_cylinders:
            return
        if self.stage == "stronghold":
            self._update_tower_turrets(dt)
            return
        for cyl in self.station_cylinders:
            if not cyl.split_triggered:
                cyl.angle = self.elapsed * cyl.spin_rate
        for cyl in self.fleet_formation:
            cyl.angle = self.elapsed * cyl.spin_rate
        self._update_station_split_pieces(dt)

        sector_step = (2.0 * math.pi) / STATION_SPLIT_SLICE_COUNT
        split_by_cyl_slice: dict[tuple[int, int], StationSplitPiece] = {
            (p.cylinder_id, p.slice_index): p for p in self.station_split_pieces
        }
        for turret in self.turrets:
            t_cyl = self._station_cyl_by_id.get(turret.cylinder_id)
            if t_cyl is not None and turret.alive:
                if turret.is_cut_turret:
                    if not t_cyl.split_triggered:
                        continue
                    target_slice = (t_cyl.split_seam_index + turret.cut_rel_slice) % STATION_SPLIT_SLICE_COUNT
                    cut_piece = split_by_cyl_slice.get((t_cyl.cylinder_id, target_slice))
                    if cut_piece is None:
                        continue
                    turret.split_piece_id = cut_piece.piece_id
                    wall_ang = cut_piece.angle + turret.cut_side * cut_piece.half_arc
                    wall_dir = (cut_piece.right * math.cos(wall_ang) + cut_piece.up * math.sin(wall_ang)).normalize()
                    norm_ang = wall_ang + turret.cut_side * (math.pi * 0.5)
                    normal = (cut_piece.right * math.cos(norm_ang) + cut_piece.up * math.sin(norm_ang)).normalize()
                    s_local = turret.s - cut_piece.s_start
                    axis_pt = cut_piece.axis_origin + cut_piece.axis_dir * s_local
                    base_pos = axis_pt + wall_dir * turret.cut_radial
                    turret.pillar_base = base_pos
                    turret.normal = normal
                    turret.position = base_pos + normal * STATION_SMALL_TURRET_HEIGHT
                else:
                    split_piece = (
                        self._station_split_by_id.get(turret.split_piece_id) if turret.split_piece_id > 0 else None
                    )
                    if split_piece is not None:
                        local_rel = (
                            turret.base_angle - STATION_SPLIT_PHASE - (split_piece.slice_index + 0.5) * sector_step
                        )
                        angle = split_piece.angle + local_rel
                        s_local = turret.s - split_piece.s_start
                        axis_pt = split_piece.axis_origin + split_piece.axis_dir * s_local
                        normal = (split_piece.right * math.cos(angle) + split_piece.up * math.sin(angle)).normalize()
                        turret.normal = normal
                        hull_r = station_hull_radius_at(s_local, turret.base_angle, split_piece.length)
                        turret.position = axis_pt + normal * (hull_r + STATION_TURRET_HEIGHT)
                    else:
                        angle = turret.base_angle + t_cyl.angle
                        s_local = turret.s - t_cyl.s_start
                        axis_pt = t_cyl.axis_origin + t_cyl.axis_dir * s_local
                        normal = (t_cyl.right * math.cos(angle) + t_cyl.up * math.sin(angle)).normalize()
                        turret.normal = normal
                        hull_r = station_hull_radius_at(s_local, turret.base_angle, t_cyl.length)
                        if turret.is_heavy:
                            turret.pillar_base = axis_pt + normal * hull_r
                            turret.position = turret.pillar_base + normal * STATION_TURRET_HEIGHT
                        else:
                            turret.position = axis_pt + normal * (hull_r + STATION_TURRET_HEIGHT)
            else:
                normal = turret.normal

            if not turret.alive:
                continue

            ahead = turret.s - self.player.s
            base_ahead = 88.0 if turret.is_cut_turret else (105.0 if t_cyl is not None else 120.0)
            max_ahead = STATION_HEAVY_TURRET_RANGE if turret.is_heavy else base_ahead
            if not (14.0 < ahead < max_ahead):  # noqa: PLR2004
                continue
            to_player = self.player.world_pos - turret.position
            dist = to_player.length()
            if dist < 1e-4:  # noqa: PLR2004
                continue
            dir_to_player = to_player * (1.0 / dist)
            # Station hull turrets only fire once rotated clearly over the cylinder horizon into view;
            # heavy turrets check facing in the cylinder cross-section so they can engage from far downrange
            if t_cyl is not None:
                if turret.is_cut_turret:
                    if not self.is_turret_visible_to_player(turret):
                        continue
                elif turret.is_heavy:
                    to_player_plane = to_player - t_cyl.axis_dir * to_player.dot(t_cyl.axis_dir)
                    plane_dist = to_player_plane.length()
                    if plane_dist <= 1e-4 or normal.dot(to_player_plane * (1.0 / plane_dist)) <= 0.25:  # noqa: PLR2004
                        continue
                elif normal.dot(dir_to_player) <= 0.16:  # noqa: PLR2004
                    continue

            turret.fire_timer -= dt
            if turret.fire_timer <= 0.0:
                lead = self.player.world_pos + self.player.forward * (self.player.speed * 0.28)
                aim = lead - turret.position
                aim_len = aim.length()
                if aim_len > 1e-4:  # noqa: PLR2004
                    shot_dir = aim * (1.0 / aim_len)
                    if turret.is_heavy:
                        muzzle_pos = turret.position + normal * 2.25
                        spread_raw = shot_dir.cross(self.player.up)
                        spread_axis = self.player.right if spread_raw.length() < 1e-4 else spread_raw.normalize()  # noqa: PLR2004
                        for fan_idx in (-1.0, 0.0, 1.0):
                            ang = fan_idx * STATION_HEAVY_TURRET_SPREAD_RAD
                            d_vec = (shot_dir * math.cos(ang) + spread_axis * math.sin(ang)).normalize()
                            self.projectiles.append(
                                Projectile(
                                    position=muzzle_pos + spread_axis * (fan_idx * 0.55),
                                    velocity=d_vec * STATION_HEAVY_SHOT_SPEED,
                                    friendly=False,
                                    ttl=5.5,
                                    radius=0.50,
                                )
                            )
                    elif turret.is_cut_turret:
                        self.projectiles.append(
                            Projectile(
                                position=turret.pillar_base + normal * 1.05,
                                velocity=shot_dir * ENEMY_SHOT_SPEED,
                                friendly=False,
                                ttl=3.4,
                                radius=0.38,
                            )
                        )
                    else:
                        muzzle_offset = normal * (1.45 if t_cyl is not None else 2.2)
                        self.projectiles.append(
                            Projectile(
                                position=turret.position + muzzle_offset,
                                velocity=shot_dir * ENEMY_SHOT_SPEED,
                                friendly=False,
                                ttl=3.8,
                                radius=0.45,
                            )
                        )
                if turret.is_heavy:
                    turret.fire_timer = 2.35
                elif turret.is_cut_turret:
                    turret.fire_timer = 1.75 if turret.cut_group == 4 else 2.35  # noqa: PLR2004
                else:
                    turret.fire_timer = 2.15

        self._update_station_hatches(dt)

    def _update_fleet_guns(self, dt: float) -> None:
        """Fire the first warship's anti-ship salvo from inside the fog and advance the passing beams."""
        for beam in self.fleet_gun_beams:
            beam.age += dt
        self.fleet_gun_beams = [b for b in self.fleet_gun_beams if not b.is_done]
        if self._fleet_guns_fired:
            return
        for cyl in self.station_cylinders:
            if cyl.has_main_guns and STATION_VIS_RANGE < cyl.s_start - self.player.s <= FLEET_GUN_FIRE_AHEAD:
                self._fleet_guns_fired = True
                self._fire_fleet_guns(cyl)

    def _fire_fleet_guns(self, cyl: StationCylinder) -> None:
        """Fire a massed salvo: the lead ship narrowly misses four fighters, nearby sister ships fire straight ahead."""

        def gun_muzzles(ship: StationCylinder) -> list[Vec3]:
            base = ship.axis_origin + ship.axis_dir * FLEET_GUN_PORT_DEPTH
            angles = [ship.angle + (k + 0.5) * math.tau / FLEET_GUN_COUNT for k in range(FLEET_GUN_COUNT)]
            return [base + (ship.right * math.cos(a) + ship.up * math.sin(a)) * FLEET_GUN_MOUNT_RADIUS for a in angles]

        muzzles = gun_muzzles(cyl)

        # Aim at the plane the squadron will have reached when the beam heads arrive
        gap = cyl.s_start - self.player.s
        frame = self.rail.sample(self.player.s + self.player.speed * gap / (FLEET_GUN_BEAM_SPEED + self.player.speed))

        def near_miss(u: float, v: float, turn: float) -> Vec3:
            # Pass on the inner side of the ring, turned sideways for the player to stay out of the camera's way
            ang = math.atan2(self.ring_center_v - v, self.ring_center_u - u) + turn
            return frame.to_world(u + math.cos(ang) * FLEET_GUN_GRAZE_DIST, v + math.sin(ang) * FLEET_GUN_GRAZE_DIST)

        player_aim = near_miss(self.player.u, self.player.v, math.radians(40.0))
        # Prefer the upper wingmen: those low on the ring fly below the screen, where a near miss goes unseen
        upper_wingmen = sorted(self.wingmen, key=lambda wm: wm.v, reverse=True)[: FLEET_GUN_COUNT - 1]
        aims = [player_aim, *(near_miss(wm.u, wm.v, 0.0) for wm in upper_wingmen)]
        # Guns whose wingman was spent on repairs fire past the empty place on the ring
        for gap_index in range(FLEET_GUN_COUNT - len(aims)):
            slot_angle = math.pi * (0.5 + (gap_index + 1) / 3.0)
            aims.append(
                near_miss(
                    self.ring_center_u + math.cos(slot_angle) * self.ring_radius,
                    self.ring_center_v + math.sin(slot_angle) * self.ring_radius,
                    0.0,
                )
            )
        # Give every gun its own fighter with the least total deflection, so the beams do not cross
        best = min(
            itertools.permutations(aims),
            key=lambda order: sum((aim - muzzle).length() for aim, muzzle in zip(order, muzzles, strict=True)),
        )
        self.fleet_gun_beams = [
            FleetGunBeam(origin=muzzle, direction=(aim - muzzle).normalize())
            for aim, muzzle in zip(best, muzzles, strict=True)
        ]
        fighters = [(self.player.u, self.player.v), *((wm.u, wm.v) for wm in self.wingmen)]
        for ship in self.fleet_formation:
            if min(math.hypot(ship.center_u - u, ship.center_v - v) for u, v in fighters) <= FLEET_GUN_SQUADRON_RANGE:
                self.fleet_gun_beams.extend(
                    FleetGunBeam(origin=muzzle, direction=ship.axis_dir * -1.0) for muzzle in gun_muzzles(ship)
                )

    @property
    def fleet_boss_engaged(self) -> bool:
        """Return True from the moment the squadron reaches the last two warships until their boss dies."""
        boss = self.active_boss
        if boss is None or not boss.alive or boss.kind != "hull_parasite":
            return False
        return any(c.carries_boss and self.player.s >= c.s_start for c in self.station_cylinders)

    def _update_fleet_pace(self, dt: float) -> None:
        """Set the speed relative to the ships, which keep pace with the squadron from the hold point on.

        The rail position stands still while the ships follow; fleet_scroll keeps the space dust streaming past.
        """
        p = self.player
        hold_s: float | None = None
        if self.active_boss is not None and self.active_boss.alive:
            hold_s = next((c.s_start + FLEET_BOSS_HOLD_OFFSET for c in self.station_cylinders if c.carries_boss), None)
        elif self.fleet_cleared:
            # Victory cruise through empty space at the end of the course, as after the other bosses
            hold_s = self.rail.total_length - END_MARGIN_S - 1.0
        p.speed = min(BASE_SPEED, p.speed + FLEET_BOSS_RELEASE_ACCEL * dt)
        if hold_s is not None:
            p.speed = min(p.speed, max(0.0, hold_s - p.s) * FLEET_BOSS_BRAKE_RATE)
        self.fleet_scroll += (BASE_SPEED - p.speed) * dt

    def is_fleet_boss_exposed(self) -> bool:
        """Return True while the rotation of the host ship leaves the boss in the player's line of sight."""
        boss = self.active_boss
        return boss is not None and not self._is_point_occluded_by_station(boss.position)

    def is_boss_core_targetable(self, boss: DomeBoss) -> bool:
        """Return True when the boss body itself can currently be aimed at."""
        if not boss.alive or boss.is_approaching or boss.kind in ("asteroid_mining", "moon_tower"):
            return False
        if boss.kind == "hull_parasite":
            return self.is_fleet_boss_exposed()
        return not boss.has_active_barrier

    def _update_fleet_boss(self, dt: float) -> None:
        """Roll the hull-clinging boss with its host ship, and let it fire when exposed."""
        boss = self.active_boss
        if boss is None or not boss.alive or boss.kind != "hull_parasite":
            return
        host = next((c for c in self.station_cylinders if c.carries_boss), None)
        if host is None:
            return
        base_angle = fleet_boss_base_angle(host)
        angle = base_angle + host.angle
        boss.surface_normal = (host.right * math.cos(angle) + host.up * math.sin(angle)).normalize()
        boss.surface_forward = host.axis_dir
        hull_r = station_hull_radius_at(FLEET_BOSS_OFFSET, base_angle, host.length)
        boss.position = (
            host.axis_origin
            + host.axis_dir * FLEET_BOSS_OFFSET
            + boss.surface_normal * (hull_r + FLEET_BOSS_MOUNT_HEIGHT)
        )
        if not self.fleet_boss_engaged:
            return
        if not self.is_fleet_boss_exposed():
            return
        boss.fire_timer -= dt
        if boss.fire_timer <= 0.0:
            boss.fire_timer = FLEET_BOSS_FIRE_INTERVAL
            boss.volley_count += 1
            self._fire_fleet_boss_volley(boss)

    def _fire_fleet_boss_volley(self, boss: DomeBoss) -> None:
        """Alternate a five-way fan with three aimed shots of different speeds."""
        muzzle = boss.position + boss.surface_normal - boss.surface_forward * 5.0
        to_player = self.player.world_pos - muzzle
        if to_player.length() < 1e-4:  # noqa: PLR2004
            return
        aim = to_player.normalize()
        shots: list[tuple[Vec3, float]] = []
        if boss.volley_count % 2 == 1:
            side = self.player.right
            for k in range(-2, 3):
                ang = k * FLEET_BOSS_FAN_STEP_RAD
                shots.append(((aim * math.cos(ang) + side * math.sin(ang)).normalize(), ENEMY_SHOT_SPEED))
        else:
            shots.extend((aim, speed) for speed in FLEET_BOSS_BURST_SPEEDS)
        self.projectiles.extend(
            Projectile(position=muzzle, velocity=direction * speed, friendly=False, ttl=4.0, radius=0.45)
            for direction, speed in shots
        )

    def _regrow_fleet_hull_units(self) -> None:
        """Restore destroyed turrets and mini-fighters of the finale ships once their spot has rolled out of sight."""
        hidden_facing: dict[int, tuple[StationCylinder, float]] = {}
        for cyl in self.station_cylinders:
            if cyl.carries_boss or cyl.is_boss_escort:
                to_player = math.atan2(self.player.v - cyl.center_v, self.player.u - cyl.center_u)
                hidden_facing[cyl.cylinder_id] = (cyl, to_player)

        def is_hidden(cylinder_id: int, base_angle: float) -> bool:
            entry = hidden_facing.get(cylinder_id)
            return entry is not None and math.cos(base_angle + entry[0].angle - entry[1]) < FLEET_RESPAWN_FACING

        for turret in self.turrets:
            if not turret.alive and is_hidden(turret.cylinder_id, turret.base_angle):
                turret.alive = True
                turret.hp = turret.max_hp
        for enemy in self.enemies:
            if (
                not enemy.alive
                and enemy.kind == "hatch_drone"
                and enemy.host_hatch_id == 0
                and is_hidden(enemy.host_cylinder_id, enemy.host_base_angle)
            ):
                enemy.alive = True
                enemy.active = False
                enemy.hp = enemy.max_hp
                enemy.s = enemy.base_s
                enemy.hatch_launched = False
                enemy.hatch_launch_age = 0.0
                enemy.crab_visible_time = 0.0

    def _update_station_hatches(self, dt: float) -> None:
        """Swing hinged station hatches open on approach and launch all clinging mini-fighters together."""
        if not self.station_hatches:
            return
        for hatch in self.station_hatches:
            cyl = self._station_cyl_by_id.get(hatch.cylinder_id)
            if cyl is None:
                continue
            ahead = hatch.s_center - self.player.s
            if hatch.state == "closed":
                if not (18.0 <= ahead <= STATION_HATCH_OPEN_AHEAD):  # noqa: PLR2004
                    continue
                mid_angle = hatch.base_angle + cyl.angle - hatch.hinge_side * (hatch.arc_span * 0.5)
                axis_pt = cyl.axis_origin + cyl.axis_dir * (hatch.s_center - cyl.s_start)
                outward_mid = (cyl.right * math.cos(mid_angle) + cyl.up * math.sin(mid_angle)).normalize()
                mid_pos = axis_pt + outward_mid * hatch.mount_radius
                to_player = self.player.world_pos - mid_pos
                to_player_plane = to_player - cyl.axis_dir * to_player.dot(cyl.axis_dir)
                plane_dist = to_player_plane.length()
                if plane_dist > 1e-4 and outward_mid.dot(to_player_plane * (1.0 / plane_dist)) > 0.35:  # noqa: PLR2004
                    hatch.state = "opening"
                    hatch.open_timer = 0.0
            elif hatch.state == "opening":
                hatch.open_timer += dt
                frac = min(1.0, hatch.open_timer / STATION_HATCH_OPEN_DURATION)
                # Smooth mechanical ease-out swing from 0 -> STATION_HATCH_OPEN_ANGLE
                ease = 1.0 - (1.0 - frac) ** 3
                hatch.open_angle = STATION_HATCH_OPEN_ANGLE * ease
                if frac >= 1.0:
                    hatch.state = "open"
                    hatch.open_timer = 0.0
            elif hatch.state == "open":
                hatch.open_angle = STATION_HATCH_OPEN_ANGLE
                hatch.open_timer += dt
                if hatch.open_timer >= STATION_HATCH_HOLD_BEFORE_LAUNCH:
                    hatch.state = "launched"
                    self._launch_hatch_drones(cyl, hatch)

    def _launch_hatch_drones(self, cyl: StationCylinder, hatch: StationHatch) -> None:
        """Launch all surviving mini-fighters clinging inside a hatch door simultaneously."""
        frame = self.rail.sample(self.player.s)
        for enemy in self.enemies:
            if not enemy.alive or enemy.kind != "hatch_drone" or enemy.host_hatch_id != hatch.hatch_id:
                continue
            if enemy.hatch_launched:
                continue
            pos, normal, _fwd = compute_hatch_drone_pose(cyl, hatch, enemy.hatch_slot)
            rel = pos - frame.position
            enemy.position = pos
            enemy.s = max(0.0, min(self.rail.total_length - 4.0, self.player.s + rel.dot(frame.forward)))
            enemy.spawn_u = rel.dot(frame.right)
            enemy.spawn_v = rel.dot(frame.up)
            enemy.u = enemy.spawn_u
            enemy.v = enemy.spawn_v
            enemy.hatch_launched = True
            enemy.hatch_launch_age = 0.0
            enemy.active = True
            enemy.facing = normal
            self.bursts.append(BurstEffect(position=pos, duration=0.26, color=(1.0, 0.72, 0.24, 1.0)))

    def _is_point_sheltered_from_tower(self, point: Vec3) -> bool:
        """Return True if lunar terrain blocks the line of sight between point and moon_tower_emitter."""
        to_tower = self.moon_tower_emitter - point
        dist = to_tower.length()
        if dist < 1e-4:  # noqa: PLR2004
            return False
        direction = to_tower * (1.0 / dist)
        hit = raycast_moon_terrain(point, direction, self.crater_ridges, max_distance=dist)
        return hit is not None and hit.distance < dist - 1.0

    def _update_moon_cover(self) -> None:
        if self.stage != "moon":
            self.player_in_crater_cover = False
            return
        self.player_in_crater_cover = self._is_point_sheltered_from_tower(self.player.world_pos)

    def _spawn_tower_strike(
        self,
        ridge_id: int,
        target_s: float,
        target_u: float,
        target_y: float,
        delay: float = 0.0,
        *,
        origin: Vec3 | None = None,
        source_pod_id: int = 0,
    ) -> None:
        frame = self.rail.sample(min(self.rail.total_length - 4.0, target_s))
        clamped_u = max(-frame.u_half * 0.78, min(frame.u_half * 0.78, target_u))
        target_v = target_y - frame.position.y
        target_pos = frame.to_world(clamped_u, target_v)
        self.tower_strikes.append(
            TowerLaserStrike(
                strike_id=self._next_strike_id,
                ridge_id=ridge_id,
                origin=self.moon_tower_emitter if origin is None else origin,
                target_pos=target_pos,
                s=target_s,
                u=clamped_u,
                v=target_v,
                age=-delay,
                source_pod_id=source_pod_id,
            )
        )
        self._next_strike_id += 1

    def _create_moon_blade_laser(self, frame: RailFrame) -> TowerBladeLaser:
        """Create the continuously active sweeping laser blade originating from the lunar tower."""
        init_u = -24.0
        init_y = 21.5
        init_v = init_y - frame.position.y
        return TowerBladeLaser(
            origin=self.moon_tower_emitter,
            target_pos=frame.to_world(init_u, init_v),
            u=init_u,
            y=init_y,
            prev_u=init_u,
            prev_y=init_y,
            start_u=init_u,
            start_y=init_y,
            end_u=24.0,
            end_y=9.0,
            trail_uv=[(init_u, init_v)],
        )

    def _plan_next_blade_slash(self, blade: TowerBladeLaser) -> None:
        """Select the next sweeping slash endpoints aimed across the player and V-formation wingmen."""
        pattern = blade.slash_index % 4
        p_u = self.player.u
        p_y = self.player.world_pos.y
        if pattern == 0:
            # Diagonal downward kesa-giri from upper-left toward player & right wingmen
            blade.start_u = max(-28.0, min(-16.0, p_u - 22.0))
            blade.start_y = 21.5
            blade.end_u = min(28.0, max(16.0, p_u + 24.0))
            blade.end_y = max(7.5, min(12.5, p_y - 1.5))
        elif pattern == 1:
            # Reverse diagonal slash from upper-right toward player & left wingmen
            blade.start_u = min(28.0, max(16.0, p_u + 22.0))
            blade.start_y = 21.5
            blade.end_u = max(-28.0, min(-16.0, p_u - 24.0))
            blade.end_y = max(7.5, min(12.5, p_y - 1.5))
        elif pattern == 2:  # noqa: PLR2004
            # Wide horizontal sweep cutting across all wingmen and the player's current altitude
            sweep_y = max(9.5, min(16.0, p_y + 0.6))
            blade.start_u = -28.0
            blade.start_y = sweep_y
            blade.end_u = 28.0
            blade.end_y = sweep_y
        else:
            # Diagonal upward cross-slash from lower-right wingman through player to upper-left wingman
            blade.start_u = 28.0
            blade.start_y = max(8.0, min(13.0, p_y - 1.0))
            blade.end_u = -28.0
            blade.end_y = max(14.0, min(21.5, p_y + 5.5))

    def _update_moon_blade_laser(self, dt: float) -> None:
        """Advance the continuously firing laser blade sweeping to slice the player and wingmen."""
        blade = self.moon_blade_laser
        if blade is None:
            return

        frame = self.rail.sample(self.player.s)
        blade.origin = self.moon_tower_emitter

        if self.moon_boss_engaged:
            # Boss battle: constant-speed 360-degree searchlight rotation sweeping across player & wingmen
            if not blade.is_rotary:
                rel0 = blade.target_pos - blade.origin
                blade.sweep_angle = math.atan2(rel0.x, rel0.z) % math.tau
                blade.sweep_y = max(9.5, min(23.0, self.player.world_pos.y))
                blade.is_rotary = True
            blade.is_slashing = True
            blade.sweep_angle = (blade.sweep_angle + MOON_BOSS_SEARCHLIGHT_SPEED * dt) % math.tau
            desired_y = max(9.0, min(23.0, self.player.world_pos.y))
            blade.sweep_y += (desired_y - blade.sweep_y) * min(1.0, dt * 0.65)
            ref_dist = max(
                36.0,
                math.hypot(self.player.world_pos.x - blade.origin.x, self.player.world_pos.z - blade.origin.z),
            )
            blade.target_pos = Vec3(
                blade.origin.x + math.sin(blade.sweep_angle) * ref_dist,
                blade.sweep_y,
                blade.origin.z + math.cos(blade.sweep_angle) * ref_dist,
            )
            blade_geom = compute_moon_beam_geometry(
                blade.origin,
                blade.target_pos,
                self.player.world_pos,
                self.player.forward,
                self.crater_ridges,
                allow_away_from_plane=True,
            )
            if blade_geom is not None and blade_geom.reaches_player_plane and blade_geom.plane_hit is not None:
                rel_hit = blade_geom.plane_hit - frame.position
                hit_u = rel_hit.dot(frame.right)
                hit_v = rel_hit.dot(frame.up)
                blade.u = hit_u
                blade.y = blade_geom.plane_hit.y
                if abs(hit_u) <= 38.0:  # noqa: PLR2004
                    blade.trail_uv.append((hit_u, hit_v))
                    if len(blade.trail_uv) > TOWER_BLADE_TRAIL_LEN:
                        del blade.trail_uv[: len(blade.trail_uv) - TOWER_BLADE_TRAIL_LEN]
                else:
                    blade.trail_uv.clear()
                dist_on_plane = (self.player.world_pos - blade_geom.plane_hit).length()
                if dist_on_plane <= blade.radius + PLAYER_RADIUS:
                    self._damage_player("laser")
            else:
                blade.trail_uv.clear()
            return

        blade.is_rotary = False
        blade.cycle_time += dt
        while blade.cycle_time >= TOWER_BLADE_CYCLE_TIME:
            blade.cycle_time -= TOWER_BLADE_CYCLE_TIME
            blade.prev_u = blade.end_u
            blade.prev_y = blade.end_y
            blade.slash_index += 1
            self._plan_next_blade_slash(blade)

        if blade.cycle_time < TOWER_BLADE_WINDUP_TIME:
            blade.is_slashing = False
            t = blade.cycle_time / TOWER_BLADE_WINDUP_TIME
            ease = 0.5 - 0.5 * math.cos(math.pi * t)
            u = blade.prev_u + (blade.start_u - blade.prev_u) * ease
            y = blade.prev_y + (blade.start_y - blade.prev_y) * ease + math.sin(math.pi * t) * 3.0
        elif blade.cycle_time < TOWER_BLADE_WINDUP_TIME + TOWER_BLADE_SLASH_TIME:
            blade.is_slashing = True
            t = (blade.cycle_time - TOWER_BLADE_WINDUP_TIME) / TOWER_BLADE_SLASH_TIME
            ease = 0.5 - 0.5 * math.cos(math.pi * (t**1.15))
            u = blade.start_u + (blade.end_u - blade.start_u) * ease
            arc_dip = -math.sin(math.pi * t) * 1.8
            y = max(6.5, blade.start_y + (blade.end_y - blade.start_y) * ease + arc_dip)
        else:
            blade.is_slashing = False
            u = blade.end_u
            y = blade.end_y

        blade.u = u
        blade.y = y
        blade_v = y - frame.position.y
        blade.target_pos = frame.to_world(u, blade_v)

        blade_geom = compute_moon_beam_geometry(
            blade.origin,
            blade.target_pos,
            self.player.world_pos,
            self.player.forward,
            self.crater_ridges,
        )
        if blade_geom is not None and blade_geom.reaches_player_plane and blade_geom.plane_hit is not None:
            blade.trail_uv.append((u, blade_v))
            if len(blade.trail_uv) > TOWER_BLADE_TRAIL_LEN:
                del blade.trail_uv[: len(blade.trail_uv) - TOWER_BLADE_TRAIL_LEN]
            if not self.player_in_crater_cover:
                dist_on_plane = (self.player.world_pos - blade_geom.plane_hit).length()
                if dist_on_plane <= blade.radius + PLAYER_RADIUS:
                    self._damage_player("laser")
        else:
            blade.trail_uv.clear()

    def _spawn_moon_boss_tank_ring(self) -> None:
        """Spawn dozens of tiny 4-legged patrol tanks encircling the tower, player, and wingmen."""
        tower = self.moon_tower_base
        next_id = max((t.tank_id for t in self.moon_tanks), default=0) + 1
        # Two concentric outer rings (9 inner + 12 outer = 21 tanks, 3/4 of the original 28-tank surround)
        ring_specs: tuple[tuple[int, float, float, float], ...] = (
            (9, 58.0, 4.5, 0.12),
            (12, 92.0, 5.5, 0.31),
        )
        spawn_idx = 0
        for count, base_r, jitter_r, phase_off in ring_specs:
            for k in range(count):
                ang = phase_off + (math.tau * k) / count
                radius = base_r + (((spawn_idx * 7) % 5) - 2) * (jitter_r * 0.45)
                direction_sign = 1.0 if spawn_idx % 2 == 0 else -1.0
                orbit_speed = direction_sign * (1.75 / radius)
                wx = tower.x + math.sin(ang) * radius
                wz = tower.z + math.cos(ang) * radius
                wy = moon_terrain_height(wx, wz, self.crater_ridges)
                wn = moon_terrain_normal(wx, wz, self.crater_ridges)
                tx = math.cos(ang) * direction_sign
                tz = -math.sin(ang) * direction_sign
                # Mix of tanks targeting the player (~40%, disrupting aim) and surrounding wingmen (~60%)
                targets_player = spawn_idx % 5 in (0, 2)
                self.moon_tanks.append(
                    MoonTank(
                        tank_id=next_id,
                        plant_id=-1,
                        anchor_x=tower.x,
                        anchor_z=tower.z,
                        orbit_radius=radius,
                        orbit_angle=ang,
                        orbit_speed=orbit_speed,
                        position=Vec3(wx, wy, wz),
                        normal=wn,
                        facing=Vec3(tx, 0.0, tz).normalize(),
                        fire_timer=0.35 + ((spawn_idx * 29) % 14) * 0.16,
                        walk_phase=spawn_idx * 0.9,
                        is_boss_escort=True,
                        aim_player=targets_player,
                    )
                )
                next_id += 1
                spawn_idx += 1

    def _select_boss_tank_target(self, tank: MoonTank) -> Vec3:
        """Choose either the player or the nearest surrounding wingman for a boss-ring tank to pepper."""
        if tank.aim_player or not self.wingmen:
            return self.player.world_pos
        nearest_wm = min(self.wingmen, key=lambda wm: (wm.position - tank.position).length())
        return nearest_wm.position

    def _update_moon_tanks(self, dt: float) -> None:
        """Advance slow-moving tiny 4-legged lunar tanks and fire harmless autocannon bursts."""
        if not self.moon_tanks:
            return
        p_pos = self.player.world_pos
        p_fwd = self.player.forward
        for tank in self.moon_tanks:
            if not tank.alive:
                continue
            tank.orbit_angle += tank.orbit_speed * dt
            tank.walk_phase += dt * 9.5
            if tank.is_boss_escort:
                wx = tank.anchor_x + math.sin(tank.orbit_angle) * tank.orbit_radius
                wz = tank.anchor_z + math.cos(tank.orbit_angle) * tank.orbit_radius
            else:
                wx = tank.anchor_x + math.cos(tank.orbit_angle) * tank.orbit_radius
                wz = tank.anchor_z + math.sin(tank.orbit_angle) * tank.orbit_radius
            wy = moon_terrain_height(wx, wz, self.crater_ridges)
            wn = moon_terrain_normal(wx, wz, self.crater_ridges)
            bob = abs(math.sin(tank.walk_phase)) * 0.06
            tank.position = Vec3(wx, wy + bob, wz)
            tank.normal = wn

            target_pos = self._select_boss_tank_target(tank) if tank.is_boss_escort else p_pos
            to_target = target_pos - tank.position
            dist = to_target.length()
            ahead = (tank.position - p_pos).dot(p_fwd)

            if (tank.is_boss_escort and 1e-3 < dist < MOON_BOSS_TANK_FIRE_RANGE) or (  # noqa: PLR2004
                not tank.is_boss_escort and 4.0 < ahead < MOON_TANK_FIRE_RANGE and dist > 1e-3  # noqa: PLR2004
            ):
                horiz = to_target - wn * to_target.dot(wn)
                if horiz.length() > 1e-3:  # noqa: PLR2004
                    tank.facing = horiz.normalize()
            else:
                sign = 1.0 if tank.orbit_speed >= 0.0 else -1.0
                if tank.is_boss_escort:
                    tan_vec = Vec3(math.cos(tank.orbit_angle) * sign, 0.0, -math.sin(tank.orbit_angle) * sign)
                else:
                    tan_vec = Vec3(-math.sin(tank.orbit_angle) * sign, 0.0, math.cos(tank.orbit_angle) * sign)
                horiz = tan_vec - wn * tan_vec.dot(wn)
                if horiz.length() > 1e-3:  # noqa: PLR2004
                    tank.facing = horiz.normalize()

            if tank.is_boss_escort:
                in_fire_zone = not self.moon_cleared and MOON_TANK_MIN_FIRE_DIST <= dist <= MOON_BOSS_TANK_FIRE_RANGE
            else:
                in_fire_zone = (
                    MOON_TANK_MIN_AHEAD < ahead < MOON_TANK_FIRE_RANGE
                    and MOON_TANK_MIN_FIRE_DIST <= dist <= MOON_TANK_FIRE_RANGE
                )
            if not in_fire_zone:
                tank.burst_left = 0
                continue

            if tank.burst_left > 0:
                tank.burst_timer -= dt
                if tank.burst_timer <= 0.0:
                    self._spawn_moon_tank_shot(tank, target_pos)
                    tank.burst_left -= 1
                    tank.burst_timer = MOON_TANK_BURST_INTERVAL
                    if tank.burst_left == 0:
                        if tank.is_boss_escort:
                            span = MOON_BOSS_TANK_COOLDOWN_MAX - MOON_BOSS_TANK_COOLDOWN_MIN
                            tank.fire_timer = MOON_BOSS_TANK_COOLDOWN_MIN + ((tank.tank_id * 37) % 10) / 9.0 * span
                        else:
                            span = MOON_TANK_COOLDOWN_MAX - MOON_TANK_COOLDOWN_MIN
                            tank.fire_timer = MOON_TANK_COOLDOWN_MIN + ((tank.tank_id * 37) % 10) / 9.0 * span
            else:
                tank.fire_timer -= dt
                if tank.fire_timer <= 0.0:
                    muzzle = tank.position + tank.normal * 0.85
                    ray = target_pos - muzzle
                    ray_len = ray.length()
                    if ray_len > 1e-3:  # noqa: PLR2004
                        hit = raycast_moon_terrain(
                            muzzle, ray * (1.0 / ray_len), self.crater_ridges, max_distance=ray_len
                        )
                        if hit is None or hit.distance >= ray_len - 1.5:
                            tank.burst_left = (
                                MOON_BOSS_TANK_BURST_COUNT if tank.is_boss_escort else MOON_TANK_BURST_COUNT
                            )
                            tank.burst_timer = 0.0
                        else:
                            tank.fire_timer = 0.55

    def _spawn_moon_tank_shot(self, tank: MoonTank, target_pos: Vec3 | None = None) -> None:
        """Fire a weak harmless autocannon tracer round toward the player or a wingman."""
        muzzle = tank.position + tank.normal * 0.82 + tank.facing * 0.85
        aim_base = self.player.world_pos if target_pos is None else target_pos
        if not tank.is_boss_escort:
            flight_t = min(1.4, (aim_base - muzzle).length() / MOON_TANK_SHOT_SPEED)
            lead_pos = aim_base + self.player.forward * (self.player.speed * flight_t * 0.45)
        else:
            lead_pos = aim_base
        to_target = lead_pos - muzzle
        dist = to_target.length()
        if dist < 1e-4:  # noqa: PLR2004
            return
        base_dir = to_target * (1.0 / dist)
        ref_up = Vec3(0.0, 1.0, 0.0) if abs(base_dir.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
        right = base_dir.cross(ref_up).normalize()
        up = right.cross(base_dir).normalize()
        # Tighter spread during boss hover so encircling tanks consistently pepper & disrupt aim
        spread_scale = 0.020 if tank.is_boss_escort else 0.032
        spread_phase = self.elapsed * 19.0 + tank.tank_id * 1.7 + tank.burst_left * 2.1
        spread_r = math.sin(spread_phase) * spread_scale
        spread_u = math.cos(spread_phase * 1.3) * (spread_scale * 0.85)
        shot_dir = (base_dir + right * spread_r + up * spread_u).normalize()
        self.projectiles.append(
            Projectile(
                position=muzzle,
                velocity=shot_dir * MOON_TANK_SHOT_SPEED,
                friendly=False,
                ttl=3.6,
                radius=0.22,
                damage=0,
            )
        )

    def _update_moon_stage(self, dt: float) -> None:
        """Evaluate Wave 1 (silent tower) -> quiet pause -> Wave 2 (active laser tower) -> Tower Boss."""
        if self.stage != "moon":
            return

        self._update_moon_cover()
        self._update_moon_tanks(dt)

        if self.moon_cleared:
            self.moon_blade_laser = None
            self.tower_strikes.clear()
            return

        if not self.moon_tower_active:
            if self.player.s >= MOON_WAVE2_TRIGGER_S:
                self.moon_tower_active = True
                self.moon_blade_laser = self._create_moon_blade_laser(self.rail.sample(self.player.s))
                self._exposed_strike_cooldown = 1.6
            else:
                self.moon_blade_laser = None
                self.tower_strikes.clear()
                return

        self._update_moon_blade_laser(dt)

        if self.moon_boss_engaged and self.active_boss is not None and self.active_boss.alive:
            # Boss standoff phase: top cannon + 4 NSEW ground cannons concentrate intermittent fire on the player
            boss = self.active_boss
            boss.spin += dt * 1.6
            top_cannon = next((p for p in boss.pods if p.pod_kind == "laser_cannon" and p.vertex_index == 0), None)
            if top_cannon is not None and not top_cannon.alive:
                self.moon_blade_laser = None
            else:
                boss.laser_timer -= dt
                if boss.laser_timer <= 0.0:
                    boss.laser_timer = MOON_BOSS_STRIKE_INTERVAL
                    self._spawn_tower_strike(
                        0,
                        self.player.s,
                        self.player.u,
                        max(5.5, self.player.world_pos.y),
                        delay=0.0,
                        origin=self.moon_tower_emitter,
                        source_pod_id=top_cannon.pod_id if top_cannon is not None else 0,
                    )

            for cannon in boss.pods:
                if cannon.pod_kind != "laser_cannon" or cannon.vertex_index <= 0 or not cannon.alive:
                    continue
                cannon.fire_timer -= dt
                if cannon.fire_timer <= 0.0:
                    cannon.fire_timer = MOON_BOSS_GROUND_CANNON_INTERVAL + (cannon.vertex_index - 1) * 0.25
                    muzzle_origin = cannon.position + Vec3(0.0, MOON_BOSS_GROUND_CANNON_MUZZLE_Y, 0.0)
                    self._spawn_tower_strike(
                        0,
                        self.player.s,
                        self.player.u,
                        max(5.5, self.player.world_pos.y),
                        delay=0.0,
                        origin=muzzle_origin,
                        source_pod_id=cannon.pod_id,
                    )
        else:
            # Trigger one intermittent telegraphed strike over each Wave 2 crater rim ridge as the player approaches
            for ridge in self.crater_ridges:
                if ridge.s < MOON_WAVE2_TRIGGER_S or ridge.ridge_id in self._triggered_ridge_ids:
                    continue
                ahead = ridge.s - self.player.s
                if 16.0 <= ahead <= 76.0:  # noqa: PLR2004
                    self._triggered_ridge_ids.add(ridge.ridge_id)
                    local_crest = moon_floor_height(self.player.u, ridge.position.z) + moon_ridge_crest_height(
                        self.player.u, ridge
                    )
                    crest_y = max(ridge.height, local_crest) + 2.2
                    self._spawn_tower_strike(ridge.ridge_id, ridge.s, self.player.u, crest_y, delay=0.0)

            # Punish staying exposed high above the craters between walls with a telegraphed intercept strike
            self._exposed_strike_cooldown = max(0.0, self._exposed_strike_cooldown - dt)
            if (
                not self.player_in_crater_cover
                and self._exposed_strike_cooldown <= 0.0
                and not self.tower_strikes
                and self.player.s < self.rail.total_length - 65.0
            ):
                ahead_s = min(self.rail.total_length - 20.0, self.player.s + 42.0)
                self._spawn_tower_strike(0, ahead_s, self.player.u, max(10.5, self.player.world_pos.y), delay=0.0)
                self._exposed_strike_cooldown = 3.2

        # Advance active telegraphed tower strikes
        remaining: list[TowerLaserStrike] = []
        for strike in self.tower_strikes:
            strike.age += dt
            if strike.is_done:
                continue

            if strike.is_firing:
                beam_geom = compute_moon_beam_geometry(
                    strike.origin,
                    strike.target_pos,
                    self.player.world_pos,
                    self.player.forward,
                    self.crater_ridges,
                )
                if not strike.burst_spawned:
                    strike.burst_spawned = True
                    if beam_geom is not None:
                        burst_pos = beam_geom.plane_hit if beam_geom.plane_hit is not None else beam_geom.beam_end
                    else:
                        burst_pos = strike.target_pos
                    self.bursts.append(BurstEffect(position=burst_pos, duration=0.45, color=(1.0, 0.28, 0.20, 1.0)))

                if not strike.hit_player and not self.player_in_crater_cover:
                    if beam_geom is not None:
                        if beam_geom.reaches_player_plane and beam_geom.plane_hit is not None:
                            dist_to_zone = (self.player.world_pos - beam_geom.plane_hit).length()
                            beam_dist = _point_to_segment_distance(
                                self.player.world_pos, strike.origin, beam_geom.beam_end
                            )
                            if dist_to_zone <= strike.radius + PLAYER_RADIUS or beam_dist <= strike.radius * 0.55:
                                strike.hit_player = True
                                self._damage_player("laser")
                    else:
                        dist_to_zone = (self.player.world_pos - strike.target_pos).length()
                        beam_dist = _point_to_segment_distance(self.player.world_pos, strike.origin, strike.target_pos)
                        if dist_to_zone <= strike.radius + PLAYER_RADIUS or beam_dist <= strike.radius * 0.55:
                            strike.hit_player = True
                            self._damage_player("laser")

            remaining.append(strike)
        self.tower_strikes = remaining

    def _begin_stronghold_entry(self) -> None:
        """Start above the roof of the first room, about to dive in through its round hatch."""
        layer = self.stronghold_layers[0]
        self.stronghold_phase = "descent"
        self.stronghold_angle = STRONGHOLD_ENTRY_ANGLE
        self.stronghold_radius = STRONGHOLD_ENTRY_RADIUS
        self.stronghold_y = layer.ceiling_y + STRONGHOLD_ENTRY_HEIGHT
        self.stronghold_pitch = STRONGHOLD_DESCENT_PITCH
        self._descent_start_y = self.stronghold_y
        self._descent_delay = 0.0
        self._descent_start_radius = self.stronghold_radius
        self._build_room_cover(0, STRONGHOLD_ENTRY_ANGLE - STRONGHOLD_ENTRY_TURN)
        self._place_boss(0, STRONGHOLD_ENTRY_ANGLE - STRONGHOLD_ENTRY_TURN)

    def _build_room_cover(self, layer_idx: int, arrival_angle: float) -> None:
        """Set up the obstacles and guns of a room, which are there before the squadron arrives."""
        layer = self.stronghold_layers[layer_idx]
        self.cover_pillars = []
        self.turrets = []
        if layer.shape == "shaft":
            self.turrets = build_shaft_lasers(layer)
            self._shaft_laser_timer = SHAFT_LASER_INTERVAL
        else:
            build = build_cover_towers if layer.shape == "square" else build_first_columns
            self.cover_pillars = build(
                floor_y=layer.floor_y,
                ceiling_height=layer.room_height,
                orbit_radius=layer.orbit_radius,
                start_angle=arrival_angle,
            )
            if layer.shape == "square":
                self.turrets = build_tower_turrets(self.cover_pillars, layer)
        self._cover_layer_idx = layer_idx
        self._gun_waves = 0
        self._gun_columns_built = 0
        self._room_age = 0.0

    def _gun_column_by_id(self, pillar_id: int) -> CoverPillar | None:
        if pillar_id == 0:
            return None
        return next((p for p in self.cover_pillars if p.pillar_id == pillar_id), None)

    def _update_shaft_guns(self, dt: float) -> None:
        """Drop destroyed laser guns down the shaft and replace them without end."""
        for wreck in self.falling_guns:
            wreck.velocity = wreck.velocity + Vec3(0.0, -FALLING_GUN_GRAVITY * dt, 0.0)
            wreck.position = wreck.position + wreck.velocity * dt
            wreck.spin += wreck.spin_rate * dt
        bottom = self.stronghold_layers[-1].floor_y
        self.falling_guns = [w for w in self.falling_guns if w.position.y > bottom]
        if self._cover_layer_idx != 2:  # noqa: PLR2004
            return
        for gun in self.turrets:
            if gun.alive:
                gun.emerge = min(1.0, gun.emerge + dt / SHAFT_LASER_EMERGE_TIME)
            elif gun.respawn_timer <= 0.0:
                gun.respawn_timer = SHAFT_LASER_RESPAWN_TIME
                self.falling_guns.append(
                    FallingGun(
                        position=gun.position,
                        normal=gun.normal,
                        velocity=gun.normal * 3.0 + Vec3(0.0, 1.5, 0.0),
                        spin_rate=2.2 + (gun.turret_id % 4) * 0.7,
                    )
                )
                self.tower_strikes = [s for s in self.tower_strikes if s.source_turret_id != gun.turret_id]
            else:
                gun.respawn_timer -= dt
                if gun.respawn_timer <= 0.0:
                    gun.alive = True
                    gun.hp = gun.max_hp
                    gun.emerge = 0.0
            gun.position = gun.pillar_base - gun.normal * (3.2 * (1.0 - gun.emerge))

    def _fire_shaft_lasers(self, dt: float, frame: RailFrame) -> None:
        """Let the row of guns ahead fire a volley of thin lasers, one at the player and the others around."""
        self._shaft_laser_timer -= dt
        if self._shaft_laser_timer > 0.0:
            return
        low, high = SHAFT_LASER_BEARING
        ready = [
            gun
            for gun in self.turrets
            if gun.alive
            and gun.emerge >= 1.0
            and low <= (self.stronghold_angle - gun.base_angle) % math.tau <= high
            and abs(gun.position.y - self.player.world_pos.y) < 32.0  # noqa: PLR2004
        ]
        if not ready:
            return
        self._shaft_laser_timer = SHAFT_LASER_INTERVAL
        guns = self._rng.sample(ready, min(SHAFT_LASER_VOLLEY, len(ready)))
        turn = self._rng.uniform(0.0, math.pi)
        for idx, gun in enumerate(guns):
            spread = 0.0 if idx == 0 else SHAFT_LASER_SPREAD * (1.0 if idx % 2 else -1.0)
            u = self.player.u + math.cos(turn) * spread
            v = self.player.v + math.sin(turn) * spread
            self.tower_strikes.append(
                TowerLaserStrike(
                    strike_id=self._next_strike_id,
                    ridge_id=0,
                    origin=gun.position + gun.normal * 2.2,
                    target_pos=frame.to_world(u, v),
                    s=0.0,
                    u=u,
                    v=v,
                    radius=SHAFT_LASER_RADIUS,
                    age=-SHAFT_LASER_STAGGER * idx,
                    source_turret_id=gun.turret_id,
                    beam_scale=SHAFT_LASER_BEAM_SCALE,
                )
            )
            self._next_strike_id += 1

    def _update_gun_columns(self, dt: float, boss: DomeBoss) -> None:
        """Bring up columns with guns as the fight in the second room goes on, and lower those without guns left."""
        if boss.layer_index != 1:
            return
        self._room_age += dt
        if self.room_sweep is None and self._gun_waves < len(GUN_COLUMN_WAVES):
            hp_share, age = GUN_COLUMN_WAVES[self._gun_waves]
            if boss.hp <= boss.max_hp * hp_share or self._room_age >= age:
                self._gun_waves += 1
                self._raise_gun_columns()
        # Even while the boss sweeps the room: destroying the guns costs the squadron this shield
        armed = {t.host_pillar_id for t in self.turrets if t.alive}
        for column in self.cover_pillars:
            if column.kind == "gun_column" and column.pillar_id not in armed:
                column.retracting = True
        self.cover_pillars = [p for p in self.cover_pillars if not (p.retracting and p.rise <= 0.0)]
        for turret in self.turrets:
            host = self._gun_column_by_id(turret.host_pillar_id)
            if host is not None:
                turret.position = Vec3(turret.position.x, sum(host.notch_heights) * 0.5, turret.position.z)
        self.turrets = [t for t in self.turrets if t.alive]

    def _raise_gun_columns(self) -> None:
        layer = self.stronghold_layers[1]
        arc = GUN_COLUMN_FIRST_ARC
        for _ in range(GUN_COLUMN_WAVE_SIZE):
            while any(
                abs(arc_ahead(self.stronghold_angle - arc / layer.orbit_radius, p, layer.orbit_radius))
                < GUN_COLUMN_MIN_GAP_ARC
                for p in self.cover_pillars
            ):
                arc += 2.0
            self._gun_columns_built += 1
            column = build_gun_column(
                100 + self._gun_columns_built,
                floor_y=layer.floor_y,
                ceiling_height=layer.room_height,
                orbit_radius=layer.orbit_radius,
                angle=self.stronghold_angle - arc / layer.orbit_radius,
                u=GUN_COLUMN_OFFSETS[(self._gun_columns_built - 1) % len(GUN_COLUMN_OFFSETS)],
            )
            self.cover_pillars.append(column)
            across = Vec3(column.facing.z, 0.0, -column.facing.x)
            for idx, side in enumerate((-GUN_COLUMN_GUN_SIDE, GUN_COLUMN_GUN_SIDE)):
                mount = column.base + across * side + column.facing * STATION_TURRET_HEIGHT
                self.turrets.append(
                    StationTurret(
                        turret_id=column.pillar_id * 2 + idx,
                        cylinder_id=0,
                        s=0.0,
                        base_angle=0.0,
                        position=Vec3(mount.x, sum(column.notch_heights) * 0.5, mount.z),
                        normal=column.facing,
                        radius=1.4,
                        hp=GUN_COLUMN_GUN_HP,
                        max_hp=GUN_COLUMN_GUN_HP,
                        fire_timer=0.8 + idx * 1.5,
                        host_pillar_id=column.pillar_id,
                    )
                )
            arc += GUN_COLUMN_SPACING_ARC

    def _boss_height(self, layer_idx: int) -> float:
        """Return how far a stronghold boss currently bobs above the flight level."""
        return 1.6 + math.cos(self.elapsed * (0.75 + layer_idx * 0.15)) * 1.6

    def _place_boss(self, layer_idx: int, arrival_angle: float) -> None:
        """Let the boss of a room wait where the fight starts, ahead of the arrival point of the squadron."""
        layer = self.stronghold_layers[layer_idx]
        boss_angle = arrival_angle - layer.boss_arc / layer.orbit_radius
        b_frame = sample_stronghold_frame(boss_angle, layer.orbit_y, 0.0, layer.name, radius=layer.orbit_radius)
        base_u = (layer.boss_arc * layer.boss_arc) / (2.0 * layer.orbit_radius) * 0.40
        anchor = b_frame.to_world(base_u, self._boss_height(layer_idx))
        self.active_boss = build_dome_boss(layer, anchor, b_frame.right, b_frame.up)
        self.active_boss.waiting = True
        self._boss_u = base_u
        self._boss_wait_angle = boss_angle

    def _spawn_layer_boss(self, layer_idx: int) -> None:
        """Start the fight against the waiting boss of a room."""
        layer = self.stronghold_layers[layer_idx]
        boss = self.active_boss
        if boss is None or not boss.waiting or boss.layer_index != layer_idx:
            self._place_boss(layer_idx, self.stronghold_angle)
            boss = self.active_boss
        if boss is not None:
            boss.waiting = False
        # The arrival point differs a little from the expected one; the boss makes up for it smoothly
        usual_angle = self.stronghold_angle - layer.boss_arc / layer.orbit_radius
        self._boss_lag = math.remainder(self._boss_wait_angle - usual_angle, math.tau)
        self.room_sweep = None
        self.sweep_pause = None
        self._sweep_timer = SWEEP_COOLDOWNS[layer_idx]
        if self._cover_layer_idx != layer_idx:
            self._build_room_cover(layer_idx, self.stronghold_angle)
        self.enemies = self._build_sentries(layer)

    def _build_sentries(self, layer: StrongholdLayer) -> list[Enemy]:
        """Post provisional sentry drones behind the first pillars, spread around the room."""
        hosts = [p for p in self.cover_pillars if abs(p.u) < STRONGHOLD_CORRIDOR_U_HALF]
        sentries: list[Enemy] = []
        for idx in range(layer.sentry_count):
            host = hosts[idx * len(hosts) // layer.sentry_count]
            sentries.append(
                Enemy(
                    enemy_id=1000 + layer.layer_index * 100 + idx,
                    kind="sentry",
                    trigger_s=0.0,
                    base_s=0.0,
                    s=0.0,
                    u=host.u,
                    v=0.0,
                    spawn_u=host.u,
                    spawn_v=0.0,
                    target_u=host.u,
                    target_v=0.0,
                    close_speed=0.0,
                    position=host.base + Vec3(0.0, STRONGHOLD_ORBIT_HEIGHT, 0.0),
                    radius=1.3,
                    hp=SENTRY_HP,
                    max_hp=SENTRY_HP,
                    fire_timer=0.8 + (idx % 3) * 0.4,
                    phase=idx * 1.3,
                    host_pillar_id=host.pillar_id,
                )
            )
        return sentries

    def _update_sentry(self, sentry: Enemy, dt: float) -> None:
        """Slip in and out from behind the host pillar while the player approaches, firing when in the open."""
        host = next((p for p in self.cover_pillars if p.pillar_id == sentry.host_pillar_id), None)
        if host is None:
            sentry.alive = False
            return
        orbit_r = self.stronghold_layers[self.stronghold_layer_idx].orbit_radius
        ahead = arc_ahead(self.stronghold_angle, host, orbit_r)
        sentry.active = host.rise >= 1.0 and -ENEMY_DESPAWN_BEHIND < ahead < SENTRY_RANGE[1] + 12.0
        if not sentry.active:
            return
        sentry.age += dt
        # Peek out on the side of the flight path, 2 m past the pillar as seen from the player
        side = -1.0 if host.u > 0.0 else 1.0
        peek = 0.5 + 0.5 * math.sin(sentry.age * 1.5 + sentry.phase)
        sentry.u = host.u + side * (host.outer_radius + 2.0) * peek
        sentry.v = 1.0 + 1.2 * math.sin(sentry.age * 0.9 + sentry.phase)
        angle = host.angle - (host.outer_radius + 1.8) / orbit_r
        frame = sample_stronghold_frame(angle, self.stronghold_y, 0.0, radius=orbit_r)
        sentry.position = frame.to_world(sentry.u, sentry.v)
        to_player = self.player.world_pos - sentry.position
        dist = to_player.length()
        if dist > 1e-3:  # noqa: PLR2004
            sentry.facing = to_player * (1.0 / dist)
        if not (SENTRY_RANGE[0] < ahead < SENTRY_RANGE[1]):
            return
        sentry.fire_timer -= dt
        if sentry.fire_timer <= 0.0 and (
            cover_between(sentry.position, self.player.world_pos, self.cover_pillars) is None
        ):
            self._spawn_enemy_shot(sentry)
            sentry.fire_timer = SENTRY_FIRE_INTERVAL

    def _find_sweep_shelter(self) -> CoverPillar | None:
        """Return a pillar the player can hide behind if the boss starts charging its room sweep right now."""
        boss = self.active_boss
        if boss is None:
            return None
        orbit_r = self.stronghold_layers[self.stronghold_layer_idx].orbit_radius
        # The squadron still glides a little while braking
        glide = self.player.speed / 6.0
        hold_angle = self.stronghold_angle - glide / orbit_r
        frame = sample_stronghold_frame(hold_angle, self.stronghold_y, 0.0, radius=orbit_r)
        boss_frame = sample_stronghold_frame(
            hold_angle - STRONGHOLD_BOSS_ARC_RATIO, self.stronghold_y, 0.0, radius=orbit_r
        )
        boss_pos = boss_frame.to_world(self._boss_u, boss.position.y - self.stronghold_y)
        reach = STRONGHOLD_CORRIDOR_U_HALF - PLAYER_RADIUS - 1.0
        for pillar in self.cover_pillars:
            if (
                pillar.rise < 1.0
                or pillar.retracting
                or not (SWEEP_COVER_ARC[0] <= arc_ahead(self.stronghold_angle, pillar, orbit_r) <= SWEEP_COVER_ARC[1])
            ):
                continue
            hidden = sum(
                cover_between(boss_pos, frame.to_world(reach * step / 8.0, 0.0), (pillar,)) is not None
                for step in range(-8, 9)
            )
            if hidden >= 2:  # Shadow at least about 2 m wide  # noqa: PLR2004
                return pillar
        return None

    @property
    def is_pillar_ahead(self) -> bool:
        """Return True when the player would soon fly into a stronghold pillar without steering."""
        return any(
            -pillar.outer_radius
            < arc_ahead(self.stronghold_angle, pillar, self.stronghold_radius)
            < SWEEP_PAUSE_LOOK_AHEAD
            and abs(self.player.u - pillar.u) < pillar.outer_radius + PLAYER_RADIUS + SWEEP_PAUSE_MARGIN
            for pillar in self.cover_pillars
        )

    def _update_room_sweep(self, dt: float, boss: DomeBoss, frame: RailFrame) -> None:
        """Charge and fire the attack that only a pillar between the boss and the player can stop."""
        blocker = cover_between(boss.position, self.player.world_pos, self.cover_pillars)
        self.sheltering_pillar_id = blocker.pillar_id if blocker is not None else 0
        sweep = self.room_sweep
        if self.sweep_pause is not None:
            self.sweep_pause += dt
            shortest, longest = SWEEP_PAUSE_TIMES
            if self.sweep_pause >= longest or (self.sweep_pause >= shortest and not self.is_pillar_ahead):
                self.sweep_pause = None
            return
        if sweep is None:
            self._sweep_timer -= dt
            if self._sweep_timer <= 0.0 and self._find_sweep_shelter() is not None:
                self.room_sweep = RoomSweep()
            return
        sweep.age += dt
        if sweep.is_done:
            self.room_sweep = None
            self.sweep_pause = 0.0
            self._sweep_timer = SWEEP_COOLDOWNS[boss.layer_index]
            return
        if not sweep.is_firing:
            return
        # Beams fan out over the whole flight corridor and stop at the pillars
        sweep.beams = []
        swing = math.sin(sweep.age * 21.0) * 1.1
        for row_v in (-4.0, 0.0, 4.0):
            for col in range(-4, 5):
                aim = frame.to_world(col * 2.6 + swing, row_v) - boss.position
                direction = aim.normalize()
                hit = raycast_cover(boss.position, direction, self.cover_pillars, SWEEP_BEAM_RANGE)
                reach = hit[0] if hit is not None else SWEEP_BEAM_RANGE
                sweep.beams.append((boss.position, boss.position + direction * reach))
        if blocker is None and not sweep.hit_player:
            sweep.hit_player = True
            self._damage_player("room sweep")

    def _spawn_descent_gauntlet(self, next_layer_idx: int) -> None:
        """Spawn a short normal-stage descent gauntlet inside the R=14 central shaft between drums."""
        # The pillars of the room vanish behind the squadron
        for pillar in self.cover_pillars:
            if abs(arc_ahead(self.stronghold_angle, pillar, self.stronghold_radius)) < 60.0:  # noqa: PLR2004
                self.bursts.append(
                    BurstEffect(
                        position=pillar.base + Vec3(0.0, STRONGHOLD_ORBIT_HEIGHT, 0.0),
                        duration=0.6,
                        color=(0.85, 0.62, 0.45, 1.0),
                    )
                )
        self.cover_pillars = []
        self.turrets = []
        # The squadron flies on for a moment to see the boss fall apart, and dives after that
        self._descent_delay = STRONGHOLD_DESCENT_DELAY
        start_angle = self.stronghold_angle - self.player.speed * STRONGHOLD_DESCENT_DELAY / self.stronghold_radius
        arrival_angle = start_angle - STRONGHOLD_DROP_TURNS[next_layer_idx - 1]
        self._build_room_cover(next_layer_idx, arrival_angle)
        self._place_boss(next_layer_idx, arrival_angle)
        self.room_sweep = None
        self.sweep_pause = None
        self.sheltering_pillar_id = 0
        self.obstacles = []
        self.enemies = []
        self.tower_strikes.clear()
        self._descent_start_y = self.stronghold_y
        self._descent_start_radius = self.stronghold_radius
        start_y = self.stronghold_y
        end_y = self.stronghold_layers[next_layer_idx].orbit_y
        start_r = self._descent_start_radius
        end_r = self.stronghold_layers[next_layer_idx].orbit_radius
        dy_total = start_y - end_y
        pitch = STRONGHOLD_DESCENT_PITCH
        total_arc = dy_total / max(0.1, abs(math.sin(pitch)))
        horiz_arc = total_arc * math.cos(pitch)

        def shaft_r_at(frac: float) -> float:
            # Matches the smooth inward-then-outward spiral from upper orbit_radius through R=14 opening to lower layer
            return self._descent_radius(start_r, end_r, frac, dy_total)

        # Cavern rocks placed along the tighter central descent shaft
        rock_layouts = (
            (0.30, -3.4, -1.2, 2.0),
            (0.44, 3.6, 1.5, 2.1),
            (0.58, -1.6, -2.5, 1.9),
            (0.72, 3.2, 0.8, 2.1),
        )
        for idx, (frac, u_off, v_off, radius) in enumerate(rock_layouts):
            r_cur = shaft_r_at(frac)
            ang = start_angle - (horiz_arc * frac) / max(18.0, r_cur)
            y_pos = start_y - dy_total * frac
            f_obs = sample_stronghold_frame(ang, y_pos, pitch, radius=r_cur)
            pos = f_obs.to_world(u_off, v_off)
            scale = Vec3(radius * 1.15, radius * 0.95, radius * 1.05)
            self.obstacles.append(
                Obstacle(
                    s=frac * total_arc,
                    u=u_off,
                    v=v_off,
                    position=pos,
                    radius=radius,
                    half_extents=scale,
                    scale=scale,
                    kind="rock",
                    color=(0.45, 0.30, 0.34, 1.0),
                    yaw=idx * 0.8,
                )
            )

        # Spawn a 4-ship enemy escort formation midway down the central descent shaft
        pattern = "echelon_right" if next_layer_idx == 1 else "diamond"
        mid_frac = 0.50
        mid_r = shaft_r_at(mid_frac)
        mid_ang = start_angle - (horiz_arc * mid_frac) / max(18.0, mid_r)
        mid_y = start_y - dy_total * mid_frac
        f_mid = sample_stronghold_frame(mid_ang, mid_y, pitch, radius=mid_r)
        for idx, (ds, du, dv) in enumerate(ENEMY_FORMATIONS[pattern], start=1):
            ang_m = mid_ang - (ds * math.cos(pitch)) / max(18.0, mid_r)
            y_m = mid_y + ds * math.sin(pitch)
            f_m = sample_stronghold_frame(ang_m, y_m, pitch, radius=mid_r)
            pos_m = f_m.to_world(du, dv)
            self.enemies.append(
                Enemy(
                    enemy_id=100 * next_layer_idx + idx,
                    kind="flank",
                    trigger_s=0.0,
                    base_s=0.0,
                    s=0.0,
                    u=du,
                    v=dv,
                    spawn_u=du,
                    spawn_v=dv,
                    target_u=du,
                    target_v=dv,
                    close_speed=0.0,
                    position=pos_m,
                    facing=f_mid.forward * -1.0,
                    hp=2,
                    alive=True,
                    active=True,
                    entry_t=1.0,
                    fire_timer=1.1 + idx * 0.45,
                    phase=float(next_layer_idx),
                    formation_id=next_layer_idx,
                )
            )

    @staticmethod
    def _descent_radius(start_r: float, end_r: float, progress: float, drop: float) -> float:
        """Return the helix radius of the dive, tight enough to clear both floor openings."""
        f = max(0.0, min(1.0, progress))
        # A long dive falls straight through the middle instead of narrowing and widening more slowly
        reach = min(1.0, STRONGHOLD_SPIRAL_DROP / drop)
        if f < reach * 0.5:
            f /= reach
        elif f > 1.0 - reach * 0.5:
            f = 1.0 - (1.0 - f) / reach
        else:
            f = 0.5
        base_r = start_r + (end_r - start_r) * f
        return base_r - (base_r - STRONGHOLD_SHAFT_RADIUS) * (math.sin(math.pi * f) ** 0.40)

    def _advance_stronghold_path(self, dt: float) -> RailFrame:
        """Advance along the current drum's horizontal circle or central-shaft descent to the next drum."""
        cur_layer = self.stronghold_layers[self.stronghold_layer_idx]
        layer_orbit_r = cur_layer.orbit_radius
        if self._descent_delay > 0.0:
            self._descent_delay = max(0.0, self._descent_delay - dt)
            self.stronghold_pitch += (0.0 - self.stronghold_pitch) * min(1.0, dt * 5.0)
        elif self.stronghold_phase == "descent":
            target_y = cur_layer.orbit_y
            remaining_y = self.stronghold_y - target_y
            total_dy = max(1.0, self._descent_start_y - target_y)
            progress = max(0.0, min(1.0, (self._descent_start_y - self.stronghold_y) / total_dy))
            level = remaining_y <= 0.6  # noqa: PLR2004
            if level and abs(layer_orbit_r - self.stronghold_radius) < 0.5:  # noqa: PLR2004
                self.stronghold_y = target_y
                self.stronghold_pitch = 0.0
                self.stronghold_radius = layer_orbit_r
                self.stronghold_phase = "orbit"
                self.obstacles = []
                self.enemies = []
                self._spawn_layer_boss(self.stronghold_layer_idx)
            elif level:
                # Drift outward onto the track before the fight starts
                self.stronghold_pitch += (0.0 - self.stronghold_pitch) * min(1.0, dt * 4.5)
                drift = (layer_orbit_r - self.stronghold_radius) * min(1.0, dt * 4.0)
                max_drift = STRONGHOLD_JOIN_SPEED * dt
                self.stronghold_radius += max(-max_drift, min(max_drift, drift))
            else:
                flare = min(1.0, remaining_y / 18.0)
                target_pitch = STRONGHOLD_DESCENT_PITCH * max(0.22, flare)
                self.stronghold_pitch += (target_pitch - self.stronghold_pitch) * min(1.0, dt * 4.5)
                # Smoothly spiral inward through the R=14 open central pit & oculus, then out to lower layer's orbit_r
                target_r = self._descent_radius(self._descent_start_radius, layer_orbit_r, progress, total_dy)
                self.stronghold_radius += (target_r - self.stronghold_radius) * min(1.0, dt * 5.0)
        else:
            self.stronghold_pitch += (0.0 - self.stronghold_pitch) * min(1.0, dt * 5.0)
            self.stronghold_y += (cur_layer.orbit_y - self.stronghold_y) * min(1.0, dt * 4.0)
            self.stronghold_radius += (layer_orbit_r - self.stronghold_radius) * min(1.0, dt * 4.0)

        v_horiz = self.player.speed * math.cos(self.stronghold_pitch)
        v_vert = self.player.speed * math.sin(self.stronghold_pitch)
        eff_r = max(18.0, self.stronghold_radius)
        self.stronghold_angle -= (v_horiz / eff_r) * dt
        self.stronghold_y += v_vert * dt
        if self.stronghold_phase == "descent":
            self.stronghold_y = max(cur_layer.orbit_y, self.stronghold_y)

        sec_name = (
            f"DESCENT TO LAYER {self.stronghold_layer_idx + 1}"
            if self.stronghold_phase == "descent"
            else ("SANCTUM CLEARED!" if self.stronghold_cleared else cur_layer.name)
        )
        corridor_u_half = 6.8 if self.stronghold_phase == "descent" else STRONGHOLD_CORRIDOR_U_HALF
        return sample_stronghold_frame(
            self.stronghold_angle,
            self.stronghold_y,
            self.stronghold_pitch,
            sec_name,
            radius=self.stronghold_radius,
            u_half=corridor_u_half,
        )

    def _apply_damage_to_boss_pod(self, pod: BossPod, *, damage: int, from_wingman: bool) -> None:
        boss = self.active_boss
        if boss is not None and boss.alive and (boss.waiting or boss.is_pod_shielded(pod)):
            self.bursts.append(BurstEffect(position=pod.position, duration=0.22, color=(0.42, 0.92, 1.0, 1.0)))
            return
        if boss is not None and boss.alive and boss.kind == "moon_tower":
            if pod.pod_kind == "tower_pillar":
                boss.hp = max(0, boss.hp - damage)
                for other in boss.pods:
                    if other.pod_kind == "tower_pillar":
                        other.hp = boss.hp
                if boss.hp <= 0:
                    boss.alive = False
                    self.moon_cleared = True
                    self.moon_blade_laser = None
                    self.tower_strikes.clear()
                    self.player.kills += 1
                    self.player.score += 2000 if not from_wingman else 1000
                    self._add_wreck("moon_tower", self.moon_tower_base, Mat4(), Vec3(0.0, 0.0, 0.0))
                    # Pillars behind armor cannot be seen
                    visible = [rem for rem in boss.pods if rem.alive and not boss.is_pod_shielded(rem)]
                    for rem in visible:
                        self.bursts.append(
                            BurstEffect(position=rem.position, duration=0.55, color=(1.0, 0.56, 0.22, 1.0))
                        )
                        self._add_tower_part_wreck(rem, boss)
                    for rem in boss.pods:
                        rem.alive = False
                else:
                    self.bursts.append(BurstEffect(position=pod.position, duration=0.22, color=(1.0, 0.62, 0.22, 1.0)))
                return

            pod.hp -= damage
            if pod.hp <= 0:
                pod.alive = False
                self.player.kills += 1
                self._add_tower_part_wreck(pod, boss)
                if pod.pod_kind == "barrier_gen":
                    self.player.score += 180 if not from_wingman else 90
                    self.bursts.append(BurstEffect(position=pod.position, duration=0.42, color=(0.45, 0.96, 1.0, 1.0)))
                    if boss.barrier_group_alive_count(0) == 0:
                        boss.barrier_broken = True
                        self.bursts.append(
                            BurstEffect(
                                position=self.moon_tower_base + Vec3(0.0, 7.8, 5.5),
                                duration=0.70,
                                color=(0.55, 0.98, 1.0, 1.0),
                            )
                        )
                elif pod.pod_kind == "tower_panel":
                    self.player.score += 320 if not from_wingman else 160
                    self.bursts.append(BurstEffect(position=pod.position, duration=0.58, color=(1.0, 0.68, 0.28, 1.0)))
                elif pod.pod_kind == "laser_cannon":
                    self.player.score += 400 if not from_wingman else 200
                    self.bursts.append(BurstEffect(position=pod.position, duration=0.64, color=(1.0, 0.30, 0.18, 1.0)))
                    self.tower_strikes = [s for s in self.tower_strikes if s.source_pod_id != pod.pod_id]
                    if pod.vertex_index == 0:
                        self.moon_blade_laser = None
            else:
                self.bursts.append(BurstEffect(position=pod.position, duration=0.18, color=(0.72, 0.88, 1.0, 1.0)))
            return

        pod.hp -= damage
        if pod.hp <= 0:
            pod.alive = False
            self.player.kills += 1
            if boss is not None and boss.alive and boss.kind == "asteroid_mining":
                if pod.pod_kind == "barrier_gen":
                    self.player.score += 150 if not from_wingman else 75
                    burst = BurstEffect(position=pod.position, duration=0.40, color=(0.45, 0.96, 1.0, 1.0))
                    self.bursts.append(burst)
                    self._add_mining_wreck(pod, boss, burst)
                    if boss.barrier_group_alive_count(pod.barrier_group) == 0:
                        # Shatter burst on the newly exposed Mining Robot or Mass Driver
                        for unit in boss.pods:
                            if unit.pod_kind in ("mining_robot", "mass_driver") and (
                                unit.barrier_group == pod.barrier_group
                            ):
                                self.bursts.append(
                                    BurstEffect(position=unit.position, duration=0.68, color=(0.55, 0.98, 1.0, 1.0))
                                )
                                break
                else:
                    self.player.score += 650 if not from_wingman else 325
                    burst = BurstEffect(position=pod.position, duration=0.65, color=(1.0, 0.45, 0.20, 1.0))
                    self.bursts.append(burst)
                    self._add_mining_wreck(pod, boss, burst)
                    if pod.pod_kind == "mining_robot":
                        self._spawn_mining_robot_crabs(pod.position)
                    boss.hp = sum(
                        max(0, u.hp) for u in boss.pods if u.alive and u.pod_kind in ("mining_robot", "mass_driver")
                    )
                    if boss.hp <= 0:
                        boss.alive = False
                        self.asteroid_cleared = True
                        self.asteroid_clear_age = 0.0
                        cur_f = self.rail.sample(self.player.s)
                        rel_ast = boss.asteroid_pos - cur_f.position
                        self._asteroid_evade_start_u = rel_ast.dot(cur_f.right)
                        self._asteroid_evade_start_v = rel_ast.dot(cur_f.up)
                        # Veer away from whichever side the giant asteroid currently sits on
                        self.asteroid_evade_sign = -1.0 if self._asteroid_evade_start_u >= 0.0 else 1.0
                        self.player.score += 1500
                        for rem in boss.pods:
                            if rem.alive:
                                rem.alive = False
                                burst = BurstEffect(rem.position, duration=0.42, color=(0.50, 0.95, 1.0, 1.0))
                                self.bursts.append(burst)
                                self._add_mining_wreck(rem, boss, burst)
                        for rock in self.boss_rocks:
                            if rock.alive:
                                rock.alive = False
                                self.bursts.append(
                                    BurstEffect(position=rock.position, duration=0.42, color=(1.0, 0.64, 0.26, 1.0))
                                )
            elif boss is not None and boss.alive and boss.kind == "siege_mortar":
                self.player.score += 300 if not from_wingman else 150
                shape = "siege_reserve" if pod.pod_kind == "reserve_mortar" else "siege_mortar"
                self._add_wreck(shape, pod.position, Mat4(), Vec3(0.0, 0.0, 0.0), tint=worn_tint(pod))
                self.bursts.append(BurstEffect(position=pod.position, duration=0.55, color=(1.0, 0.62, 0.24, 1.0)))
                if not boss.has_active_barrier:
                    boss.barrier_broken = True
                    self.bursts.append(BurstEffect(position=boss.position, duration=0.70, color=(1.0, 0.86, 0.5, 1.0)))
            elif boss is not None and boss.alive and boss.kind == "beacon_carrier":
                self.player.score += 250 if not from_wingman else 120
                drift = self.player.forward * self.player.speed  # The boss keeps its distance from the squadron
                self.bursts.append(
                    BurstEffect(position=pod.position, duration=0.45, color=(0.45, 0.96, 1.0, 1.0), velocity=drift)
                )
                self._add_generator_wreck(pod, boss, drift)
                if not boss.has_active_barrier and not boss.barrier_broken:
                    boss.barrier_broken = True
                    boss.beacon_launch_timer = 0.85
                    self.bursts.append(BurstEffect(position=boss.position, duration=0.70, color=(0.55, 0.98, 1.0, 1.0)))
            else:
                self.player.score += 250 if not from_wingman else 120
                self.bursts.append(BurstEffect(position=pod.position, duration=0.45, color=(1.0, 0.65, 0.22, 1.0)))
                if pod is not self.supply_carrier or self.stage_cleared:  # That one falls apart into voxels on the spot
                    self._add_stronghold_wreck(
                        "boss_pod", pod.position, self.facing_player_orientation(pod.position), worn_tint(pod)
                    )
                self._count_kill(pod, self.player.forward * -1.0)
                if boss is not None and boss.alive:
                    # Destroying a Stronghold pod deals bonus stagger damage to the boss core
                    self._apply_damage_to_boss(boss, damage=2, from_wingman=from_wingman)
        else:
            if boss is not None and boss.alive and boss.kind == "asteroid_mining":
                boss.hp = sum(
                    max(0, u.hp) for u in boss.pods if u.alive and u.pod_kind in ("mining_robot", "mass_driver")
                )
            self.bursts.append(BurstEffect(position=pod.position, duration=0.18, color=(0.55, 0.95, 1.0, 1.0)))

    def _apply_damage_to_boss(self, boss: DomeBoss, *, damage: int, from_wingman: bool) -> None:
        if not boss.alive:
            return
        if boss.waiting:
            self.bursts.append(BurstEffect(position=boss.position, duration=0.22, color=(0.42, 0.92, 1.0, 1.0)))
            return
        if boss.has_active_barrier:
            # Octahedral barrier absorbs hits to the core until all 6 vertex generators are destroyed
            self.bursts.append(BurstEffect(position=boss.position, duration=0.22, color=(0.42, 0.92, 1.0, 1.0)))
            return
        boss.hp = max(0, boss.hp - damage)
        if boss.hp <= 0:
            boss.alive = False
            self.player.kills += 1
            self.player.score += (
                1500
                if boss.kind in ("beacon_carrier", "hull_parasite", "siege_mortar")
                else 1000 * (boss.layer_index + 1)
            )
            for pod in boss.pods:
                if pod.alive:
                    pod.alive = False
                    self.bursts.append(BurstEffect(position=pod.position, duration=0.50, color=(1.0, 0.60, 0.20, 1.0)))
                    if boss.kind == "dome":
                        self._add_stronghold_wreck(
                            "boss_pod", pod.position, self.facing_player_orientation(pod.position), worn_tint(pod)
                        )
            self.bursts.append(BurstEffect(position=boss.position, duration=0.65, color=(1.0, 0.35, 0.22, 1.0)))
            if boss.kind == "dome":
                self._add_stronghold_wreck(
                    STRONGHOLD_BOSS_SHAPES[boss.layer_index],
                    boss.position,
                    self.stronghold_boss_orientation(boss),
                    (1.0, 1.0, 1.0),
                )
            self.tower_strikes.clear()

            if boss.kind == "beacon_carrier":
                self.space_cleared = True
                p = self.player
                self._add_wreck(
                    "boss",
                    boss.position,
                    carrier_orientation(p.right, p.up, p.forward, boss.spin, boss.radius),
                    p.forward * p.speed,  # It kept its distance from the squadron
                )
                for beacon in self.beacons:
                    if beacon.is_launched and beacon.alive:
                        beacon.alive = False
                        self.bursts.append(
                            BurstEffect(position=beacon.position, duration=0.40, color=(1.0, 0.72, 0.28, 1.0))
                        )
                        self._add_beacon_wreck(beacon)
            elif boss.kind == "asteroid_mining":
                self.asteroid_cleared = True
                for rock in self.boss_rocks:
                    if rock.alive:
                        rock.alive = False
                        self.bursts.append(
                            BurstEffect(position=rock.position, duration=0.42, color=(1.0, 0.64, 0.26, 1.0))
                        )
            elif boss.kind == "hull_parasite":
                self.fleet_cleared = True
                self._add_wreck("leech", *leech_placement(boss), Vec3(0.0, 0.0, 0.0))
                host = next((c for c in self.station_cylinders if c.carries_boss), None)
                self._mount_last_wreck_on_hull(host.cylinder_id if host is not None else 0)
            elif boss.kind == "siege_mortar":
                self.projectiles = [proj for proj in self.projectiles if proj.friendly]
                # All of the fortress falls into the shaft, which it opens to the squadron
                ground = boss.position - Vec3(0.0, SIEGE_BOSS_CORE_HEIGHT, 0.0)
                self._add_wreck("siege_fortress", ground, Mat4(), Vec3(0.0, 0.0, 0.0))
                self._add_wreck("siege_core", boss.position, Mat4(), Vec3(0.0, 0.0, 0.0))
            elif self.stronghold_layer_idx + 1 < len(self.stronghold_layers):
                self.stronghold_layer_idx += 1
                self.stronghold_phase = "descent"
                self._spawn_descent_gauntlet(self.stronghold_layer_idx)
            else:
                self.stronghold_phase = "cleared"
                self.stronghold_cleared = True
        else:
            color = (0.55, 0.95, 1.0, 1.0) if not from_wingman else (0.55, 0.95, 0.72, 1.0)
            self.bursts.append(BurstEffect(position=boss.position, duration=0.18, color=color))

    def _update_space_boss(self, dt: float, frame: RailFrame) -> None:
        """Spawn and drive the Stage 1 Beacon-Layer Mothership (octahedral barrier + kinetic beacons)."""
        if self.stage != "space":
            return

        if not self.space_boss_spawned and self.player.s >= self.rail.total_length * SPACE_BOSS_TRIGGER_FRAC:
            self.space_boss_spawned = True
            anchor = frame.position + frame.forward * SPACE_BOSS_ENTRY_AHEAD + frame.up * (self.ring_center_v * 0.48)
            self.active_boss = build_space_beacon_carrier(anchor, frame)

        boss = self.active_boss
        if boss is None or not boss.alive or boss.kind != "beacon_carrier":
            return

        # Smoothly glide the Beacon Carrier out of deep space fog into combat distance (48m)
        boss.approach_age += dt
        t_app = min(1.0, boss.approach_age / SPACE_BOSS_APPROACH_TIME)
        ease_app = 1.0 - (1.0 - t_app) ** 3
        boss.approach_ahead = SPACE_BOSS_ENTRY_AHEAD + (SPACE_BOSS_AHEAD - SPACE_BOSS_ENTRY_AHEAD) * ease_app

        boss.spin += dt * (0.72 if boss.has_active_barrier else 1.25)
        weave_scale = ease_app
        weave_u = math.sin(self.elapsed * 0.65) * 4.2 * weave_scale
        weave_v = self.ring_center_v * 0.48 + math.cos(self.elapsed * 0.52) * 2.4 * weave_scale
        boss.position = (
            frame.position + frame.forward * boss.approach_ahead + frame.right * weave_u + frame.up * weave_v
        )

        # Place the 6 barrier generators on the exact rotated vertices of the octahedron
        bx, by, bz = compute_barrier_basis(frame.right, frame.up, frame.forward, boss.spin)
        for pod in boss.pods:
            if not pod.alive:
                continue
            ld = pod.local_dir if pod.local_dir is not None else Vec3(1.0, 0.0, 0.0)
            pod.position = boss.position + (bx * ld.x + by * ld.y + bz * ld.z) * boss.barrier_radius

        # Phase 1: Fire coordinated 3-shot lined-up bursts from the mothership's 4 horns (alternating pairs)
        if boss.has_active_barrier and not boss.is_approaching:
            horns = compute_beacon_carrier_horn_positions(
                boss.position,
                boss.radius,
                boss.spin,
                frame.right,
                frame.up,
                frame.forward,
            )
            if boss.horn_burst_left > 0:
                boss.horn_burst_timer -= dt
                if boss.horn_burst_timer <= 0.0:
                    for horn_idx, shot_dir in boss.horn_burst_dirs:
                        self.projectiles.append(
                            Projectile(
                                position=horns[horn_idx] + shot_dir * 0.6,
                                velocity=shot_dir * ENEMY_SHOT_SPEED,
                                friendly=False,
                                ttl=3.8,
                                radius=0.45,
                            )
                        )
                    boss.horn_burst_left -= 1
                    if boss.horn_burst_left > 0:
                        boss.horn_burst_timer = SPACE_BOSS_HORN_BURST_STEP
            else:
                boss.fire_timer -= dt
                if boss.fire_timer <= 0.0:
                    pair = (0, 2) if boss.horn_pair_idx % 2 == 0 else (1, 3)
                    boss.horn_pair_idx += 1
                    lead_target = self.player.world_pos + self.player.forward * 5.0
                    boss.horn_burst_dirs = []
                    for horn_idx in pair:
                        to_p = lead_target - horns[horn_idx]
                        dist = to_p.length()
                        if dist > 1e-4:  # noqa: PLR2004
                            shot_dir = to_p * (1.0 / dist)
                            boss.horn_burst_dirs.append((horn_idx, shot_dir))
                            self.projectiles.append(
                                Projectile(
                                    position=horns[horn_idx] + shot_dir * 0.6,
                                    velocity=shot_dir * ENEMY_SHOT_SPEED,
                                    friendly=False,
                                    ttl=3.8,
                                    radius=0.45,
                                )
                            )
                    boss.horn_burst_left = SPACE_BOSS_HORN_BURST_COUNT - 1
                    boss.horn_burst_timer = SPACE_BOSS_HORN_BURST_STEP
                    boss.fire_timer = SPACE_BOSS_HORN_INTERVAL

        # Phase 2: Once all 6 barrier generators are gone, launch stored beacons as kinetic mass weapons!
        if not boss.has_active_barrier:
            boss.horn_burst_left = 0
            boss.horn_burst_dirs.clear()
            if not boss.barrier_broken:
                boss.barrier_broken = True
                boss.beacon_launch_timer = 0.85
            boss.beacon_launch_timer -= dt
            if boss.beacon_launch_timer <= 0.0:
                self._launch_boss_beacons(boss, frame)
                enraged = boss.hp <= boss.max_hp // 2
                boss.beacon_launch_timer = 1.45 if enraged else 1.80

    def _launch_boss_beacons(self, boss: DomeBoss, frame: RailFrame) -> None:
        """Eject spinning stored beacons as kinetic mass-weapon projectiles toward the formation."""
        enraged = boss.hp <= boss.max_hp // 2
        count = 3 if enraged else 2
        boss.beacon_volley_count += 1
        muzzle = boss.position - frame.forward * (boss.radius + 1.2)
        offsets = (
            (0.0, 0.0),
            (-7.5 if boss.beacon_volley_count % 2 == 0 else 7.5, -4.5),
            (7.5 if boss.beacon_volley_count % 2 == 0 else -7.5, -2.0),
        )
        for idx in range(count):
            du, dv = offsets[idx]
            # Aim near the player's future flight plane (accounting for player forward motion)
            intercept = (
                self.player.world_pos + frame.forward * (self.player.speed * 0.60) + frame.right * du + frame.up * dv
            )
            to_target = intercept - muzzle
            dist = to_target.length()
            if dist < 1e-4:  # noqa: PLR2004
                continue
            vel = to_target * (SPACE_BOSS_BEACON_SPEED / dist)
            self._next_beacon_id += 1
            self.beacons.append(
                Beacon(
                    beacon_id=self._next_beacon_id,
                    s=self.player.s + SPACE_BOSS_AHEAD,
                    u=0.0,
                    v=0.0,
                    position=muzzle + frame.right * ((idx - 0.5 * (count - 1)) * 1.4),
                    radius=2.0,
                    hp=2,
                    alive=True,
                    spin=idx * 1.1,
                    is_launched=True,
                    velocity=vel,
                    ttl=5.5,
                )
            )
        self.bursts.append(BurstEffect(position=muzzle, duration=0.32, color=(1.0, 0.70, 0.22, 1.0)))

    def _update_asteroid_boss(self, dt: float, frame: RailFrame) -> None:
        """Spawn and drive the Stage 2 Boss: colossal off-screen asteroid with Pyramid, Mining Robot & Mass Driver."""
        if self.stage != "asteroid":
            return

        if not self.asteroid_boss_spawned and self.player.s >= ASTEROID_BOSS_TRIGGER_S:
            self.asteroid_boss_spawned = True
            self.active_boss = build_asteroid_mining_boss(frame)

        boss = self.active_boss
        if boss is None or boss.kind != "asteroid_mining":
            return

        if not boss.alive:
            # Keep the colossal asteroid in space while the formation banks & changes course to fly around it
            self.asteroid_clear_age += dt
            phase = min(1.0, self.asteroid_clear_age / ASTEROID_BOSS_FLYBY_DURATION)
            self.asteroid_evade_turn = math.sin(math.pi * phase) ** 0.85 if phase < 1.0 else 0.0
            ahead = ASTEROID_BOSS_CENTER_AHEAD - 260.0 * (phase**2.0)
            evade_u = self._asteroid_evade_start_u - self.asteroid_evade_sign * 210.0 * (phase**1.1)
            evade_v = self._asteroid_evade_start_v - 34.0 * (phase**1.1)
            boss.asteroid_pos = frame.position + frame.forward * ahead + frame.right * evade_u + frame.up * evade_v
            self._carry_mounted_effects(boss, frame)
            return

        # Glide slowly in from off-screen right, then smoothly trace a circle on screen
        # so both the Mining Robot and Mass Driver periodically sweep right into the player's movement zone
        boss.approach_age += dt
        t_app = min(1.0, boss.approach_age / ASTEROID_BOSS_APPROACH_TIME)
        ease = 1.0 - (1.0 - t_app) ** 3
        orbit_time = max(0.0, boss.approach_age - ASTEROID_BOSS_APPROACH_TIME * 0.85)
        orbit_angle = orbit_time * ASTEROID_BOSS_ORBIT_SPEED
        target_u = math.cos(orbit_angle) * ASTEROID_BOSS_ORBIT_RADIUS
        target_v = math.sin(orbit_angle) * ASTEROID_BOSS_ORBIT_RADIUS
        cur_u = ASTEROID_BOSS_ENTRY_U + (target_u - ASTEROID_BOSS_ENTRY_U) * ease
        cur_v = target_v * ease

        boss.asteroid_pos = (
            frame.position + frame.forward * ASTEROID_BOSS_CENTER_AHEAD + frame.right * cur_u + frame.up * cur_v
        )
        self._carry_mounted_effects(boss, frame)

        def mount_world(off: Vec3) -> Vec3:
            return boss.asteroid_pos + frame.right * off.x + frame.up * off.y + frame.forward * off.z

        robot_pos = mount_world(ASTEROID_BOSS_ROBOT_OFFSET)
        driver_pos = mount_world(ASTEROID_BOSS_DRIVER_OFFSET)
        boss.position = (robot_pos + driver_pos) * 0.5
        boss.spin += dt * 0.6

        unit_centers = {0: robot_pos, 1: driver_pos}
        for pod in boss.pods:
            if pod.pod_kind == "mining_robot":
                pod.position = robot_pos
            elif pod.pod_kind == "mass_driver":
                pod.position = driver_pos
            elif pod.pod_kind == "barrier_gen" and pod.local_dir is not None:
                c = unit_centers.get(pod.barrier_group, boss.position)
                ld = pod.local_dir
                pod.position = (
                    c
                    + frame.right * (ld.x * pod.barrier_xy)
                    + frame.up * (ld.y * pod.barrier_xy)
                    - frame.forward * (ld.z * pod.barrier_z)
                )

        if boss.is_approaching:
            boss.mass_driver_charge = 0.0
            return

        # Mining Robot lobs slow boulders; Mass Driver charges and fires high-speed rocks while alive
        driver_alive = False
        for pod in boss.pods:
            if not pod.alive:
                continue
            if pod.pod_kind == "mining_robot":
                pod.fire_timer -= dt
                if pod.fire_timer <= 0.0:
                    self._launch_boss_rock(pod.position, frame, fast=False)
                    pod.fire_timer = ASTEROID_BOSS_SLOW_ROCK_INTERVAL
            elif pod.pod_kind == "mass_driver":
                driver_alive = True
                pod.fire_timer -= dt
                if pod.fire_timer <= ASTEROID_BOSS_DRIVER_CHARGE_TIME:
                    boss.mass_driver_charge = max(
                        0.0,
                        min(1.0, 1.0 - pod.fire_timer / ASTEROID_BOSS_DRIVER_CHARGE_TIME),
                    )
                else:
                    boss.mass_driver_charge = 0.0
                if pod.fire_timer <= 0.0:
                    self._launch_boss_rock(pod.position, frame, fast=True)
                    boss.mass_driver_charge = 0.0
                    pod.fire_timer = ASTEROID_BOSS_FAST_ROCK_INTERVAL
        if not driver_alive:
            boss.mass_driver_charge = 0.0

    def _spawn_mining_robot_crabs(self, origin: Vec3) -> None:
        """Launch 4 normal-sized 6-legged crab hoppers from underneath the destroyed giant Mining Robot."""
        frame = self.rail.sample(self.player.s)
        next_id = max((e.enemy_id for e in self.enemies), default=0) + 1
        # (spawn_du, spawn_dv, target_du, target_dv, flight_time)
        layouts: tuple[tuple[float, float, float, float, float], ...] = (
            (-1.5, -1.3, 0.0, 0.0, 1.55),
            (1.5, -1.3, 2.6, 1.2, 1.75),
            (-1.3, 1.2, -2.6, 1.4, 1.95),
            (1.3, 1.2, 0.0, -2.2, 2.15),
        )
        for idx, (sdu, sdv, tdu, tdv, flight_time) in enumerate(layouts):
            spawn_pos = origin + frame.right * sdu + frame.up * sdv - frame.forward * 0.6
            future_s = min(self.rail.total_length - 2.0, self.player.s + self.player.speed * flight_time)
            intercept = self.rail.sample(future_s).to_world(self.player.u + tdu, self.player.v + tdv)
            v_crab = (intercept - spawn_pos) * (1.0 / flight_time)
            rel_vel = v_crab - self.player.forward * self.player.speed
            facing = rel_vel.normalize() if rel_vel.length() > 1e-4 else frame.forward * -1.0  # noqa: PLR2004
            self.enemies.append(
                Enemy(
                    enemy_id=next_id + idx,
                    kind="crab",
                    trigger_s=self.player.s,
                    base_s=self.player.s + ASTEROID_BOSS_CENTER_AHEAD,
                    s=self.player.s + (spawn_pos - self.player.world_pos).dot(self.player.forward),
                    u=sdu,
                    v=sdv,
                    spawn_u=sdu,
                    spawn_v=sdv,
                    target_u=tdu,
                    target_v=tdv,
                    close_speed=0.0,
                    position=spawn_pos,
                    facing=facing,
                    radius=CRAB_RADIUS,
                    hp=1,
                    max_hp=1,
                    alive=True,
                    active=True,
                    fire_timer=999.0,
                    phase=float(idx * 1.1),
                    formation_id=0,
                    host_meteor_id=0,
                    crab_state="leaping",
                    crab_velocity=v_crab,
                    crab_leap_age=0.0,
                )
            )

    def _launch_boss_rock(self, origin: Vec3, frame: RailFrame, *, fast: bool) -> None:
        """Hurl a slow boulder (Mining Robot) or high-speed rock (Mass Driver) toward the player."""
        muzzle = origin - frame.forward * (5.2 if fast else 3.2)
        rel_speed = ASTEROID_BOSS_FAST_ROCK_REL_SPEED if fast else ASTEROID_BOSS_SLOW_ROCK_REL_SPEED
        # Aim toward the player's current screen-plane slot while matching player forward travel speed
        to_target = self.player.world_pos - muzzle
        dist = to_target.length()
        if dist < 1e-4:  # noqa: PLR2004
            return
        rel_dir = to_target * (1.0 / dist)
        world_vel = frame.forward * self.player.speed + rel_dir * rel_speed
        self._next_boss_rock_id += 1
        self.boss_rocks.append(
            BossRock(
                rock_id=self._next_boss_rock_id,
                position=muzzle,
                velocity=world_vel,
                radius=1.45 if fast else 2.45,
                hp=1 if fast else 2,
                fast=fast,
                ttl=4.5 if fast else 7.5,
                spin_x=3.8 if fast else 1.1,
                spin_y=4.4 if fast else 1.5,
            )
        )
        flash_col = (0.45, 0.96, 1.0, 1.0) if fast else (1.0, 0.72, 0.28, 1.0)
        self.bursts.append(BurstEffect(position=muzzle, duration=0.28, color=flash_col))

    def _apply_damage_to_boss_rock(self, rock: BossRock, *, damage: int, from_wingman: bool) -> None:
        rock.hp -= damage
        if rock.hp <= 0:
            rock.alive = False
            self.player.score += (160 if rock.fast else 120) if not from_wingman else 60
            burst_col = (1.0, 0.78, 0.36, 1.0) if rock.fast else (0.78, 0.62, 0.46, 1.0)
            self.bursts.append(BurstEffect(position=rock.position, duration=0.38, color=burst_col))
        else:
            self.bursts.append(BurstEffect(position=rock.position, duration=0.18, color=(0.85, 0.76, 0.62, 1.0)))

    def _update_boss_rocks(self, dt: float) -> None:
        kept: list[BossRock] = []
        for rock in self.boss_rocks:
            if not rock.alive:
                continue
            rock.ttl -= dt
            if rock.ttl <= 0.0:
                continue
            rock.position = rock.position + rock.velocity * dt
            rock.rot_x += rock.spin_x * dt
            rock.rot_y += rock.spin_y * dt
            if (rock.position - self.player.world_pos).dot(self.player.forward) < -22.0:  # noqa: PLR2004
                continue
            kept.append(rock)
        self.boss_rocks = kept

    def _update_stronghold_stage(self, dt: float, frame: RailFrame) -> None:
        """Update the active dome boss, orbiting pods, final boss laser strikes, and descent escorts."""
        if self.stage != "stronghold":
            return

        for pillar in self.cover_pillars:
            if pillar.retracting:
                pillar.rise = max(0.0, pillar.rise - dt / GUN_COLUMN_RETRACT_TIME)
            else:
                pillar.rise = min(1.0, pillar.rise + dt / COVER_RISE_TIME)

        # Keep player safely above the current dome floor during orbit
        if self.stronghold_phase != "descent":
            floor_y = self.stronghold_layers[self.stronghold_layer_idx].floor_y
            min_v = (floor_y + STRONGHOLD_FLOOR_CLEARANCE) - frame.position.y
            if self.player.v < min_v:
                self.player.v = min_v
                self.player.offset_v = self.player.v - self.player.base_v
                self._update_player_frame(frame)

        self._update_shaft_guns(dt)

        # Advance any telegraphed laser strikes of the final boss and the guns on the shaft wall
        if self.tower_strikes:
            rem_strikes: list[TowerLaserStrike] = []
            for strike in self.tower_strikes:
                strike.age += dt
                if strike.source_turret_id == 0 and self.active_boss is not None and self.active_boss.alive:
                    strike.origin = self.active_boss.position
                strike.target_pos = frame.to_world(strike.u, strike.v)
                if strike.is_done:
                    continue
                if strike.is_firing:
                    beam_geom = compute_moon_beam_geometry(
                        strike.origin,
                        strike.target_pos,
                        self.player.world_pos,
                        self.player.forward,
                        clip_terrain=False,
                    )
                    plane_hit = (
                        beam_geom.plane_hit
                        if beam_geom is not None and beam_geom.plane_hit is not None
                        else strike.target_pos
                    )
                    beam_end = beam_geom.beam_end if beam_geom is not None else strike.target_pos
                    if not strike.burst_spawned:
                        strike.burst_spawned = True
                        self.bursts.append(BurstEffect(position=plane_hit, duration=0.45, color=(1.0, 0.28, 0.20, 1.0)))
                    if not strike.hit_player:
                        dist_z = (self.player.world_pos - plane_hit).length()
                        beam_d = _point_to_segment_distance(self.player.world_pos, strike.origin, beam_end)
                        shielded = cover_between(strike.origin, self.player.world_pos, self.cover_pillars) is not None
                        if not shielded and (dist_z <= strike.radius + PLAYER_RADIUS or beam_d <= strike.radius * 0.55):
                            strike.hit_player = True
                            self._damage_player("laser" if strike.source_turret_id == 0 else "wall laser")
                rem_strikes.append(strike)
            self.tower_strikes = rem_strikes

        if self.active_boss is None or not self.active_boss.alive:
            self.room_sweep = None
            self.sweep_pause = None
            return

        boss = self.active_boss
        if not boss.waiting:
            self._update_room_sweep(dt, boss, frame)
            self._update_gun_columns(dt, boss)
        layer = self.stronghold_layers[boss.layer_index]
        boss.spin += dt * (1.1 + boss.layer_index * 0.28)

        # Position boss centered straight ahead along the player's curving orbit sightline
        if boss.waiting:
            boss_angle = self._boss_wait_angle
        else:
            self._boss_lag -= self._boss_lag * min(1.0, dt / STRONGHOLD_BOSS_START_TIME)
            boss_angle = self.stronghold_angle - layer.boss_arc / layer.orbit_radius + self._boss_lag
        b_frame = sample_stronghold_frame(boss_angle, layer.orbit_y, 0.0, layer.name, radius=layer.orbit_radius)
        base_u = (layer.boss_arc * layer.boss_arc) / (2.0 * layer.orbit_radius) * 0.40
        if self.room_sweep is None:
            weave_u = base_u + math.sin(self.elapsed * (0.95 + boss.layer_index * 0.18)) * 3.0
            weave_u = find_clear_offset(
                self.cover_pillars, boss_angle, layer.orbit_radius, weave_u, boss.radius + 1.6, 14.0
            )
            self._boss_u += (weave_u - self._boss_u) * min(1.0, dt * 3.2)
        boss.position = b_frame.to_world(self._boss_u, self._boss_height(boss.layer_index))
        # Pull the pods in while the boss squeezes past a pillar
        near_pillar = any(
            abs(arc_ahead(boss_angle, p, layer.orbit_radius)) < p.outer_radius + layer.pod_orbit_radius
            for p in self.cover_pillars
            if abs(p.u) < STRONGHOLD_CORRIDOR_U_HALF
        )
        pod_reach = boss.radius + 1.3 if near_pillar else layer.pod_orbit_radius

        # Orbit boss pods around the core in the plane facing the player so all are multi-lockable
        for pod in boss.pods:
            if not pod.alive:
                continue
            p_ang = pod.angle_offset + boss.spin * STRONGHOLD_POD_TURN
            pod.orbit_radius += (pod_reach - pod.orbit_radius) * min(1.0, dt * 4.0)
            pod.position = (
                boss.position
                + b_frame.right * (math.cos(p_ang) * pod.orbit_radius)
                + b_frame.up * (math.sin(p_ang) * pod.orbit_radius)
            )
            if boss.waiting:
                continue
            if self.room_sweep is not None or self.sweep_pause is not None:
                continue  # All power goes into the sweep
            pod.fire_timer -= dt
            if pod.fire_timer <= 0.0:
                to_p = self.player.world_pos - pod.position
                dist = to_p.length()
                if dist > 1e-4:  # noqa: PLR2004
                    d_vec = to_p * (1.0 / dist)
                    self.projectiles.append(
                        Projectile(
                            position=pod.position + d_vec * (pod.radius + 0.5),
                            velocity=d_vec * STRONGHOLD_SHOT_SPEED,
                            friendly=False,
                            ttl=3.6,
                            radius=0.45,
                            source="pod shot",
                        )
                    )
                pod.fire_timer = 3.4 - boss.layer_index * 0.15

        # Boss core burst fire
        if boss.waiting or self.room_sweep is not None or self.sweep_pause is not None:
            return
        boss.fire_timer -= dt
        if boss.fire_timer <= 0.0:
            to_p = (self.player.world_pos + self.player.forward * 6.0) - boss.position
            dist = to_p.length()
            if dist > 1e-4:  # noqa: PLR2004
                base_dir = to_p * (1.0 / dist)
                spread_offsets = (-0.16, 0.0, 0.16) if boss.layer_index >= 1 else (-0.12, 0.12)
                for off in spread_offsets:
                    shot_dir = (base_dir + b_frame.right * off).normalize()
                    self.projectiles.append(
                        Projectile(
                            position=boss.position + shot_dir * (boss.radius + 0.6),
                            velocity=shot_dir * STRONGHOLD_SHOT_SPEED,
                            friendly=False,
                            ttl=3.6,
                            radius=0.52,
                            source="boss shot",
                        )
                    )
            boss.fire_timer = 2.5 - boss.layer_index * 0.2

        # Final Boss (Layer 3): periodic telegraphed core laser strike projected onto player's plane
        if boss.layer_index == 2:  # noqa: PLR2004
            self._fire_shaft_lasers(dt, frame)
            boss.laser_timer -= dt
            if boss.laser_timer <= 0.0 and all(s.source_turret_id != 0 for s in self.tower_strikes):
                t_pos = frame.to_world(self.player.u, self.player.v)
                self.tower_strikes.append(
                    TowerLaserStrike(
                        strike_id=self._next_strike_id,
                        ridge_id=0,
                        origin=boss.position,
                        target_pos=t_pos,
                        s=0.0,
                        u=self.player.u,
                        v=self.player.v,
                        radius=3.4,
                    )
                )
                self._next_strike_id += 1
                boss.laser_timer = 4.6

    def _update_lasers(self, dt: float) -> None:
        alive_lasers: list[LaserBeam] = []
        for beam in self.lasers:
            beam.age += dt
            if beam.age < beam.duration:
                alive_lasers.append(beam)
        self.lasers = alive_lasers

    def _apply_damage_to_beacon(self, beacon: Beacon, *, damage: int, from_wingman: bool) -> None:
        beacon.hp -= damage
        if beacon.hp <= 0:
            beacon.alive = False
            self.player.beacons_destroyed += 1
            self.player.score += 200 if not from_wingman else 100
            # Large enough to show around the rock
            burst = BurstEffect(position=beacon.position, duration=0.6, color=(1.0, 0.80, 0.30, 1.0))
            self.bursts.append(burst)
            if beacon is not self.supply_carrier or self.stage_cleared:
                burst.velocity = beacon.velocity
                self._add_beacon_wreck(beacon)
            self._count_kill(beacon, self.player.forward * -1.0)
        else:
            self.bursts.append(BurstEffect(position=beacon.position, duration=0.20, color=(0.55, 0.95, 1.0, 1.0)))

    def _count_kill(self, source: SupplyCarrier, facing: Vec3) -> None:
        """Count an enemy shot down, and repair the player at once if it was the marked supply carrier."""
        if self.stage_cleared or self.mission_failed:
            return
        if source is not self.supply_carrier:
            self._kills_until_supply -= 1
            return
        self.supply_carrier = None
        self._kills_until_supply = self._rng.randint(*SUPPLY_KILLS)
        self._supply_mark_delay = SUPPLY_INTERVAL
        self.supplies_taken += 1
        max_hp = 1 if isinstance(source, MoonTank) else 2 if isinstance(source, Beacon) else source.max_hp
        p = self.player
        p.hp = min(p.max_hp, p.hp + (SUPPLY_HEAL_SMALL if max_hp <= 1 else SUPPLY_HEAL))
        self.voxel_bursts.append(VoxelBurst(kind=_supply_kind(source), facing=facing, position=source.position))

    def _update_supply_carrier(self, dt: float) -> None:
        """Mark the enemy that repairs the player next."""
        self._supply_mark_delay = max(0.0, self._supply_mark_delay - dt)
        if self.stage_cleared:
            self.supply_carrier = None
            return
        current = self.supply_carrier
        if current is not None:
            if current.alive and self._is_in_supply_range(current.position):
                return  # The marker never moves to another enemy while this one is around, or it would hop along a chain
            self.supply_carrier = None
            self._supply_mark_delay = SUPPLY_MARK_DELAY
        if self._kills_until_supply > 0 or self._supply_mark_delay > 0.0:
            return
        p = self.player
        best_aside = math.inf
        for source in self._supply_candidates():
            rel = source.position - p.world_pos
            ahead = rel.dot(p.forward)
            aside = (rel - p.forward * ahead).length()
            # One near the line of flight is the easiest to aim at, and those already close are gone too soon
            if (
                ahead >= SUPPLY_NEW_MARK_AHEAD
                and aside < best_aside
                and self._is_in_supply_range(source.position)
                and cover_between(p.world_pos, source.position, self.cover_pillars) is None
            ):
                best_aside = aside
                self.supply_carrier = source

    def _is_in_supply_range(self, position: Vec3) -> bool:
        """Return True if an enemy is ahead and near enough to be, or stay, the supply carrier."""
        p = self.player
        rel = position - p.world_pos
        ahead = rel.dot(p.forward)
        return (
            SUPPLY_MARK_AHEAD[0] <= ahead <= SUPPLY_MARK_AHEAD[1]
            and (rel - p.forward * ahead).length() <= SUPPLY_MARK_ASIDE
        )

    def _supply_candidates(self) -> Iterator[SupplyCarrier]:
        """Yield the enemies the player can see and shoot now, except those a missile is about to hit."""
        chased = {(missile.target_kind, missile.target_id) for missile in self.missiles}
        for enemy in self.enemies:
            if (
                enemy.alive
                and enemy.active
                and ("enemy", enemy.enemy_id) not in chased
                and not self._is_enemy_occluded_by_station(enemy)
                and not (enemy.host_meteor_id > 0 and self._is_enemy_occluded_by_meteor(enemy))
            ):
                yield enemy
        for beacon in self.beacons:
            if beacon.alive and ("beacon", beacon.beacon_id) not in chased:
                yield beacon
        for turret in self.turrets:
            if turret.alive and ("turret", turret.turret_id) not in chased and self.is_turret_visible_to_player(turret):
                yield turret
        for tank in self.moon_tanks:
            if tank.alive and ("moon_tank", tank.tank_id) not in chased:
                yield tank
        boss = self.active_boss
        if self.stage == "stronghold" and boss is not None and boss.alive and not boss.is_approaching:
            for pod in boss.pods:
                if pod.alive and ("boss_pod", pod.pod_id) not in chased and not boss.is_pod_shielded(pod):
                    yield pod

    def _apply_damage_to_enemy(self, enemy: Enemy, *, damage: int, from_wingman: bool) -> None:
        enemy.hp -= damage
        if enemy.hp <= 0:
            enemy.alive = False
            self.player.kills += 1
            if enemy.kind == "spiral":
                bonus = 300
                burst_col = (1.0, 0.62, 0.25, 1.0)
            elif enemy.kind == "charger":
                bonus = 180
                burst_col = (1.0, 0.36, 0.16, 1.0)
            elif enemy.kind == "chain":
                bonus = 120
                burst_col = (1.0, 0.62, 0.25, 1.0)
            elif enemy.kind == "crab":
                bonus = 140
                burst_col = (1.0, 0.42, 0.24, 1.0)
            else:
                bonus = 150 if enemy.kind in ("ambush", "choke") else 100
                burst_col = (1.0, 0.45, 0.25, 1.0)
            self.player.score += bonus if not from_wingman else bonus // 2
            burst = BurstEffect(position=enemy.position, color=burst_col)
            self.bursts.append(burst)
            if enemy is not self.supply_carrier or self.stage_cleared:  # That one falls apart into voxels on the spot
                burst.velocity = _wreck_velocity(enemy)
                self._add_enemy_wreck(enemy)
            self._count_kill(enemy, enemy.facing)
        else:
            self.bursts.append(BurstEffect(position=enemy.position, duration=0.18, color=(0.55, 0.95, 1.0, 1.0)))

    def _update_beacons(self, dt: float) -> None:
        kept: list[Beacon] = []
        for beacon in self.beacons:
            if beacon.is_launched:
                if not beacon.alive:
                    continue
                beacon.ttl -= dt
                if beacon.ttl <= 0.0:
                    continue
                beacon.position = beacon.position + beacon.velocity * dt
                beacon.spin += dt * 7.5
                if (beacon.position - self.player.world_pos).dot(self.player.forward) < -24.0:  # noqa: PLR2004
                    continue
                kept.append(beacon)
            else:
                if beacon.alive:
                    beacon.spin += dt * 1.6
                kept.append(beacon)
        self.beacons = kept

    def _update_meteors(self, dt: float) -> None:
        """Activate and move crossing meteors from off-screen across the asteroid belt corridor."""
        for meteor in self.meteors:
            if meteor.passed:
                continue
            if not meteor.active:
                if self.player.s >= meteor.trigger_s:
                    meteor.active = True
                else:
                    continue

            meteor.u += meteor.vel_u * dt
            meteor.v += meteor.vel_v * dt
            meteor.s = min(self.rail.total_length, max(0.0, meteor.s + meteor.vel_s * dt))
            meteor.rot_x += meteor.spin_x * dt
            meteor.rot_y += meteor.spin_y * dt

            frame = self.rail.sample(meteor.s)
            meteor.position = frame.to_world(meteor.u, meteor.v)

            if meteor.s < self.player.s - 24.0 or math.hypot(meteor.u, meteor.v) > 180.0:  # noqa: PLR2004
                meteor.passed = True

    def _update_wingman_fire(self, dt: float) -> None:
        """Allow nearby wingmen on the ring to provide light covering fire against enemies and boss pods."""
        targets: list[Vec3] = [
            e.position
            for e in self.enemies
            if e.alive
            and e.active
            and e.kind not in ("spiral", "chain", "repair_bot")
            and not (e.kind == "crab" and e.crab_state == "perched")
            and e.s > self.player.s + 10.0
            and e is not self.supply_carrier  # Left to the player
        ]
        if self.active_boss is not None and self.active_boss.alive and not self.active_boss.is_approaching:
            if self.is_boss_core_targetable(self.active_boss):
                targets.append(self.active_boss.position)
            targets.extend(
                p.position
                for p in self.active_boss.pods
                if p.alive and not self.active_boss.is_pod_shielded(p) and p is not self.supply_carrier
            )
        if not targets:
            return
        for wm in self.wingmen:
            wm.fire_cooldown -= dt
            if wm.fire_cooldown > 0.0:
                continue
            nearest: Vec3 | None = None
            nearest_dist = WINGMAN_ENGAGE_DIST
            for target_pos in targets:
                d = (target_pos - wm.position).length()
                if d < nearest_dist:
                    nearest_dist = d
                    nearest = target_pos
            if nearest is not None:
                direction = (nearest - wm.position).normalize()
                self.projectiles.append(
                    Projectile(
                        position=wm.position + direction * 1.4,
                        velocity=direction * WINGMAN_SHOT_SPEED,
                        friendly=True,
                        ttl=1.6,
                        radius=0.35,
                        from_wingman=True,
                    )
                )
                wm.fire_cooldown = 2.25

    def _check_player_collisions(self, frame: RailFrame) -> None:
        for obs in self.obstacles:
            if not point_hits_obstacle(self.player.world_pos, PLAYER_RADIUS, obs):
                continue
            delta = self.player.world_pos - obs.position
            dist = delta.length()
            push_dir = delta * (1.0 / dist) if dist > 1e-4 else frame.right  # noqa: PLR2004
            self.player.u += push_dir.dot(frame.right) * 1.2
            self.player.v += push_dir.dot(frame.up) * 1.2
            self.player.u = max(-frame.u_half + PLAYER_RADIUS, min(frame.u_half - PLAYER_RADIUS, self.player.u))
            self.player.v = max(-frame.v_half + PLAYER_RADIUS, min(frame.v_half - PLAYER_RADIUS, self.player.v))
            self.player.offset_u = self.player.u - self.player.base_u
            self.player.offset_v = self.player.v - self.player.base_v
            self._update_player_frame(frame)
            self._damage_player_by_collision("obstacle")

        for beacon in self.beacons:
            if not beacon.alive:
                continue
            if (self.player.world_pos - beacon.position).length() <= beacon.radius + PLAYER_RADIUS:
                beacon.alive = False
                self.bursts.append(BurstEffect(position=beacon.position, color=(1.0, 0.55, 0.20, 1.0)))
                if beacon.is_launched:
                    self._damage_player("beacon")
                else:
                    self._damage_player_by_collision("beacon")

        for rock in self.boss_rocks:
            if not rock.alive:
                continue
            if (self.player.world_pos - rock.position).length() <= rock.radius + PLAYER_RADIUS:
                rock.alive = False
                self.bursts.append(BurstEffect(position=rock.position, color=(1.0, 0.58, 0.24, 1.0)))
                self._damage_player("thrown rock")

        for enemy in self.enemies:
            if not enemy.alive or not enemy.active:
                continue
            if enemy.kind == "repair_bot":
                continue  # Harmless by itself; only its pillar can hurt
            if (self.player.world_pos - enemy.position).length() <= enemy.radius + PLAYER_RADIUS:
                enemy.alive = False
                self.bursts.append(BurstEffect(position=enemy.position, color=(1.0, 0.36, 0.16, 1.0)))
                self._damage_player(f"{enemy.kind} ram")

        if self.stage == "moon":
            px, py, pz = self.player.world_pos.x, self.player.world_pos.y, self.player.world_pos.z
            terrain_y = moon_terrain_height(px, pz, self.crater_ridges)
            ridge_lift = moon_ridges_elevation(px, pz, self.crater_ridges)
            # Colliding into a raised crater-rim terrain wall damages and lifts the ship over the crest
            if ridge_lift >= 2.2 and py - PLAYER_RADIUS <= terrain_y:  # noqa: PLR2004
                self.player.v = max(self.player.v + 1.6, (terrain_y + MOON_FLOOR_CLEARANCE) - frame.position.y)
                self.player.v = min(frame.v_half - PLAYER_RADIUS, self.player.v)
                self.player.offset_v = self.player.v - self.player.base_v
                self._update_player_frame(frame)
                self._damage_player_by_collision("ridge")
            else:
                # Prevent diving below the lunar basin floor
                min_v = (terrain_y + MOON_FLOOR_CLEARANCE) - frame.position.y
                if self.player.v < min_v:
                    self.player.v = min(frame.v_half - PLAYER_RADIUS, min_v)
                    self.player.offset_v = self.player.v - self.player.base_v
                    self._update_player_frame(frame)

        for piece in self.station_split_pieces:
            if not (piece.s_start - 1.0 <= self.player.s <= piece.s_end + 1.0):
                continue
            signed_dist, _qu, _qv, nu, nv = _closest_point_to_split_piece(piece, self.player.u, self.player.v)
            if signed_dist < PLAYER_RADIUS:
                push = (PLAYER_RADIUS - signed_dist) + 0.45
                self.player.u += nu * push
                self.player.v += nv * push
                self.player.u = max(-frame.u_half + PLAYER_RADIUS, min(frame.u_half - PLAYER_RADIUS, self.player.u))
                self.player.v = max(-frame.v_half + PLAYER_RADIUS, min(frame.v_half - PLAYER_RADIUS, self.player.v))
                self.player.offset_u = self.player.u - self.player.base_u
                self.player.offset_v = self.player.v - self.player.base_v
                self._update_player_frame(frame)
                self._damage_player_by_collision("hull")

        self._check_repair_pillar_collisions(frame)
        self._check_cover_collisions(frame)

        for meteor in self.meteors:
            if not meteor.active or meteor.passed:
                continue
            delta = self.player.world_pos - meteor.position
            dist = delta.length()
            if dist > 1.2 * max(meteor.scale) + METEOR_CONTACT_RADIUS:
                continue
            gap = rock_surface_distance(
                self.player.world_pos, meteor.position, meteor.rot_x, meteor.rot_y, meteor.scale
            )
            if gap < METEOR_CONTACT_RADIUS:
                push_dir = delta * (1.0 / dist) if dist > 1e-4 else frame.up  # noqa: PLR2004
                push = (METEOR_CONTACT_RADIUS - gap) + 0.5
                self.player.u += push_dir.dot(frame.right) * push
                self.player.v += push_dir.dot(frame.up) * push
                self.player.u = max(-frame.u_half + PLAYER_RADIUS, min(frame.u_half - PLAYER_RADIUS, self.player.u))
                self.player.v = max(-frame.v_half + PLAYER_RADIUS, min(frame.v_half - PLAYER_RADIUS, self.player.v))
                self.player.offset_u = self.player.u - self.player.base_u
                self.player.offset_v = self.player.v - self.player.base_v
                self._update_player_frame(frame)
                self._apply_ship_jolt(push_dir, strength=0.85)
                self._damage_player_by_collision("meteor")

    def _check_repair_pillar_collisions(self, frame: RailFrame) -> None:
        """Knock the player aside when a sweeping repair ship pillar strikes the craft."""
        reach = REPAIR_PILLAR_RADIUS + PLAYER_RADIUS
        for cyl in self.station_cylinders:
            if not cyl.is_repair_ship or not (cyl.s_start <= self.player.s <= cyl.s_end):
                continue
            du = self.player.u - cyl.center_u
            dv = self.player.v - cyl.center_v
            for pillar in self.repair_pillars:
                if abs(cyl.s_start + pillar.s_local - self.player.s) > reach:
                    continue
                angle = pillar.base_angle + cyl.angle
                cos_a, sin_a = math.cos(angle), math.sin(angle)
                along = du * cos_a + dv * sin_a
                side = dv * cos_a - du * sin_a
                if not (0.0 < along < pillar.tip_radius + PLAYER_RADIUS) or abs(side) >= reach:
                    continue
                sign = 1.0 if side >= 0.0 else -1.0
                push = reach - abs(side) + 0.45
                nu, nv = -sin_a * sign, cos_a * sign
                self.player.u += nu * push
                self.player.v += nv * push
                self.player.u = max(-frame.u_half + PLAYER_RADIUS, min(frame.u_half - PLAYER_RADIUS, self.player.u))
                self.player.v = max(-frame.v_half + PLAYER_RADIUS, min(frame.v_half - PLAYER_RADIUS, self.player.v))
                self.player.offset_u = self.player.u - self.player.base_u
                self.player.offset_v = self.player.v - self.player.base_v
                self._update_player_frame(frame)
                self._apply_ship_jolt(frame.right * nu + frame.up * nv, strength=0.85)
                self._damage_player_by_collision("pillar")
                return

    def _check_cover_collisions(self, frame: RailFrame) -> None:
        """Bounce the player sideways off the towers and columns."""
        pillar = point_hits_cover(self.player.world_pos, PLAYER_RADIUS, self.cover_pillars)
        if pillar is None:
            return
        reach = pillar.radius + PLAYER_RADIUS + 0.25
        side = self.player.u - pillar.u
        if pillar.kind == "tower":
            margin = PLAYER_RADIUS + 0.25
            left, right = (
                tower_exit_shift(pillar, self.player.world_pos, frame.right * d, margin) for d in (-1.0, 1.0)
            )
            limit = frame.u_half - PLAYER_RADIUS
            go_right = right < left
            if self.player.u + right > limit:
                go_right = False
            elif self.player.u - left < -limit:
                go_right = True
            self.player.u += right if go_right else -left
            push = frame.right * (1.0 if go_right else -1.0)
        else:
            sign = 1.0 if side >= 0.0 else -1.0
            along = arc_ahead(self.stronghold_angle, pillar, self.stronghold_radius)
            half_width = math.sqrt(max(0.0, reach * reach - along * along))
            self.player.u = pillar.u + sign * max(abs(side), half_width)
            push = frame.right * sign
        self.player.offset_u = self.player.u - self.player.base_u
        self.player.offset_v = self.player.v - self.player.base_v
        self._update_player_frame(frame)
        if self.player.collision_timer <= 0.0:
            self._apply_ship_jolt(push, strength=0.7)
        if self.sweep_pause is None:  # Touching a pillar while looking for the way out is harmless
            self._damage_player_by_collision("pillar")

    def _repair_pillar_evasion(self, wm: Wingman) -> tuple[float, float]:
        """Return the planar shift that takes a wingman clear of pillars about to sweep through its slot."""
        safe_dist = 4.6
        look_ahead = 18.0
        shift_u = shift_v = 0.0
        for cyl in self.station_cylinders:
            if not cyl.is_repair_ship or not (cyl.s_start - look_ahead <= self.player.s <= cyl.s_end):
                continue
            # Measure from the formation slot, so the shift does not shrink as the wingman moves aside
            du = wm.base_u - cyl.center_u
            dv = wm.base_v - cyl.center_v
            for pillar in self.repair_pillars:
                ahead = cyl.s_start + pillar.s_local - self.player.s
                if not (-PLAYER_RADIUS <= ahead <= look_ahead):
                    continue
                # Pillar direction at the moment the squadron reaches its row
                angle = pillar.base_angle + cyl.angle + cyl.spin_rate * ahead / max(1.0, self.player.speed)
                along = du * math.cos(angle) + dv * math.sin(angle)
                side = dv * math.cos(angle) - du * math.sin(angle)
                if 0.0 < along < pillar.tip_radius + 1.5 and abs(side) < safe_dist:
                    push = (safe_dist - abs(side)) * (1.0 if side >= 0.0 else -1.0)
                    shift_u -= math.sin(angle) * push
                    shift_v += math.cos(angle) * push
        return shift_u, shift_v

    def _apply_ship_jolt(self, impulse_dir: Vec3, *, strength: float = 0.65) -> None:
        """Shake the player ship attitude and aim without dealing damage, disrupting aim & lock-on."""
        du = impulse_dir.dot(self.player.right)
        dv = impulse_dir.dot(self.player.up)
        if abs(du) < 0.25:  # noqa: PLR2004
            du = 0.65 * self.player.jolt_sign
        if abs(dv) < 0.20:  # noqa: PLR2004
            dv = 0.50 * (-self.player.jolt_sign)
        self.player.jolt_sign = -self.player.jolt_sign
        self.player.jolt_amp = min(1.0, max(self.player.jolt_amp, 0.25) + strength * 0.72)
        self.player.jolt_phase = 0.04
        # Immediate aim & attitude kick so firing right after impact visibly veers off-target
        self.player.aim_u = max(
            -AIM_STICK_DEFLECT_X,
            min(AIM_STICK_DEFLECT_X, self.player.aim_u + du * 0.24 * strength),
        )
        self.player.aim_v = max(
            -AIM_STICK_DEFLECT_Y,
            min(AIM_STICK_DEFLECT_Y, self.player.aim_v + dv * 0.22 * strength),
        )
        self.player.bank_angle = max(-0.85, min(0.85, self.player.bank_angle - du * 0.38 * strength))
        self.player.pitch_angle = max(-0.45, min(0.45, self.player.pitch_angle + dv * 0.24 * strength))
        self._update_player_frame(self._frame)

    def _damage_player(self, source: str) -> None:
        """Take a heavy hit from an enemy attack."""
        if self.player.invuln_timer > 0.0 or self.stage_cleared:
            return
        self.player.invuln_timer = ATTACK_INVULN_TIME
        self._lose_hp(ATTACK_DAMAGE, "attack", source)

    def _damage_player_by_collision(self, source: str) -> None:
        """Take a light hit from flying into scenery."""
        if self.player.invuln_timer > 0.0 or self.player.collision_timer > 0.0 or self.stage_cleared:
            return
        self.player.collision_timer = COLLISION_INVULN_TIME
        self._lose_hp(COLLISION_DAMAGE, "collision", source)

    def _lose_hp(self, amount: int, cause: DamageCause, source: str) -> None:
        self.damage_log.append(DamageEvent(self.elapsed, cause, source, amount))
        self.hit_flash_timer = 0.25 if cause == "attack" else 0.10
        if self.invincible:
            return
        self.player.hp = max(0, self.player.hp - amount)
        if self.player.hp == 0:
            self.mission_failed = True
            self.bursts.append(BurstEffect(position=self.player.world_pos, duration=1.2, color=(1.0, 0.55, 0.25, 1.0)))

    def _respawn_stage_entities(self) -> None:
        if self.stage == "moon":
            self.moon_tower_active = False
            self.moon_blade_laser = None
        elif self.moon_blade_laser is not None:
            self.moon_blade_laser.trail_uv.clear()
        self.fleet_gun_beams.clear()
        self._fleet_guns_fired = False
        self.enemies = [
            e for e in self.enemies if not (e.kind == "crab" and e.host_meteor_id == 0 and e.host_cylinder_id == 0)
        ]
        for hatch in self.station_hatches:
            hatch.state = "closed"
            hatch.open_angle = 0.0
            hatch.open_timer = 0.0
        sector_step = (2.0 * math.pi) / STATION_SPLIT_SLICE_COUNT
        for cyl in self.station_cylinders:
            cyl.split_triggered = False
            cyl.split_age = 0.0
            cyl.split_base_angle = 0.0
            cyl.split_seam_angle = 0.0
            cyl.split_seam_index = 0
            cyl.split_entry_du = 0.0
            cyl.split_entry_dv = 0.0
        for piece in self.station_split_pieces:
            p_cyl = self._station_cyl_by_id.get(piece.cylinder_id)
            if p_cyl is not None:
                piece.center_u = p_cyl.center_u
                piece.center_v = p_cyl.center_v
                piece.axis_origin = p_cyl.axis_origin
            piece.angle = (piece.slice_index + 0.5) * sector_step
            piece.vel_u = 0.0
            piece.vel_v = 0.0
            piece.roll_rate = 0.0
            piece.split_active = False
            piece.split_age = 0.0
        for enemy in self.enemies:
            enemy.alive = True
            enemy.active = False
            enemy.entry_t = 0.0
            enemy.age = 0.0
            enemy.hp = enemy.max_hp
            enemy.s = enemy.base_s
            enemy.u = enemy.spawn_u
            enemy.v = enemy.spawn_v
            enemy.hold_timer = 0.0
            enemy.charger_state = "rush"
            enemy.spin_angle = 0.0
            enemy.chain_started = False
            enemy.hatch_launched = False
            enemy.hatch_launch_age = 0.0
            enemy.crab_state = "perched"
            enemy.crab_velocity = Vec3(0.0, 0.0, 0.0)
            enemy.crab_leap_age = 0.0
            enemy.crab_visible_time = 0.0
            if enemy.kind == "crab":
                host = self._meteor_by_id.get(enemy.host_meteor_id)
                if host is not None:
                    pos, normal, tangent = compute_rock_surface_pose(
                        host.position, host.rot_x, host.rot_y, host.scale, enemy.host_face_index
                    )
                    enemy.position = pos
                    enemy.surface_normal = normal
                    enemy.facing = tangent
                    continue
                host_cyl = self._station_cyl_by_id.get(enemy.host_cylinder_id)
                if host_cyl is not None:
                    axis_pt = host_cyl.axis_origin + host_cyl.axis_dir * (enemy.base_s - host_cyl.s_start)
                    normal = (
                        host_cyl.right * math.cos(enemy.host_base_angle) + host_cyl.up * math.sin(enemy.host_base_angle)
                    ).normalize()
                    enemy.position = axis_pt + normal * station_hull_radius_at(
                        enemy.base_s - host_cyl.s_start, enemy.host_base_angle, host_cyl.length
                    )
                    enemy.surface_normal = normal
                    enemy.facing = host_cyl.axis_dir * -1.0
                    continue
            frame = self.rail.sample(enemy.s)
            enemy.position = frame.to_world(enemy.u, enemy.v)
            enemy.facing = frame.forward * -1.0
        self.beacons = [b for b in self.beacons if not b.is_launched]
        for beacon in self.beacons:
            beacon.alive = True
            beacon.hp = 2
        if self.stage == "space":
            self.space_boss_spawned = False
            self.space_cleared = False
            self.active_boss = None
        if self.stage == "fleet":
            self.fleet_cleared = False
            self.active_boss = build_fleet_boss(self.station_cylinders)
        if self.stage == "asteroid":
            self.asteroid_boss_spawned = False
            self.asteroid_cleared = False
            self.asteroid_clear_age = 0.0
            self.asteroid_evade_sign = -1.0
            self.asteroid_evade_turn = 0.0
            self._asteroid_evade_start_u = 0.0
            self._asteroid_evade_start_v = 0.0
            self.active_boss = None
            self.boss_rocks.clear()
        for meteor in self.meteors:
            meteor.active = False
            meteor.passed = False
            meteor.s = meteor.start_s
            meteor.u = meteor.start_u
            meteor.v = meteor.start_v
            frame = self.rail.sample(meteor.s)
            meteor.position = frame.to_world(meteor.u, meteor.v)
        for turret in self.turrets:
            turret.alive = True
            turret.hp = turret.max_hp
        for tank in self.moon_tanks:
            tank.alive = True
            tank.hp = 1
            tank.burst_left = 0
            tank.burst_timer = 0.0

    def _update_enemies(self, dt: float) -> None:
        if self.stage == "stronghold":
            # Descent gauntlet enemies hover along the helical descent shaft and fire as player dives past
            for enemy in self.enemies:
                if not enemy.alive:
                    continue
                if enemy.kind == "sentry":
                    self._update_sentry(enemy, dt)
                    continue
                rel = enemy.position - self.player.world_pos
                ahead = rel.dot(self.player.forward)
                if ahead < -ENEMY_DESPAWN_BEHIND:
                    enemy.alive = False
                    continue
                if 10.0 < ahead < 90.0:  # noqa: PLR2004
                    enemy.fire_timer -= dt
                    if enemy.fire_timer <= 0.0:
                        self._spawn_enemy_shot(enemy)
                        enemy.fire_timer = 2.05
            return

        for enemy in self.enemies:
            if not enemy.alive:
                continue

            if enemy.kind == "chain":
                self._update_chain_enemy(enemy, dt)
                continue
            if enemy.kind == "crab":
                self._update_crab_enemy(enemy, dt)
                continue
            if enemy.kind == "hatch_drone":
                self._update_hatch_drone_enemy(enemy, dt)
                continue
            if enemy.kind == "repair_bot":
                self._update_repair_bot(enemy)
                continue

            if not enemy.active:
                if self.player.s >= enemy.trigger_s:
                    enemy.active = True
                    enemy.entry_t = 0.0
                    enemy.age = 0.0
                    enemy.hold_timer = 0.0
                    enemy.charger_state = "rush"
                else:
                    continue

            enemy.age += dt
            if enemy.kind == "bomber":
                self._update_bomber(enemy, dt)
                continue
            if enemy.kind == "howitzer":
                self._update_howitzer(enemy, dt)
                continue
            if enemy.kind == "spiral":
                self._update_spiral_enemy(enemy, dt)
                continue
            if enemy.kind == "charger":
                self._update_charger_enemy(enemy, dt)
                continue

            prev_pos = enemy.position
            enemy.entry_t = min(1.0, enemy.entry_t + dt * (1.45 if enemy.kind != "ambush" else 1.85))
            ease = 1.0 - (1.0 - enemy.entry_t) ** 3

            enemy.s = max(0.0, enemy.s - enemy.close_speed * dt)
            ahead_dist = enemy.s - self.player.s
            if ahead_dist < -ENEMY_DESPAWN_BEHIND:
                enemy.alive = False
                continue

            frame = self.rail.sample(enemy.s)
            if self.stage == "moon":
                # High-altitude overlook arc: descend from high above crater walls, sweep across while
                # looking down at the player, then pull up overhead without ever clipping terrain ridges
                weave_u = math.sin(self.elapsed * 1.45 + enemy.phase) * 2.4 * ease
                weave_v = math.cos(self.elapsed * 1.25 + enemy.phase) * 0.9 * ease
                pullup_v = (
                    ((MOON_ENEMY_PULLUP_AHEAD - ahead_dist) ** 1.35) * 0.14
                    if ahead_dist < MOON_ENEMY_PULLUP_AHEAD
                    else 0.0
                )
                enemy.u = enemy.spawn_u + (enemy.target_u - enemy.spawn_u) * ease + weave_u
                enemy.v = enemy.spawn_v + (enemy.target_v - enemy.spawn_v) * ease + weave_v + pullup_v
                raw_pos = frame.to_world(enemy.u, enemy.v)
                terrain_y = moon_terrain_height(raw_pos.x, raw_pos.z, self.crater_ridges)
                min_world_y = max(
                    MOON_ENEMY_MIN_ALTITUDE,
                    terrain_y + MOON_ENEMY_TERRAIN_CLEARANCE,
                    self.player.world_pos.y + MOON_ENEMY_OVERLOOK_OFFSET,
                )
                if raw_pos.y < min_world_y:
                    enemy.v += min_world_y - raw_pos.y
                    raw_pos = frame.to_world(enemy.u, enemy.v)
                enemy.position = raw_pos

                move_delta = enemy.position - prev_pos
                move_dir = move_delta.normalize() if move_delta.length() > 1e-3 else frame.forward * -1.0  # noqa: PLR2004
                to_player = self.player.world_pos - enemy.position
                if ahead_dist > 8.0 and to_player.length() > 1e-3:  # noqa: PLR2004
                    look_dir = to_player.normalize()
                    blended = move_dir * 0.35 + look_dir * 0.65
                    enemy.facing = blended.normalize() if blended.length() > 1e-4 else look_dir  # noqa: PLR2004
                else:
                    enemy.facing = move_dir
            else:
                weave_amp_u = 1.15 if enemy.formation_id > 0 else 1.6
                weave_amp_v = 0.65 if enemy.formation_id > 0 else 0.9
                weave_u = math.sin(self.elapsed * 1.85 + enemy.phase) * weave_amp_u * ease
                weave_v = math.cos(self.elapsed * 1.45 + enemy.phase) * weave_amp_v * ease
                enemy.u = enemy.spawn_u + (enemy.target_u - enemy.spawn_u) * ease + weave_u
                enemy.v = enemy.spawn_v + (enemy.target_v - enemy.spawn_v) * ease + weave_v
                enemy.position = frame.to_world(enemy.u, enemy.v)

                move_delta = enemy.position - prev_pos
                if move_delta.length() > 1e-3:  # noqa: PLR2004
                    enemy.facing = move_delta.normalize()
                else:
                    enemy.facing = frame.forward * -1.0

            if enemy.entry_t > 0.55 and ahead_dist > 14.0:  # noqa: PLR2004
                enemy.fire_timer -= dt
                if enemy.fire_timer <= 0.0:
                    self._spawn_enemy_shot(enemy)
                    if self.stage == "asteroid":
                        enemy.fire_timer = 2.65
                    elif enemy.formation_id > 0:
                        enemy.fire_timer = 1.95 if enemy.kind == "choke" else 2.25
                    else:
                        enemy.fire_timer = 1.15 if enemy.kind == "choke" else 1.55

    def _update_spiral_enemy(self, enemy: Enemy, dt: float) -> None:
        """Move a power-up carrier slowly along a smooth helix emerging from deep ahead."""
        enemy.s = min(self.rail.total_length - 8.0, max(0.0, enemy.s - enemy.close_speed * dt))
        ahead_dist = enemy.s - self.player.s
        if ahead_dist < -ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            return

        radius_scale = 0.35 + 0.65 * min(1.0, enemy.age / SPIRAL_EXPAND_TIME)
        theta = enemy.phase + enemy.age * enemy.spiral_speed
        enemy.u = enemy.target_u + math.cos(theta) * enemy.spiral_radius_u * radius_scale
        enemy.v = enemy.target_v + math.sin(theta) * enemy.spiral_radius_v * radius_scale

        frame = self.rail.sample(enemy.s)
        enemy.position = frame.to_world(enemy.u, enemy.v)
        enemy.facing = frame.forward * -1.0
        spin_dir = 1.0 if enemy.spiral_speed >= 0.0 else -1.0
        enemy.spin_angle += dt * 1.9 * spin_dir

    def _update_charger_enemy(self, enemy: Enemy, dt: float) -> None:
        """Rush down the formation ring axis at high speed, brake and fan out around the ring, then lunge."""
        hold_dist = enemy.hold_dist if enemy.hold_dist > 0.0 else CHARGER_HOLD_DIST
        ahead_dist = enemy.s - self.player.s

        if enemy.charger_state == "rush":
            if ahead_dist > hold_dist + CHARGER_BRAKE_BAND:
                enemy.s = max(0.0, enemy.s - enemy.close_speed * dt)
            else:
                frac = max(0.0, (ahead_dist - hold_dist) / CHARGER_BRAKE_BAND)
                rel_close = max(4.0, (self.player.speed + enemy.close_speed) * (frac**0.75))
                new_ahead = max(hold_dist, ahead_dist - rel_close * dt)
                enemy.s = min(self.rail.total_length - 6.0, self.player.s + new_ahead)
                if new_ahead <= hold_dist + 0.35:
                    enemy.charger_state = "hold"
                    enemy.hold_timer = 0.0

            frame = self.rail.sample(enemy.s)
            blend = min(1.0, dt * 2.4)
            enemy.u += (enemy.target_u - enemy.u) * blend
            enemy.v += (enemy.target_v - enemy.v) * blend
            enemy.spin_angle += dt * 4.5
        elif enemy.charger_state == "hold":
            enemy.hold_timer += dt
            bob_s = math.sin(enemy.hold_timer * 3.6 + enemy.phase) * 1.1
            desired_s = min(self.rail.total_length - 6.0, self.player.s + hold_dist + bob_s)
            # Match player forward speed first so hold_dist has zero steady-state lag
            enemy.s = min(self.rail.total_length - 6.0, enemy.s + self.player.speed * dt)
            enemy.s += (desired_s - enemy.s) * min(1.0, dt * 8.0)

            frame = self.rail.sample(enemy.s)
            jitter_u = math.sin(enemy.hold_timer * 4.4 + enemy.phase) * 0.90
            jitter_v = math.cos(enemy.hold_timer * 3.8 + enemy.phase) * 0.70
            goal_u = enemy.target_u + jitter_u
            goal_v = enemy.target_v + jitter_v
            prev_u = enemy.u
            blend = min(1.0, dt * 2.6)
            enemy.u += (goal_u - enemy.u) * blend
            enemy.v += (goal_v - enemy.v) * blend
            lat_vel = (enemy.u - prev_u) / max(dt, 1e-4)
            target_roll = max(-0.55, min(0.55, -lat_vel * 0.06))
            enemy.spin_angle += (target_roll - enemy.spin_angle) * min(1.0, dt * 8.0)

            enemy.fire_timer -= dt
            if enemy.fire_timer <= 0.0:
                self._spawn_enemy_shot(enemy)
                enemy.fire_timer = 1.45

            if enemy.hold_timer >= enemy.hold_duration:
                enemy.charger_state = "lunge"
        else:
            enemy.s = max(0.0, enemy.s - CHARGER_LUNGE_SPEED * dt)
            ahead_dist = enemy.s - self.player.s
            if ahead_dist < -ENEMY_DESPAWN_BEHIND:
                enemy.alive = False
                return
            frame = self.rail.sample(enemy.s)
            if ahead_dist > 5.0:  # noqa: PLR2004
                # Lunge radially outward from the ring center toward the formation rim
                du = enemy.target_u - self.ring_center_u
                dv = enemy.target_v - self.ring_center_v
                rad = math.hypot(du, dv)
                if rad > 1e-3:  # noqa: PLR2004
                    rim_u = self.ring_center_u + (du / rad) * self.ring_radius
                    rim_v = self.ring_center_v + (dv / rad) * self.ring_radius
                else:
                    rim_u = self.player.u
                    rim_v = self.player.v
                blend = min(1.0, dt * 2.0)
                enemy.u += (rim_u - enemy.u) * blend
                enemy.v += (rim_v - enemy.v) * blend
            enemy.spin_angle += dt * 7.5

        enemy.position = frame.to_world(enemy.u, enemy.v)
        to_player = self.player.world_pos - enemy.position
        if to_player.length() > 1e-3:  # noqa: PLR2004
            enemy.facing = to_player.normalize()
        else:
            enemy.facing = frame.forward * -1.0

    def _update_chain_enemy(self, enemy: Enemy, dt: float) -> None:
        """Advance a Gaplus-style chain drone along a shared parametric curve or asteroid wake."""
        if not enemy.chain_started:
            if self.player.s > enemy.trigger_s + 40.0:
                enemy.alive = False
                return
            if self.player.s >= enemy.trigger_s:
                enemy.chain_started = True
                enemy.age = 0.0
            else:
                return

        enemy.age += dt
        tau = enemy.age - enemy.chain_delay
        if tau < 0.0:
            return

        if enemy.chain_pattern == "station_helix":
            cyl = self._station_cyl_by_id.get(enemy.host_cylinder_id)
            if cyl is None:
                enemy.alive = False
                enemy.active = False
                return
            drone_s = enemy.base_s - enemy.close_speed * tau
            ahead = drone_s - self.player.s
            if ahead < -ENEMY_DESPAWN_BEHIND:
                enemy.alive = False
                enemy.active = False
                return
            enemy.active = True
            orbit_r = enemy.spiral_radius_u if enemy.spiral_radius_u > 0.0 else cyl.radius + STATION_CHAIN_CLEARANCE
            theta = enemy.host_base_angle + enemy.spiral_speed * tau
            axis_pt = cyl.axis_origin + cyl.axis_dir * (drone_s - cyl.s_start)
            radial = cyl.right * math.cos(theta) + cyl.up * math.sin(theta)
            pos = axis_pt + radial * orbit_r

            tangent_circ = cyl.right * (-math.sin(theta)) + cyl.up * math.cos(theta)
            vel_helix = tangent_circ * (orbit_r * enemy.spiral_speed) - cyl.axis_dir * enemy.close_speed
            enemy.s = max(0.0, min(self.rail.total_length - 4.0, drone_s))
            enemy.u = cyl.center_u + math.cos(theta) * orbit_r
            enemy.v = cyl.center_v + math.sin(theta) * orbit_r
            enemy.position = pos
            enemy.facing = vel_helix.normalize() if vel_helix.length() > 1e-4 else cyl.axis_dir * -1.0  # noqa: PLR2004
            enemy.spin_angle = 0.0
            if ahead > 12.0 and not self._is_enemy_occluded_by_station(enemy):  # noqa: PLR2004
                enemy.fire_timer -= dt
                if enemy.fire_timer <= 0.0:
                    self._spawn_enemy_shot(enemy)
                    enemy.fire_timer = 3.6
            return

        if enemy.chain_pattern == "meteor_trail":
            host = self._meteor_by_id.get(enemy.host_meteor_id)
            if host is None:
                enemy.alive = False
                enemy.active = False
                return
            rel_speed = max(1.0, BASE_SPEED - host.vel_s)
            lead_s = max(12.0, host.start_s - host.trigger_s)
            lat_spd = math.hypot(host.vel_u, host.vel_v)
            in_u = -host.vel_u / lat_spd if lat_spd > 1e-4 else 1.0  # noqa: PLR2004
            in_v = -host.vel_v / lat_spd if lat_spd > 1e-4 else 0.0  # noqa: PLR2004
            diag = enemy.chain_index * METEOR_CHAIN_DIAG_STEP

            ahead = (lead_s - rel_speed * tau) + diag
            if ahead < -ENEMY_DESPAWN_BEHIND:
                enemy.alive = False
                enemy.active = False
                return
            enemy.active = True
            u = (host.start_u + host.vel_u * tau) + in_u * diag
            v = (host.start_v + host.vel_v * tau) + in_v * diag

            frame = self.rail.sample(self.player.s)
            pos = frame.position + frame.forward * ahead + frame.right * u + frame.up * v
            # Point nose-to-tail along the 45-degree diagonal chain toward the lead drone / asteroid
            chain_fwd = (frame.forward * -1.0 - frame.right * in_u - frame.up * in_v).normalize()
            enemy.s = max(0.0, min(self.rail.total_length - 4.0, self.player.s + ahead))
            enemy.u = u
            enemy.v = v
            enemy.position = pos
            enemy.facing = chain_fwd
            enemy.spin_angle = 0.0
            if ahead > 12.0 and not self._is_enemy_occluded_by_meteor(enemy):  # noqa: PLR2004
                enemy.fire_timer -= dt
                if enemy.fire_timer <= 0.0:
                    self._spawn_enemy_shot(enemy)
                    enemy.fire_timer = 3.6
            return

        duration = max(0.5, enemy.chain_duration)
        if tau >= duration:
            enemy.alive = False
            enemy.active = False
            return

        enemy.active = True
        t_norm = tau / duration
        ahead, u, v = sample_chain_path(enemy.chain_pattern, t_norm)
        t_next = min(1.0, t_norm + 0.015)
        ahead_n, u_n, v_n = sample_chain_path(enemy.chain_pattern, t_next)

        frame = self.rail.sample(self.player.s)
        pos = frame.position + frame.forward * ahead + frame.right * u + frame.up * v
        pos_n = frame.position + frame.forward * ahead_n + frame.right * u_n + frame.up * v_n

        enemy.s = min(self.rail.total_length - 4.0, self.player.s + ahead)
        enemy.u = u
        enemy.v = v
        enemy.position = pos

        tangent = pos_n - pos
        if tangent.length() > 1e-3:  # noqa: PLR2004
            enemy.facing = tangent.normalize()
        else:
            enemy.facing = frame.forward * -1.0
        # Subtle aerodynamic bank into horizontal curves
        enemy.spin_angle = max(-0.65, min(0.65, -(u_n - u) * 0.25))

        if 0.20 < t_norm < 0.80:  # noqa: PLR2004
            enemy.fire_timer -= dt
            if enemy.fire_timer <= 0.0:
                self._spawn_enemy_shot(enemy)
                enemy.fire_timer = 3.6

    def is_point_on_screen(
        self,
        world_pos: Vec3,
        *,
        max_ndc_x: float = CRAB_ONSCREEN_NDC_X,
        max_ndc_y: float = CRAB_ONSCREEN_NDC_Y,
        aspect: float = 16.0 / 9.0,
        fov_deg: float = 62.0,
    ) -> bool:
        """Return True when world_pos projects clearly inside the active camera viewport."""
        cam = self.camera
        view_fwd = cam.target - cam.position
        if view_fwd.length() < 1e-4:  # noqa: PLR2004
            return False
        view_fwd = view_fwd.normalize()
        view_right = view_fwd.cross(cam.up)
        if view_right.length() < 1e-4:  # noqa: PLR2004
            return False
        view_right = view_right.normalize()
        view_up = view_right.cross(view_fwd).normalize()

        rel = world_pos - cam.position
        depth = rel.dot(view_fwd)
        if depth <= 1.0:
            return False
        half_h = depth * math.tan(math.radians(fov_deg * 0.5))
        half_w = half_h * aspect
        ndc_x = rel.dot(view_right) / half_w
        ndc_y = rel.dot(view_up) / half_h
        return abs(ndc_x) <= max_ndc_x and abs(ndc_y) <= max_ndc_y

    def _update_hatch_drone_enemy(self, enemy: Enemy, dt: float) -> None:
        """Keep mini-fighters clung to their station hull or swinging hatch door until launch, then swarm."""
        if not enemy.hatch_launched:
            cyl = self._station_cyl_by_id.get(enemy.host_cylinder_id)
            if cyl is None:
                enemy.alive = False
                enemy.active = False
                return

            if enemy.host_hatch_id == 0:
                # Wave 2 Cylinder 1: perched directly on the rotating cylinder exterior, taking off on approach
                if self.player.s > enemy.base_s + ENEMY_DESPAWN_BEHIND:
                    enemy.alive = False
                    enemy.active = False
                    return
                cam_s = max(0.0, self.player.s - SPACE_CAMERA_BACK_DIST)
                if not (cyl.s_end > cam_s and cyl.s_start < cam_s + STATION_VIS_RANGE):
                    enemy.active = False
                    return

                s_local = enemy.base_s - cyl.s_start
                hull_r = station_hull_radius_at(s_local, enemy.host_base_angle, cyl.length) + 0.08
                angle = enemy.host_base_angle + cyl.angle
                axis_pt = cyl.axis_origin + cyl.axis_dir * s_local
                normal = (cyl.right * math.cos(angle) + cyl.up * math.sin(angle)).normalize()
                pos = axis_pt + normal * hull_r
                enemy.active = True
                enemy.position = pos
                enemy.surface_normal = normal
                enemy.facing = cyl.axis_dir * -1.0
                enemy.s = enemy.base_s
                enemy.u = cyl.center_u + math.cos(angle) * hull_r
                enemy.v = cyl.center_v + math.sin(angle) * hull_r
                enemy.spin_angle = 0.0

                ahead = enemy.base_s - self.player.s
                if not (16.0 <= ahead <= STATION_PERCHED_DRONE_TAKEOFF_AHEAD):  # noqa: PLR2004
                    return
                to_player = self.player.world_pos - pos
                to_player_plane = to_player - cyl.axis_dir * to_player.dot(cyl.axis_dir)
                plane_dist = to_player_plane.length()
                facing_corridor = plane_dist > 1e-4 and normal.dot(to_player_plane * (1.0 / plane_dist)) > 0.30  # noqa: PLR2004
                if not facing_corridor or self._is_enemy_occluded_by_station(enemy):
                    return

                enemy.crab_visible_time += dt
                takeoff_delay = 0.12 + (enemy.hatch_slot % 3) * 0.06
                if enemy.crab_visible_time >= takeoff_delay:
                    frame = self.rail.sample(self.player.s)
                    rel = pos - frame.position
                    enemy.s = max(0.0, min(self.rail.total_length - 4.0, self.player.s + rel.dot(frame.forward)))
                    enemy.spawn_u = rel.dot(frame.right)
                    enemy.spawn_v = rel.dot(frame.up)
                    enemy.u = enemy.spawn_u
                    enemy.v = enemy.spawn_v
                    enemy.hatch_launched = True
                    enemy.hatch_launch_age = 0.0
                    self.bursts.append(BurstEffect(position=pos, duration=0.24, color=(0.45, 0.94, 1.0, 1.0)))
                return

            hatch = self._station_hatch_by_id.get(enemy.host_hatch_id)
            if hatch is None or self.player.s > hatch.s_center + ENEMY_DESPAWN_BEHIND:
                enemy.alive = False
                enemy.active = False
                return
            if hatch.open_angle < math.radians(22.0):
                enemy.active = False
                return
            pos, normal, fwd = compute_hatch_drone_pose(cyl, hatch, enemy.hatch_slot)
            enemy.active = True
            enemy.position = pos
            enemy.surface_normal = normal
            enemy.facing = fwd
            enemy.s = hatch.s_center
            enemy.spin_angle = 0.0
            return

        # Post-launch simultaneous sortie: burst off the open hatch and sweep smoothly into the player's corridor
        prev_pos = enemy.position
        enemy.hatch_launch_age += dt
        enemy.s = max(0.0, enemy.s - enemy.close_speed * dt)
        ahead_dist = enemy.s - self.player.s
        if ahead_dist < -ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            enemy.active = False
            return

        ease = 1.0 - (1.0 - min(1.0, enemy.hatch_launch_age / 1.15)) ** 3
        weave_u = math.sin(enemy.hatch_launch_age * 2.6 + enemy.phase) * 0.9 * ease
        weave_v = math.cos(enemy.hatch_launch_age * 2.1 + enemy.phase) * 0.55 * ease
        enemy.u = enemy.spawn_u + (enemy.target_u - enemy.spawn_u) * ease + weave_u
        enemy.v = enemy.spawn_v + (enemy.target_v - enemy.spawn_v) * ease + weave_v
        frame = self.rail.sample(enemy.s)
        enemy.position = frame.to_world(enemy.u, enemy.v)

        move_delta = enemy.position - prev_pos
        if move_delta.length() > 1e-3:  # noqa: PLR2004
            enemy.facing = move_delta.normalize()
        else:
            enemy.facing = frame.forward * -1.0
        enemy.spin_angle = max(-0.55, min(0.55, -(enemy.target_u - enemy.spawn_u) * 0.04 * (1.0 - ease)))

        if enemy.hatch_launch_age > 0.35 and ahead_dist > 14.0:  # noqa: PLR2004
            enemy.fire_timer -= dt
            if enemy.fire_timer <= 0.0:
                self._spawn_enemy_shot(enemy)
                enemy.fire_timer = 2.45

    def _fire_ballistic(self, origin: Vec3, target: Vec3, flight_time: float, source: str) -> None:
        """Launch a shell or bomb that gravity carries to a target in the given time."""
        self.projectiles.append(
            Projectile(
                position=origin,
                velocity=solve_ballistic_velocity(origin, target, flight_time),
                friendly=False,
                ttl=flight_time + BALLISTIC_EXTRA_TTL,
                radius=SHELL_RADIUS,
                is_ballistic=True,
                impact_point=target,
                source=source,
            )
        )

    def _predict_player_position(self, flight_time: float, du: float = 0.0, dv: float = 0.0) -> Vec3:
        """Return where the player will be after flight_time seconds if it holds its place on the screen."""
        s = self.player.s + self.player.speed * flight_time
        return self.rail.sample(s).to_world(self.player.u + du, self.player.v + dv)

    def _update_bomber(self, enemy: Enemy, dt: float) -> None:
        """Slide in above the flight path, drop bombs that fall into the player's way, then climb off."""
        ahead = enemy.s - self.player.s
        leaving = enemy.age > BOMBER_HOLD_TIME
        target_ahead = 170.0 if leaving else BOMBER_HOLD_AHEAD
        enemy.s = min(self.rail.total_length, enemy.s + self.player.speed * dt + (target_ahead - ahead) * dt * 0.9)
        if leaving and ahead > 130.0:  # noqa: PLR2004
            enemy.alive = False
            return
        enemy.entry_t = min(1.0, enemy.entry_t + dt * 0.5)
        ease = 1.0 - (1.0 - enemy.entry_t) ** 3
        climb = max(0.0, enemy.age - BOMBER_HOLD_TIME) * 6.0
        enemy.u = enemy.target_u + math.sin(enemy.age * 0.8 + enemy.phase) * 3.0
        enemy.v = enemy.spawn_v + (enemy.target_v - enemy.spawn_v) * ease + climb
        frame = self.rail.sample(enemy.s)
        enemy.position = frame.to_world(enemy.u, enemy.v)
        enemy.facing = frame.forward
        if leaving or enemy.entry_t < 0.8 or ahead > BOMBER_HOLD_AHEAD + 14.0:  # noqa: PLR2004
            return
        enemy.fire_timer -= dt
        if enemy.fire_timer <= 0.0:
            enemy.fire_timer = BOMBER_BOMB_INTERVAL
            origin = enemy.position - frame.up * 1.8
            fall_time = free_fall_time(origin.y - self.player.world_pos.y)
            if fall_time > 0.6:  # noqa: PLR2004
                self._fire_ballistic(origin, self._predict_player_position(fall_time), fall_time, "bomb")

    def _update_howitzer(self, enemy: Enemy, dt: float) -> None:
        """Lob shells in high arcs from the ground onto the player's predicted position."""
        ahead = enemy.s - self.player.s
        if ahead < -ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            return
        to_player = self.player.world_pos - enemy.position
        flat = Vec3(to_player.x, 0.0, to_player.z)
        if flat.length() > 1e-3:  # noqa: PLR2004
            enemy.facing = flat.normalize()
        if not (HOWITZER_RANGE[0] < ahead < HOWITZER_RANGE[1]):
            return
        enemy.fire_timer -= dt
        if enemy.fire_timer <= 0.0:
            enemy.fire_timer = HOWITZER_INTERVAL
            # Every second shell goes wide on the side the player might dodge to
            shots = int(enemy.age / HOWITZER_INTERVAL)
            du = 0.0 if (shots + enemy.enemy_id) % 2 == 0 else math.copysign(4.5, math.sin(enemy.phase + shots))
            self._fire_ballistic(
                enemy.position + Vec3(0.0, HOWITZER_MUZZLE_HEIGHT - 1.4, 0.0),
                self._predict_player_position(HOWITZER_SHELL_TIME, du),
                HOWITZER_SHELL_TIME,
                "shell",
            )

    def wingman_ghosting(self, wingman: Wingman) -> float:
        """Return how see-through a wingman is drawn: 1 behind the player in V formation, 0 beside or ahead of it."""
        if self.stage in ("space", "asteroid", "fleet"):
            return 0.0  # Ring formation, in one plane with the player
        behind = -(wingman.position - self.player.world_pos).dot(self.player.forward)
        near, far = WINGMAN_GHOST_BEHIND
        return max(0.0, min(1.0, (behind - near) / (far - near)))

    @property
    def siege_engaged(self) -> bool:
        """Return True while the squadron fights the mortar fortress in front of the shaft."""
        boss = self.active_boss
        return (
            boss is not None
            and boss.alive
            and boss.kind == "siege_mortar"
            and self.player.s >= self.siege_hold_s - SIEGE_ENGAGE_AHEAD
        )

    def _update_planet_pace(self, dt: float) -> None:
        """Fall from orbit, brake to a hover in front of the fortress, and dive into the shaft once it is destroyed."""
        p = self.player
        if p.s < self._entry_end_s:
            self._entry_age += dt
            p.speed = entry_speed(self._entry_end_s - p.s, BASE_SPEED)
            return
        p.speed += (BASE_SPEED - p.speed) * min(1.0, dt * 1.5)
        if self.active_boss is not None and self.active_boss.alive:
            p.speed = min(p.speed, max(0.0, self.siege_hold_s - p.s) * 0.9)
        elif p.s >= self.rail.total_length - END_MARGIN_S:
            p.speed = 0.0

    def _update_entry_debris(self) -> None:
        """Move the debris that falls along with the squadron. It comes to rest once the squadron has slowed down."""
        for idx, obs in enumerate(self.obstacles):
            if obs.pass_time is None:
                continue
            s = max(0.0, self.player.s + (obs.pass_time - self._entry_age) * DEBRIS_CLOSING_SPEED)
            self.obstacles[idx] = replace(obs, s=s, position=self.rail.sample(s).to_world(obs.u, obs.v))

    @property
    def siege_reserves_rising(self) -> bool:
        """Return True while the reserve mortars of the fortress are coming up."""
        boss = self.active_boss
        return self.siege_engaged and boss is not None and any(pod.rise < 1.0 for pod in boss.pods)

    def _raise_siege_reserves(self, boss: DomeBoss, dt: float) -> None:
        """Push the reserve mortars up through the deck once the first ones are destroyed."""
        if boss.reserve_pods and not any(pod.alive for pod in boss.pods):
            boss.pods.extend(boss.reserve_pods)
            boss.reserve_pods = []
        ground = boss.position - Vec3(0.0, SIEGE_BOSS_CORE_HEIGHT, 0.0)
        for pod in boss.pods:
            if pod.rise >= 1.0:
                continue
            was_waiting = pod.rise <= 0.0
            pod.rise = min(1.0, pod.rise + dt / SIEGE_RESERVE_RISE_TIME)
            t = max(0.0, pod.rise)
            depth = SIEGE_RESERVE_DEPTH * (1.0 - t * t * (3.0 - 2.0 * t))
            pod.position = ground + pod.local_offset - Vec3(0.0, depth, 0.0)
            if was_waiting and pod.rise > 0.0:
                hatch = ground + Vec3(pod.local_offset.x, SIEGE_DECK_HEIGHT, pod.local_offset.z)
                self.bursts.append(BurstEffect(position=hatch, duration=0.7, color=(0.95, 0.78, 0.55, 1.0)))

    def _update_siege_curtain(self, dt: float, boss: DomeBoss) -> None:
        """Throw volleys of shells in rows across the corridor; every volley fills more of the pattern."""
        self._siege_curtain_timer -= dt
        if self._siege_curtain_timer <= 0.0:
            rows = siege_curtain_rows(self._siege_curtain_count)
            self._siege_curtain_timer = (len(rows) - 1) * SIEGE_CURTAIN_ROW_DELAY + SIEGE_CURTAIN_PAUSE
            # Follow the player by up to half a column: no spot between two columns stays safe, and the gaps stay in reach
            reach = 0.5 * SIEGE_CURTAIN_SPACING
            shift = max(-reach, min(reach, self.player.u)) - self.player.u
            for idx, cols in enumerate(rows):
                targets = [
                    (col, self._predict_player_position(SIEGE_SHELL_TIME, shift + col * SIEGE_CURTAIN_SPACING))
                    for col in cols
                ]
                self._siege_curtain_rows.append((self.elapsed + idx * SIEGE_CURTAIN_ROW_DELAY, targets))
            self._siege_curtain_count += 1
        while self._siege_curtain_rows and self._siege_curtain_rows[0][0] <= self.elapsed:
            _, targets = self._siege_curtain_rows.pop(0)
            for col, target in targets:
                self._fire_ballistic(boss.position + Vec3(col * 1.8, 3.0, 2.0), target, SIEGE_SHELL_TIME, "shell")

    def _update_siege_mortar(self, dt: float) -> None:
        """Run the provisional Stage 5 boss: mortars, reserve mortars, then the core behind curtains of shells."""
        boss = self.active_boss
        if boss is None or boss.kind != "siege_mortar" or not boss.alive or not self.siege_engaged:
            return
        self.player.section_name = f"BOSS: {boss.name}"
        boss.approach_ahead = 0.0
        boss.approach_age += dt
        boss.spin += dt * 0.6
        self._raise_siege_reserves(boss, dt)

        for pod in boss.pods:
            if not pod.alive or pod.rise < 1.0:
                continue
            pod.fire_timer -= dt
            if pod.fire_timer <= 0.0:
                pod.fire_timer = SIEGE_MORTAR_INTERVAL
                boss.volley_count += 1
                du = (0.0, 4.0, 0.0, -4.0)[boss.volley_count % 4]
                self._fire_ballistic(
                    pod.position + Vec3(0.0, 2.2, 0.0),
                    self._predict_player_position(SIEGE_SHELL_TIME, du),
                    SIEGE_SHELL_TIME,
                    "shell",
                )

        if not boss.has_active_barrier:
            boss.core_exposure = min(1.0, boss.core_exposure + dt / SIEGE_ARMOR_SINK_TIME)
            self._update_siege_curtain(dt, boss)

        boss.fire_timer -= dt
        if boss.fire_timer <= 0.0:
            boss.fire_timer = SIEGE_CORE_INTERVAL
            to_player = self.player.world_pos - boss.position
            direction = to_player.normalize()
            for speed in (ENEMY_SHOT_SPEED, ENEMY_SHOT_SPEED * 1.3):
                self.projectiles.append(
                    Projectile(
                        position=boss.position + direction * (boss.radius + 0.6),
                        velocity=direction * speed,
                        friendly=False,
                        ttl=4.0,
                        radius=0.52,
                        source="boss shot",
                    )
                )

    def _update_repair_bot(self, enemy: Enemy) -> None:
        """Carry an unarmed repair robot around with its pillar while it creeps up and down the shaft."""
        cyl = self._station_cyl_by_id.get(enemy.host_cylinder_id)
        ahead = enemy.base_s - self.player.s
        if cyl is None or ahead < -ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            enemy.active = False
            return
        enemy.active = ahead <= REPAIR_BOT_ACTIVE_AHEAD
        angle = enemy.host_base_angle + cyl.angle
        outward = cyl.right * math.cos(angle) + cyl.up * math.sin(angle)
        height = enemy.spiral_radius_u + math.sin(self.elapsed * 0.9 + enemy.phase) * 1.2
        # Cling to the side of the pillar that faces the approaching player
        enemy.surface_normal = cyl.axis_dir * -1.0
        enemy.position = (
            cyl.axis_origin
            + cyl.axis_dir * (enemy.base_s - cyl.s_start - REPAIR_PILLAR_RADIUS * 0.8)
            + outward * height
        )
        enemy.facing = outward
        enemy.u = cyl.center_u + math.cos(angle) * height
        enemy.v = cyl.center_v + math.sin(angle) * height

    def _update_station_crab_perched(self, enemy: Enemy, dt: float) -> None:
        """Ride the rotating mothership hull until in view, then jump up off its surface into the flight lanes."""
        cyl = self._station_cyl_by_id.get(enemy.host_cylinder_id)
        if cyl is None or self.player.s > enemy.base_s + ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            enemy.active = False
            return

        cam_s = max(0.0, self.player.s - SPACE_CAMERA_BACK_DIST)
        if not (cyl.s_end > cam_s and cyl.s_start < cam_s + STATION_VIS_RANGE):
            enemy.active = False
            return

        enemy.active = True
        angle = enemy.host_base_angle + cyl.angle
        axis_pt = cyl.axis_origin + cyl.axis_dir * (enemy.base_s - cyl.s_start)
        normal = (cyl.right * math.cos(angle) + cyl.up * math.sin(angle)).normalize()
        hull_r = station_hull_radius_at(enemy.base_s - cyl.s_start, enemy.host_base_angle, cyl.length)
        pos = axis_pt + normal * hull_r
        enemy.position = pos
        enemy.surface_normal = normal
        enemy.s = enemy.base_s
        enemy.u = cyl.center_u + math.cos(angle) * hull_r
        enemy.v = cyl.center_v + math.sin(angle) * hull_r
        enemy.spin_angle = 0.0

        to_player = self.player.world_pos - pos
        dist = to_player.length()
        face_aim = to_player - normal * to_player.dot(normal)
        enemy.facing = face_aim.normalize() if face_aim.length() > 1e-4 else cyl.axis_dir * -1.0  # noqa: PLR2004

        ahead = enemy.base_s - self.player.s
        facing_player = dist > 1e-4 and normal.dot(to_player * (1.0 / dist)) > 0.15  # noqa: PLR2004
        if not (8.0 <= ahead <= STATION_CRAB_LEAP_AHEAD and facing_player):  # noqa: PLR2004
            return
        if self._is_enemy_occluded_by_station(enemy) or not self.is_point_on_screen(pos):
            return

        enemy.crab_visible_time += dt
        # Crabs of a cluster jump one after another rather than all at once
        if enemy.crab_visible_time < 0.14 + (enemy.enemy_id % 4) * 0.16:
            return
        flight_time = max(0.50, min(1.35, dist / CRAB_LEAP_CLOSING_SPEED))
        sideways = to_player - cyl.axis_dir * to_player.dot(cyl.axis_dir)
        jump_speed = STATION_CRAB_JUMP_SPEED + (enemy.enemy_id * 7 % 10) * 0.5
        enemy.crab_state = "leaping"
        enemy.crab_velocity = (
            normal * jump_speed
            + sideways * (STATION_CRAB_HOMING / flight_time)
            - cyl.axis_dir * STATION_CRAB_DRIFT_SPEED
        )
        enemy.crab_leap_age = 0.0
        enemy.position = pos + normal * 0.35
        enemy.facing = enemy.crab_velocity.normalize()

    def _update_crab_enemy(self, enemy: Enemy, dt: float) -> None:
        """Ride a spinning asteroid facet or station drum until visible, then leap in zero-G."""
        if enemy.crab_state == "perched":
            if enemy.host_cylinder_id > 0:
                self._update_station_crab_perched(enemy, dt)
                return
            meteor = self._meteor_by_id.get(enemy.host_meteor_id)
            if meteor is None or meteor.passed:
                enemy.alive = False
                enemy.active = False
                return
            if not meteor.active:
                return

            enemy.active = True
            pos, normal, tangent = compute_rock_surface_pose(
                meteor.position, meteor.rot_x, meteor.rot_y, meteor.scale, enemy.host_face_index
            )
            enemy.position = pos
            enemy.surface_normal = normal
            enemy.s = meteor.s
            enemy.u = meteor.u
            enemy.v = meteor.v
            enemy.spin_angle = 0.0

            to_player = self.player.world_pos - pos
            dist = to_player.length()
            face_aim = to_player - normal * to_player.dot(normal)
            enemy.facing = face_aim.normalize() if face_aim.length() > 1e-4 else tangent  # noqa: PLR2004

            rel = pos - self.player.world_pos
            ahead = rel.dot(self.player.forward)
            facing_player = dist > 1e-4 and normal.dot(to_player * (1.0 / dist)) > 0.15  # noqa: PLR2004
            if ahead >= 5.0 and facing_player and self.is_point_on_screen(pos):  # noqa: PLR2004
                enemy.crab_visible_time += dt
                leap_delay = 0.16 + (enemy.host_face_index % 3) * 0.10
                if enemy.crab_visible_time >= leap_delay:
                    flight_time = max(0.50, min(1.35, dist / CRAB_LEAP_CLOSING_SPEED))
                    future_s = min(self.rail.total_length - 2.0, self.player.s + self.player.speed * flight_time)
                    intercept = self.rail.sample(future_s).to_world(self.player.u, self.player.v)
                    v_crab = (intercept - pos) * (1.0 / flight_time)
                    m_frame = self.rail.sample(meteor.s)
                    v_meteor = m_frame.right * meteor.vel_u + m_frame.up * meteor.vel_v + m_frame.forward * meteor.vel_s
                    if (v_crab - v_meteor).dot(normal) >= CRAB_MIN_SEPARATION_SPEED:
                        enemy.crab_state = "leaping"
                        enemy.crab_velocity = v_crab
                        enemy.crab_leap_age = 0.0
                        enemy.position = pos + normal * 0.25
                        rel_vel = v_crab - self.player.forward * self.player.speed
                        enemy.facing = (
                            rel_vel.normalize() if rel_vel.length() > 1e-4 else (to_player * (1.0 / dist))  # noqa: PLR2004
                        )
            return

        # Zero-G ballistic flight: sail straight at constant velocity toward the player's path
        enemy.crab_leap_age += dt
        enemy.position = enemy.position + enemy.crab_velocity * dt
        rel = enemy.position - self.player.world_pos
        ahead = rel.dot(self.player.forward)
        enemy.s = max(0.0, self.player.s + ahead)
        enemy.spin_angle += dt * 3.6
        if ahead < -ENEMY_DESPAWN_BEHIND or enemy.crab_leap_age > CRAB_LEAP_TTL:
            enemy.alive = False
            enemy.active = False

    def _spawn_enemy_shot(self, enemy: Enemy) -> None:
        if self.stage == "asteroid":
            # Looser non-homing scatter in the asteroid belt so enemies don't focus-fire the player
            spread_u = math.sin(enemy.phase * 2.3 + self.elapsed) * 5.0
            spread_v = math.cos(enemy.phase * 1.7 + self.elapsed) * 3.0
            lead_target = (
                self.player.world_pos
                + self.player.forward * (self.player.speed * 0.25)
                + self.player.right * spread_u
                + self.player.up * spread_v
            )
        else:
            lead_target = self.player.world_pos + self.player.forward * (self.player.speed * 0.30)
        to_target = lead_target - enemy.position
        dist = to_target.length()
        if dist < 1e-4:  # noqa: PLR2004
            return
        direction = to_target * (1.0 / dist)
        self.projectiles.append(
            Projectile(
                position=enemy.position + direction * (enemy.radius + 0.5),
                velocity=direction * (STRONGHOLD_SHOT_SPEED if self.stage == "stronghold" else ENEMY_SHOT_SPEED),
                friendly=False,
                ttl=3.8,
                radius=0.45,
                source=f"{enemy.kind} shot",
            )
        )

    def _update_projectiles(self, dt: float) -> None:
        remaining: list[Projectile] = []
        for proj in self.projectiles:
            proj.ttl -= dt
            if proj.ttl <= 0.0:
                continue
            if proj.is_ballistic:
                proj.position = proj.position + proj.velocity * dt + PLANET_GRAVITY * (0.5 * dt * dt)
                proj.velocity = proj.velocity + PLANET_GRAVITY * dt
                if self.planet is not None and proj.velocity.y < 0.0:
                    ground_y = self.planet.height_at(proj.position.x, proj.position.z)
                    if proj.position.y <= ground_y:
                        self.bursts.append(
                            BurstEffect(position=proj.position, duration=0.45, color=(1.0, 0.62, 0.28, 1.0))
                        )
                        continue
            else:
                proj.position = proj.position + proj.velocity * dt

            if self._hits_obstacle(proj.position, proj.radius):
                continue

            if proj.friendly:
                if self._try_hit_target(proj):
                    continue
            elif (proj.position - self.player.world_pos).length() <= PLAYER_RADIUS + proj.radius:
                if proj.damage > 0:
                    self._damage_player(proj.source)
                else:
                    # Weak autocannon round deals no HP damage but jolts the ship and disrupts shooting
                    vel_len = proj.velocity.length()
                    imp_dir = proj.velocity * (1.0 / vel_len) if vel_len > 1e-4 else self.player.right  # noqa: PLR2004
                    jolt_strength = 0.55 if self.moon_boss_engaged else 0.65
                    self._apply_ship_jolt(imp_dir, strength=jolt_strength)
                    self.bursts.append(
                        BurstEffect(position=proj.position, duration=0.16, color=(0.96, 0.90, 0.62, 1.0))
                    )
                continue
            elif proj.damage == 0 and self.moon_boss_engaged:
                # Weak rounds from surrounding boss-ring tanks also ping off the encircling wingmen
                hit_wingman = False
                for wm in self.wingmen:
                    if (proj.position - wm.position).length() <= 1.25 + proj.radius:
                        wm.bank_angle = max(
                            -0.85, min(0.85, wm.bank_angle + (0.35 if wm.slot_index % 2 == 0 else -0.35))
                        )
                        self.bursts.append(
                            BurstEffect(position=proj.position, duration=0.14, color=(0.96, 0.90, 0.62, 1.0))
                        )
                        hit_wingman = True
                        break
                if hit_wingman:
                    continue

            remaining.append(proj)

        self.projectiles = remaining

    def _apply_damage_to_moon_tank(self, tank: MoonTank, *, damage: int) -> None:
        tank.hp -= damage
        if tank.hp <= 0:
            tank.alive = False
            self.player.score += 50
            self.bursts.append(BurstEffect(position=tank.center, duration=0.32))
            if tank is not self.supply_carrier or self.stage_cleared:  # That one falls apart into voxels on the spot
                self._add_wreck(
                    "tank", tank.position, perched_orientation(tank.normal, tank.facing), Vec3(0.0, 0.0, 0.0)
                )
            self._count_kill(tank, tank.facing)

    def _try_hit_target(self, proj: Projectile) -> bool:
        """Damage the first target that a shot of the squadron touches."""
        for kind in SHOT_TARGET_ORDER:
            if kind == "boss" and self.active_boss is not None and self.active_boss.kind in BOSSES_WITHOUT_CORE:
                continue
            for _, target in self._targets_of_kind(kind):
                if (proj.position - target_center(target)).length() <= target.radius + proj.radius:
                    self._damage_target(target, damage=1, from_wingman=proj.from_wingman)
                    return True
        return False

    def _update_bursts(self, dt: float) -> None:
        self._carry_effects_on_hulls()
        alive_bursts: list[BurstEffect] = []
        for burst in self.bursts:
            burst.age += dt
            burst.position += burst.velocity * dt
            burst.velocity *= math.exp(-WRECK_SLOWDOWN * dt)
            if burst.age < burst.lifetime:
                alive_bursts.append(burst)
        self.bursts = alive_bursts
        for wreck in self.wrecks:
            for spot in wreck.advance(dt):
                burst = BurstEffect(spot, duration=WRECK_BLAST_TIME, velocity=wreck.velocity, color=WRECK_BLAST_COLOR)
                if wreck.mount is not None:
                    self._mount_on_asteroid(burst)
                if wreck.hull_mount is not None:
                    self._mount_on_hull(burst, wreck.hull_mount.cylinder_id, wreck.hull_mount.piece_id)
                self.bursts.append(burst)
        self.wrecks = [wreck for wreck in self.wrecks if not wreck.is_over]

    def _measure_enemy_velocities(self, dt: float) -> None:
        for enemy in self.enemies:
            if not enemy.alive or not enemy.active:
                enemy.last_position = None
                continue
            if enemy.last_position is not None:
                enemy.velocity = (enemy.position - enemy.last_position) * (1.0 / dt)
            enemy.last_position = enemy.position

    def _add_enemy_wreck(self, enemy: Enemy) -> None:
        shape = wreck_shape(enemy.kind)
        self._add_wreck(shape, enemy.position, enemy_orientation(enemy), _wreck_velocity(enemy))
        is_attached = (
            enemy.kind == "repair_bot"
            or (enemy.kind == "hatch_drone" and not enemy.hatch_launched)
            or (enemy.kind == "crab" and enemy.crab_state == "perched")
        )
        if is_attached:
            self._mount_last_wreck_on_hull(enemy.host_cylinder_id)

    def _add_beacon_wreck(self, beacon: Beacon) -> None:
        self._add_wreck(
            "beacon",
            beacon.position,
            beacon_orientation(beacon.spin),
            beacon.velocity,
            tint=LAUNCHED_BEACON_TINT if beacon.is_launched else (1.0, 1.0, 1.0),
        )

    def generator_orientation(self, pod: BossPod, boss: DomeBoss) -> Mat4:
        """Return how a barrier generator is turned. Those of the laser tower turn before the fight starts."""
        spin = self.elapsed * MOON_GENERATOR_SPIN if boss.kind == "moon_tower" else boss.spin
        return generator_orientation(spin, pod.radius)

    def _add_generator_wreck(self, pod: BossPod, boss: DomeBoss, velocity: Vec3) -> None:
        self._add_wreck("generator", pod.position, self.generator_orientation(pod, boss), velocity)

    def facing_player_orientation(self, position: Vec3, roll: float = 0.0) -> Mat4:
        """Return how a model at some position looks at the player, rolled about its line of sight."""
        away = position - self.player.world_pos
        away = away.normalize() if away.length() > 1e-4 else self.player.forward  # noqa: PLR2004
        ref = Vec3(0.0, 1.0, 0.0) if abs(away.y) < 0.95 else self.player.up  # noqa: PLR2004
        return facing_orientation(away, ref, roll)

    def stronghold_boss_orientation(self, boss: DomeBoss) -> Mat4:
        """Return how a boss of the stronghold is turned: its shells between the pods and its eye on the player."""
        roll = boss.spin * STRONGHOLD_POD_TURN - math.pi  # The export has turned the models half around
        return self.facing_player_orientation(boss.position, roll)

    def _add_stronghold_wreck(
        self, shape: str, position: Vec3, orientation: Mat4, tint: tuple[float, float, float]
    ) -> None:
        """Let a boss of the stronghold or one of its pods come apart, along with the explosion that was added last."""
        # They flew ahead of the squadron along its circle around the shaft
        boss = self.active_boss
        layer = self.stronghold_layers[boss.layer_index if boss is not None else self.stronghold_layer_idx]
        angle = self.stronghold_angle - layer.boss_arc / layer.orbit_radius
        course = sample_stronghold_frame(angle, layer.orbit_y, 0.0, radius=layer.orbit_radius).forward
        velocity = course * min(WRECK_MAX_SPEED, self.player.speed)
        self.bursts[-1].velocity = velocity
        self._add_wreck(shape, position, orientation, velocity, tint=tint)

    def _add_tower_part_wreck(self, pod: BossPod, boss: DomeBoss) -> None:
        still = Vec3(0.0, 0.0, 0.0)
        if pod.pod_kind == "barrier_gen":
            self._add_generator_wreck(pod, boss, still)
        elif pod.pod_kind != "tower_pillar":
            position, orientation = tower_part_placement(pod)
            self._add_wreck(pod.pod_kind, position, orientation, still, tint=worn_tint(pod))
        elif pod.barrier_group > 0:  # The lowest pillar is part of the tower itself
            self._add_wreck("tower_pillar", pod.position, Mat4(), still)

    def _add_mining_wreck(self, pod: BossPod, boss: DomeBoss, burst: BurstEffect) -> None:
        """Let a part of the mining asteroid come apart in its place there, along with its explosion."""
        if pod.pod_kind == "barrier_gen":
            self._add_generator_wreck(pod, boss, Vec3(0.0, 0.0, 0.0))
        else:
            p = self.player
            place = mining_orientation(p.right, p.up, p.forward)
            self._add_wreck(pod.pod_kind, pod.position, place, Vec3(0.0, 0.0, 0.0))
        self._mount_on_asteroid(self.wrecks[-1])
        self._mount_on_asteroid(burst)

    def _mount_on_asteroid(self, effect: Wreck | BurstEffect) -> None:
        if self.active_boss is not None:
            offset, frame = effect.position - self.active_boss.asteroid_pos, self._frame
            effect.mount = Vec3(offset.dot(frame.right), offset.dot(frame.up), offset.dot(frame.forward))

    def _hull_frame(self, cylinder_id: int, piece_id: int) -> Mat4 | None:
        """Return the axis and the rotation of a ship, or of a piece of the one that splits."""
        hull = self._station_split_by_id.get(piece_id) if piece_id > 0 else self._station_cyl_by_id.get(cylinder_id)
        if hull is None:
            return None
        cos_a, sin_a = math.cos(hull.angle), math.sin(hull.angle)
        turned = basis_orientation(
            hull.right * cos_a + hull.up * sin_a, hull.up * cos_a - hull.right * sin_a, hull.right.cross(hull.up)
        )
        return Mat4.from_translation(hull.axis_origin) @ turned

    def _mount_last_wreck_on_hull(self, cylinder_id: int, piece_id: int = 0) -> None:
        """Let the wreck that was added last and its explosion turn with the ship, if there is one under them."""
        self._mount_on_hull(self.wrecks[-1], cylinder_id, piece_id)
        self._mount_on_hull(self.bursts[-1], cylinder_id, piece_id)

    def _mount_on_hull(self, effect: Wreck | BurstEffect, cylinder_id: int, piece_id: int) -> None:
        frame = self._hull_frame(cylinder_id, piece_id)
        if frame is None:
            return
        place = Mat4.from_translation(effect.position)
        if isinstance(effect, Wreck):
            place = place @ effect.orientation
        effect.velocity = Vec3(0.0, 0.0, 0.0)
        effect.hull_mount = HullMount(cylinder_id, piece_id, ~frame @ place)

    def _carry_effects_on_hulls(self) -> None:
        effects: list[Wreck | BurstEffect] = [*self.wrecks, *self.bursts]
        for effect in effects:
            mount = effect.hull_mount
            frame = self._hull_frame(mount.cylinder_id, mount.piece_id) if mount is not None else None
            if mount is None or frame is None:
                continue
            place = frame @ mount.place
            effect.position = Vec3(place[12], place[13], place[14])
            if isinstance(effect, Wreck):
                effect.orientation = Mat4(*place[:12], 0.0, 0.0, 0.0, 1.0)

    def _carry_mounted_effects(self, boss: DomeBoss, frame: RailFrame) -> None:
        effects: list[Wreck | BurstEffect] = [*self.wrecks, *self.bursts]
        for effect in effects:
            if effect.mount is not None:
                place = effect.mount
                effect.position = (
                    boss.asteroid_pos + frame.right * place.x + frame.up * place.y + frame.forward * place.z
                )

    def _add_wreck(
        self,
        shape: str,
        position: Vec3,
        orientation: Mat4,
        velocity: Vec3,
        tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        """Let something come apart, never twice in a row in the same way."""
        count = len(WRECK_SEQUENCES[shape])
        variant = (self._wreck_variants.get(shape, 0) + self._wreck_rng.randint(1, count - 1)) % count
        self._wreck_variants[shape] = variant
        self.wrecks.append(Wreck(shape, variant, position, orientation, tint, velocity))

    def _hits_obstacle(self, point: Vec3, radius: float) -> bool:
        if any(point_hits_obstacle(point, radius, obs) for obs in self.obstacles):
            return True
        if self.cover_pillars and point_hits_cover(point, radius, self.cover_pillars, through_notch=True):
            return True
        if self.stage == "moon" and point.y - radius <= moon_terrain_height(point.x, point.z, self.crater_ridges):
            return True
        for cyl in (*self.station_cylinders, *self.visible_fleet_formation()):
            if cyl.is_splittable:
                continue
            rel = point - cyl.axis_origin
            axial = rel.dot(cyl.axis_dir)
            if 0.0 <= axial <= cyl.length:
                radial = rel - cyl.axis_dir * axial
                hull_angle = math.atan2(radial.dot(cyl.up), radial.dot(cyl.right)) - cyl.angle
                if radial.length() <= station_hull_radius_at(axial, hull_angle, cyl.length) + radius:
                    return True
        for piece in self.station_split_pieces:
            rel = point - piece.axis_origin
            axial = rel.dot(piece.axis_dir)
            if 0.0 <= axial <= piece.length:
                radial_u = rel.dot(piece.right)
                radial_v = rel.dot(piece.up)
                hull_angle = math.atan2(radial_v, radial_u) - piece.angle + (piece.slice_index + 0.5) * math.pi / 3.0
                if math.hypot(radial_u, radial_v) > station_hull_radius_at(axial, hull_angle, piece.length) + radius:
                    continue
                signed_dist, _qu, _qv, _nu, _nv = _closest_point_to_split_piece(
                    piece, piece.center_u + radial_u, piece.center_v + radial_v
                )
                if signed_dist <= radius:
                    return True
        return any(
            m.active and not m.passed and (point - m.position).length() <= m.radius * METEOR_SOLID_CORE_RATIO + radius
            for m in self.meteors
        )

    def _update_camera(self, dt: float) -> None:
        cam_blend = min(1.0, dt * 5.0)
        step = dt / VIEW_SWITCH_TIME
        self._view_t = min(1.0, self._view_t + step) if self.close_view else max(0.0, self._view_t - step)
        closeness = self._view_t * self._view_t * (3.0 - 2.0 * self._view_t)
        if self.stage in ("space", "asteroid", "fleet"):
            # Center camera on the player near the 12 o'clock arc of the giant 2x fixed ring
            # so flanking wingmen appear near screen edges while the far side extends off-screen.
            self.camera.smooth_u += (self.player.u - self.camera.smooth_u) * cam_blend
            self.camera.smooth_v += (self.player.v - self.camera.smooth_v) * cam_blend
            view = OPEN_FAR_VIEW.blend(OPEN_CLOSE_VIEW, closeness)
            cam_frame = self.rail.sample(max(0.0, self.player.s - view.back))
            look_frame = self.rail.sample(min(self.rail.total_length, self.player.s + CAMERA_LOOK_AHEAD))
            evade_turn = self.asteroid_evade_turn if (self.stage == "asteroid" and self.asteroid_cleared) else 0.0
            evade_look_u = self.asteroid_evade_sign * 14.0 * evade_turn
            evade_look_v = 4.5 * evade_turn
            self.camera.position = cam_frame.to_world(
                self.camera.smooth_u * view.follow_u,
                self.camera.smooth_v * view.follow_v + view.above,
            )
            self.camera.target = look_frame.to_world(
                self.camera.smooth_u * view.look_u + evade_look_u,
                self.camera.smooth_v * view.look_v + SPACE_CAMERA_LOOK_DOWN_OFFSET + evade_look_v,
            )
            if evade_turn > 1e-4:  # noqa: PLR2004
                cam_roll = -self.asteroid_evade_sign * 0.16 * evade_turn
                cr, sr = math.cos(cam_roll), math.sin(cam_roll)
                self.camera.up = (cam_frame.up * cr - cam_frame.right * sr).normalize()
            else:
                self.camera.up = cam_frame.up
            return

        view = FAR_VIEW.blend(CLOSE_VIEW, closeness)
        if self.stage == "stronghold":
            self.camera.smooth_u += (self.player.u - self.camera.smooth_u) * cam_blend
            self.camera.smooth_v += (self.player.v - self.camera.smooth_v) * cam_blend
            pitch = self.stronghold_pitch
            cur_r = self.stronghold_radius
            eff_r = max(18.0, cur_r)
            # The small rooms need a shorter camera arm, or the curve would carry the player off the screen
            back_arc = min(view.back, 0.40 * eff_r * view.back / CAMERA_BACK_DIST)
            look_arc = min(CAMERA_LOOK_AHEAD, 0.55 * eff_r)
            # A short arm of the close view also needs less height, and to follow the player more closely
            arm = 1.0 + (back_arc / view.back - 1.0) * closeness
            cam_angle = self.stronghold_angle + (back_arc * math.cos(pitch)) / eff_r
            cam_y = self.stronghold_y - back_arc * math.sin(pitch)
            look_angle = self.stronghold_angle - (look_arc * math.cos(pitch)) / eff_r
            look_y = self.stronghold_y + look_arc * math.sin(pitch)
            cam_frame = sample_stronghold_frame(cam_angle, cam_y, pitch, radius=cur_r)
            look_frame = sample_stronghold_frame(look_angle, look_y, pitch, radius=cur_r)
            self.camera.position = cam_frame.to_world(
                self.camera.smooth_u * (1.0 - (1.0 - view.follow_u) * arm),
                self.camera.smooth_v * (1.0 - (1.0 - view.follow_v) * arm) + view.above * arm,
            )
            self.camera.target = look_frame.to_world(
                self.camera.smooth_u * view.look_u + 0.12 * cur_r,  # Look into the curve less than the path bends
                self.camera.smooth_v * view.look_v + CAMERA_LOOK_DOWN_OFFSET,
            )
            self.camera.up = cam_frame.up
            return

        # Planet descent & Moon stage: follow the leading player smoothly
        self.camera.smooth_u += (self.player.u - self.camera.smooth_u) * cam_blend
        self.camera.smooth_v += (self.player.v - self.camera.smooth_v) * cam_blend

        if self.stage == "moon" and self.moon_boss_engaged:
            engage_t = min(1.0, self.moon_boss_age / 2.2)
            sway_u = math.sin(self.moon_boss_age * MOON_BOSS_SWAY_SPEED) * MOON_BOSS_SWAY_AMP * engage_t
            boss_view = MOON_BOSS_FAR_VIEW.blend(MOON_BOSS_CLOSE_VIEW, closeness)
            view = view.blend(boss_view, engage_t)
            base_cam = self.rail.sample(max(0.0, self.player.s - view.back))
            self.camera.position = Vec3(
                base_cam.position.x + sway_u + self.camera.smooth_u * view.follow_u,
                base_cam.position.y + self.camera.smooth_v * view.follow_v + view.above,
                base_cam.position.z,
            )
            self.camera.target = Vec3(
                self.moon_tower_base.x + self.camera.smooth_u * boss_view.look_u,
                19.5 + self.camera.smooth_v * boss_view.look_v,
                self.moon_tower_base.z,
            )
            self.camera.up = base_cam.up
            return

        cam_frame = self.rail.sample(max(0.0, self.player.s - view.back))
        look_frame = self.rail.sample(min(self.rail.total_length, self.player.s + CAMERA_LOOK_AHEAD))

        self.camera.position = cam_frame.to_world(
            self.camera.smooth_u * view.follow_u,
            self.camera.smooth_v * view.follow_v + view.above,
        )
        self.camera.target = look_frame.to_world(
            self.camera.smooth_u * view.look_u,
            self.camera.smooth_v * view.look_v + CAMERA_LOOK_DOWN_OFFSET,
        )
        self.camera.up = cam_frame.up
        if self.stage == "moon":
            eye = self.camera.position
            floor = moon_terrain_height(eye.x, eye.z, self.crater_ridges) + MOON_CAMERA_CLEARANCE
            self.camera.position = Vec3(eye.x, max(eye.y, floor), eye.z)
        if self.turbulence > 0.0:
            shake = 0.34 * self.turbulence
            offset = cam_frame.right * (shake * math.sin(self.elapsed * 31.0) * math.sin(self.elapsed * 5.3))
            offset = offset + cam_frame.up * (
                shake * math.sin(self.elapsed * 37.0 + 1.1) * math.sin(self.elapsed * 4.1)
            )
            self.camera.position = self.camera.position + offset
            self.camera.target = self.camera.target + offset * 2.4
