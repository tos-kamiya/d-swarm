# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Builders of what waits in each stage: ships, enemies, guns, and bosses."""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import replace
from itertools import combinations, pairwise
from typing import TYPE_CHECKING

from pyglet.math import Vec3

from dswarm.entities import (
    Beacon,
    BossPod,
    CrossingMeteor,
    DomeBoss,
    Enemy,
    MoonTank,
    RepairPillar,
    SpringTrap,
    StationCylinder,
    StationHatch,
    StationSplitPiece,
    StationTurret,
    StrongholdLayer,
    Wingman,
)
from dswarm.geometry import (
    choose_stake_face,
    closest_point_on_annular_sector_2d,
    compute_rock_surface_pose,
    moon_ridges_elevation,
    moon_terrain_height,
    moon_terrain_normal,
    warship_hull_radius,
)
from dswarm.rail import planet_course_s
from dswarm.tuning import (
    ASTEROID_BOSS_CENTER_AHEAD,
    ASTEROID_BOSS_DRIVER_BARRIER_XY,
    ASTEROID_BOSS_DRIVER_BARRIER_Z,
    ASTEROID_BOSS_DRIVER_HP,
    ASTEROID_BOSS_DRIVER_OFFSET,
    ASTEROID_BOSS_ENTRY_U,
    ASTEROID_BOSS_GEN_HP,
    ASTEROID_BOSS_ROBOT_BARRIER_XY,
    ASTEROID_BOSS_ROBOT_BARRIER_Z,
    ASTEROID_BOSS_ROBOT_HP,
    ASTEROID_BOSS_ROBOT_OFFSET,
    ASTEROID_CHARGER_TRIGGER_S,
    ASTEROID_START_S,
    BASE_SPEED,
    BOMBER_ALTITUDE,
    BOMBER_BOMB_INTERVAL,
    BOMBER_HP,
    CHAIN_SPACING_T,
    CHARGER_HOLD_DIST,
    CHARGER_HOLD_DURATION,
    CHARGER_RUSH_CLOSE_SPEED,
    CRAB_RADIUS,
    CROSSFIRE_GUN_GROUP,
    CROSSFIRE_GUN_HP,
    CROSSFIRE_GUN_OFFSET,
    CROSSFIRE_GUN_RADIAL,
    ENEMY_DESPAWN_BEHIND,
    ENEMY_FORMATIONS,
    FLEET_BOSS_HOLD_OFFSET,
    FLEET_BOSS_HP,
    FLEET_BOSS_OFFSET,
    FLEET_BOSS_RADIUS,
    FLEET_BOSS_ROLL_BRAKE_TIME,
    FLEET_BOSS_ROLL_SPEED,
    FLEET_BOSS_ROLL_STOP_DELAY,
    FLEET_ESCORT_DRONE_CLOSE_SPEED,
    FLEET_ESCORT_DRONE_ROWS,
    FLEET_FORMATION_PITCH,
    FLEET_FORMATION_SIZE,
    FLEET_ROW_COUNT,
    FLEET_ROW_FIRST_FACING_DELAY,
    FLEET_ROW_OFFSETS,
    FLEET_SLOW_RAMP_DIST,
    FLEET_SLOW_SPEED,
    FLEET_WAVE2_SLOW_AHEAD,
    HEAVY_BATTERY_FRONT,
    HEAVY_BATTERY_INNER_GAP,
    HEAVY_BATTERY_REAR,
    HEAVY_BATTERY_RING_SIZE,
    HOWITZER_HP,
    HOWITZER_RANGE,
    METEOR_CHAIN_DIAG_STEP,
    MOON_BOSS_CANNON_HP,
    MOON_BOSS_CORE_HP,
    MOON_BOSS_GEN_HP,
    MOON_BOSS_GROUND_CANNON_CENTER_Y,
    MOON_BOSS_GROUND_CANNON_DIST,
    MOON_BOSS_PANEL_HP,
    MOON_INFANTRY_RADIUS,
    MOON_ROOF,
    MOON_TANK_PATROL_SPEED,
    MOON_TOWER_EMITTER_HEIGHT,
    OCTAHEDRON_LOCAL_DIRS,
    PARKED_DRONE_FIRST_OFFSET,
    PARKED_DRONE_RADIAL,
    PARKED_DRONE_SPACING,
    PYRAMID_LOCAL_VERTS,
    REPAIR_BOT_DROP,
    REPAIR_BOT_RADIUS,
    REPAIR_BUSY_BOTS,
    REPAIR_PILLAR_FIRST_ROW,
    REPAIR_PILLAR_ROW_LEADS,
    REPAIR_PILLAR_ROW_SLOTS,
    REPAIR_PILLAR_ROW_STEP,
    REPAIR_PILLAR_SLOTS,
    REPAIR_PILLAR_TIP_RADII,
    REPAIR_STUB_TIP_RADII,
    REPAIR_WORKER_SLOTS,
    SHAFT_HEIGHT,
    SHAFT_LASER_HEIGHTS,
    SHAFT_LASER_ROWS,
    SHAFT_LASER_SPACING,
    SHAFT_RAIL_DEPTH,
    SIEGE_BOSS_CORE_HEIGHT,
    SIEGE_BOSS_HP,
    SIEGE_BOSS_RADIUS,
    SIEGE_MORTAR_HP,
    SIEGE_MORTAR_INTERVAL,
    SIEGE_MORTAR_OFFSETS,
    SIEGE_RESERVE_DEPTH,
    SIEGE_RESERVE_HP,
    SIEGE_RESERVE_OFFSETS,
    SIEGE_RESERVE_RISE_TIME,
    SIEGE_RESERVE_STAGGER,
    SPACE_BOSS_BARRIER_RADIUS,
    SPACE_BOSS_CORE_RADIUS,
    SPACE_BOSS_ENTRY_AHEAD,
    SPACE_BOSS_GEN_HP,
    SPACE_BOSS_HP,
    SPACE_RING_RADIUS,
    SPACE_WINGMAN_COUNT,
    SPIRAL_ANGULAR_SPEED,
    SPIRAL_CLOSE_SPEED,
    SPIRAL_RADIUS_U,
    SPIRAL_RADIUS_V,
    SPLIT_HULL_GUNS,
    SPLIT_SMALL_GUN_OFFSETS,
    SPLIT_SMALL_GUN_RADIAL,
    SPRINGER_COLUMNS,
    SPRINGER_GAP_COLUMNS,
    SPRINGER_GAPS,
    SPRINGER_PLANT_GAP,
    SPRINGER_ROWS,
    SPRINGER_SPACING,
    SPRINGER_TANK_GAP,
    START_S,
    STATION_ABREAST_STAGGERS,
    STATION_BOTTOM_CENTER_V,
    STATION_CHAIN_CLEARANCE,
    STATION_CHAIN_WIDE_CLEARANCE,
    STATION_CHAIN_WIDE_SPEED_RATIO,
    STATION_CRAB_ROWS,
    STATION_CRABS_PER_ROW,
    STATION_CYLINDERS_PER_WAVE,
    STATION_FIRST_CYLINDER_S,
    STATION_HATCH_ARC_SPAN,
    STATION_HATCH_AXIAL_LEN,
    STATION_HATCH_COLS,
    STATION_HATCH_DRONE_RADIUS,
    STATION_HATCH_SINGLE_AXIAL_LEN,
    STATION_HEAVY_TURRET_HP,
    STATION_INTER_WAVE_GAP,
    STATION_INTRA_WAVE_GAP,
    STATION_RADIUS,
    STATION_SEGMENT_LENGTH,
    STATION_SHIP_TYPES,
    STATION_SMALL_TURRET_RADIUS,
    STATION_SPIN_RATE,
    STATION_SPLIT_PHASE,
    STATION_SPLIT_SLICE_COUNT,
    STATION_SPLIT_SLOW_AHEAD,
    STATION_TURRET_HEIGHT,
    STATION_UPPER_CENTER_U,
    STATION_UPPER_CENTER_V,
    STATION_VIS_RANGE,
    STRONGHOLD_CHASE_SPEED,
    STRONGHOLD_CORRIDOR_U_HALF,
    STRONGHOLD_ORBIT_HEIGHT,
    TOWER_TURRET_HEIGHTS,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dswarm.cover import CoverPillar
    from dswarm.entities import StationLane
    from dswarm.geometry import CraterRidge, MoonPlant, Obstacle, PlanetSurface
    from dswarm.rail import RailFrame, RailPath


def compute_station_hatch_frame(cyl: StationCylinder, hatch: StationHatch) -> tuple[Vec3, Vec3, Vec3, Vec3]:
    """Return right-handed (hinge_pos, x_axis, outward, forward_dir) at the axial end-edge hinge."""
    angle = hatch.base_angle + cyl.angle
    axis_pt = cyl.axis_origin + cyl.axis_dir * (hatch.s_center - cyl.s_start)
    outward = (cyl.right * math.cos(angle) + cyl.up * math.sin(angle)).normalize()
    sign = 1.0 if hatch.hinge_side >= 0 else -1.0
    x_axis = (cyl.axis_dir.cross(outward) * sign).normalize()
    forward_dir = cyl.axis_dir * sign
    hinge_pos = axis_pt + outward * hatch.mount_radius
    return (hinge_pos, x_axis, outward, forward_dir)


def compute_hatch_drone_pose(
    cyl: StationCylinder,
    hatch: StationHatch,
    slot_index: int,
    cols: int = STATION_HATCH_COLS,
) -> tuple[Vec3, Vec3, Vec3]:
    """Return (world_pos, world_normal, world_fwd) for a mini-fighter clinging inside a 2-row end-hinged door."""
    hinge_pos, x_axis, outward, _forward_dir = compute_station_hatch_frame(cyl, hatch)
    row = slot_index // max(1, cols)
    col = slot_index % max(1, cols)
    frac = 0.5 if cols <= 1 else col / (cols - 1)
    phi = hatch.arc_span * (0.14 + 0.72 * frac)
    r_in = hatch.mount_radius
    lx0 = r_in * math.sin(phi)
    ly0 = r_in * math.cos(phi) - r_in - 0.14
    nx0 = -math.sin(phi)
    ny0 = -math.cos(phi)

    # Door swings outward by +open_angle around local +Z (the axial hinge line)
    cos_o = math.cos(hatch.open_angle)
    sin_o = math.sin(hatch.open_angle)
    lx = lx0 * cos_o - ly0 * sin_o
    ly = lx0 * sin_o + ly0 * cos_o
    nx = nx0 * cos_o - ny0 * sin_o
    ny = nx0 * sin_o + ny0 * cos_o

    # 1-row hatches center axially; 2-row hatches place Row 0 near front (-axis_dir) and Row 1 near rear (+axis_dir)
    row_s_offset = 0.0 if hatch.rows <= 1 else (-0.23 if row == 0 else 0.23) * hatch.axial_len
    world_pos = hinge_pos + x_axis * lx + outward * ly + cyl.axis_dir * row_s_offset
    world_normal = (x_axis * nx + outward * ny).normalize()
    world_fwd = cyl.axis_dir * -1.0
    return (world_pos, world_normal, world_fwd)


def _append_enemy_formation(
    enemies: list[Enemy],
    rail: RailPath,
    *,
    formation_id: int,
    pattern: str,
    kind: str,
    trig_frac: float,
    ahead: float,
    su_m: float,
    sv_m: float,
    tu_r: float,
    tv_r: float,
    close_spd: float,
    base_fire_delay: float,
    fire_stagger: float,
    hp: int = 2,
    v_bias: float = 0.0,
) -> None:
    """Append a cohesive multi-ship enemy squadron sharing trigger_s, phase, and close_speed."""
    total = rail.total_length
    trigger_s = trig_frac * total
    leader_base_s = min(total - 24.0, trigger_s + ahead)
    leader_frame = rail.sample(leader_base_s)
    leader_spawn_u = su_m * leader_frame.u_half
    leader_spawn_v = sv_m * leader_frame.v_half + v_bias
    leader_target_u = tu_r * leader_frame.u_half
    leader_target_v = tv_r * leader_frame.v_half + v_bias
    shared_phase = formation_id * 1.15

    offsets = ENEMY_FORMATIONS[pattern]
    for member_idx, (ds, du, dv) in enumerate(offsets):
        enemy_id = len(enemies) + 1
        member_s = min(total - 14.0, leader_base_s + ds)
        frame = rail.sample(member_s)
        spawn_u = leader_spawn_u + du
        spawn_v = leader_spawn_v + dv
        target_u = leader_target_u + du
        target_v = leader_target_v + dv
        enemies.append(
            Enemy(
                enemy_id=enemy_id,
                kind=kind,
                trigger_s=trigger_s,
                base_s=member_s,
                s=member_s,
                u=spawn_u,
                v=spawn_v,
                spawn_u=spawn_u,
                spawn_v=spawn_v,
                target_u=target_u,
                target_v=target_v,
                close_speed=close_spd,
                position=frame.to_world(spawn_u, spawn_v),
                facing=frame.forward * -1.0,
                hp=hp,
                max_hp=hp,
                fire_timer=base_fire_delay + member_idx * fire_stagger,
                phase=shared_phase,
                formation_id=formation_id,
            )
        )


def _append_charger_wave(
    enemies: list[Enemy],
    rail: RailPath,
    *,
    wave_idx: int,
    trigger_s: float,
    members: tuple[tuple[float, float, float, float, float, float], ...],
) -> None:
    """Append chargers that rush in together, each as (ahead, spawn_u, spawn_v, hold_u, hold_v, hold_dist)."""
    for m_idx, (ahead, su, sv, hu, hv, h_dist) in enumerate(members):
        base_s = min(rail.total_length - 14.0, trigger_s + ahead)
        frame = rail.sample(base_s)
        enemies.append(
            Enemy(
                enemy_id=len(enemies) + 1,
                kind="charger",
                trigger_s=trigger_s,
                base_s=base_s,
                s=base_s,
                u=su,
                v=sv,
                spawn_u=su,
                spawn_v=sv,
                target_u=hu,
                target_v=hv,
                close_speed=CHARGER_RUSH_CLOSE_SPEED,
                position=frame.to_world(su, sv),
                facing=frame.forward * -1.0,
                radius=1.65,
                hp=2,
                max_hp=2,
                fire_timer=0.85 + m_idx * 0.35,
                phase=wave_idx * 1.4 + m_idx * 0.9,
                formation_id=0,
                hold_dist=h_dist,
                hold_duration=CHARGER_HOLD_DURATION,
            )
        )


def build_space_wingmen() -> list[Wingman]:
    """Create 5 wingmen occupying a 6-slot circle (leaving 90 deg / top-center for the player)."""
    total_slots = SPACE_WINGMAN_COUNT + 1
    wingmen: list[Wingman] = []
    for slot in range(1, total_slots):
        angle = (math.pi * 0.5) + (2.0 * math.pi * slot) / total_slots
        wingmen.append(
            Wingman(
                slot_index=slot,
                angle_rad=angle,
                fire_cooldown=0.95 + slot * 0.30,
            )
        )
    return wingmen


def build_v_wingmen() -> list[Wingman]:
    """Create 5 wingmen in a V-formation (2 left, 3 right) that fan into a 6-way boss surround."""
    # (slot_index, trail_s, lateral_u, vertical_v, boss_surround_deg around tower where player is 0 deg / +Z)
    moon_slots = (
        (1, -8.5, -15.0, -0.51, -60.0),  # Left inner -> 300 deg (front-left)
        (2, -8.5, 15.0, -0.51, 60.0),  # Right inner -> 60 deg (front-right)
        (3, -17.7, -29.2, -1.53, -120.0),  # Left outer -> 240 deg (rear-left)
        (4, -17.7, 29.2, -1.53, 120.0),  # Right mid -> 120 deg (rear-right)
        (5, -26.5, 43.0, -2.55, 180.0),  # Right outer -> 180 deg (swings around right to rear of tower)
    )
    return [
        Wingman(
            slot_index=slot,
            angle_rad=math.radians(surround_deg),
            v_offset_s=ds,
            v_offset_u=du,
            v_offset_v=dv,
            fire_cooldown=0.50 + slot * 0.20,
        )
        for slot, ds, du, dv, surround_deg in moon_slots
    ]


def build_asteroid_meteors(rail: RailPath) -> list[CrossingMeteor]:
    """Build opening small foreshadowing asteroids followed by medium-to-colossal crossing meteors.

    The stage opens with small asteroids drifting slowly across the screen while no enemies are
    present, telegraphing the approaching asteroid belt. Once combat begins after the solo spiral
    carrier exits, larger and colossal meteors sweep across the corridor at 1/3 relative speed.
    """
    total = rail.total_length
    meteors: list[CrossingMeteor] = []
    stake_rng = random.Random(2)  # noqa: S311

    # Opening foreshadowing pebbles: 2 small, well-spaced rocks drifting gently across the forward view
    # (trigger_offset_s, lead_s, start_u, start_v, vel_u, vel_v, vel_s, radius, color)
    intro_specs: tuple[
        tuple[float, float, float, float, float, float, float, float, tuple[float, float, float, float]], ...
    ] = (
        (2.0, 38.0, -48.0, -3.0, 11.5, -1.2, 19.5, 1.65, (0.62, 0.53, 0.44, 1.0)),
        (82.0, 42.0, 56.0, 5.0, -11.0, -1.6, 19.5, 1.45, (0.64, 0.55, 0.47, 1.0)),
    )
    for idx, (trig_off, lead_s, su, sv, vu, vv, vs, radius, color) in enumerate(intro_specs, start=1):
        trigger_s = ASTEROID_START_S + trig_off
        start_s = min(total - 10.0, trigger_s + lead_s)
        rel_spd = max(1.0, BASE_SPEED - vs)
        cross_s = min(total - 10.0, trigger_s + BASE_SPEED * (lead_s / rel_spd))
        frame = rail.sample(start_s)
        scale = Vec3(radius * 1.15, radius * 0.92, radius * 1.08)
        meteors.append(
            CrossingMeteor(
                meteor_id=idx,
                trigger_s=trigger_s,
                start_s=start_s,
                cross_s=cross_s,
                s=start_s,
                u=su,
                v=sv,
                start_u=su,
                start_v=sv,
                vel_u=vu,
                vel_v=vv,
                vel_s=vs,
                radius=radius,
                scale=scale,
                position=frame.to_world(su, sv),
                color=color,
                stake_face=choose_stake_face(stake_rng),
                rot_x=idx * 0.9,
                rot_y=idx * 1.3,
                spin_x=0.28 + (idx % 3) * 0.08,
                spin_y=0.36 + (idx % 3) * 0.10,
            )
        )

    meteor_vel_s = BASE_SPEED * (2.0 / 3.0)  # +16 u/s -> relative pass-by speed = 8 u/s (1/3 of 24 u/s)
    rel_speed = BASE_SPEED - meteor_vel_s
    # Act 2 (5 clean asteroids) -> Pause #1 -> Act 3 (4 infested asteroids) -> Pause #2 -> Act 4 (3 chain-shielded)
    # (cross_s, lead_s, start_u, start_v, cross_u, cross_v, radius, color, has_crabs, has_chain)
    specs: list[
        tuple[float, float, float, float, float, float, float, tuple[float, float, float, float], bool, bool]
    ] = [
        # Act 2: First 5 non-small asteroids have NO crabs and NO trailing chains
        (550.0, 40.0, 90.0, 8.0, -7.0, 4.5, 4.0, (0.58, 0.48, 0.40, 1.0), False, False),
        (665.0, 44.0, -96.0, 16.0, 5.0, -2.0, 6.2, (0.54, 0.45, 0.38, 1.0), False, False),
        (785.0, 46.0, -104.0, -5.0, -1.5, -3.5, 8.8, (0.50, 0.41, 0.35, 1.0), False, False),
        (895.0, 44.0, 92.0, -14.0, -4.0, 3.0, 5.4, (0.55, 0.46, 0.39, 1.0), False, False),
        (1015.0, 48.0, -68.0, -64.0, -4.0, 1.0, 9.8, (0.47, 0.39, 0.35, 1.0), False, False),
        # --- Quiet Drift #1 ("間"): ~6s calm between s=1015 and s=1165 ---
        # Act 3: Crab-infested asteroids arrive after the first pause
        (1285.0, 40.0, 90.0, 8.0, -7.0, 4.5, 4.6, (0.56, 0.46, 0.38, 1.0), True, False),
        (1410.0, 46.0, -104.0, -5.0, -1.5, -3.5, 8.6, (0.50, 0.41, 0.35, 1.0), True, False),
        (1535.0, 48.0, -68.0, -64.0, -4.0, 1.0, 9.6, (0.47, 0.39, 0.35, 1.0), True, False),
        (1660.0, 48.0, 18.0, 66.0, 4.5, -1.5, 10.2, (0.48, 0.39, 0.34, 1.0), True, False),
        # --- Quiet Drift #2 ("2度目の間"): ~6.5s calm between s=1660 and s=1821 ---
        # Act 4: 2 chain-only shield asteroids, then 2 hybrid shield asteroids carrying both hoppers and chains
        (1965.0, 48.0, 88.0, 6.0, -30.0, -2.0, 7.6, (0.54, 0.44, 0.37, 1.0), False, True),
        (2130.0, 48.0, -88.0, -4.0, 30.0, 4.0, 7.8, (0.52, 0.43, 0.36, 1.0), False, True),
        (2295.0, 48.0, 88.0, -5.0, -30.0, 3.0, 8.2, (0.50, 0.41, 0.35, 1.0), True, True),
        (2460.0, 48.0, 12.0, 62.0, -6.0, -26.0, 8.6, (0.48, 0.39, 0.34, 1.0), True, True),
    ]
    for offset_idx, (
        cross_s_raw,
        lead_s,
        su,
        sv,
        cu,
        cv,
        radius,
        color,
        has_crabs,
        has_chain,
    ) in enumerate(specs, start=1):
        idx = len(meteors) + 1
        cross_s = min(total - 18.0, cross_s_raw)
        travel_time = lead_s / rel_speed
        trigger_s = max(ASTEROID_START_S, cross_s - BASE_SPEED * travel_time)
        start_s = min(total - 10.0, trigger_s + lead_s)
        actual_time = max(2.0, (cross_s - trigger_s) / BASE_SPEED)
        vel_u = (cu - su) / actual_time
        vel_v = (cv - sv) / actual_time
        frame = rail.sample(start_s)
        scale = Vec3(radius * 1.12, radius * 0.96, radius * 1.06)
        meteors.append(
            CrossingMeteor(
                meteor_id=idx,
                trigger_s=trigger_s,
                start_s=start_s,
                cross_s=cross_s,
                s=start_s,
                u=su,
                v=sv,
                start_u=su,
                start_v=sv,
                vel_u=vel_u,
                vel_v=vel_v,
                vel_s=meteor_vel_s,
                radius=radius,
                scale=scale,
                position=frame.to_world(su, sv),
                color=color,
                stake_face=choose_stake_face(stake_rng),
                rot_x=offset_idx * 0.7,
                rot_y=offset_idx * 1.1,
                spin_x=0.22 + (offset_idx % 3) * 0.14,
                spin_y=0.30 + (offset_idx % 4) * 0.12,
                has_crabs=has_crabs,
                has_chain=has_chain,
            )
        )
    return meteors


def build_asteroid_enemies(rail: RailPath, meteors: list[CrossingMeteor]) -> list[Enemy]:
    """Build Stage 2 enemies: quiet intro, solo spiral, crab-free asteroid waves, quiet pause, then crab wave."""
    total = rail.total_length
    ring_axis_v = -SPACE_RING_RADIUS
    formation_v_bias = ring_axis_v * 0.55
    enemies: list[Enemy] = []

    # Solo spiral carrier appearing once after the opening small-asteroid foreshadowing stretch (~5.8s in)
    spiral_trig_s = ASTEROID_START_S + 140.0
    spiral_ahead = 70.0  # Close enough to be passed as the first formation arrives
    spiral_base_s = min(total - 18.0, spiral_trig_s + spiral_ahead)
    spiral_frame = rail.sample(spiral_base_s)
    spiral_phase = -0.30
    init_scale = 0.35
    spiral_su = math.cos(spiral_phase) * SPIRAL_RADIUS_U * init_scale
    spiral_sv = ring_axis_v + math.sin(spiral_phase) * SPIRAL_RADIUS_V * init_scale
    enemies.append(
        Enemy(
            enemy_id=1,
            kind="spiral",
            trigger_s=spiral_trig_s,
            base_s=spiral_base_s,
            s=spiral_base_s,
            u=spiral_su,
            v=spiral_sv,
            spawn_u=spiral_su,
            spawn_v=spiral_sv,
            target_u=0.0,
            target_v=ring_axis_v,
            close_speed=SPIRAL_CLOSE_SPEED,
            position=spiral_frame.to_world(spiral_su, spiral_sv),
            facing=spiral_frame.forward * -1.0,
            radius=1.90,
            hp=3,
            max_hp=3,
            fire_timer=999.0,
            phase=spiral_phase,
            formation_id=0,
            spiral_radius_u=SPIRAL_RADIUS_U,
            spiral_radius_v=SPIRAL_RADIUS_V,
            spiral_speed=SPIRAL_ANGULAR_SPEED,
        )
    )

    # Act 2 enemy waves begin as the solo spiral exits (~412m), pause across QUIET DRIFT (~860 -> 1225m),
    # then resume in Act 3 alongside the crab-infested asteroids
    # (pattern, kind, trig_s, ahead, su_m, sv_m, tu_r, tv_r, close_spd)
    formation_specs: list[tuple[str, str, float, float, float, float, float, float, float]] = [
        # Act 2: Alongside the 5 crab-free asteroids
        ("tri_wing", "flank", 412.0, 66.0, -3.1, 0.30, -0.25, 0.22, 7.5),
        ("echelon_right", "flank", 560.0, 68.0, 3.1, -0.20, 0.22, -0.14, 8.0),
        ("tri_wing", "swoop", 710.0, 70.0, 0.35, 2.9, 0.18, 0.22, 8.0),
        ("echelon_left", "flank", 855.0, 68.0, -3.2, -0.15, -0.20, -0.12, 8.5),
        # --- Quiet Drift ("間") ---
        # Act 3: Alongside the 4 crab-carrying asteroids
        ("diamond", "swoop", 1225.0, 70.0, -0.35, -2.8, -0.15, -0.14, 8.5),
        ("tri_wing", "flank", 1380.0, 68.0, 3.2, 0.25, 0.20, 0.18, 8.5),
        ("echelon_right", "flank", 1530.0, 68.0, -3.1, 0.20, -0.18, 0.14, 8.5),
        # --- Quiet Drift #2 ("2度目の間") ---
        # Act 4: Light escorts alongside the 4 asteroid-shielded chain streams
        ("tri_wing", "flank", 1940.0, 68.0, -3.1, -0.15, -0.22, -0.12, 8.5),
        ("tri_wing", "swoop", 2180.0, 68.0, 0.30, 2.8, 0.18, 0.16, 8.5),
        ("tri_wing", "flank", 2360.0, 68.0, 3.1, 0.20, 0.18, 0.14, 8.5),
    ]
    for fid, (pattern, kind, trig_s, ahead, su_m, sv_m, tu_r, tv_r, close_spd) in enumerate(formation_specs, start=1):
        _append_enemy_formation(
            enemies,
            rail,
            formation_id=fid,
            pattern=pattern,
            kind=kind,
            trig_frac=min(0.95, trig_s / total),
            ahead=ahead,
            su_m=su_m,
            sv_m=sv_m,
            tu_r=tu_r,
            tv_r=tv_r,
            close_spd=close_spd,
            base_fire_delay=1.9,
            fire_stagger=0.65,
            v_bias=formation_v_bias,
        )

    # Small 6-legged hoppers ride on the Act 3 infested asteroids and the latter Act 4 chain-shield asteroids
    infested_meteors = [m for m in meteors if m.has_crabs]
    crab_face_layouts: tuple[tuple[int, ...], ...] = (
        (1, 2),
        (2, 5, 1),
        (6, 7),
        (4, 3),
        (7, 3),
        (2, 0, 3),
    )
    for m_idx, meteor in enumerate(infested_meteors):
        faces = crab_face_layouts[min(m_idx, len(crab_face_layouts) - 1)]
        for face_idx in faces:
            pos, normal, tangent = compute_rock_surface_pose(
                meteor.position, meteor.rot_x, meteor.rot_y, meteor.scale, face_idx
            )
            enemies.append(
                Enemy(
                    enemy_id=len(enemies) + 1,
                    kind="crab",
                    trigger_s=meteor.trigger_s,
                    base_s=meteor.start_s,
                    s=meteor.start_s,
                    u=meteor.start_u,
                    v=meteor.start_v,
                    spawn_u=meteor.start_u,
                    spawn_v=meteor.start_v,
                    target_u=meteor.start_u,
                    target_v=meteor.start_v,
                    close_speed=0.0,
                    position=pos,
                    facing=tangent,
                    radius=CRAB_RADIUS,
                    hp=1,
                    max_hp=1,
                    fire_timer=999.0,
                    phase=float(meteor.meteor_id * 3 + face_idx),
                    formation_id=0,
                    host_meteor_id=meteor.meteor_id,
                    host_face_index=face_idx,
                    crab_state="perched",
                    surface_normal=normal,
                )
            )

    # Act 4: Tight 45-degree diagonal chain streams trailing behind approaching shield asteroids
    shielded_meteors = [m for m in meteors if m.has_chain]
    chain_counts = (8, 8, 10, 10)
    for c_idx, meteor in enumerate(shielded_meteors):
        count = chain_counts[min(c_idx, len(chain_counts) - 1)]
        rel_speed = max(1.0, BASE_SPEED - meteor.vel_s)
        lead_s = max(12.0, meteor.start_s - meteor.trigger_s)
        v_3d = math.hypot(rel_speed, meteor.vel_u, meteor.vel_v)
        lead_delay = (meteor.radius + 2.2) / max(1.0, v_3d)
        duration = (lead_s + ENEMY_DESPAWN_BEHIND + count * METEOR_CHAIN_DIAG_STEP) / rel_speed + 0.5
        trig_frame = rail.sample(meteor.trigger_s)
        init_pos = (
            trig_frame.position
            + trig_frame.forward * lead_s
            + trig_frame.right * meteor.start_u
            + trig_frame.up * meteor.start_v
        )
        for m_idx in range(count):
            enemies.append(
                Enemy(
                    enemy_id=len(enemies) + 1,
                    kind="chain",
                    trigger_s=meteor.trigger_s,
                    base_s=meteor.start_s,
                    s=meteor.start_s,
                    u=meteor.start_u,
                    v=meteor.start_v,
                    spawn_u=meteor.start_u,
                    spawn_v=meteor.start_v,
                    target_u=meteor.start_u,
                    target_v=meteor.start_v,
                    close_speed=0.0,
                    position=init_pos,
                    facing=trig_frame.forward * -1.0,
                    radius=1.35,
                    hp=1,
                    max_hp=1,
                    fire_timer=2.6 + (m_idx % 3) * 0.85 if m_idx % 3 == 0 else 999.0,
                    phase=float(meteor.meteor_id * 2 + m_idx * 0.3),
                    formation_id=0,
                    chain_pattern="meteor_trail",
                    chain_delay=lead_delay,
                    chain_duration=duration,
                    chain_index=m_idx,
                    host_meteor_id=meteor.meteor_id,
                )
            )

    # A trio of chargers between the last chain and the boss, gone by the time the boss is in place
    _append_charger_wave(
        enemies,
        rail,
        wave_idx=1,
        trigger_s=ASTEROID_CHARGER_TRIGGER_S,
        members=(
            (104.0, 0.0, ring_axis_v + 5.0, 0.0, ring_axis_v + 15.5, CHARGER_HOLD_DIST - 2.0),
            (120.0, -6.0, ring_axis_v - 1.0, -14.5, ring_axis_v + 6.0, CHARGER_HOLD_DIST + 2.0),
            (136.0, 6.0, ring_axis_v - 1.0, 14.5, ring_axis_v + 6.0, CHARGER_HOLD_DIST + 5.5),
        ),
    )
    return enemies


def build_station_cylinders(rail: RailPath) -> list[StationCylinder]:
    """Build 3 waves of 3 disjoint rotating cylindrical warships with quiet pauses between waves.

    Intra-wave gap exceeds STATION_VIS_RANGE so cylinders appear one at a time, except that the last two ships of
    Wave 2 fly almost abreast, slightly staggered in depth, and the last two of Wave 3 exactly abreast. The longer inter-wave gap creates a cylinder-free and enemy-free quiet pause ('間').
    """
    lane_centers: dict[StationLane, tuple[float, float]] = {
        "bottom": (0.0, STATION_BOTTOM_CENTER_V),
        "upper_left": (-STATION_UPPER_CENTER_U, STATION_UPPER_CENTER_V),
        "upper_right": (STATION_UPPER_CENTER_U, STATION_UPPER_CENTER_V),
    }
    wave_configs: tuple[tuple[tuple[StationLane, float], ...], ...] = (
        # Wave 1: bottom -> upper-left -> upper-right
        (
            ("bottom", -STATION_SPIN_RATE),
            ("upper_left", STATION_SPIN_RATE),
            ("upper_right", -STATION_SPIN_RATE),
        ),
        # Wave 2: upper-left -> bottom and upper-right side by side, staggered (slightly brisker rotation)
        (
            ("upper_left", STATION_SPIN_RATE * 1.15),
            ("bottom", STATION_SPIN_RATE * 1.15),
            ("upper_right", STATION_SPIN_RATE * 1.15),
        ),
        # Wave 3: upper-right -> upper-left -> bottom and upper-left exactly side by side (fastest rotation, except for
        # the ship of the boss)
        (
            ("upper_right", -STATION_SPIN_RATE * 1.30),
            ("upper_left", STATION_SPIN_RATE * 1.30),
            ("bottom", -FLEET_BOSS_ROLL_SPEED),  # Until the boss is in front of the player
            ("upper_left", STATION_SPIN_RATE * 1.30),
        ),
    )

    cylinders: list[StationCylinder] = []
    cid = 1
    s_cursor = STATION_FIRST_CYLINDER_S
    for wave_idx, wave_lanes in enumerate(wave_configs, start=1):
        for slot_idx, (lane, spin_rate) in enumerate(wave_lanes):
            stagger = STATION_ABREAST_STAGGERS.get((wave_idx, slot_idx))
            if stagger is not None:
                s_cursor = cylinders[-1].s_start + stagger
            s_start = s_cursor
            s_end = s_start + STATION_SEGMENT_LENGTH
            cu, cv = lane_centers[lane]
            frame = rail.sample(s_start)
            cylinders.append(
                StationCylinder(
                    cylinder_id=cid,
                    lane=lane,
                    s_start=s_start,
                    s_end=s_end,
                    center_u=cu,
                    center_v=cv,
                    radius=STATION_RADIUS,
                    spin_rate=spin_rate,
                    axis_origin=frame.to_world(cu, cv),
                    axis_dir=frame.forward,
                    right=frame.right,
                    up=frame.up,
                    wave_index=wave_idx,
                    has_main_guns=cid == 1,
                    is_repair_ship=cid == 2,  # noqa: PLR2004
                    ship_type=STATION_SHIP_TYPES[cid - 1],
                    is_splittable=(wave_idx == 3 and slot_idx == 1),  # noqa: PLR2004
                    carries_boss=(wave_idx == 3 and slot_idx == 2),  # noqa: PLR2004
                    is_boss_escort=(wave_idx == 3 and slot_idx == 3),  # noqa: PLR2004
                )
            )
            cid += 1
            if slot_idx < len(wave_lanes) - 1:
                s_cursor = s_end + STATION_INTRA_WAVE_GAP
            else:
                s_cursor = s_end + STATION_INTER_WAVE_GAP
    return cylinders


def build_fleet_formation(rail: RailPath, cylinders: list[StationCylinder]) -> list[StationCylinder]:
    """Build the 24 sister ships (bare hulls without surface turrets) surrounding the first warship in a square grid."""
    lead = cylinders[0]
    frame = rail.sample(lead.s_start)
    half = FLEET_FORMATION_SIZE // 2
    hulls: list[StationCylinder] = []
    for row in range(-half, half + 1):
        for col in range(-half, half + 1):
            if row == 0 and col == 0:
                continue
            cu = lead.center_u + col * FLEET_FORMATION_PITCH
            cv = lead.center_v + row * FLEET_FORMATION_PITCH
            hulls.append(
                replace(
                    lead,
                    cylinder_id=100 + len(hulls),
                    center_u=cu,
                    center_v=cv,
                    axis_origin=frame.to_world(cu, cv),
                    spin_rate=lead.spin_rate if (row + col) % 2 == 0 else -lead.spin_rate,
                )
            )
    return hulls


def build_repair_pillars(cyl: StationCylinder) -> list[RepairPillar]:
    """Lay out rows of long lane-crossing pillars with rings of short ones in between."""
    face_angle = math.atan2(-cyl.center_v, -cyl.center_u)
    step = math.tau / REPAIR_PILLAR_SLOTS
    pillars: list[RepairPillar] = []
    for row, lead in enumerate(REPAIR_PILLAR_ROW_LEADS):
        s_local = REPAIR_PILLAR_FIRST_ROW + row * REPAIR_PILLAR_ROW_STEP
        est_t = max(0.0, (cyl.s_start + s_local - START_S) / BASE_SPEED)
        arrival_face = face_angle - cyl.spin_rate * est_t
        base = arrival_face + math.radians(lead)
        # The tallest short pillars just reach the player's lane, so none of them points that way on arrival
        stub_base = arrival_face + math.radians(lead * 0.5)
        for i, k in enumerate(REPAIR_PILLAR_ROW_SLOTS[row % 2]):
            tip = REPAIR_PILLAR_TIP_RADII[(row + k) % len(REPAIR_PILLAR_TIP_RADII)]
            pillars.append(RepairPillar(s_local, base + k * step, tip, has_worker=k in REPAIR_WORKER_SLOTS))
            stub = REPAIR_STUB_TIP_RADII[(row * 5 + k) % len(REPAIR_STUB_TIP_RADII)]
            pillars.append(RepairPillar(s_local + REPAIR_PILLAR_ROW_STEP * 0.5, stub_base + (2 * i + 1) * step, stub))
    return pillars


def build_station_split_pieces(cylinders: list[StationCylinder]) -> list[StationSplitPiece]:
    """Build 4 longitudinal 90-degree axial hull slabs for each splittable station drum (Wave 3 Drum 2)."""
    pieces: list[StationSplitPiece] = []
    next_id = 1
    sector_step = (2.0 * math.pi) / STATION_SPLIT_SLICE_COUNT
    for cyl in cylinders:
        if not cyl.is_splittable:
            continue
        for slice_idx in range(STATION_SPLIT_SLICE_COUNT):
            mid_angle = STATION_SPLIT_PHASE + (slice_idx + 0.5) * sector_step
            pieces.append(
                StationSplitPiece(
                    piece_id=next_id,
                    cylinder_id=cyl.cylinder_id,
                    slice_index=slice_idx,
                    s_start=cyl.s_start,
                    s_end=cyl.s_end,
                    center_u=cyl.center_u,
                    center_v=cyl.center_v,
                    angle=mid_angle,
                    axis_origin=cyl.axis_origin,
                    axis_dir=cyl.axis_dir,
                    right=cyl.right,
                    up=cyl.up,
                )
            )
            next_id += 1
    return pieces


def closest_point_to_split_piece(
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


def station_hull_radius_at(s_local: float, hull_angle: float, length: float = STATION_SEGMENT_LENGTH) -> float:
    """Return the armor surface radius at axial offset s_local and hull-local (unrotated) angle."""
    return warship_hull_radius(s_local, hull_angle, STATION_RADIUS, length)


def split_hull_radius_at(s_local: float, from_middle: float, length: float = STATION_SEGMENT_LENGTH) -> float:
    """Return the armor surface radius of the ship that splits, whose quarters are all alike.

    from_middle is the angle from the middle of any of its pieces.
    """
    quarter = math.tau / STATION_SPLIT_SLICE_COUNT
    return station_hull_radius_at(s_local, STATION_SPLIT_PHASE + (from_middle + quarter / 2.0) % quarter, length)


def _fleet_slow_zones(cylinders: Sequence[StationCylinder]) -> list[tuple[float, float]]:
    """Return (start_s, end_s) of the half-speed zones, at Wave 2 and at the ship that splits, in order."""
    zones: list[tuple[float, float]] = []
    wave2 = [c for c in cylinders if c.wave_index == 2]  # noqa: PLR2004
    if wave2:
        zones.append((wave2[0].s_start - FLEET_WAVE2_SLOW_AHEAD, max(c.s_end for c in wave2)))
    zones.extend((c.s_start - STATION_SPLIT_SLOW_AHEAD, c.s_end) for c in cylinders if c.is_splittable)
    return zones


def fleet_cruise_speed(s: float, cylinders: Sequence[StationCylinder]) -> float:
    """Return the rail speed at position s before the finale boss hold, slowing through Wave 2 and the crossing."""
    for slow_start, slow_end in _fleet_slow_zones(cylinders):
        if slow_start < s < slow_end + FLEET_SLOW_RAMP_DIST:
            frac = min(1.0, (s - slow_start) / FLEET_SLOW_RAMP_DIST, 1.0 - (s - slow_end) / FLEET_SLOW_RAMP_DIST)
            return BASE_SPEED + (FLEET_SLOW_SPEED - BASE_SPEED) * frac
    return BASE_SPEED


def _segment_travel_time(a: float, b: float, seg_start: float, seg_end: float, v0: float, v1: float) -> float:
    """Integrate dx / v(x) over the overlap of [a, b] with [seg_start, seg_end] for linear v(x)."""
    lo = max(a, seg_start)
    hi = min(b, seg_end)
    if hi <= lo:
        return 0.0
    if math.isclose(v0, v1):
        return (hi - lo) / v0
    span = seg_end - seg_start
    va = v0 + (v1 - v0) * ((lo - seg_start) / span)
    vb = v0 + (v1 - v0) * ((hi - seg_start) / span)
    return (span / (v1 - v0)) * math.log(vb / va)


def fleet_arrival_time(s: float, cylinders: Sequence[StationCylinder]) -> float:
    """Return the expected stage time to reach rail position s from START_S under fleet_cruise_speed."""
    if s <= START_S:
        return 0.0
    ramp = FLEET_SLOW_RAMP_DIST
    segments: list[tuple[float, float, float, float]] = []
    begin = START_S
    for slow_start, slow_end in _fleet_slow_zones(cylinders):
        segments += [
            (begin, slow_start, BASE_SPEED, BASE_SPEED),
            (slow_start, slow_start + ramp, BASE_SPEED, FLEET_SLOW_SPEED),
            (slow_start + ramp, slow_end, FLEET_SLOW_SPEED, FLEET_SLOW_SPEED),
            (slow_end, slow_end + ramp, FLEET_SLOW_SPEED, BASE_SPEED),
        ]
        begin = slow_end + ramp
    segments.append((begin, max(s, begin), BASE_SPEED, BASE_SPEED))
    return sum(_segment_travel_time(START_S, s, a, b, v0, v1) for a, b, v0, v1 in segments)


def _fleet_hold_time(cyl: StationCylinder, cylinders: Sequence[StationCylinder]) -> float:
    """Return the expected stage time at which the squadron settles alongside a finale ship."""
    return fleet_arrival_time(cyl.s_start + FLEET_BOSS_HOLD_OFFSET, cylinders) + 2.0


def fleet_boss_base_angle(host: StationCylinder) -> float:
    """Return the hull angle of the boss, on the side of the player once the ship has stopped rolling."""
    return math.atan2(-host.center_v, -host.center_u)


def fleet_boss_ship_angle(host: StationCylinder, cylinders: Sequence[StationCylinder], elapsed: float) -> float:
    """Return how far the ship of the boss still has to roll. It slows down evenly, and stops with the boss in view."""
    left = max(0.0, _fleet_hold_time(host, cylinders) + FLEET_BOSS_ROLL_STOP_DELAY - elapsed)
    if left > FLEET_BOSS_ROLL_BRAKE_TIME:
        return -host.spin_rate * (left - 0.5 * FLEET_BOSS_ROLL_BRAKE_TIME)
    return -host.spin_rate * left * left / (2.0 * FLEET_BOSS_ROLL_BRAKE_TIME)


def fleet_gun_rows(cyl: StationCylinder, cylinders: Sequence[StationCylinder]) -> list[float]:
    """Return the hull angles of the rows of guns on the escort of the boss."""
    face_angle = math.atan2(-cyl.center_v, -cyl.center_u)
    first = face_angle - cyl.spin_rate * (_fleet_hold_time(cyl, cylinders) + FLEET_ROW_FIRST_FACING_DELAY)
    return [first + row * math.tau / FLEET_ROW_COUNT for row in range(FLEET_ROW_COUNT)]


def _fleet_escort_rows(cyl: StationCylinder, cylinders: Sequence[StationCylinder]) -> list[tuple[float, float]]:
    """Return (axial offset, hull angle) of the center of each mini-fighter row on the boss escort ship."""
    face_angle = math.atan2(-cyl.center_v, -cyl.center_u)
    quarter_turn = 0.5 * math.pi / abs(cyl.spin_rate)
    # Midway between two rows of guns
    first_facing = _fleet_hold_time(cyl, cylinders) + FLEET_ROW_FIRST_FACING_DELAY - 0.5 * quarter_turn
    return [
        (s_off, face_angle - cyl.spin_rate * (first_facing + turns * quarter_turn))
        for s_off, turns in FLEET_ESCORT_DRONE_ROWS
    ]


def build_fleet_boss(cylinders: list[StationCylinder]) -> DomeBoss | None:
    """Create the Stage 4 boss clinging to the hull of its host ship."""
    host = next((c for c in cylinders if c.carries_boss), None)
    if host is None:
        return None
    return DomeBoss(
        boss_id=400,
        layer_index=0,
        name="HULL LEECH",
        position=host.axis_origin + host.axis_dir * FLEET_BOSS_OFFSET,
        radius=FLEET_BOSS_RADIUS,
        hp=FLEET_BOSS_HP,
        max_hp=FLEET_BOSS_HP,
        pods=[],
        kind="hull_parasite",
        fire_timer=0.8,
    )


def build_station_hatches(cylinders: list[StationCylinder]) -> list[StationHatch]:
    """Build arc-elongated, end-hinged launch hatches on Wave 2 Cylinder 2 (bottom)."""
    wave2_cyls = [c for c in cylinders if c.wave_index == 2]  # noqa: PLR2004
    if len(wave2_cyls) < 2:  # noqa: PLR2004
        return []
    cyl = wave2_cyls[1]
    player_face = math.atan2(-cyl.center_v, -cyl.center_u)
    # 4 well-spaced hatches, all hinged on the left end (+1). The spin carries open doors to the left, away from the
    # ship flying abreast on the right; varied angles scatter them so they do not overlap on screen.
    # Hatches #1 and #3 open with 1 row (5 craft), while Hatches #2 and #4 launch 2 rows (2x5 = 10 craft)
    # (s_offset, center_arrival_angle, hinge_side, rows)
    hatch_specs: tuple[tuple[float, float, int, int], ...] = (
        (24.0, player_face + 0.06, 1, 1),
        (58.0, player_face - 0.10, 1, 2),
        (92.0, player_face + 0.12, 1, 1),
        (126.0, player_face - 0.06, 1, 2),
    )
    hatches: list[StationHatch] = []
    open_ref_ahead = 74.0
    for hid, (s_off, center_arrival_ang, hinge_side, rows) in enumerate(hatch_specs, start=1):
        s_center = cyl.s_start + s_off
        est_t = fleet_arrival_time(s_center - open_ref_ahead, cylinders)
        hinge_arrival_ang = center_arrival_ang + hinge_side * (STATION_HATCH_ARC_SPAN * 0.5)
        base_ang = hinge_arrival_ang - cyl.spin_rate * est_t
        hatches.append(
            StationHatch(
                hatch_id=hid,
                cylinder_id=cyl.cylinder_id,
                s_center=s_center,
                base_angle=base_ang,
                hinge_side=hinge_side,
                rows=rows,
                axial_len=STATION_HATCH_SINGLE_AXIAL_LEN if rows <= 1 else STATION_HATCH_AXIAL_LEN,
            )
        )
    return hatches


def angle_diff_abs(a: float, b: float) -> float:
    """Return shortest unsigned angular distance in [0, pi]."""
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def _build_heavy_battery(cyl: StationCylinder, cylinders: Sequence[StationCylinder]) -> list[StationTurret]:
    """Place rings of guns evenly around the third ship of Wave 2, some of which never come to face the squadron.

    One heavy turret of each end faces the squadron as it arrives. The others follow from it, and the two ends are
    staggered by about half a step.
    """
    player_face = math.atan2(-cyl.center_v, -cyl.center_u)
    step = math.tau / HEAVY_BATTERY_RING_SIZE
    front, rear = (
        player_face + lead - cyl.spin_rate * fleet_arrival_time(cyl.s_start + offset - 66.0, cylinders)
        for offset, lead in ((HEAVY_BATTERY_FRONT, -0.08), (HEAVY_BATTERY_REAR, 0.08))
    )
    middle = (HEAVY_BATTERY_FRONT + HEAVY_BATTERY_REAR) / 2.0
    rings = (
        (HEAVY_BATTERY_FRONT, front, True),
        (HEAVY_BATTERY_REAR, rear, True),
        (HEAVY_BATTERY_FRONT, front + step / 2.0, False),
        (HEAVY_BATTERY_FRONT + HEAVY_BATTERY_INNER_GAP, front, False),
        (middle, front, False),
        (middle, front + step / 2.0, False),
        (HEAVY_BATTERY_REAR - HEAVY_BATTERY_INNER_GAP, rear, False),
        (HEAVY_BATTERY_REAR, rear + step / 2.0, False),
    )
    turrets: list[StationTurret] = []
    for ring, (offset, first_angle, is_heavy) in enumerate(rings):
        for k in range(HEAVY_BATTERY_RING_SIZE):
            angle = first_angle + k * step
            normal = (cyl.right * math.cos(angle) + cyl.up * math.sin(angle)).normalize()
            foot = cyl.axis_origin + cyl.axis_dir * offset + normal * station_hull_radius_at(offset, angle, cyl.length)
            turret = StationTurret(
                turret_id=len(turrets) + 1,
                cylinder_id=cyl.cylinder_id,
                s=cyl.s_start + offset,
                base_angle=angle,
                position=foot + normal * STATION_TURRET_HEIGHT,
                normal=normal,
                fire_timer=1.2 + (ring % 3) * 0.25 + k * 0.55,
                pillar_base=foot,
            )
            if is_heavy:
                turret.is_heavy = True
                turret.radius = 1.95
                turret.hp = turret.max_hp = STATION_HEAVY_TURRET_HP
            turrets.append(turret)
    return turrets


def _build_split_hull_guns(
    cyl: StationCylinder, pieces: Sequence[StationSplitPiece], first_id: int
) -> list[StationTurret]:
    """Place the same guns on the armor of every piece of the ship that splits."""
    guns: list[StationTurret] = []
    for ring, (offset, from_middle) in enumerate(SPLIT_HULL_GUNS):
        for piece in pieces:
            angle = piece.angle + from_middle
            normal = (cyl.right * math.cos(angle) + cyl.up * math.sin(angle)).normalize()
            foot = split_hull_radius_at(offset, from_middle, cyl.length)
            guns.append(
                StationTurret(
                    turret_id=first_id + len(guns),
                    cylinder_id=cyl.cylinder_id,
                    s=cyl.s_start + offset,
                    base_angle=angle,
                    position=cyl.axis_origin + cyl.axis_dir * offset + normal * (foot + STATION_TURRET_HEIGHT),
                    normal=normal,
                    fire_timer=1.2 + (ring % 3) * 0.25 + piece.slice_index * 0.55,
                    split_piece_id=piece.piece_id,
                )
            )
    return guns


def build_station_turrets(
    cylinders: list[StationCylinder],
    hatches: list[StationHatch] | None = None,
    split_pieces: list[StationSplitPiece] | None = None,
) -> list[StationTurret]:
    """Place helical hull turrets, the heavy battery of Wave 2 Drum 3, and the guns of the ships of Wave 3."""
    turrets: list[StationTurret] = []
    next_id = 1
    hatches_by_cyl: dict[int, list[StationHatch]] = {}
    for hatch in hatches or ():
        hatches_by_cyl.setdefault(hatch.cylinder_id, []).append(hatch)
    pieces_by_cyl: dict[int, list[StationSplitPiece]] = {}
    for piece in split_pieces or ():
        pieces_by_cyl.setdefault(piece.cylinder_id, []).append(piece)

    # Wave 2 Cylinder 3 (upper-right): a symmetric battery with heavy 3-shot turrets at both ends
    wave2_cyls = [c for c in cylinders if c.wave_index == 2]  # noqa: PLR2004
    battery_ship = wave2_cyls[2] if len(wave2_cyls) >= 3 else None  # noqa: PLR2004
    if battery_ship is not None:
        turrets = _build_heavy_battery(battery_ship, cylinders)
        next_id += len(turrets)

    # Wave 3 Drum 2 (splittable): every piece carries the same guns. Those on the cut faces are few enough to leave the
    # stage to the guns of the crossfire.
    for cyl in cylinders:
        if not cyl.is_splittable:
            continue
        hull_guns = _build_split_hull_guns(cyl, pieces_by_cyl.get(cyl.cylinder_id, ()), next_id)
        turrets += hull_guns
        next_id += len(hull_guns)
        for ring, arm in itertools.product(range(len(SPLIT_SMALL_GUN_OFFSETS)), range(STATION_SPLIT_SLICE_COUNT)):
            s_off = SPLIT_SMALL_GUN_OFFSETS[ring]
            axis_pt = cyl.axis_origin + cyl.axis_dir * s_off
            turrets.append(
                StationTurret(
                    turret_id=next_id,
                    cylinder_id=cyl.cylinder_id,
                    s=cyl.s_start + s_off,
                    base_angle=0.0,
                    position=axis_pt,
                    normal=cyl.up,
                    radius=STATION_SMALL_TURRET_RADIUS,
                    hp=1,
                    max_hp=1,
                    fire_timer=1.5 + arm * 0.28,
                    pillar_base=axis_pt,
                    is_cut_turret=True,
                    cut_group=ring + 1,
                    cut_rel_slice=arm,
                    cut_side=-1,
                    cut_radial=SPLIT_SMALL_GUN_RADIAL,
                )
            )
            next_id += 1
        for arm in range(STATION_SPLIT_SLICE_COUNT):
            axis_pt = cyl.axis_origin + cyl.axis_dir * CROSSFIRE_GUN_OFFSET
            turrets.append(
                StationTurret(
                    turret_id=next_id,
                    cylinder_id=cyl.cylinder_id,
                    s=cyl.s_start + CROSSFIRE_GUN_OFFSET,
                    base_angle=0.0,
                    position=axis_pt,
                    normal=cyl.up,
                    radius=1.95,
                    hp=CROSSFIRE_GUN_HP,
                    max_hp=CROSSFIRE_GUN_HP,
                    is_heavy=True,
                    pillar_base=axis_pt,
                    is_cut_turret=True,
                    is_crossfire=True,
                    cut_group=CROSSFIRE_GUN_GROUP + arm % 2,
                    cut_rel_slice=arm,
                    cut_side=-1,
                    cut_radial=CROSSFIRE_GUN_RADIAL,
                )
            )
            next_id += 1

    for cyl in cylinders:
        if cyl.is_repair_ship or cyl.carries_boss or cyl.is_splittable or cyl is battery_ship:
            continue
        if cyl.is_boss_escort:
            for angle, s_off in itertools.product(fleet_gun_rows(cyl, cylinders), FLEET_ROW_OFFSETS):
                normal = (cyl.right * math.cos(angle) + cyl.up * math.sin(angle)).normalize()
                hull_r = station_hull_radius_at(s_off, angle, cyl.length)
                turrets.append(
                    StationTurret(
                        turret_id=next_id,
                        cylinder_id=cyl.cylinder_id,
                        s=cyl.s_start + s_off,
                        base_angle=angle,
                        position=cyl.axis_origin + cyl.axis_dir * s_off + normal * (hull_r + STATION_TURRET_HEIGHT),
                        normal=normal,
                    )
                )
                next_id += 1
            continue
        batteries_per_cylinder = 4 + cyl.wave_index  # Escalate 5 -> 6 -> 7 batteries across Waves 1-3
        cyl_hatches = hatches_by_cyl.get(cyl.cylinder_id, ())
        # Direction from cylinder axis toward the player's flight corridor (0, 0)
        face_angle = math.atan2(-cyl.center_v, -cyl.center_u)
        spin_sign = 1.0 if cyl.spin_rate >= 0.0 else -1.0
        s_lo = cyl.s_start + 12.0
        s_hi = cyl.s_end - 18.0
        for b_idx in range(batteries_per_cylinder):
            frac = b_idx / max(1, batteries_per_cylinder - 1)
            base_s = s_lo + frac * (s_hi - s_lo)
            est_t = fleet_arrival_time(base_s - 50.0, cylinders)
            # Offset on the approaching horizon side so turrets roll steadily across face_angle
            arrival_angle = face_angle - spin_sign * math.radians(24.0 + ((b_idx % 3) - 1) * 14.0)
            base_lead_angle = arrival_angle - cyl.spin_rate * est_t

            offsets: tuple[tuple[float, float], ...]
            if b_idx % 2 == 0:
                offsets = (
                    (0.0, 0.0),
                    (5.2, -spin_sign * math.radians(16.0)),
                    (10.4, -spin_sign * math.radians(32.0)),
                    (3.0, math.radians(180.0)),
                )
            else:
                offsets = (
                    (0.0, spin_sign * math.radians(8.0)),
                    (5.5, -spin_sign * math.radians(12.0)),
                    (2.5, math.radians(165.0)),
                )

            for m_idx, (ds, d_ang) in enumerate(offsets):
                s = min(cyl.s_end - 6.0, base_s + ds)
                angle = base_lead_angle + d_ang
                if any(
                    abs(s - h.s_center) <= h.axial_len * 0.75 + 2.5
                    and angle_diff_abs(angle, h.base_angle - h.hinge_side * (h.arc_span * 0.5)) <= h.arc_span * 0.65
                    for h in cyl_hatches
                ):
                    continue
                axis_pt = cyl.axis_origin + cyl.axis_dir * (s - cyl.s_start)
                normal = (cyl.right * math.cos(angle) + cyl.up * math.sin(angle)).normalize()
                hull_r = station_hull_radius_at(s - cyl.s_start, angle, cyl.length)
                pos = axis_pt + normal * (hull_r + STATION_TURRET_HEIGHT)
                turrets.append(
                    StationTurret(
                        turret_id=next_id,
                        cylinder_id=cyl.cylinder_id,
                        s=s,
                        base_angle=angle,
                        position=pos,
                        normal=normal,
                        fire_timer=1.2 + m_idx * 0.55 + (b_idx % 3) * 0.25,
                    )
                )
                next_id += 1

    return turrets


def build_planet_turrets(obstacles: list[Obstacle]) -> list[StationTurret]:
    """Mount single-barrel defense turrets atop selected rectangular planetary towers."""
    turrets: list[StationTurret] = []
    up_normal = Vec3(0.0, 1.0, 0.0)
    next_id = 1
    for obs in obstacles:
        if obs.kind != "tower" or not obs.has_turret:
            continue
        top_center = Vec3(obs.position.x, obs.position.y + obs.half_extents.y, obs.position.z)
        turrets.append(
            StationTurret(
                turret_id=next_id,
                cylinder_id=0,
                s=obs.s,
                base_angle=math.pi * 0.5,
                position=top_center + up_normal * STATION_TURRET_HEIGHT,
                normal=up_normal,
                radius=1.9,
                hp=2,
                fire_timer=1.1 + (next_id % 3) * 0.35,
            )
        )
        next_id += 1
    return turrets


def build_tower_turrets(towers: list[CoverPillar], layer: StrongholdLayer) -> list[StationTurret]:
    """Mount turrets on the tower faces that look toward the squadron as it comes along the track."""
    turrets: list[StationTurret] = []
    for tower in towers:
        # Seen from 30 m before the tower on the flight path
        approach = tower.angle + 30.0 / layer.orbit_radius
        to_track = Vec3(math.cos(approach), 0.0, math.sin(approach)) * layer.orbit_radius - tower.base
        if abs(to_track.x) > abs(to_track.z):
            normal = Vec3(math.copysign(1.0, to_track.x), 0.0, 0.0)
        else:
            normal = Vec3(0.0, 0.0, math.copysign(1.0, to_track.z))
        on_track = abs(tower.u) < STRONGHOLD_CORRIDOR_U_HALF
        heights = TOWER_TURRET_HEIGHTS if on_track else TOWER_TURRET_HEIGHTS[tower.pillar_id % 2 :][:1]
        for height in heights:
            turret_id = len(turrets) + 1
            turrets.append(
                StationTurret(
                    turret_id=turret_id,
                    cylinder_id=0,
                    s=0.0,
                    base_angle=0.0,
                    position=tower.base + normal * (tower.radius + STATION_TURRET_HEIGHT) + Vec3(0.0, height, 0.0),
                    normal=normal,
                    radius=1.9,
                    fire_timer=0.6 + (turret_id % 4) * 0.7,
                    tower_id=tower.pillar_id,
                )
            )
    return turrets


def build_shaft_lasers(layer: StrongholdLayer) -> list[StationTurret]:
    """Line the wall of the shaft with upright rows of laser guns that point inward."""
    guns: list[StationTurret] = []
    low, high = SHAFT_LASER_HEIGHTS
    levels = round((high - low) / SHAFT_LASER_SPACING) + 1
    mount_r = layer.dome_radius - SHAFT_RAIL_DEPTH - STATION_TURRET_HEIGHT
    for row in range(SHAFT_LASER_ROWS):
        angle = math.tau * row / SHAFT_LASER_ROWS
        inward = Vec3(-math.cos(angle), 0.0, -math.sin(angle))
        for level in range(row % 2, levels, 2):  # Staggered from row to row
            y = layer.orbit_y + low + level * SHAFT_LASER_SPACING
            position = inward * -mount_r + Vec3(0.0, y, 0.0)
            guns.append(
                StationTurret(
                    turret_id=1 + row * levels + level,
                    cylinder_id=0,
                    s=0.0,
                    base_angle=angle,
                    position=position,
                    normal=inward,
                    radius=1.9,
                    pillar_base=position,
                )
            )
    return guns


def build_station_enemies(
    rail: RailPath,
    cylinders: list[StationCylinder],
    hatches: list[StationHatch] | None = None,
) -> list[Enemy]:
    """Build Stage 4 enemies: Wave 0 solo spiral, Wave 1 repair robots & hull crabs, Wave 3 helical chains, wave escorts.

    - Wave 0: Solo spiral donut approaching down the formation ring while Cylinder 1 looms from afar.
    - Wave 1 Cyl 1 (bottom): Rotating turret drum only (approaching smoothly from afar).
    - Wave 1 Cyl 2 (upper-left): Unarmed repair ship whose pillars sweep the lanes, with harmless repair robots.
    - Wave 1 Cyl 3 (upper-right): Asteroid mining mothership with many 6-legged crabs that jump up off its hull
      into the player's and wingmen's flight paths.
    - Wave 2 Cyl 1 (upper-left): Hull-perched fighters inside a wide helical chain stream.
    - Wave 3 Cyl 1 (upper-right) and Cyl 3 (bottom): 1 and 2 helical chain streams wrapping from behind the hull.
    - Inter-wave pauses ('QUIET DRIFT') between Wave 1->2 and Wave 2->3 remain completely enemy-free.
    """
    total = rail.total_length
    ring_axis_v = -SPACE_RING_RADIUS
    formation_v_bias = ring_axis_v * 0.40
    enemies: list[Enemy] = []

    # Wave 0: Solo spiral carrier donut opening (same motif as Stage 1 & Stage 2)
    spiral_trig_s = START_S + 15.0
    spiral_ahead = 88.0
    spiral_base_s = min(total - 18.0, spiral_trig_s + spiral_ahead)
    spiral_frame = rail.sample(spiral_base_s)
    spiral_phase = -0.25
    init_scale = 0.35
    spiral_su = math.cos(spiral_phase) * SPIRAL_RADIUS_U * init_scale
    spiral_sv = ring_axis_v + math.sin(spiral_phase) * SPIRAL_RADIUS_V * init_scale
    enemies.append(
        Enemy(
            enemy_id=1,
            kind="spiral",
            trigger_s=spiral_trig_s,
            base_s=spiral_base_s,
            s=spiral_base_s,
            u=spiral_su,
            v=spiral_sv,
            spawn_u=spiral_su,
            spawn_v=spiral_sv,
            target_u=0.0,
            target_v=ring_axis_v,
            close_speed=SPIRAL_CLOSE_SPEED,
            position=spiral_frame.to_world(spiral_su, spiral_sv),
            facing=spiral_frame.forward * -1.0,
            radius=1.90,
            hp=3,
            max_hp=3,
            fire_timer=999.0,
            phase=spiral_phase,
            formation_id=0,
            spiral_radius_u=SPIRAL_RADIUS_U,
            spiral_radius_v=SPIRAL_RADIUS_V,
            spiral_speed=SPIRAL_ANGULAR_SPEED,
        )
    )

    # Escort squadrons placed inside intra-wave gaps and Wave 1 Cyl 3 (none in inter-wave pauses!)
    # (cyl_index, offset_from_s_end, pattern, kind, su_m, sv_m, tu_r, tv_r, close_spd)
    formation_specs: tuple[tuple[int, float, str, str, float, float, float, float, float], ...] = (
        # Wave 1: Gap 1A (three squadrons), Gap 1B (nothing beside the unarmed repair ship, Cyl 2), and Cyl 3 left/lower-left escorts alongside crabs
        (0, 35.0, "tri_wing", "flank", 3.1, -0.15, 0.20, -0.10, 7.5),
        (0, 117.0, "diamond", "swoop", 0.35, -2.8, 0.18, -0.14, 8.0),
        (0, 150.0, "v_wedge", "flank", 3.2, -0.15, 0.18, -0.10, 8.0),  # Passes just before the pillars begin
        (1, 35.0, "tri_wing", "flank", -3.1, -0.15, -0.20, -0.10, 8.0),
        (2, -167.0, "echelon_left", "flank", -3.2, -0.15, -0.24, -0.10, 8.0),
        (2, -103.0, "diamond", "swoop", -0.45, -2.8, -0.22, -0.14, 8.0),
        # --- Quiet Drift #1 ("間"): no enemies between Wave 1 (cyl 2) and Wave 2 (cyl 3) ---
        # Wave 2: escorts in the only gap, before Cyl 2 and Cyl 3 arrive as a pair
        (3, 35.0, "diamond", "swoop", -0.35, 2.9, -0.14, 0.16, 8.0),
        # --- Quiet Drift #2 ("間"): no enemies between Wave 2 (cyl 5) and Wave 3 (cyl 6) ---
        # Wave 3: intra-wave gap escorts
        (6, 35.0, "v_wedge", "flank", 3.2, -0.15, 0.16, -0.10, 8.5),
        (7, 35.0, "wall_box", "swoop", 0.25, 2.9, 0.12, 0.18, 8.5),
    )
    for fid, (cyl_idx, s_offset, pattern, kind, su_m, sv_m, tu_r, tv_r, close_spd) in enumerate(
        formation_specs, start=1
    ):
        if cyl_idx >= len(cylinders):
            continue
        trig_s = cylinders[cyl_idx].s_end + s_offset
        _append_enemy_formation(
            enemies,
            rail,
            formation_id=fid,
            pattern=pattern,
            kind=kind,
            trig_frac=min(0.95, trig_s / total),
            ahead=66.0,
            su_m=su_m,
            sv_m=sv_m,
            tu_r=tu_r,
            tv_r=tv_r,
            close_spd=close_spd,
            base_fire_delay=1.6,
            fire_stagger=0.60,
            v_bias=formation_v_bias,
        )

    # Wave 1 Cylinder 2 (upper-left): harmless repair robots at work around the middle of some long pillars
    for ship in cylinders:
        if not ship.is_repair_ship:
            continue
        workers = [p for p in build_repair_pillars(ship) if p.has_worker]
        for w_idx, pillar in enumerate(workers):
            host_s = ship.s_start + pillar.s_local
            enemies.append(
                Enemy(
                    enemy_id=len(enemies) + 1,
                    kind="repair_bot",
                    trigger_s=host_s,
                    base_s=host_s,
                    s=host_s,
                    u=ship.center_u,
                    v=ship.center_v,
                    spawn_u=ship.center_u,
                    spawn_v=ship.center_v,
                    target_u=ship.center_u,
                    target_v=ship.center_v,
                    close_speed=0.0,
                    position=ship.axis_origin + ship.axis_dir * pillar.s_local,
                    facing=ship.axis_dir * -1.0,
                    radius=REPAIR_BOT_RADIUS,
                    hp=1,
                    max_hp=1,
                    fire_timer=999.0,
                    phase=w_idx * 1.7,
                    host_cylinder_id=ship.cylinder_id,
                    host_base_angle=pillar.base_angle,
                    spiral_radius_u=(ship.radius + pillar.tip_radius) * 0.5 - REPAIR_BOT_DROP,
                    is_busy=w_idx in REPAIR_BUSY_BOTS,
                )
            )

    # Wave 2 Cylinder 1, Wave 3 Cylinder 1, and Wave 3 Cylinder 3: helical chain streams coiling out from behind
    # (cylinder_index, hull_clearance, speed_ratio, indices of the helix_streams it gets)
    helix_hosts: tuple[tuple[int, float, float, tuple[int, ...]], ...] = (
        (3, STATION_CHAIN_WIDE_CLEARANCE, STATION_CHAIN_WIDE_SPEED_RATIO, (1,)),
        (6, STATION_CHAIN_CLEARANCE, 1.0, (0,)),
        (8, STATION_CHAIN_CLEARANCE, 1.0, (0, 1)),
    )
    for host_idx, clearance, speed_ratio, stream_ids in helix_hosts:
        if host_idx >= len(cylinders):
            continue
        host = cylinders[host_idx]
        face_angle = math.atan2(-host.center_v, -host.center_u)
        back_angle = face_angle + math.pi
        orbit_r = host.radius + clearance
        # Angular speed and launch interval follow orbit and speed, so drones stay equally spaced on every helix
        ang_speed = 1.55 * speed_ratio * (host.radius + STATION_CHAIN_CLEARANCE) / orbit_r
        launch_interval = 0.11 / speed_ratio
        # The first ship of a wave holds its chain back until it is alongside, so the quiet pause before it stays empty
        first_trigger = 2.0 if host_idx % STATION_CYLINDERS_PER_WAVE == 0 else -20.0
        # (trigger_offset_from_s_start, base_s_offset, drone_count, angular_speed)
        helix_streams: tuple[tuple[float, float, int, float], ...] = (
            (first_trigger, 114.0, 12, ang_speed),
            (25.0, 152.0, 12, -ang_speed),
        )
        for s_idx, (trig_off, base_off, count, ang_spd) in enumerate(helix_streams):
            if s_idx not in stream_ids:
                continue
            trig_s = host.s_start + trig_off
            base_s = host.s_start + base_off
            axis_pt = host.axis_origin + host.axis_dir * (base_s - host.s_start)
            radial = host.right * math.cos(back_angle) + host.up * math.sin(back_angle)
            init_pos = axis_pt + radial * orbit_r
            init_u = host.center_u + math.cos(back_angle) * orbit_r
            init_v = host.center_v + math.sin(back_angle) * orbit_r
            for m_idx in range(count):
                enemies.append(
                    Enemy(
                        enemy_id=len(enemies) + 1,
                        kind="chain",
                        trigger_s=trig_s,
                        base_s=base_s,
                        s=base_s,
                        u=init_u,
                        v=init_v,
                        spawn_u=init_u,
                        spawn_v=init_v,
                        target_u=init_u,
                        target_v=init_v,
                        close_speed=4.0,
                        position=init_pos,
                        facing=host.axis_dir * -1.0,
                        radius=1.35,
                        hp=1,
                        max_hp=1,
                        fire_timer=2.5 + (m_idx % 3) * 0.8 if m_idx % 3 == 0 else 999.0,
                        phase=float(s_idx * 4 + m_idx * 0.3),
                        formation_id=0,
                        spiral_radius_u=orbit_r,
                        spiral_speed=ang_spd,
                        chain_pattern="station_helix",
                        chain_delay=m_idx * launch_interval,
                        chain_duration=5.5,
                        chain_index=m_idx,
                        host_cylinder_id=host.cylinder_id,
                        host_base_angle=back_angle,
                    )
                )

    # Wave 1 Cylinder 3 (upper-right): asteroid mining mothership whose hull crabs jump up as the squadron passes
    if len(cylinders) >= 3:  # noqa: PLR2004
        cyl3 = cylinders[2]
        player_face = math.atan2(-cyl3.center_v, -cyl3.center_u)
        leap_ref_ahead = 46.0
        for c_idx in range(STATION_CRAB_ROWS * STATION_CRABS_PER_ROW):
            row, col = divmod(c_idx, STATION_CRABS_PER_ROW)
            # Loose clusters over the player-facing side of the hull, shifted from row to row
            arrival_ang = player_face + (col - 1) * 0.42 + math.sin(row * 2.4) * 0.20
            host_s = cyl3.s_start + 14.0 + row * 11.4 + col * 3.4
            est_t = max(0.0, (host_s - leap_ref_ahead - START_S) / BASE_SPEED)
            base_ang = arrival_ang - cyl3.spin_rate * est_t
            axis_pt = cyl3.axis_origin + cyl3.axis_dir * (host_s - cyl3.s_start)
            normal = (cyl3.right * math.cos(base_ang) + cyl3.up * math.sin(base_ang)).normalize()
            hull_r = station_hull_radius_at(host_s - cyl3.s_start, base_ang, cyl3.length)
            pos = axis_pt + normal * hull_r
            u0 = cyl3.center_u + math.cos(base_ang) * hull_r
            v0 = cyl3.center_v + math.sin(base_ang) * hull_r
            enemies.append(
                Enemy(
                    enemy_id=len(enemies) + 1,
                    kind="crab",
                    trigger_s=cyl3.s_start - STATION_VIS_RANGE,
                    base_s=host_s,
                    s=host_s,
                    u=u0,
                    v=v0,
                    spawn_u=u0,
                    spawn_v=v0,
                    target_u=u0,
                    target_v=v0,
                    close_speed=0.0,
                    position=pos,
                    facing=cyl3.axis_dir * -1.0,
                    radius=CRAB_RADIUS,
                    hp=1,
                    max_hp=1,
                    fire_timer=999.0,
                    phase=float(c_idx * 0.9),
                    formation_id=0,
                    host_cylinder_id=cyl3.cylinder_id,
                    host_base_angle=base_ang,
                    host_group=row + 1,
                    crab_state="perched",
                    surface_normal=normal,
                )
            )

    # Wave 2 Cylinder 1 (upper-left): compact mini-fighters perched directly on the rotating drum hull,
    # taking off to swarm the player upon approach (foreshadowing the enclosed hatch rows on Drum 2)
    # The escort of the Wave 3 boss carries more of them, timed for a squadron that has stopped closing in
    takeoff_ref_ahead = 66.0
    # (host ship, [(axial offset, hull angle of the row center)], closing speed)
    perched_ships: list[tuple[StationCylinder, list[tuple[float, float]], float]] = []
    wave2_cyls = [c for c in cylinders if c.wave_index == 2]  # noqa: PLR2004
    if wave2_cyls:
        cyl4 = wave2_cyls[0]
        cyl4_face = math.atan2(-cyl4.center_v, -cyl4.center_u)
        rows4 = [
            (
                s_off,
                cyl4_face
                + face_off
                - cyl4.spin_rate * fleet_arrival_time(cyl4.s_start + s_off - takeoff_ref_ahead, cylinders),
            )
            for s_off, face_off in ((22.0, -0.08), (56.0, 0.10), (90.0, -0.06), (124.0, 0.08))
        ]
        perched_ships.append((cyl4, rows4, 15.0))
    perched_ships.extend(
        (c, _fleet_escort_rows(c, cylinders), FLEET_ESCORT_DRONE_CLOSE_SPEED) for c in cylinders if c.is_boss_escort
    )
    row_arc_span = math.radians(30.0)
    for perch_cyl, perched_rows, close_speed in perched_ships:
        for r_idx, (s_off, row_angle) in enumerate(perched_rows):
            host_s = perch_cyl.s_start + s_off
            axis_pt = perch_cyl.axis_origin + perch_cyl.axis_dir * s_off
            for slot_idx in range(STATION_HATCH_COLS):
                slot_frac = (slot_idx / max(1, STATION_HATCH_COLS - 1)) * 2.0 - 1.0
                base_ang = row_angle + slot_frac * (row_arc_span * 0.5)
                hull_r = station_hull_radius_at(s_off, base_ang, perch_cyl.length) + 0.08
                normal = (perch_cyl.right * math.cos(base_ang) + perch_cyl.up * math.sin(base_ang)).normalize()
                pos = axis_pt + normal * hull_r
                u0 = perch_cyl.center_u + math.cos(base_ang) * hull_r
                v0 = perch_cyl.center_v + math.sin(base_ang) * hull_r
                enemies.append(
                    Enemy(
                        enemy_id=len(enemies) + 1,
                        kind="hatch_drone",
                        trigger_s=host_s,
                        base_s=host_s,
                        s=host_s,
                        u=u0,
                        v=v0,
                        spawn_u=u0,
                        spawn_v=v0,
                        target_u=slot_frac * 9.0,
                        target_v=ring_axis_v * 0.28 + (abs(slot_frac) - 0.5) * 2.4,
                        close_speed=close_speed,
                        position=pos,
                        facing=perch_cyl.axis_dir * -1.0,
                        radius=STATION_HATCH_DRONE_RADIUS,
                        hp=1,
                        max_hp=1,
                        fire_timer=1.35 + (slot_idx % 3) * 0.45,
                        phase=float(r_idx * 3 + slot_idx * 0.65),
                        formation_id=0,
                        host_cylinder_id=perch_cyl.cylinder_id,
                        host_base_angle=base_ang,
                        host_hatch_id=0,
                        # Those of the escort are replaced during the boss fight, so they would earn it without end
                        host_group=0 if perch_cyl.is_boss_escort else r_idx + 1,
                        hatch_slot=slot_idx,
                        hatch_launched=False,
                        surface_normal=normal,
                    )
                )

    # Wave 3 Drum 2 (splittable): fighters parked on the cut faces, which neither take off nor fire
    for cyl in cylinders:
        if not cyl.is_splittable:
            continue
        for rel_slice in range(STATION_SPLIT_SLICE_COUNT):
            for slot_idx in range(STATION_HATCH_COLS):
                s_off = PARKED_DRONE_FIRST_OFFSET + slot_idx * PARKED_DRONE_SPACING
                host_s = cyl.s_start + s_off
                enemies.append(
                    Enemy(
                        enemy_id=len(enemies) + 1,
                        kind="hatch_drone",
                        trigger_s=host_s,
                        base_s=host_s,
                        s=host_s,
                        u=cyl.center_u,
                        v=cyl.center_v,
                        spawn_u=cyl.center_u,
                        spawn_v=cyl.center_v,
                        target_u=cyl.center_u,
                        target_v=cyl.center_v,
                        close_speed=0.0,
                        position=cyl.axis_origin + cyl.axis_dir * s_off,
                        facing=cyl.axis_dir * -1.0,
                        radius=STATION_HATCH_DRONE_RADIUS,
                        hp=1,
                        max_hp=1,
                        fire_timer=999.0,
                        host_cylinder_id=cyl.cylinder_id,
                        host_group=rel_slice + 1,
                        hatch_slot=slot_idx,
                        cut_rel_slice=rel_slice,
                        cut_side=1,
                        cut_radial=PARKED_DRONE_RADIAL,
                    )
                )

    # Wave 2 Cylinder 2 (bottom): compact mini-fighters stowed in 1x5 (hatches #1 and #3) and 2x5 (hatches #2 and #4) rows
    cyl_by_id = {c.cylinder_id: c for c in cylinders}
    for hatch in hatches or ():
        h_cyl = cyl_by_id.get(hatch.cylinder_id)
        if h_cyl is None:
            continue
        drone_count = hatch.rows * STATION_HATCH_COLS
        for slot_idx in range(drone_count):
            row = slot_idx // STATION_HATCH_COLS
            col = slot_idx % STATION_HATCH_COLS
            pos, normal, fwd = compute_hatch_drone_pose(h_cyl, hatch, slot_idx)
            # Launch fan targets spread horizontally into a 1-row or 2-tier wave across the player's corridor
            col_frac = (col / max(1, STATION_HATCH_COLS - 1)) * 2.0 - 1.0
            row_v_shift = 0.0 if hatch.rows <= 1 else (1.6 if row == 0 else -1.6)
            row_u_shift = 0.0 if row == 0 else (0.7 if col_frac >= 0.0 else -0.7)
            can_fire = True if hatch.rows <= 1 else ((row + col) % 2 == 0)
            enemies.append(
                Enemy(
                    enemy_id=len(enemies) + 1,
                    kind="hatch_drone",
                    trigger_s=hatch.s_center,
                    base_s=hatch.s_center,
                    s=hatch.s_center,
                    u=h_cyl.center_u,
                    v=h_cyl.center_v,
                    spawn_u=h_cyl.center_u,
                    spawn_v=h_cyl.center_v,
                    target_u=col_frac * 9.8 + row_u_shift,
                    target_v=ring_axis_v * 0.28 + row_v_shift + (abs(col_frac) - 0.5) * 1.4,
                    close_speed=15.0,
                    position=pos,
                    facing=fwd,
                    radius=STATION_HATCH_DRONE_RADIUS,
                    hp=1,
                    max_hp=1,
                    fire_timer=1.55 + col * 0.35 if can_fire else 999.0,
                    phase=float(hatch.hatch_id * 3 + slot_idx * 0.55),
                    formation_id=0,
                    host_cylinder_id=h_cyl.cylinder_id,
                    host_hatch_id=hatch.hatch_id,
                    host_group=hatch.hatch_id,
                    hatch_slot=slot_idx,
                    hatch_launched=False,
                    surface_normal=normal,
                )
            )

    # Wave 3 Cylinder 1 (upper-right): standard rotating drum accompanied by Stage 1 high-speed chargers
    # that rush in from deep ahead, briefly spin-brake and linger on screen, then lunge past
    wave3_cyls = [c for c in cylinders if c.wave_index == 3]  # noqa: PLR2004
    if wave3_cyls:
        cyl7 = wave3_cyls[0]
        # (trigger_offset_from_cyl7_start, members: (ahead, spawn_u, spawn_v, hold_u, hold_v, hold_dist))
        w3_charger_waves: tuple[tuple[float, tuple[tuple[float, float, float, float, float, float], ...]], ...] = (
            (
                4.0,
                (
                    (104.0, -4.5, ring_axis_v + 4.0, -11.5, ring_axis_v + 12.5, CHARGER_HOLD_DIST - 1.5),
                    (120.0, 3.5, ring_axis_v + 2.0, 9.5, ring_axis_v + 9.0, CHARGER_HOLD_DIST + 2.5),
                ),
            ),
            (
                74.0,
                (
                    (104.0, -2.0, ring_axis_v + 6.0, -2.5, ring_axis_v + 16.0, CHARGER_HOLD_DIST - 2.0),
                    (120.0, -7.0, ring_axis_v + 0.0, -14.0, ring_axis_v + 7.5, CHARGER_HOLD_DIST + 2.0),
                    (134.0, 4.5, ring_axis_v - 1.5, 12.5, ring_axis_v + 6.5, CHARGER_HOLD_DIST + 5.0),
                ),
            ),
        )
        for wave_idx, (trig_off, members) in enumerate(w3_charger_waves, start=1):
            _append_charger_wave(enemies, rail, wave_idx=wave_idx, trigger_s=cyl7.s_start + trig_off, members=members)
    return enemies


def build_stronghold_layers() -> tuple[StrongholdLayer, ...]:
    """Build 3 stacked basement rooms, narrowing toward the final boss core: a square hall, a dome, and a deep shaft."""
    return (
        StrongholdLayer(
            layer_index=0,
            name="UPPER VAULT [1/3]",
            floor_y=112.0,
            orbit_y=112.0 + STRONGHOLD_ORBIT_HEIGHT,
            dome_radius=100.0,
            orbit_radius=74.0,
            room_tint=(0.88, 0.85, 0.90, 1.0),
            boss_name="WARDEN SENTINEL",
            boss_hp=80,
            boss_radius=3.0,
            pod_count=3,
            pod_hp=8,
            pod_orbit_radius=5.0,
            sentry_count=0,  # They wait in ambushes instead
            shape="square",
            flight_speed=STRONGHOLD_CHASE_SPEED,
        ),
        StrongholdLayer(
            layer_index=1,
            name="REACTOR VAULT [2/3]",
            floor_y=56.0,
            orbit_y=56.0 + STRONGHOLD_ORBIT_HEIGHT,
            dome_radius=88.0,
            orbit_radius=64.0,
            room_tint=(0.88, 0.58, 0.62, 1.0),
            boss_name="CRIMSON CRUSHER",
            boss_hp=100,
            boss_radius=3.2,
            pod_count=4,
            pod_hp=9,
            pod_orbit_radius=5.4,
            sentry_count=5,
        ),
        StrongholdLayer(
            layer_index=2,
            name="CORE SANCTUM [3/3]",
            floor_y=38.0 - SHAFT_HEIGHT,
            orbit_y=-24.0,
            dome_radius=62.0,
            orbit_radius=44.0,
            room_tint=(0.72, 0.30, 0.33, 1.0),
            boss_name="OVERMIND CORE",
            boss_hp=240,
            boss_radius=3.6,
            pod_count=5,
            pod_hp=10,
            pod_orbit_radius=5.8,
            sentry_count=0,
            shape="shaft",
            room_height=SHAFT_HEIGHT,
        ),
    )


def build_dome_boss(layer: StrongholdLayer, anchor_pos: Vec3, right: Vec3, up: Vec3) -> DomeBoss:
    """Create the multi-part guardian boss (core + orbiting pods) for a dome layer."""
    pods: list[BossPod] = []
    for p_idx in range(layer.pod_count):
        ang = (2.0 * math.pi * p_idx) / layer.pod_count
        pod_pos = (
            anchor_pos
            + right * (math.cos(ang) * layer.pod_orbit_radius)
            + up * (math.sin(ang) * layer.pod_orbit_radius)
        )
        pods.append(
            BossPod(
                pod_id=layer.layer_index * 10 + p_idx + 1,
                angle_offset=ang,
                orbit_radius=layer.pod_orbit_radius,
                position=pod_pos,
                hp=layer.pod_hp,
                max_hp=layer.pod_hp,
                fire_timer=1.4 + p_idx * 0.45,
            )
        )
    return DomeBoss(
        boss_id=layer.layer_index + 1,
        layer_index=layer.layer_index,
        name=layer.boss_name,
        position=anchor_pos,
        radius=layer.boss_radius,
        hp=layer.boss_hp,
        max_hp=layer.boss_hp,
        pods=pods,
    )


def build_moon_tanks(
    rail: RailPath,
    plants: list[MoonPlant],
    ridges: list[CraterRidge],
    first_id: int,
) -> list[MoonTank]:
    """Place tiny 4-legged patrol tanks near valley plants plus one lone scout in the inter-wave mare."""
    tanks: list[MoonTank] = []
    number = 1
    for idx, plant in enumerate(plants):
        # 1 patrol tank per valley plant (~3/4 of the prior double-escort density)
        orbit_r = 4.6 + ((idx * 3) % 4) * 0.75
        angle0 = plant.yaw + 0.65
        direction_sign = 1.0 if idx % 2 == 0 else -1.0
        orbit_speed = direction_sign * (MOON_TANK_PATROL_SPEED / orbit_r)
        wx = plant.position.x + math.cos(angle0) * orbit_r
        wz = plant.position.z + math.sin(angle0) * orbit_r
        wy = moon_terrain_height(wx, wz, ridges)
        wn = moon_terrain_normal(wx, wz, ridges)
        tx = -math.sin(angle0) * direction_sign
        tz = math.cos(angle0) * direction_sign
        tanks.append(
            MoonTank(
                enemy_id=first_id + number - 1,
                number=number,
                plant_id=plant.plant_id,
                anchor_x=plant.position.x,
                anchor_z=plant.position.z,
                orbit_radius=orbit_r,
                orbit_angle=angle0,
                orbit_speed=orbit_speed,
                position=Vec3(wx, wy, wz),
                surface_normal=wn,
                facing=Vec3(tx, 0.0, tz).normalize(),
                fire_timer=0.45 + (number % 5) * 0.22,
                walk_phase=number * 1.1,
            )
        )
        number += 1

    # Place a single solitary patrol tank in the middle of the quiet mare pause between Wave 1 and Wave 2
    sorted_ridges = sorted(ridges, key=lambda r: r.s)
    for i in range(len(sorted_ridges) - 1):
        r0 = sorted_ridges[i]
        r1 = sorted_ridges[i + 1]
        if r1.s - r0.s > 240.0:  # noqa: PLR2004
            mid_s = 0.5 * (r0.s + r1.s)
            frame = rail.sample(mid_s)
            anchor_x = frame.position.x + 3.5
            anchor_z = frame.position.z
            orbit_r = 5.2
            angle0 = 1.2
            orbit_speed = MOON_TANK_PATROL_SPEED / orbit_r
            wx = anchor_x + math.cos(angle0) * orbit_r
            wz = anchor_z + math.sin(angle0) * orbit_r
            wy = moon_terrain_height(wx, wz, ridges)
            wn = moon_terrain_normal(wx, wz, ridges)
            tanks.append(
                MoonTank(
                    enemy_id=first_id + number - 1,
                    number=number,
                    plant_id=0,
                    anchor_x=anchor_x,
                    anchor_z=anchor_z,
                    orbit_radius=orbit_r,
                    orbit_angle=angle0,
                    orbit_speed=orbit_speed,
                    position=Vec3(wx, wy, wz),
                    surface_normal=wn,
                    facing=Vec3(-math.sin(angle0), 0.0, math.cos(angle0)).normalize(),
                    fire_timer=0.45,
                    walk_phase=0.8,
                )
            )
            number += 1
            break
    roof = Vec3(*MOON_ROOF)
    tanks.append(
        MoonTank(
            kind="infantry",
            enemy_id=first_id + len(tanks),
            number=len(tanks) + 1,
            plant_id=-1,
            anchor_x=roof.x,
            anchor_z=roof.z,
            orbit_radius=0.0,
            orbit_angle=0.0,
            orbit_speed=0.0,
            position=roof,
            facing=Vec3(0.0, 0.0, 1.0),
            radius=MOON_INFANTRY_RADIUS,
            fire_timer=0.35,
        )
    )
    return tanks


def _spring_trap_gaps() -> list[frozenset[int]]:
    """Return all ways to leave gaps in a row of traps, with a trap at least between any two of them."""
    starts = range(SPRINGER_COLUMNS - SPRINGER_GAP_COLUMNS + 1)
    return [
        frozenset(first + i for first in firsts for i in range(SPRINGER_GAP_COLUMNS))
        for firsts in combinations(starts, SPRINGER_GAPS)
        if all(b - a > SPRINGER_GAP_COLUMNS for a, b in pairwise(firsts))
    ]


def build_spring_traps(
    rail: RailPath,
    plants: list[MoonPlant],
    ridges: list[CraterRidge],
    first_id: int,
    rng: random.Random,
) -> list[SpringTrap]:
    """Lay the spring traps out in rows across the valleys, with gaps where the player can slip through.

    The gaps differ from one row to the next, and keep clear of the plants and the tanks around them if possible.
    """
    traps: list[SpringTrap] = []
    # The quiet mare stays free
    valleys = [(r0, r1) for r0, r1 in pairwise(sorted(ridges, key=lambda r: r.s)) if r1.s - r0.s <= 240.0]  # noqa: PLR2004
    all_gaps = _spring_trap_gaps()
    for (r0, r1), count in zip(valleys, SPRINGER_ROWS, strict=True):
        first_s, last_s = r0.s + r0.depth * 0.65 + 14.0, r1.s - r1.depth * 0.65 - 6.0
        step = (last_s - first_s) / max(1, count)
        previous: frozenset[int] = frozenset()
        for row in range(count):
            choices: list[tuple[float, float, frozenset[int], dict[int, Vec3]]] = []
            for share in (0.3, 0.4, 0.5, 0.6, 0.7):
                s = first_s + (row + share) * step
                spots: dict[int, Vec3] = {}
                costs = [0.0] * SPRINGER_COLUMNS
                for column in range(SPRINGER_COLUMNS):
                    spot = rail.sample(s).to_world((column - (SPRINGER_COLUMNS - 1) / 2.0) * SPRINGER_SPACING, 0.0)
                    gap = min((math.hypot(spot.x - p.position.x, spot.z - p.position.z) for p in plants), default=99.0)
                    if gap < SPRINGER_PLANT_GAP or moon_ridges_elevation(spot.x, spot.z, ridges) > 0.8:  # noqa: PLR2004
                        costs[column] = 100.0  # No room for a trap
                        continue
                    costs[column] = 1.0 if gap < SPRINGER_TANK_GAP else 0.0
                    spots[column] = Vec3(spot.x, moon_terrain_height(spot.x, spot.z, ridges), spot.z)
                for gaps in all_gaps:
                    cost = sum(costs[c] for c in range(SPRINGER_COLUMNS) if c not in gaps) + 3.0 * len(gaps & previous)
                    choices.append((cost + rng.random(), s, gaps, spots))
            _, s, previous, spots = min(choices, key=lambda choice: choice[0])
            for column, spot in spots.items():
                if column in previous:
                    continue
                normal = moon_terrain_normal(spot.x, spot.z, ridges)
                traps.append(
                    SpringTrap(
                        enemy_id=first_id + len(traps),
                        base_s=s,
                        s=s,
                        u=(column - (SPRINGER_COLUMNS - 1) / 2.0) * SPRINGER_SPACING,
                        position=spot,
                        surface_normal=normal,
                        home=spot,
                        home_normal=normal,
                    )
                )
    return traps


def build_moon_enemies(rail: RailPath) -> list[Enemy]:
    """Build high-altitude enemy formations starting mid-Wave 1, pausing in the quiet mare, and resuming in Wave 2."""
    total = max(1.0, rail.total_length)
    formation_specs: list[tuple[str, str, float, float, float, float, float, float, float]] = [
        # Wave 1: aerial enemies begin partway through (after the opening valley & Ridge 1)
        ("tri_wing", "flank", 225.0 / total, 90.0, -2.5, 3.0, 0.30, 1.40, 7.5),
        ("diamond", "swoop", 310.0 / total, 94.0, -0.15, 3.4, 0.12, 1.40, 8.0),
        ("echelon_right", "flank", 395.0 / total, 92.0, 2.5, 3.1, -0.28, 1.45, 8.0),
        # Quiet inter-wave mare pause (s = 485..675): no aerial formations
        # Wave 2: tower active + aerial overlook formations across all Wave 2 basins
        ("tri_wing", "flank", 780.0 / total, 90.0, -2.5, 3.0, 0.30, 1.40, 7.5),
        ("line_abreast", "swoop", 872.0 / total, 94.0, -0.15, 3.4, 0.14, 1.42, 8.0),
        ("echelon_right", "flank", 965.0 / total, 92.0, 2.5, 3.1, -0.28, 1.45, 8.0),
        ("v_wedge", "flank", 1060.0 / total, 92.0, -2.5, 3.0, 0.24, 1.44, 8.0),
        ("tri_wing", "swoop", 1155.0 / total, 94.0, 0.15, 3.4, -0.15, 1.38, 8.0),
        ("v_wedge", "flank", 1250.0 / total, 92.0, 2.5, 3.0, -0.24, 1.44, 8.0),
        ("echelon_left", "flank", 1345.0 / total, 92.0, -2.4, 2.9, 0.26, 1.48, 8.5),
        ("diamond", "swoop", 1420.0 / total, 94.0, 0.15, 3.4, -0.12, 1.40, 8.5),
    ]
    enemies: list[Enemy] = []
    for fid, (pattern, kind, trig_frac, ahead, su_m, sv_m, tu_r, tv_r, close_spd) in enumerate(
        formation_specs, start=1
    ):
        _append_enemy_formation(
            enemies,
            rail,
            formation_id=fid,
            pattern=pattern,
            kind=kind,
            trig_frac=trig_frac,
            ahead=ahead,
            su_m=su_m,
            sv_m=sv_m,
            tu_r=tu_r,
            tv_r=tv_r,
            close_spd=close_spd,
            base_fire_delay=1.6,
            fire_stagger=0.60,
        )
    return enemies


def sample_chain_path(pattern: str, t_norm: float) -> tuple[float, float, float]:
    """Sample (ahead_dist, u, v) along a wide full-screen Gaplus-style chain curve for t_norm in [0, 1]."""
    t = max(0.0, min(1.0, t_norm))
    entry_end = 0.14
    exit_start = 0.86

    if t < entry_end:
        e = 1.0 - (1.0 - t / entry_end) ** 2
        ahead = 112.0 + (42.0 - 112.0) * e
    elif t > exit_start:
        e = ((t - exit_start) / (1.0 - exit_start)) ** 2
        ahead = 42.0 + (104.0 - 42.0) * e
    else:
        ahead = 42.0

    if pattern == "figure8":
        # Grand full-screen horizontal figure-8 sweeping wide across top/bottom/left/right
        theta = -0.25 + t * (2.0 * math.pi + 0.50)
        u = 42.0 * math.sin(theta)
        v = -3.0 + 20.0 * math.sin(2.0 * theta)
        return (ahead, u, v)

    # Default "s_sweep": dramatic wide S-ribbon whipping across upper/lower/left/right screen edges
    u = -44.0 * math.cos(math.pi * t) + 12.0 * math.sin(2.0 * math.pi * t)
    v = -2.0 + 22.0 * math.sin(2.5 * math.pi * t + 0.45)
    return (ahead, u, v)


def compute_barrier_basis(
    frame_right: Vec3,
    frame_up: Vec3,
    frame_forward: Vec3,
    spin: float,
) -> tuple[Vec3, Vec3, Vec3]:
    """Compute orthonormal rotated (bx, by, bz) axes for the Stage 1 octahedral barrier."""
    spin_y = spin * 0.65
    spin_x = 0.42 + math.sin(spin * 0.40) * 0.28
    cy, sy = math.cos(spin_y), math.sin(spin_y)
    cx, sx = math.cos(spin_x), math.sin(spin_x)

    # Rotate around frame_up by spin_y, then around rotated local X by spin_x
    r1 = frame_right * cy + frame_forward * (-sy)
    f1 = frame_right * sy + frame_forward * cy
    u1 = frame_up

    bx = r1.normalize()
    by = (u1 * cx + f1 * sx).normalize()
    bz = (u1 * (-sx) + f1 * cx).normalize()
    return (bx, by, bz)


def build_space_beacon_carrier(anchor_pos: Vec3, frame: RailFrame) -> DomeBoss:
    """Create the Stage 1 Beacon-Layer Mothership wrapped in a 6-vertex octahedral barrier."""
    bx, by, bz = compute_barrier_basis(frame.right, frame.up, frame.forward, spin=0.0)
    pods: list[BossPod] = []
    for idx, local_d in enumerate(OCTAHEDRON_LOCAL_DIRS):
        world_offset = (bx * local_d.x + by * local_d.y + bz * local_d.z) * SPACE_BOSS_BARRIER_RADIUS
        pods.append(
            BossPod(
                pod_id=101 + idx,
                angle_offset=0.0,
                orbit_radius=SPACE_BOSS_BARRIER_RADIUS,
                position=anchor_pos + world_offset,
                radius=1.80,
                hp=SPACE_BOSS_GEN_HP,
                max_hp=SPACE_BOSS_GEN_HP,
                fire_timer=1.6 + idx * 0.42,
                local_dir=local_d,
                pod_kind="barrier_gen",
            )
        )
    return DomeBoss(
        boss_id=100,
        layer_index=0,
        name="BEACON CARRIER",
        position=anchor_pos,
        radius=SPACE_BOSS_CORE_RADIUS,
        hp=SPACE_BOSS_HP,
        max_hp=SPACE_BOSS_HP,
        pods=pods,
        kind="beacon_carrier",
        barrier_radius=SPACE_BOSS_BARRIER_RADIUS,
        beacon_launch_timer=1.0,
        approach_ahead=SPACE_BOSS_ENTRY_AHEAD,
        approach_age=0.0,
    )


def build_moon_tower_boss(tower_base: Vec3, ridges: Sequence[CraterRidge] = ()) -> DomeBoss:
    """Create the Stage 3 Laser Tower boss with barrier, 6 panels, and 5 destructible laser cannons."""
    pods: list[BossPod] = []
    pod_id = 1

    # Route A: 5-vertex square-pyramid barrier projecting cleanly outside the lower unfinished opening
    gen_offsets: tuple[Vec3, ...] = (
        Vec3(0.0, 8.3, 22.0),  # 0: front apex projecting sharply toward the player
        Vec3(-9.6, 1.8, 8.4),  # 1: bottom-left base corner outside tower pillar
        Vec3(9.6, 1.8, 8.4),  # 2: bottom-right base corner outside tower pillar
        Vec3(9.6, 14.8, 8.4),  # 3: top-right base corner
        Vec3(-9.6, 14.8, 8.4),  # 4: top-left base corner
    )
    for v_idx, offset in enumerate(gen_offsets):
        pods.append(
            BossPod(
                pod_id=pod_id,
                angle_offset=0.0,
                orbit_radius=0.0,
                position=tower_base + offset,
                radius=1.65,
                hp=MOON_BOSS_GEN_HP,
                max_hp=MOON_BOSS_GEN_HP,
                pod_kind="barrier_gen",
                local_offset=offset,
                barrier_group=0,
                vertex_index=v_idx,
            )
        )
        pod_id += 1

    # Exposed lower core pillar behind the barrier (shared structural HP = boss.hp)
    lower_pillar_off = Vec3(0.0, 7.8, 2.8)
    pods.append(
        BossPod(
            pod_id=pod_id,
            angle_offset=0.0,
            orbit_radius=0.0,
            position=tower_base + lower_pillar_off,
            radius=3.4,
            hp=MOON_BOSS_CORE_HP,
            max_hp=MOON_BOSS_CORE_HP,
            pod_kind="tower_pillar",
            local_offset=lower_pillar_off,
            barrier_group=0,
        )
    )
    pod_id += 1

    # Route B: 6 segmented outer armor panels (2 cols x 3 rows) each concealing an internal pillar segment
    panel_group = 1
    for py in (18.2, 26.2, 34.2):
        for px in (-4.2, 4.2):
            panel_off = Vec3(px, py, 7.7)
            pods.append(
                BossPod(
                    pod_id=pod_id,
                    angle_offset=0.0,
                    orbit_radius=0.0,
                    position=tower_base + panel_off,
                    radius=3.8,
                    hp=MOON_BOSS_PANEL_HP,
                    max_hp=MOON_BOSS_PANEL_HP,
                    pod_kind="tower_panel",
                    local_offset=panel_off,
                    barrier_group=panel_group,
                )
            )
            pod_id += 1

            pillar_off = Vec3(px * 0.48, py, 3.6)
            pods.append(
                BossPod(
                    pod_id=pod_id,
                    angle_offset=0.0,
                    orbit_radius=0.0,
                    position=tower_base + pillar_off,
                    radius=2.8,
                    hp=MOON_BOSS_CORE_HP,
                    max_hp=MOON_BOSS_CORE_HP,
                    pod_kind="tower_pillar",
                    local_offset=pillar_off,
                    barrier_group=panel_group,
                )
            )
            pod_id += 1
            panel_group += 1

    # Destructible laser cannons: 1 mounted atop the tower (vertex_index=0) + 4 NSEW ground emplacements (1..4)
    top_cannon_off = Vec3(0.0, MOON_TOWER_EMITTER_HEIGHT, 0.0)
    pods.append(
        BossPod(
            pod_id=pod_id,
            angle_offset=0.0,
            orbit_radius=0.0,
            position=tower_base + top_cannon_off,
            radius=3.5,
            hp=MOON_BOSS_CANNON_HP,
            max_hp=MOON_BOSS_CANNON_HP,
            fire_timer=2.4,
            pod_kind="laser_cannon",
            local_offset=top_cannon_off,
            vertex_index=0,
        )
    )
    pod_id += 1

    ground_cannon_specs: tuple[tuple[int, float, float, float], ...] = (
        (1, 0.0, MOON_BOSS_GROUND_CANNON_DIST, 0.90),  # South (+Z, front of tower outside pyramid apex)
        (2, MOON_BOSS_GROUND_CANNON_DIST, 0.0, 1.55),  # East (+X, right of tower)
        (3, 0.0, -MOON_BOSS_GROUND_CANNON_DIST, 2.85),  # North (-Z, behind tower)
        (4, -MOON_BOSS_GROUND_CANNON_DIST, 0.0, 2.20),  # West (-X, left of tower)
    )
    for c_idx, dx, dz, init_fire in ground_cannon_specs:
        wx = tower_base.x + dx
        wz = tower_base.z + dz
        wy = moon_terrain_height(wx, wz, ridges) + MOON_BOSS_GROUND_CANNON_CENTER_Y
        cannon_pos = Vec3(wx, wy, wz)
        pods.append(
            BossPod(
                pod_id=pod_id,
                angle_offset=0.0,
                orbit_radius=0.0,
                position=cannon_pos,
                radius=2.8,
                hp=MOON_BOSS_CANNON_HP,
                max_hp=MOON_BOSS_CANNON_HP,
                fire_timer=init_fire,
                pod_kind="laser_cannon",
                local_offset=cannon_pos - tower_base,
                vertex_index=c_idx,
            )
        )
        pod_id += 1

    return DomeBoss(
        boss_id=300,
        layer_index=0,
        name="LASER TOWER",
        position=tower_base + Vec3(0.0, 22.0, 2.6),
        radius=6.0,
        hp=MOON_BOSS_CORE_HP,
        max_hp=MOON_BOSS_CORE_HP,
        pods=pods,
        kind="moon_tower",
        approach_ahead=1.0,
    )


def build_asteroid_mining_boss(frame: RailFrame) -> DomeBoss:
    """Create the Stage 2 Boss: colossal asteroid with Mining Robot & Mass Driver, each inside a 5-vertex pyramid barrier."""
    asteroid_pos = frame.position + frame.forward * ASTEROID_BOSS_CENTER_AHEAD + frame.right * ASTEROID_BOSS_ENTRY_U

    def offset_world(off: Vec3) -> Vec3:
        return asteroid_pos + frame.right * off.x + frame.up * off.y + frame.forward * off.z

    def pyramid_vertex_world(center: Vec3, vert: Vec3, r_xy: float, r_z: float) -> Vec3:
        return center + frame.right * (vert.x * r_xy) + frame.up * (vert.y * r_xy) - frame.forward * (vert.z * r_z)

    robot_pos = offset_world(ASTEROID_BOSS_ROBOT_OFFSET)
    driver_pos = offset_world(ASTEROID_BOSS_DRIVER_OFFSET)

    pods: list[BossPod] = [
        BossPod(
            pod_id=201,
            angle_offset=0.0,
            orbit_radius=0.0,
            position=robot_pos,
            radius=3.4,
            hp=ASTEROID_BOSS_ROBOT_HP,
            max_hp=ASTEROID_BOSS_ROBOT_HP,
            fire_timer=1.2,
            pod_kind="mining_robot",
            local_offset=ASTEROID_BOSS_ROBOT_OFFSET,
            barrier_group=0,
            barrier_xy=ASTEROID_BOSS_ROBOT_BARRIER_XY,
            barrier_z=ASTEROID_BOSS_ROBOT_BARRIER_Z,
        ),
        BossPod(
            pod_id=202,
            angle_offset=0.0,
            orbit_radius=0.0,
            position=driver_pos,
            radius=3.4,
            hp=ASTEROID_BOSS_DRIVER_HP,
            max_hp=ASTEROID_BOSS_DRIVER_HP,
            fire_timer=1.8,
            pod_kind="mass_driver",
            local_offset=ASTEROID_BOSS_DRIVER_OFFSET,
            barrier_group=1,
            barrier_xy=ASTEROID_BOSS_DRIVER_BARRIER_XY,
            barrier_z=ASTEROID_BOSS_DRIVER_BARRIER_Z,
        ),
    ]

    # 5 barrier generators (apex + 4 base corners) on each of the 2 pyramids = 10 total
    pyramid_groups = (
        (0, 210, robot_pos, ASTEROID_BOSS_ROBOT_BARRIER_XY, ASTEROID_BOSS_ROBOT_BARRIER_Z),
        (1, 220, driver_pos, ASTEROID_BOSS_DRIVER_BARRIER_XY, ASTEROID_BOSS_DRIVER_BARRIER_Z),
    )
    for group_idx, base_id, center_pos, r_xy, r_z in pyramid_groups:
        for v_idx, v_local in enumerate(PYRAMID_LOCAL_VERTS):
            pods.append(
                BossPod(
                    pod_id=base_id + v_idx,
                    angle_offset=0.0,
                    orbit_radius=r_xy,
                    position=pyramid_vertex_world(center_pos, v_local, r_xy, r_z),
                    radius=1.55,
                    hp=ASTEROID_BOSS_GEN_HP,
                    max_hp=ASTEROID_BOSS_GEN_HP,
                    fire_timer=999.0,
                    local_dir=v_local,
                    pod_kind="barrier_gen",
                    barrier_group=group_idx,
                    vertex_index=v_idx,
                    barrier_xy=r_xy,
                    barrier_z=r_z,
                )
            )

    total_unit_hp = ASTEROID_BOSS_ROBOT_HP + ASTEROID_BOSS_DRIVER_HP
    return DomeBoss(
        boss_id=200,
        layer_index=0,
        name="MINING ASTEROID",
        position=(robot_pos + driver_pos) * 0.5,
        radius=4.0,
        hp=total_unit_hp,
        max_hp=total_unit_hp,
        pods=pods,
        kind="asteroid_mining",
        barrier_radius=ASTEROID_BOSS_DRIVER_BARRIER_XY,
        approach_ahead=ASTEROID_BOSS_CENTER_AHEAD,
        approach_age=0.0,
        asteroid_pos=asteroid_pos,
    )


def build_space_beacons(rail: RailPath) -> list[Beacon]:
    """Place destructible enemy beacons sparsely along the pre-boss space course."""
    total = rail.total_length
    # (rail_frac, u_ratio, v_ratio) — landmarks across acts and quiet intervals ahead of the boss
    specs: list[tuple[float, float, float]] = [
        (0.09, -0.32, 0.16),
        (0.22, 0.38, -0.22),
        (0.32, -0.18, 0.28),
        (0.46, 0.40, 0.12),
        (0.57, -0.34, -0.22),
        (0.75, 0.20, 0.18),
    ]
    beacons: list[Beacon] = []
    for idx, (frac, u_r, v_r) in enumerate(specs, start=1):
        s = frac * total
        frame = rail.sample(s)
        u = u_r * frame.u_half
        v = v_r * frame.v_half
        beacons.append(
            Beacon(
                beacon_id=idx,
                s=s,
                u=u,
                v=v,
                position=frame.to_world(u, v),
                spin=idx * 0.9,
            )
        )
    return beacons


def build_space_enemies(rail: RailPath) -> list[Enemy]:
    """Build Stage 1 waves with deliberate quiet intervals ('間') and escalating intensity.

    Act 1 (0.045):        Solo spiral carrier opening
    Act 2 (0.16 - 0.23):  Small 3-ship -> 4-ship flank formations
    [Quiet Drift #1]:     0.23 -> 0.36 (~5.5s of enemy-free open space)
    Act 3 (0.36 - 0.49):  2nd spiral + 4-ship swoop -> first charger pair -> 5-ship v_wedge
    [Quiet Drift #2]:     0.49 -> 0.61 (~5.0s calm before the storm)
    Act 4 (0.61 - 0.70):  3rd spiral + 6-ship box -> 3-ship charger wave -> final 6-ship escort
    [Pre-Boss Silence]:   0.70 -> 0.81 (~5.5s quiet stretch before Beacon Carrier looms out of fog)
    """
    ring_axis_v = -SPACE_RING_RADIUS
    # Center flank/swoop formations around the formation ring interior (upper half around the central axis)
    formation_v_bias = ring_axis_v * 0.55
    # (pattern, kind, trig_frac, ahead, su_m, sv_m, tu_r, tv_r, close_spd) — sizes escalate 3 -> 4 -> 4 -> 5 -> 6 -> 6
    formation_specs: list[tuple[str, str, float, float, float, float, float, float, float]] = [
        # Act 2: Small 3-ship tri-wing opening contact, then 4-ship right echelon
        ("tri_wing", "flank", 0.16, 64.0, -3.1, 0.35, -0.24, 0.40, 7.5),
        ("echelon_right", "flank", 0.22, 68.0, 3.1, 0.45, 0.46, 0.25, 8.0),
        # --- Quiet Interval #1 (0.22 -> 0.36) ---
        # Act 3: 4-ship diamond swoop, then 5-ship V-wedge alongside first chargers
        ("diamond", "swoop", 0.39, 68.0, -0.45, -2.6, -0.35, -0.35, 8.5),
        ("v_wedge", "flank", 0.49, 68.0, -3.2, 0.20, -0.38, 0.15, 8.5),
        # --- Quiet Interval #2 (0.49 -> 0.61) ---
        # Act 4: Full 6-ship box squadrons leading up to the pre-boss silence
        ("wall_box", "swoop", 0.63, 72.0, 0.35, 3.0, 0.35, 0.30, 8.5),
        ("wall_box", "flank", 0.70, 70.0, 3.2, -0.15, 0.28, -0.20, 9.0),
        # --- Pre-Boss Quiet Interval #3 (0.70 -> 0.81) ---
    ]
    enemies: list[Enemy] = []
    for fid, (pattern, kind, trig_frac, ahead, su_m, sv_m, tu_r, tv_r, close_spd) in enumerate(
        formation_specs, start=1
    ):
        _append_enemy_formation(
            enemies,
            rail,
            formation_id=fid,
            pattern=pattern,
            kind=kind,
            trig_frac=trig_frac,
            ahead=ahead,
            su_m=su_m,
            sv_m=sv_m,
            tu_r=tu_r,
            tv_r=tv_r,
            close_spd=close_spd,
            base_fire_delay=1.25,
            fire_stagger=0.48,
            v_bias=formation_v_bias,
        )

    total = rail.total_length

    # Spiral power-up carriers orbiting slowly around the formation ring's exact central axis:
    # Wave 0 (0.045) appears completely alone at the opening; 2nd & 3rd herald Acts 3 & 4 after each quiet interval
    # (trig_frac, ahead, center_u, center_v, phase, spin_sign)
    spiral_specs: tuple[tuple[float, float, float, float, float, float], ...] = (
        (0.045, 92.0, 0.0, ring_axis_v, -0.25, 1.0),
        (0.36, 94.0, 0.0, ring_axis_v, 3.35, -1.0),
        (0.61, 94.0, 0.0, ring_axis_v, -0.15, 1.0),
    )
    for trig_frac, ahead, cu, cv, phase, spin_sign in spiral_specs:
        trigger_s = trig_frac * total
        base_s = min(total - 18.0, trigger_s + ahead)
        frame = rail.sample(base_s)
        init_scale = 0.35
        su = cu + math.cos(phase) * SPIRAL_RADIUS_U * init_scale
        sv = cv + math.sin(phase) * SPIRAL_RADIUS_V * init_scale
        enemies.append(
            Enemy(
                enemy_id=len(enemies) + 1,
                kind="spiral",
                trigger_s=trigger_s,
                base_s=base_s,
                s=base_s,
                u=su,
                v=sv,
                spawn_u=su,
                spawn_v=sv,
                target_u=cu,
                target_v=cv,
                close_speed=SPIRAL_CLOSE_SPEED,
                position=frame.to_world(su, sv),
                facing=frame.forward * -1.0,
                radius=1.90,
                hp=3,
                max_hp=3,
                fire_timer=999.0,
                phase=phase,
                formation_id=0,
                spiral_radius_u=SPIRAL_RADIUS_U,
                spiral_radius_v=SPIRAL_RADIUS_V,
                spiral_speed=SPIRAL_ANGULAR_SPEED * spin_sign,
            )
        )

    # High-speed kamikaze chargers introduced in Act 3 (2 ships) and Act 4 (3 ships)
    # (trig_frac, members: tuple of (ahead, spawn_u, spawn_v, hold_u, hold_v, hold_dist))
    charger_waves: tuple[tuple[float, tuple[tuple[float, float, float, float, float, float], ...]], ...] = (
        (
            0.45,
            (
                (104.0, -4.5, ring_axis_v + 3.0, -11.5, ring_axis_v + 10.5, CHARGER_HOLD_DIST - 1.5),
                (122.0, 4.5, ring_axis_v + 3.0, 11.5, ring_axis_v + 10.5, CHARGER_HOLD_DIST + 3.0),
            ),
        ),
        (
            0.66,
            (
                (104.0, 0.0, ring_axis_v + 5.0, 0.0, ring_axis_v + 15.5, CHARGER_HOLD_DIST - 2.0),
                (120.0, -6.0, ring_axis_v - 1.0, -14.5, ring_axis_v + 6.0, CHARGER_HOLD_DIST + 2.0),
                (136.0, 6.0, ring_axis_v - 1.0, 14.5, ring_axis_v + 6.0, CHARGER_HOLD_DIST + 5.5),
            ),
        ),
    )
    for wave_idx, (trig_frac, members) in enumerate(charger_waves, start=1):
        _append_charger_wave(enemies, rail, wave_idx=wave_idx, trigger_s=trig_frac * total, members=members)

    # Gaplus-style chain streams: many 1-HP drones following the exact same 3D path nose-to-tail
    # so pinning the auto-laser on one spot shreds the entire chain consecutively
    # (trig_frac, pattern, count, duration)
    chain_waves: tuple[tuple[float, str, int, float], ...] = (
        (0.18, "s_sweep", 8, 6.2),
        (0.41, "figure8", 12, 7.6),
    )
    for chain_idx, (trig_frac, pattern, count, duration) in enumerate(chain_waves, start=1):
        trigger_s = trig_frac * total
        init_ahead, init_u, init_v = sample_chain_path(pattern, 0.0)
        base_s = min(total - 14.0, trigger_s + init_ahead)
        frame = rail.sample(trigger_s)
        init_pos = frame.position + frame.forward * init_ahead + frame.right * init_u + frame.up * init_v
        for m_idx in range(count):
            enemies.append(
                Enemy(
                    enemy_id=len(enemies) + 1,
                    kind="chain",
                    trigger_s=trigger_s,
                    base_s=base_s,
                    s=base_s,
                    u=init_u,
                    v=init_v,
                    spawn_u=init_u,
                    spawn_v=init_v,
                    target_u=init_u,
                    target_v=init_v,
                    close_speed=0.0,
                    position=init_pos,
                    facing=frame.forward * -1.0,
                    radius=1.35,
                    hp=1,
                    max_hp=1,
                    fire_timer=2.8 + (m_idx % 3) * 0.85 if m_idx % 3 == 0 else 999.0,
                    phase=chain_idx * 1.7 + m_idx * 0.3,
                    formation_id=0,
                    chain_pattern=pattern,
                    chain_delay=m_idx * CHAIN_SPACING_T,
                    chain_duration=duration,
                )
            )

    return enemies


def build_planet_enemies(rail: RailPath, planet: PlanetSurface) -> list[Enemy]:
    """Build the provisional Stage 5 roster: fighters and bombers first, then howitzer batteries on the ground."""
    enemies: list[Enemy] = []

    # (pattern, kind, trig_frac, ahead, su_m, sv_m, tu_r, tv_r, close_spd). The first ones come while the craft
    # still levels off, so that the fight begins in sight of the other squadrons
    formation_specs: list[tuple[str, str, float, float, float, float, float, float, float]] = [
        # Air defense zone
        ("v_wedge", "flank", 0.254, 70.0, -3.2, 0.40, -0.18, 0.10, 8.0),
        ("diamond", "swoop", 0.300, 68.0, -0.30, 2.9, 0.16, 0.10, 8.0),
        ("echelon_right", "flank", 0.385, 68.0, 3.2, 0.20, 0.18, 0.10, 8.5),
        ("line_abreast", "flank", 0.505, 68.0, -3.2, 0.25, -0.10, 0.12, 8.5),
        ("v_wedge", "swoop", 0.550, 68.0, 0.30, 2.8, 0.10, 0.12, 8.5),
        # Ground defense line: light air cover above the batteries
        ("tri_wing", "flank", 0.665, 66.0, 3.2, 0.30, 0.14, 0.20, 8.5),
        ("diamond", "flank", 0.765, 66.0, -3.2, 0.30, -0.12, 0.20, 8.5),
    ]
    for fid, (pattern, kind, trig_frac, ahead, su_m, sv_m, tu_r, tv_r, close_spd) in enumerate(
        formation_specs, start=1
    ):
        _append_enemy_formation(
            enemies,
            rail,
            formation_id=fid,
            pattern=pattern,
            kind=kind,
            trig_frac=planet_course_s(rail, trig_frac) / rail.total_length,
            ahead=ahead,
            su_m=su_m,
            sv_m=sv_m,
            tu_r=tu_r,
            tv_r=tv_r,
            close_spd=close_spd,
            base_fire_delay=1.15,
            fire_stagger=0.62,
        )

    # Bomber flights hold above the flight path and drop bombs: (trig_frac, lateral offsets)
    bomber_specs: list[tuple[float, tuple[float, ...]]] = [
        (0.335, (0.0,)),
        (0.440, (-7.0, 7.0)),
        (0.590, (-8.0, 8.0)),
    ]
    for trig_frac, offsets in bomber_specs:
        for slot, u in enumerate(offsets):
            trigger_s = planet_course_s(rail, trig_frac)
            frame = rail.sample(trigger_s + 120.0)
            enemies.append(
                Enemy(
                    enemy_id=len(enemies) + 1,
                    kind="bomber",
                    trigger_s=trigger_s,
                    base_s=frame.s,
                    s=frame.s,
                    u=u,
                    v=BOMBER_ALTITUDE + 12.0,
                    spawn_u=u,
                    spawn_v=BOMBER_ALTITUDE + 12.0,
                    target_u=u,
                    target_v=BOMBER_ALTITUDE,
                    close_speed=0.0,
                    position=frame.to_world(u, BOMBER_ALTITUDE + 12.0),
                    facing=frame.forward,
                    radius=2.6,
                    hp=BOMBER_HP,
                    max_hp=BOMBER_HP,
                    fire_timer=1.0 + slot * BOMBER_BOMB_INTERVAL * 0.5,
                    phase=slot * 2.0,
                )
            )

    # Howitzer batteries dug in beside the flight path: (rail_frac, lateral offsets)
    battery_specs: list[tuple[float, tuple[float, ...]]] = [
        (0.630, (-9.0, 8.0)),
        (0.700, (-10.0, 5.0)),
        (0.755, (-8.0, 1.0, 10.0)),
        (0.815, (-11.0, -3.0, 9.0)),
        (0.865, (-10.0, 10.0)),
    ]
    for frac, offsets in battery_specs:
        for slot, u in enumerate(offsets):
            frame = rail.sample(planet_course_s(rail, frac) + slot * 5.0)
            above = frame.to_world(u, 0.0)
            hit = planet.raycast(above, Vec3(0.0, -1.0, 0.0), max_distance=120.0)
            ground = hit.point if hit is not None else Vec3(above.x, planet.height_at(above.x, above.z), above.z)
            enemies.append(
                Enemy(
                    enemy_id=len(enemies) + 1,
                    kind="howitzer",
                    trigger_s=frame.s - HOWITZER_RANGE[1] - 60.0,
                    base_s=frame.s,
                    s=frame.s,
                    u=u,
                    v=ground.y - frame.position.y,
                    spawn_u=u,
                    spawn_v=ground.y - frame.position.y,
                    target_u=u,
                    target_v=ground.y - frame.position.y,
                    close_speed=0.0,
                    position=ground + Vec3(0.0, 1.4, 0.0),
                    facing=frame.forward * -1.0,
                    radius=2.2,
                    hp=HOWITZER_HP,
                    max_hp=HOWITZER_HP,
                    fire_timer=0.3 + slot * 0.9,
                    phase=slot * 1.7 + frac * 40.0,
                )
            )

    return enemies


def build_siege_mortar_boss(planet: PlanetSurface) -> DomeBoss:
    """Create the provisional Stage 5 boss: a mortar fortress plugging the shaft into the underground base."""
    center = Vec3(planet.center_x, 0.0, planet.center_z)
    pods = [
        BossPod(
            pod_id=idx + 1,
            angle_offset=0.0,
            orbit_radius=0.0,
            position=center + Vec3(right, up, back),
            radius=2.6,
            hp=SIEGE_MORTAR_HP,
            max_hp=SIEGE_MORTAR_HP,
            fire_timer=1.5 + idx * SIEGE_MORTAR_INTERVAL / len(SIEGE_MORTAR_OFFSETS),
            pod_kind="mortar",
        )
        for idx, (right, up, back) in enumerate(SIEGE_MORTAR_OFFSETS)
    ]
    reserve_pods = [
        BossPod(
            pod_id=len(pods) + idx + 1,
            angle_offset=0.0,
            orbit_radius=0.0,
            position=center + Vec3(right, up - SIEGE_RESERVE_DEPTH, back),
            local_offset=Vec3(right, up, back),
            radius=2.6,
            hp=SIEGE_RESERVE_HP,
            max_hp=SIEGE_RESERVE_HP,
            fire_timer=0.4 + idx * (SIEGE_MORTAR_INTERVAL / len(SIEGE_RESERVE_OFFSETS) - SIEGE_RESERVE_STAGGER),
            pod_kind="reserve_mortar",
            rise=-idx * SIEGE_RESERVE_STAGGER / SIEGE_RESERVE_RISE_TIME,
        )
        for idx, (right, up, back) in enumerate(SIEGE_RESERVE_OFFSETS)
    ]
    return DomeBoss(
        boss_id=1,
        layer_index=0,
        name="SIEGE MORTAR",
        position=center + Vec3(0.0, SIEGE_BOSS_CORE_HEIGHT, 0.0),
        radius=SIEGE_BOSS_RADIUS,
        hp=SIEGE_BOSS_HP,
        max_hp=SIEGE_BOSS_HP,
        pods=pods,
        fire_timer=2.0,
        kind="siege_mortar",
        reserve_pods=reserve_pods,
    )
