# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, TypeAlias

from pyglet.math import Mat4, Vec3

from dswarm.cover import (
    COVER_RISE_TIME,
    CoverPillar,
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
from dswarm.geometry import (
    DEBRIS_CLOSING_SPEED,
    MOON_RIDGE_WALL_THRESHOLD,
    WARSHIP_CORE_RATIO,
    WARSHIP_FACETS,
    CraterRidge,
    MoonPlant,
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
    warship_hull_radius,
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
    RailPath,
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
    PLAYER_MAX_HP,
    REPAIR_ABSORB_START,
    SUPPLY_FIRST_KILLS,
    SUPPLY_HEAL,
    SUPPLY_HEAL_SMALL,
    SUPPLY_INTERVAL,
    SUPPLY_KILLS,
    VOXEL_BURST_TIME,
    DamageCause,
    DamageEvent,
    SquadronState,
    StageDebrief,
    needs_wingman_repair,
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
    from collections.abc import Iterator, Sequence

    from dswarm.input import InputState

StageId = Literal["planet", "space", "asteroid", "moon", "fleet", "stronghold"]
STAGE_ORDER: tuple[StageId, ...] = ("space", "asteroid", "moon", "fleet", "planet", "stronghold")
ShipType = Literal["gunship", "repair_ship", "mining_ship", "carrier", "ironclad"]
TargetKind = Literal["enemy", "beacon", "turret", "boss", "boss_pod", "boss_rock", "moon_tank"]
RoomShape = Literal["square", "dome", "shaft"]
StrongholdPhase = Literal["orbit", "descent", "cleared"]
ChargerState = Literal["rush", "hold", "lunge"]
CrabState = Literal["perched", "leaping"]
BossKind = Literal["dome", "beacon_carrier", "asteroid_mining", "moon_tower", "hull_parasite", "siege_mortar"]
PodKind = Literal[
    "pod",
    "barrier_gen",
    "mining_robot",
    "mass_driver",
    "tower_panel",
    "tower_pillar",
    "laser_cannon",
    "mortar",
    "reserve_mortar",
]

START_S = 50.0
END_MARGIN_S = 26.0
BASE_SPEED = 24.0
PLAYER_STRAFE_SPEED = 17.0
PLAYER_RADIUS = 0.90
PLAYER_FIRE_INTERVAL = 0.14
PLAYER_SHOT_SPEED = 140.0
LASER_RANGE = 170.0
LASER_DURATION = 0.11
LASER_SIGHT_PADDING = 1.15
LASER_SIGHT_CONE_TAN = 0.024
LASER_SIGHT_MAX_PAD = 2.6
MISSILE_COOLDOWN = 0.55
MISSILE_CAPACITY = 20
MISSILE_RELOAD_TIME = 1.0  # Seconds until one more missile is ready
MISSILE_SPEED = 82.0 / 3.0
MISSILE_DAMAGE = 3
LOCKON_FRAME_DIST = 12.0  # Distance of the tilted 3D lock-on circle ahead of the player
LOCKON_RADIUS = 5.75  # Approximately the same area as the former 12.48 x 8.32 sight
LOCKON_MIN_DIST = 4.0
LOCKON_MAX_DIST = 115.0  # Maximum lock-on range, measured from the player along the aim
MAX_LOCKONS = 6
MULTI_LOCK_INTERVAL = 0.3
WINGMAN_SHOT_SPEED = 120.0
ENEMY_SHOT_SPEED = 32.0
CHOKE_WIDTH_THRESHOLD = 8.2
ENEMY_DESPAWN_BEHIND = 12.0

# Stage 1 special enemy parameters (spiral power-up carrier & close-range kamikaze charger)
SPIRAL_CLOSE_SPEED = -15.5  # Moves slowly forward along s so relative approach is ~8.5 u/s
SPIRAL_ANGULAR_SPEED = 0.42  # Slow, graceful helical rotation concentric with the formation ring (rad/s)
SPIRAL_RADIUS_U = 13.0
SPIRAL_RADIUS_V = 13.0
SPIRAL_EXPAND_TIME = 3.5
CHARGER_RUSH_CLOSE_SPEED = 46.0  # High-speed rush toward player (~70 u/s relative)
CHARGER_BRAKE_BAND = 24.0  # Deceleration distance band before holding at close range
CHARGER_HOLD_DIST = 23.0  # Close-range hover distance ahead of the formation ring plane
CHARGER_HOLD_DURATION = 3.5  # Time hovering at close range on screen before final lunge
CHARGER_LUNGE_SPEED = 32.0
CHAIN_SPACING_T = 0.24  # Time interval (> PLAYER_FIRE_INTERVAL) between consecutive chain drones

# Stage 2 asteroid crab hoppers (small legged rammers clinging to asteroids and leaping in zero-G)
CRAB_RADIUS = 0.80
CRAB_LEAP_CLOSING_SPEED = 34.0
CRAB_MIN_SEPARATION_SPEED = 1.5
CRAB_LEAP_TTL = 5.5
CRAB_ONSCREEN_NDC_X = 0.78
CRAB_ONSCREEN_NDC_Y = 0.76
METEOR_SOLID_CORE_RATIO = 0.58
METEOR_CONTACT_RADIUS = 0.60  # Player size against meteors: between the half thickness and half span of the ship
METEOR_CHAIN_DIAG_STEP = 2.75  # Tight 45-degree diagonal spacing behind lead chain drone (ahead + lateral)

# Stage 2 Boss (Colossal Mining Asteroid with 2 Pyramid-Shielded Units: Mining Robot & Mass Driver)
ASTEROID_BOSS_TRIGGER_S = 2645.0
ASTEROID_BOSS_LOOP_S = 2710.0
ASTEROID_BOSS_CENTER_AHEAD = 92.0  # Center of giant 192m x 128m asteroid (front cliff sits at ~58m ahead)
ASTEROID_BOSS_ENTRY_U = 220.0  # Glides slowly in from 100% off-screen right
ASTEROID_BOSS_ORBIT_RADIUS = 18.5  # Slow circular motion on screen so both units swing into player reach
ASTEROID_BOSS_ORBIT_SPEED = 0.42  # rad/s (~15s full circle)
ASTEROID_BOSS_APPROACH_TIME = 6.5
ASTEROID_BOSS_ROBOT_OFFSET = Vec3(-18.0, 4.0, -35.0)  # Left rocky terrace (passes directly through (0, 0))
ASTEROID_BOSS_DRIVER_OFFSET = Vec3(18.0, -4.0, -34.0)  # Right rocky ridge (passes directly through (0, 0))
ASTEROID_BOSS_ROBOT_HP = 14
ASTEROID_BOSS_DRIVER_HP = 14
ASTEROID_BOSS_GEN_HP = 3  # 5 vertices x 2 pyramids = 10 generators (1 homing missile destroys each)
ASTEROID_BOSS_ROBOT_BARRIER_XY = 5.6
ASTEROID_BOSS_ROBOT_BARRIER_Z = 7.4
ASTEROID_BOSS_DRIVER_BARRIER_XY = 5.8
ASTEROID_BOSS_DRIVER_BARRIER_Z = 9.6
ASTEROID_BOSS_SLOW_ROCK_REL_SPEED = 18.0  # Mining Robot: slow looming boulder
ASTEROID_BOSS_FAST_ROCK_REL_SPEED = 62.0  # Mass Driver: high-speed railgun rock
ASTEROID_BOSS_SLOW_ROCK_INTERVAL = 2.45
ASTEROID_BOSS_FAST_ROCK_INTERVAL = 2.65
ASTEROID_BOSS_DRIVER_CHARGE_TIME = 0.65
ASTEROID_BOSS_FLYBY_DURATION = 5.6  # Duration of post-clear course-change flyby around the giant asteroid
PYRAMID_LOCAL_VERTS: tuple[Vec3, ...] = (
    Vec3(0.0, 0.0, 1.0),  # 0: apex (+Z toward player)
    Vec3(-1.0, -1.0, -0.35),  # 1: bottom-left base
    Vec3(1.0, -1.0, -0.35),  # 2: bottom-right base
    Vec3(1.0, 1.0, -0.35),  # 3: top-right base
    Vec3(-1.0, 1.0, -0.35),  # 4: top-left base
)

# Stage 1 Boss (Beacon-Layer Mothership with 6-vertex octahedral barrier)
SPACE_BOSS_TRIGGER_FRAC = 0.81
SPACE_BOSS_LOOP_FRAC = 0.82
SPACE_BOSS_AHEAD = 48.0
SPACE_BOSS_ENTRY_AHEAD = 190.0  # Starts deep in distance fog and glides smoothly forward
SPACE_BOSS_APPROACH_TIME = 6.0  # Slow cinematic approach duration (seconds)
SPACE_BOSS_BARRIER_RADIUS = 9.8
SPACE_BOSS_CORE_RADIUS = 4.2
SPACE_BOSS_HP = 24
SPACE_BOSS_GEN_HP = 4
SPACE_BOSS_BEACON_SPEED = 42.0
SPACE_BOSS_HORN_BURST_COUNT = 3
SPACE_BOSS_HORN_BURST_STEP = 0.095
SPACE_BOSS_HORN_INTERVAL = 2.15
OCTAHEDRON_LOCAL_DIRS: tuple[Vec3, ...] = (
    Vec3(1.0, 0.0, 0.0),
    Vec3(-1.0, 0.0, 0.0),
    Vec3(0.0, 1.0, 0.0),
    Vec3(0.0, -1.0, 0.0),
    Vec3(0.0, 0.0, 1.0),
    Vec3(0.0, 0.0, -1.0),
)

# Formation geometry
SPACE_WINGMAN_COUNT = 5
OUTWARD_FLARE_RAD = math.radians(34.0)
PLANET_HOVER_FLARE_RAD = math.radians(30.0)
SPACE_RING_RADIUS = 19.25  # Fixed wide radius (1.1x of 17.5) for the deep-space circular formation
PLAYER_MAX_PLANAR_OFFSET = 6.5  # Max shift from the 12 o'clock base point within the space circle plane
WINGMAN_MAX_PLANAR_OFFSET = 2.8  # Max autonomous shift from each wingman's base point in the circle plane
METEOR_DODGE_SLIP_MAX = 5.5  # Subtle forward/back longitudinal dodge assist when steering away from giant meteors
WINGMAN_ENGAGE_DIST = 105.0
WINGMAN_GHOST_BEHIND = (0.6, 2.2)  # Distances behind the player between which a V-formation wingman turns see-through

# Alien warship fleet parameters: cylindrical hulls (Wave 0 approach + 3 waves x 3 disjoint lanes with pauses between waves)
STATION_RADIUS = 18.0
STATION_SEGMENT_LENGTH = 155.0
STATION_FIRST_CYLINDER_S = 460.0  # Starts well ahead so Cylinder 1 looms from afar after Wave 0 solo spiral
STATION_VIS_RANGE = 185.0  # Long fog-in / draw range (< 195m intra gap) so drums loom smoothly from far away
STATION_INTRA_WAVE_GAP = 195.0  # Gap between cylinders inside a wave (> STATION_VIS_RANGE)
STATION_INTER_WAVE_GAP = 330.0  # Longer enemy-free quiet pause ('間') between waves (~6s empty space)
# (wave, slot) of each ship that flies abreast of the previous one, and how much farther downrange it sits
STATION_ABREAST_STAGGERS = {(2, 2): 25.0, (3, 3): 0.0}
STATION_WAVE_COUNT = 3
# What the ships of the three waves are for, which only shows in their looks
STATION_SHIP_TYPES: tuple[ShipType, ...] = (
    *("gunship", "repair_ship", "mining_ship"),
    *("carrier", "carrier", "ironclad"),
    *("ironclad", "ironclad", "ironclad", "carrier"),
)
STATION_CYLINDERS_PER_WAVE = 3
STATION_SPIN_RATE = 0.24  # Base axial rotation (rad/s) so hull turrets & crabs continuously crest the horizon
STATION_CHAIN_CLEARANCE = 7.2  # Wide radial clearance off station hull for helical chain streams wrapping drums
STATION_CHAIN_WIDE_CLEARANCE = 10.5  # Orbit just outside the player's lane, clear of fighters perched on the hull
STATION_CHAIN_WIDE_SPEED_RATIO = 0.75  # Slow enough for held laser fire at one spot to pick off drones one by one
STATION_CRAB_LEAP_AHEAD = 62.0  # Forward distance window at which hull crabs jump off the mining mothership
STATION_CRAB_ROWS = 12
STATION_CRABS_PER_ROW = 3
STATION_CRAB_JUMP_SPEED = 6.0  # Slowest jump straight away from the hull; crabs differ by up to +4.5
STATION_CRAB_DRIFT_SPEED = 3.0  # Slow drift toward the approaching squadron along the hull
STATION_CRAB_HOMING = 0.15  # Small sideways share of a true intercept course, so jumps only lean toward the player
STATION_HATCH_MOUNT_RADIUS = STATION_RADIUS * 1.058  # Slightly proud of the highest armor plates (19.044m)
STATION_HATCH_ARC_SPAN = math.radians(34.0)  # Elongated arc along cylinder circumference (~11.3m wide)
STATION_HATCH_SINGLE_AXIAL_LEN = 3.8  # Compact 1-row depth for the first hatch
STATION_HATCH_AXIAL_LEN = 7.2  # Extended 2-row depth for subsequent hatches holding 2x5 mini-fighters
STATION_HATCH_OPEN_ANGLE = math.radians(105.0)  # Swings sideways open around the end-edge axial hinge
STATION_HATCH_OPEN_AHEAD = 92.0  # Distance ahead of player at which a facing hatch starts swinging open
STATION_HATCH_OPEN_DURATION = 0.85  # Smooth mechanical hinge opening duration (seconds)
STATION_HATCH_HOLD_BEFORE_LAUNCH = 0.30  # Brief beat while open so clinging mini-fighters are clearly visible
STATION_HATCH_ROWS = 2
STATION_HATCH_COLS = 5
STATION_HATCH_DRONES_PER_HATCH = STATION_HATCH_ROWS * STATION_HATCH_COLS
STATION_HATCH_DRONE_RADIUS = 0.88
STATION_PERCHED_DRONE_TAKEOFF_AHEAD = 76.0  # Distance at which hull-perched Wave 2 Drum 1 mini-fighters take off
STATION_HEAVY_TURRET_HP = 5
STATION_HEAVY_TURRET_RANGE = 210.0  # Long-range engagement: rear-mounted heavy turrets fire from far downrange
STATION_HEAVY_SHOT_SPEED = 42.0  # Faster heavy plasma bolts that cross long range cleanly
STATION_HEAVY_TURRET_SPREAD_RAD = math.radians(6.0)  # 3-bullet simultaneous spread angle
HatchState = Literal["closed", "opening", "open", "launched"]
STATION_TURRET_HEIGHT = 0.55
STATION_HULL_CLEARANCE = 1.55
STATION_BOTTOM_CENTER_V = -(STATION_RADIUS + 7.6)
STATION_UPPER_CENTER_U = 22.5
STATION_UPPER_CENTER_V = 14.4
STATION_SPLIT_SLICE_COUNT = 4
STATION_SPLIT_FIRST_FACET = 1  # Hull armor facet where slice 0 starts, so that a seam faces the player on arrival
STATION_SPLIT_PHASE = STATION_SPLIT_FIRST_FACET * 2.0 * math.pi / WARSHIP_FACETS
STATION_SPLIT_HALF_ARC = math.pi / STATION_SPLIT_SLICE_COUNT
STATION_SPLIT_INNER_RADIUS = 0.0  # Solid 90-degree axial pie-wedges (firewood-style 4-way split)
STATION_SPLIT_TRIGGER_AHEAD = 115.0  # Distance ahead of Drum 2 front cap where the 4-way axial split cracks open
STATION_SPLIT_RADIAL_BURST = (
    6.4  # Smooth opening amplitude so the canyon and 4-way gaps are wide enough for firing lines
)
STATION_SPLIT_RADIAL_TAU = 2.6  # Ease-out time constant for initial opening (seconds)
STATION_SPLIT_RADIAL_SPEED = 0.80  # Continued gentle steady separation speed (u/s) as pieces drift apart bit by bit
STATION_SPLIT_ENTRY_TIME = STATION_SPLIT_TRIGGER_AHEAD / BASE_SPEED  # Expected arrival time at s_start (~4.79s)
STATION_SPLIT_PERP_TAU = 1.8  # Lateral alignment time constant so parallel walls frame the gap on entry
STATION_SPLIT_CENTER_TIME = (
    10.2  # Time for cluster center to settle on the corridor (player passes through the 4-way center)
)
STATION_SPLIT_CANYON_OFFSET = 6.2  # Lateral offset off (0, 0) so the player steers into the wide parallel gap
STATION_SMALL_TURRET_HEIGHT = 0.42  # Hit-sphere center offset above the flat cut face for small pillbox turrets
STATION_SMALL_TURRET_RADIUS = 1.05  # Compact hitbox radius for cut-face small turrets
# Anti-ship main guns sunk into the near end caps of the first warship and its battle formation. Their single salvo passes the squadron while the
# ship itself is still hidden in the fog, and deals no damage: the guns are meant for ships, not small fighters.
FLEET_GUN_COUNT = 4
FLEET_GUN_MOUNT_RADIUS = 11.0  # Distance of each gun port from the hull axis
FLEET_GUN_PORT_RADIUS = 3.0
FLEET_GUN_PORT_DEPTH = 1.6  # Shallow recess into the end cap
FLEET_GUN_FIRE_AHEAD = 218.0  # Distance to the end cap at which the salvo fires (> STATION_VIS_RANGE)
FLEET_GUN_BEAM_RADIUS = 2.2
FLEET_GUN_BEAM_SPEED = 420.0
FLEET_GUN_BEAM_DURATION = 0.9  # Emission time, so each beam is speed * duration long
FLEET_GUN_BEAM_RANGE = 360.0
FLEET_GUN_GRAZE_DIST = 4.4  # Beam axis to fighter center: a near miss, with room for wingmen weaving ~1 m
FLEET_GUN_SQUADRON_RANGE = 190.0  # Ships whose axis passes this close to any fighter join the salvo
FLEET_FORMATION_SIZE = 5  # The first warship waits at the center of a 5x5 grid of identical hulls
FLEET_FORMATION_PITCH = 135.0  # Axis spacing: ~99 m between hulls, so only the closest ships loom at close range
# Stage 4 finale: once the squadron is partway along the last two ships, they match its speed until the boss dies
FLEET_BOSS_HOLD_OFFSET = 45.0  # Distance past the front caps at which both ships start keeping pace
FLEET_BOSS_BRAKE_RATE = 1.2  # Closing speed per meter left to the hold point (1/s), for a smooth match
FLEET_BOSS_RELEASE_ACCEL = 9.0  # How quickly the ships fall behind again after the boss dies (u/s^2)
FLEET_BOSS_OFFSET = 105.0  # Axial position of the boss along its host hull, 60 m ahead of the holding player
FLEET_BOSS_FIRST_FACING_DELAY = 8.0  # Seconds after the hold starts until the boss first faces the player
FLEET_BOSS_HP = 90  # Two to three passes over the horizon under steady fire
FLEET_BOSS_MODEL_SCALE = 1.45
FLEET_BOSS_RADIUS = 5.0
FLEET_BOSS_MOUNT_HEIGHT = 3.0  # Hit-sphere center above the hull surface
FLEET_BOSS_FOOTPRINT = (11.0, 0.70)  # Axial (m) and angular (rad) half-size kept free of turrets
FLEET_BOSS_FIRE_INTERVAL = 1.5
FLEET_BOSS_FAN_STEP_RAD = math.radians(7.0)
FLEET_BOSS_BURST_SPEEDS = (28.0, 36.0, 44.0)  # Aimed shots launched together that string out into a line
FLEET_ESCORT_DRONE_CLOSE_SPEED = 26.0  # Faster than usual, since the player no longer flies toward the drones
# (axial offset, quarter turns behind the first row): one row crests the horizon about every five seconds
FLEET_ESCORT_DRONE_ROWS = ((114.0, 0), (82.0, 1), (98.0, 2), (66.0, 3))
FLEET_ESCORT_ROW_FOOTPRINT = (4.0, 0.42)
FLEET_RESPAWN_FACING = 0.0  # Hull units regrow once they point away from the player, well below the horizon
# Unarmed repair ship (Wave 1, second warship): long thin pillars sweep across the squadron's lanes as the hull rolls
REPAIR_PILLAR_RADIUS = 0.4  # Collision radius of the round pillars
REPAIR_PILLAR_SLOTS = 6  # Evenly spaced positions around the hull in each row, of which only half carry a pillar
REPAIR_PILLAR_ROW_SLOTS = (
    (0, 2, 5),
    (0, 2, 4),
)  # Used positions in even and odd rows; slot 0 reaches the player's lane
REPAIR_WORKER_SLOTS = (0, 5)  # Pillars that carry a repair robot
REPAIR_PILLAR_FIRST_ROW = 10.0
REPAIR_PILLAR_ROW_STEP = 7.8
# Angle (degrees) by which one pillar of each row leads the player's direction at the moment the player passes it.
# 0 blocks an undodged course; the others cross just before or after, keeping clear of the upper-left wingman's
# slot (about +16) and of the camera that follows 20 m behind (about -11).
REPAIR_PILLAR_ROW_LEADS = (0, -22, 27, 5, -28, 0, -20, 30, 4, -25, 0, 25, -21, 3, 28, -24, 0, -26)
REPAIR_PILLAR_TIP_RADII = (58.0, 48.0, 64.0, 42.0, 54.0, 50.0)  # From the hull axis; the player's lane is at ~26.7
REPAIR_STUB_TIP_RADII = (26.0, 23.0, 25.0, 28.0, 24.0, 27.0)  # Short pillars between the rows
REPAIR_BOT_DROP = 3.4  # Robots work this far below the midpoint of a pillar's exposed length
REPAIR_BOT_RADIUS = 1.1
REPAIR_BOT_ACTIVE_AHEAD = 130.0
StationLane = Literal["bottom", "upper_left", "upper_right"]

# Moon crater-cover & distant laser tower parameters
MOON_TOWER_EMITTER_HEIGHT = 45.6
MOON_WAVE2_TRIGGER_S = 755.0
MOON_BOSS_TRIGGER_S = 1585.0
MOON_BOSS_STANDOFF_S = 1644.0
MOON_BOSS_CORE_HP = 24
MOON_BOSS_PANEL_HP = 12
MOON_BOSS_GEN_HP = 3
MOON_BOSS_CANNON_HP = 8
MOON_BOSS_GROUND_CANNON_DIST = 28.0
MOON_BOSS_GROUND_CANNON_CENTER_Y = 2.4
MOON_BOSS_GROUND_CANNON_MUZZLE_Y = 1.5
MOON_BOSS_GROUND_CANNON_INTERVAL = 3.6
MOON_BOSS_SWAY_AMP = 6.5
MOON_BOSS_SWAY_SPEED = 0.34
MOON_BOSS_STRIKE_INTERVAL = 3.2
MOON_BOSS_SURROUND_RADIUS = 30.0
MOON_TOWER_COVER_RADIUS = 9.0  # What is behind this part of the tower cannot be seen
# Surround of the planet and stronghold bosses: radius, and heights above the boss of the front, rear, and far slots
BOSS_SURROUND_PLANET = (36.0, (5.5, 11.5, 20.0))
BOSS_SURROUND_STRONGHOLD = (20.5, (3.0, 6.0, 9.0))
BOSS_SURROUND_DELAY = 1.5  # The squadron arrives in V formation before it fans out
BOSS_SURROUND_MOVE_TIME = 2.6
SUPPLY_MARK_DELAY = 0.8  # Pause after losing a carrier, so that the next marker reads as a new one
SUPPLY_MARK_AHEAD = (4.0, 160.0)  # Distances ahead at which an enemy may be a supply carrier
SUPPLY_NEW_MARK_AHEAD = 25.0
SUPPLY_MARK_ASIDE = 40.0  # Sideways distance from the player at which enemies are not marked anymore
REPAIR_DOCK_OFFSET = 3.6  # Distance beside the player at which a wingman is taken apart for repairs
MOON_BOSS_SEARCHLIGHT_SPEED = 0.72  # Constant 360-degree searchlight rotation rate (rad/s)
MOON_BOSS_TANK_FIRE_RANGE = 152.0
MOON_BOSS_TANK_BURST_COUNT = 9
MOON_BOSS_TANK_COOLDOWN_MIN = 3.30
MOON_BOSS_TANK_COOLDOWN_MAX = 5.70
TOWER_STRIKE_CHARGE_TIME = 1.55
TOWER_STRIKE_FIRE_TIME = 0.55
TOWER_STRIKE_RADIUS = 3.2
TOWER_BEAM_NEAR_EXTENSION = 140.0
TOWER_BLADE_RADIUS = 2.0
TOWER_BLADE_WINDUP_TIME = 1.05
TOWER_BLADE_SLASH_TIME = 1.65
TOWER_BLADE_HOLD_TIME = 0.50
TOWER_BLADE_CYCLE_TIME = TOWER_BLADE_WINDUP_TIME + TOWER_BLADE_SLASH_TIME + TOWER_BLADE_HOLD_TIME
TOWER_BLADE_TRAIL_LEN = 14
MOON_FLOOR_CLEARANCE = 1.8
MOON_ENEMY_TERRAIN_CLEARANCE = 5.5
MOON_ENEMY_MIN_ALTITUDE = 18.5
MOON_ENEMY_OVERLOOK_OFFSET = 5.5
MOON_ENEMY_PULLUP_AHEAD = 26.0
MOON_GENERATOR_SPIN = 1.3  # Speed of the barrier generators, as that of a boss
MOON_TANK_RADIUS = 0.78
MOON_TANK_PATROL_SPEED = 2.1
MOON_TANK_FIRE_RANGE = 122.0
MOON_TANK_MIN_AHEAD = 8.0
MOON_TANK_MIN_FIRE_DIST = 14.0
MOON_TANK_SHOT_SPEED = 46.0
MOON_TANK_BURST_COUNT = 12
MOON_TANK_BURST_INTERVAL = 0.13
MOON_TANK_COOLDOWN_MIN = 2.30
MOON_TANK_COOLDOWN_MAX = 3.70

# Target Planet: enemies whose bombs and shells follow gravity (provisional roster)
PLANET_ENTRY_END = 0.275  # Fraction of the course at which the craft has slowed down to its cruising speed
BOMBER_ALTITUDE = 15.0  # Height above the flight path while bombing
BOMBER_HOLD_AHEAD = 46.0
BOMBER_HOLD_TIME = 8.0
BOMBER_BOMB_INTERVAL = 1.5
BOMBER_HP = 6
HOWITZER_HP = 4
HOWITZER_RANGE = (26.0, 118.0)  # Distances ahead between which a howitzer fires
HOWITZER_INTERVAL = 3.4
HOWITZER_SHELL_TIME = 2.1  # Flight time from muzzle to the player's predicted position
HOWITZER_MUZZLE_HEIGHT = 3.2
SHELL_RADIUS = 1.0
BALLISTIC_EXTRA_TTL = 2.5  # Lifetime of a shell that missed its impact point
SIEGE_STANDOFF_Z = -686.0  # Where the squadron hovers while the mortar fortress still blocks the shaft
SIEGE_ENGAGE_AHEAD = 60.0
SIEGE_BOSS_CORE_HEIGHT = 18.5
SIEGE_BOSS_HP = 55
SIEGE_BOSS_RADIUS = 4.2
SIEGE_MORTAR_HP = 12
SIEGE_MORTAR_OFFSETS = (  # (right, up, toward the player) from the ground center of the fortress
    (-21.0, 12.5, 14.0),
    (-9.0, 12.0, 25.0),
    (9.0, 12.0, 25.0),
    (21.0, 12.5, 14.0),
)
SIEGE_RESERVE_OFFSETS = (  # Hidden below the deck until the first mortars are gone; left and right alternate
    (-16.5, 12.0, 26.0),
    (15.0, 16.5, 7.0),
    (-29.0, 14.0, 4.0),
    (16.5, 12.0, 26.0),
    (-15.0, 16.5, 7.0),
    (29.0, 14.0, 4.0),
)
SIEGE_RESERVE_HP = 8
SIEGE_RESERVE_DEPTH = 14.0  # How far below its firing position a reserve mortar waits
SIEGE_RESERVE_RISE_TIME = 2.0
SIEGE_RESERVE_STAGGER = 0.3  # Delay between one reserve mortar and the next
SIEGE_DECK_HEIGHT = 8.0
SIEGE_SHELL_TIME = 2.3
SIEGE_MORTAR_INTERVAL = 4.0  # Per mortar; they take turns
SIEGE_CURTAIN_FIRST_DELAY = 1.0  # From the exposure of the core to the first volley
SIEGE_CURTAIN_PAUSE = 0.9  # Between the last row of a volley and the next volley
SIEGE_CURTAIN_SPACING = 5.52  # Wide enough to tell a gap from the space between two shells
SIEGE_CURTAIN_ROW_DELAY = 0.66  # Between the rows of one volley; long enough to move on to the next gap
SIEGE_CORE_INTERVAL = 2.8
SIEGE_ARMOR_SINK_TIME = 1.0  # The core can be hurt from the start, and the first volley follows

# Stronghold multi-layer underground boss rush parameters
STRONGHOLD_ORBIT_RADIUS = 74.0
STRONGHOLD_OCULUS_RADIUS = 14.0  # Inter-layer floor pit & ceiling oculus opening radius (half of 28m)
STRONGHOLD_SHAFT_RADIUS = 5.0  # Spiral inward cleanly through the R=14 central opening during descent
STRONGHOLD_BOSS_ARC_RATIO = 0.50  # Distance kept ahead by the boss, relative to the radius of the flight path
STRONGHOLD_BOSS_SHAPES = ("warden", "crusher", "overmind")  # By layer
STRONGHOLD_POD_TURN = 0.85  # Speed of the pods around a boss, relative to its spin
STRONGHOLD_ORBIT_HEIGHT = 15.0
STRONGHOLD_WALL_HEIGHT = 21.0
STRONGHOLD_VAULT_HEIGHT = 13.0
STRONGHOLD_CORRIDOR_U_HALF = 13.0
STRONGHOLD_DESCENT_PITCH = -0.58  # Smooth helical dive through the central shaft between dome layers
STRONGHOLD_SPIRAL_DROP = 56.0  # Height over which a dive narrows and widens again
STRONGHOLD_FLOOR_CLEARANCE = 2.2
STRONGHOLD_ORBIT_SPEED = 13.0  # Slow enough to weave between the pillars
STRONGHOLD_DESCENT_SPEED = 20.0
STRONGHOLD_JOIN_SPEED = 18.0  # Sideways, from the end of a dive out to the circular track
STRONGHOLD_SHOT_SPEED = 18.0  # Slow, as shots are fired from close range
STRONGHOLD_ENTRY_RADIUS = 45.0  # The stage starts above the roof, circling in toward the round hatch
STRONGHOLD_ENTRY_HEIGHT = 26.0  # Above the ceiling of the first room
STRONGHOLD_ENTRY_ANGLE = math.radians(78.0)  # Chosen so that the dive passes midway between the towers
STRONGHOLD_ENTRY_TURN = 5.18  # Angle flown until the arrival on the track
STRONGHOLD_CHASE_SPEED = 18.0  # After the boss of the square room, whose towers stand far apart
STRONGHOLD_CHASE_V_SCALE = 0.44  # Size of the V formation of a chase, relative to that in the open
STRONGHOLD_CHASE_FORM_TIME = 2.0  # Time to change between the narrow formation of a dive and the wide V
STRONGHOLD_CHASE_U_LIMITS = (-14.0, 19.5)  # Keeps the wingmen off the towers beside the track and off the walls
TOWER_TURRET_HEIGHTS = (12.0, 18.5)  # Above the floor, on the face toward the approaching squadron
TOWER_TURRET_RANGE = (12.0, 58.0)  # Distances ahead between which a tower turret fires
TOWER_TURRET_INTERVAL = 3.2
STRONGHOLD_DESCENT_DELAY = 1.3  # Seconds of level flight after a fight, in which the boss falls apart in view
STRONGHOLD_DROP_TURNS = (5.83, 9.58)  # Angles flown from the end of a fight until the arrival in the next room
STRONGHOLD_BOSS_START_TIME = 1.2  # For a waiting boss to settle at its usual distance ahead of the player
# Each wave of gun columns rises at this share of the boss HP, or after this many seconds in the second room
GUN_COLUMN_WAVES = ((0.85, 10.0), (0.60, 28.0), (0.35, 46.0))
GUN_COLUMN_WAVE_SIZE = 3
GUN_COLUMN_OFFSETS = (-6.0, 5.5, -3.0, 7.0, 3.0, -7.0, 0.5)  # Repeating offsets from the flight path
GUN_COLUMN_FIRST_ARC = 62.0  # Well beyond the boss
GUN_COLUMN_SPACING_ARC = 26.0
GUN_COLUMN_MIN_GAP_ARC = 14.0  # Between neighboring columns
GUN_COLUMN_RETRACT_TIME = 1.8
GUN_COLUMN_GUN_HP = 3
GUN_COLUMN_GUN_SIDE = 1.35  # Sideways distance of both guns from the middle of the notch
# Third room: a deep shaft, whose wall carries upright rows of laser guns that never run out
SHAFT_HEIGHT = 288.0
SHAFT_LASER_ROWS = 6
SHAFT_LASER_SPACING = 10.0
SHAFT_LASER_HEIGHTS = (-60.0, 50.0)  # Range covered by each row, relative to the flight level
SHAFT_RAIL_DEPTH = 1.2  # How far the rails that carry the guns stand out from the wall
SHAFT_LASER_BEARING = (0.95, 2.0)  # Angle ahead on the circular track between which a row fires
SHAFT_LASER_INTERVAL = 3.4  # Between volleys
SHAFT_LASER_VOLLEY = 3
SHAFT_LASER_STAGGER = 0.28
SHAFT_LASER_SPREAD = 5.0  # Distance of the other impact points from the player
SHAFT_LASER_RADIUS = 1.3
SHAFT_LASER_BEAM_SCALE = 0.4  # Thickness of the beam, relative to that of the lunar tower
SHAFT_LASER_RESPAWN_TIME = 5.0
SHAFT_LASER_EMERGE_TIME = 1.0
FALLING_GUN_GRAVITY = 20.0
SENTRY_HP = 2
SENTRY_RANGE = (9.0, 44.0)
SENTRY_FIRE_INTERVAL = 2.4
SWEEP_CHARGE_TIME = 2.4  # Time to get behind a pillar before the boss sweeps the room
SWEEP_FIRE_TIME = 0.9
SWEEP_COVER_ARC = (9.0, 14.0)  # Distance to the sheltering pillar at which the boss starts charging
SWEEP_COOLDOWNS = (7.0, 6.5, 6.0)
# After the sweep, the squadron waits until the player has steered clear of the pillar ahead
SWEEP_PAUSE_TIMES = (0.7, 3.0)  # Shortest and longest wait
SWEEP_PAUSE_LOOK_AHEAD = 20.0
SWEEP_PAUSE_MARGIN = 0.5  # Free space wanted between the player and the pillar
SWEEP_BEAM_RANGE = 90.0
# Places in the shadow of a pillar where wingmen hide: distance behind its surface and distance from its middle
WINGMAN_HIDE_SLOTS = tuple((back, side) for back in (2.6, 5.8, 9.0, 12.2, 15.4) for side in (-1.6, 1.6))
WINGMAN_HIDE_REACH = 28.0  # Longest way to a hiding place
WINGMAN_HIDE_TIME = 1.5
WINGMAN_REJOIN_TIME = 1.8
WINGMAN_HIDE_SPEED = 28.0  # Limit on the way to a hiding place and back, on top of the flight speed
WINGMAN_HIDE_GAP = 2.8  # Free space around each hidden wingman and the player's lateral plane

# Camera framing
CAMERA_BACK_DIST = 26.5
CAMERA_ABOVE_OFFSET = 6.7
CAMERA_LOOK_AHEAD = 52.0
CAMERA_LOOK_DOWN_OFFSET = -2.1
SPACE_CAMERA_BACK_DIST = 20.0
SPACE_CAMERA_ABOVE_OFFSET = 2.8
SPACE_CAMERA_LOOK_DOWN_OFFSET = -1.0
MOON_CAMERA_CLEARANCE = 1.8  # The close view would otherwise dip into the crater rims
VIEW_SWITCH_TIME = 0.3  # Seconds between the far and the close view

AIM_AHEAD_DIST = 54.0
AIM_STICK_DEFLECT_X = 0.48
AIM_STICK_DEFLECT_Y = 0.42
AIM_MOVE_LEAD_X = 0.22
AIM_MOVE_LEAD_Y = 0.18
AIM_RETURN_TIME = 3.0
MANUAL_AIM_DEADBAND = 0.05


@dataclass(slots=True)
class PlayerState:
    """Mutable state of the player craft within the outward-facing ring formation."""

    s: float = START_S
    base_u: float = 0.0
    base_v: float = 0.0
    offset_u: float = 0.0  # In-plane shift from the 12 o'clock circle slot
    offset_v: float = 0.0
    dodge_s_offset: float = 0.0  # Subtle temporary longitudinal dodge assist near giant meteors
    u: float = 0.0
    v: float = 0.0
    world_pos: Vec3 = field(default_factory=lambda: Vec3(0.0, 196.0, 0.0))
    forward: Vec3 = field(default_factory=lambda: Vec3(0.0, -0.5, -0.866))
    right: Vec3 = field(default_factory=lambda: Vec3(1.0, 0.0, 0.0))
    up: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.866, -0.5))
    outward_dir: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.866, -0.5))
    aim_u: float = 0.0
    aim_v: float = 0.0
    aim_return_remaining: float = 0.0
    released_aim_u: float = 0.0
    released_aim_v: float = 0.0
    aim_dir: Vec3 = field(default_factory=lambda: Vec3(0.0, -0.5, -0.866))
    lock_right: Vec3 = field(default_factory=lambda: Vec3(1.0, 0.0, 0.0))
    lock_up: Vec3 = field(default_factory=lambda: Vec3(0.0, 1.0, 0.0))
    lock_forward: Vec3 = field(default_factory=lambda: Vec3(0.0, -0.5, -0.866))
    bank_angle: float = 0.0
    pitch_angle: float = 0.0
    jolt_amp: float = 0.0
    jolt_phase: float = 0.0
    jolt_sign: float = 1.0
    speed: float = BASE_SPEED
    hp: int = PLAYER_MAX_HP
    max_hp: int = PLAYER_MAX_HP
    invuln_timer: float = 0.0
    collision_timer: float = 0.0  # Protects against repeated collisions, but not against attacks
    fire_cooldown: float = 0.0
    missile_cooldown: float = 0.0
    missiles_ready: int = MISSILE_CAPACITY
    missile_reload: float = 0.0  # Progress in [0, 1) of the next missile
    score: int = 0
    kills: int = 0
    beacons_destroyed: int = 0
    turrets_destroyed: int = 0
    lap: int = 1
    in_choke_zone: bool = False
    section_name: str = "HIGH ORBIT"
    shadow_hit: RayHit | None = None
    obstacle_ahead_hit: RayHit | None = None


@dataclass(slots=True)
class Wingman:
    """Allied wingman in either the deep-space circle or planet V (chevron) formation."""

    slot_index: int
    angle_rad: float  # Used in space circle formation
    v_offset_s: float = 0.0  # Trailing distance behind player in planet V-formation (<= 0)
    v_offset_u: float = 0.0  # Lateral wing offset in planet V-formation
    v_offset_v: float = 0.0  # Vertical offset in planet V-formation
    base_u: float = 0.0
    base_v: float = 0.0
    offset_u: float = 0.0
    offset_v: float = 0.0
    u: float = 0.0
    v: float = 0.0
    bank_angle: float = 0.0
    position: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    outward_dir: Vec3 = field(default_factory=lambda: Vec3(1.0, 0.0, 0.0))
    fire_cooldown: float = 0.6
    move_offset: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))  # Left over from the previous formation
    move_age: float = BOSS_SURROUND_MOVE_TIME  # Time since the last change between V formation and boss surround
    hide_pillar_id: int = 0  # Pillar that shields it from the room sweep, or 0
    hide_slot: tuple[float, float] = (0.0, 0.0)
    hide_offset: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))  # From the formation to the hiding place
    hide_weight: float = 0.0  # 1 when fully hidden, 0 in formation
    is_hiding: bool = False  # Until it is back in formation
    cover_shift: float = 0.0  # Sideways shift around stronghold pillars while surrounding a boss
    surround_weight: float = 0.0  # 1 when facing the surrounded boss, 0 when facing along the flight path


@dataclass(slots=True)
class VoxelBurst:
    """A destroyed supply carrier falling apart into voxels on the spot."""

    kind: str  # What was destroyed, for the shape: an Enemy.kind, "beacon", "turret", "tank", or "pod"
    facing: Vec3
    position: Vec3
    age: float = 0.0

    @property
    def progress(self) -> float:
        return min(1.0, self.age / VOXEL_BURST_TIME)


@dataclass(slots=True)
class StationCylinder:
    """Finite rotating cylindrical alien warship hull placed along one of 3 screen lanes."""

    cylinder_id: int
    lane: StationLane
    s_start: float
    s_end: float
    center_u: float
    center_v: float
    radius: float
    spin_rate: float
    axis_origin: Vec3
    axis_dir: Vec3
    right: Vec3
    up: Vec3
    angle: float = 0.0
    wave_index: int = 1
    carries_boss: bool = False
    is_boss_escort: bool = False
    is_splittable: bool = False
    split_triggered: bool = False
    split_age: float = 0.0
    split_base_angle: float = 0.0
    split_seam_angle: float = 0.0
    split_seam_index: int = 0
    split_entry_du: float = 0.0
    split_entry_dv: float = 0.0
    has_main_guns: bool = False
    is_repair_ship: bool = False
    ship_type: ShipType = "ironclad"

    @property
    def length(self) -> float:
        return self.s_end - self.s_start


@dataclass(frozen=True, slots=True)
class RepairPillar:
    """Thin round pillar standing on the repair ship hull, fixed in the rotating hull frame."""

    s_local: float
    base_angle: float
    tip_radius: float
    has_worker: bool = False


@dataclass(slots=True)
class StationSplitPiece:
    """One of 4 longitudinal 90-degree hull slabs split axially from Wave 3 Drum 2."""

    piece_id: int
    cylinder_id: int
    slice_index: int
    s_start: float
    s_end: float
    center_u: float
    center_v: float
    angle: float
    vel_u: float = 0.0
    vel_v: float = 0.0
    roll_rate: float = 0.0
    inner_radius: float = STATION_SPLIT_INNER_RADIUS
    outer_radius: float = STATION_RADIUS
    half_arc: float = STATION_SPLIT_HALF_ARC
    axis_origin: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    axis_dir: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, -1.0))
    right: Vec3 = field(default_factory=lambda: Vec3(1.0, 0.0, 0.0))
    up: Vec3 = field(default_factory=lambda: Vec3(0.0, 1.0, 0.0))
    split_active: bool = False
    split_age: float = 0.0

    @property
    def length(self) -> float:
        return self.s_end - self.s_start


@dataclass(slots=True)
class StationHatch:
    """Curved launch hatch elongated along the cylinder arc and hinged along one end edge."""

    hatch_id: int
    cylinder_id: int
    s_center: float
    base_angle: float  # Circumferential angle of the axial hinge line at t=0
    hinge_side: int = 1  # +1: door extends clockwise from hinge; -1: door extends counter-clockwise
    rows: int = STATION_HATCH_ROWS
    arc_span: float = STATION_HATCH_ARC_SPAN
    axial_len: float = STATION_HATCH_AXIAL_LEN
    mount_radius: float = STATION_HATCH_MOUNT_RADIUS
    state: HatchState = "closed"
    open_angle: float = 0.0
    open_timer: float = 0.0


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


@dataclass(slots=True)
class StationTurret:
    """Surface-mounted turret (single-barrel or heavy 3-shot)."""

    turret_id: int
    cylinder_id: int
    s: float
    base_angle: float  # Circumferential angle at t=0 (pi/2 = top/+up, pi = left, 0 = right)
    position: Vec3
    normal: Vec3
    radius: float = 1.55
    hp: int = 2
    max_hp: int = 2
    alive: bool = True
    fire_timer: float = 1.5
    is_heavy: bool = False
    pillar_base: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    split_piece_id: int = 0
    is_cut_turret: bool = False
    cut_group: int = 0  # 1: longitudinal line, 2: transverse row, 3: diagonal line, 4: 4-corner square
    cut_rel_slice: int = 0  # Slice offset relative to cyl.split_seam_index (0..3)
    cut_side: int = 0  # -1 (-half_arc wall) or +1 (+half_arc wall)
    cut_radial: float = 0.0  # Distance from wedge central spine along the flat cut face (m)
    host_pillar_id: int = 0  # Stronghold gun column that carries it
    respawn_timer: float = 0.0  # Until a destroyed gun on the shaft wall is replaced
    emerge: float = 1.0  # Below 1 while a new gun on the shaft wall still comes out


@dataclass(slots=True)
class FallingGun:
    """Wreck of a laser gun dropping down the shaft."""

    position: Vec3
    normal: Vec3
    velocity: Vec3
    spin_rate: float
    spin: float = 0.0


@dataclass(slots=True)
class Beacon:
    """Destructible enemy space relay beacon (stationary landmark or boss-launched kinetic weapon)."""

    beacon_id: int
    s: float
    u: float
    v: float
    position: Vec3
    radius: float = 2.0
    hp: int = 2
    alive: bool = True
    spin: float = 0.0
    is_launched: bool = False
    velocity: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    ttl: float = 0.0


@dataclass(slots=True)
class CrossingMeteor:
    """Large asteroid chunk flying in from off-screen across the player's flight path."""

    meteor_id: int
    trigger_s: float  # Player s that activates this meteor's approach
    start_s: float  # Meteor s when activated (lead_s ahead of player)
    cross_s: float  # Rail s at which the meteor intercepts the player's corridor
    s: float
    u: float
    v: float
    start_u: float
    start_v: float
    vel_u: float
    vel_v: float
    vel_s: float
    radius: float
    scale: Vec3
    position: Vec3
    color: tuple[float, float, float, float]
    rot_x: float = 0.0
    rot_y: float = 0.0
    spin_x: float = 0.5
    spin_y: float = 0.7
    active: bool = False
    passed: bool = False
    has_crabs: bool = False
    has_chain: bool = False


@dataclass(frozen=True, slots=True)
class StrongholdLayer:
    """Configuration for one subterranean layer in Stage 6 (widest at top, narrower below)."""

    layer_index: int
    name: str
    floor_y: float
    orbit_y: float
    dome_radius: float  # Half the side length of a square room
    orbit_radius: float
    room_tint: tuple[float, float, float, float]
    boss_name: str
    boss_hp: int
    boss_radius: float
    pod_count: int
    pod_hp: int
    pod_orbit_radius: float
    sentry_count: int
    shape: RoomShape = "dome"
    flight_speed: float = STRONGHOLD_ORBIT_SPEED
    room_height: float = STRONGHOLD_WALL_HEIGHT + STRONGHOLD_VAULT_HEIGHT

    @property
    def is_chase(self) -> bool:
        """Return True when the squadron pursues the boss in V formation instead of surrounding it."""
        return self.shape != "shaft"

    @property
    def ceiling_y(self) -> float:
        return self.floor_y + self.room_height

    @property
    def boss_arc(self) -> float:
        """Flight distance that the boss keeps ahead of the player."""
        return self.orbit_radius * STRONGHOLD_BOSS_ARC_RATIO


@dataclass(slots=True)
class BossRock:
    """Tumbling boulder hurled by the Stage 2 Mining Robot (slow) or Mass Driver (high-speed)."""

    rock_id: int
    position: Vec3
    velocity: Vec3
    radius: float
    hp: int
    fast: bool
    alive: bool = True
    ttl: float = 8.0
    rot_x: float = 0.0
    rot_y: float = 0.0
    spin_x: float = 1.4
    spin_y: float = 1.8


@dataclass(slots=True)
class BossPod:
    """Orbiting sub-unit / turret pod, barrier generator, mining robot, or mass driver."""

    pod_id: int
    angle_offset: float
    orbit_radius: float
    position: Vec3
    radius: float = 1.65
    hp: int = 4
    max_hp: int = 4
    alive: bool = True
    fire_timer: float = 1.6
    local_dir: Vec3 | None = None
    pod_kind: PodKind = "pod"
    local_offset: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    barrier_group: int = -1
    vertex_index: int = -1
    barrier_xy: float = 0.0
    barrier_z: float = 0.0
    rise: float = 1.0  # Below 1 while a reserve mortar is still coming up; negative while it waits for its turn


@dataclass(slots=True)
class DomeBoss:
    """Multi-part boss (subterranean dome guardian, Stage 1 Beacon Carrier, or Stage 2 Mining Asteroid)."""

    boss_id: int
    layer_index: int
    name: str
    position: Vec3
    radius: float
    hp: int
    max_hp: int
    pods: list[BossPod]
    alive: bool = True
    spin: float = 0.0
    fire_timer: float = 1.3
    laser_timer: float = 4.2
    kind: BossKind = "dome"
    barrier_radius: float = 0.0
    barrier_broken: bool = False
    beacon_launch_timer: float = 1.4
    beacon_volley_count: int = 0
    waiting: bool = False  # Stronghold bosses cannot be hurt until the squadron has dived into their room
    approach_ahead: float = SPACE_BOSS_AHEAD
    approach_age: float = 0.0
    horn_pair_idx: int = 0
    horn_burst_left: int = 0
    horn_burst_timer: float = 0.0
    horn_burst_dirs: list[tuple[int, Vec3]] = field(default_factory=list)
    asteroid_pos: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    mass_driver_charge: float = 0.0
    surface_normal: Vec3 = field(default_factory=lambda: Vec3(0.0, 1.0, 0.0))
    surface_forward: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, -1.0))
    volley_count: int = 0
    reserve_pods: list[BossPod] = field(default_factory=list)  # Brought up once all pods are destroyed
    core_exposure: float = 0.0  # How far the armor of the mortar fortress has sunk away from its core, 0 to 1

    @property
    def has_active_barrier(self) -> bool:
        """Return True while a barrier-protected boss still has any live barrier generator."""
        if self.kind == "beacon_carrier":
            return any(pod.alive for pod in self.pods)
        if self.kind == "siege_mortar":
            return bool(self.reserve_pods) or any(pod.alive for pod in self.pods)
        if self.kind in ("asteroid_mining", "moon_tower"):
            return any(pod.alive and pod.pod_kind == "barrier_gen" for pod in self.pods)
        return False

    def is_pod_shielded(self, pod: BossPod) -> bool:
        """Return True when a boss sub-unit is still protected by an active barrier or armor panel."""
        if self.kind == "siege_mortar":
            return pod.rise < 1.0
        if self.kind == "asteroid_mining" and pod.pod_kind in ("mining_robot", "mass_driver"):
            return any(
                other.alive and other.pod_kind == "barrier_gen" and other.barrier_group == pod.barrier_group
                for other in self.pods
            )
        if self.kind == "moon_tower" and pod.pod_kind == "tower_pillar":
            if pod.barrier_group == 0:
                return any(
                    other.alive and other.pod_kind == "barrier_gen" and other.barrier_group == 0 for other in self.pods
                )
            return any(
                other.alive and other.pod_kind == "tower_panel" and other.barrier_group == pod.barrier_group
                for other in self.pods
            )
        return False

    def barrier_group_alive_count(self, group: int) -> int:
        """Return the number of live barrier generators in the given barrier_group."""
        return sum(1 for pod in self.pods if pod.alive and pod.pod_kind == "barrier_gen" and pod.barrier_group == group)

    @property
    def is_approaching(self) -> bool:
        """Return True while the boss is still gliding into combat station, or waiting for the squadron."""
        if self.waiting:
            return True
        if self.kind == "beacon_carrier":
            return self.approach_ahead > SPACE_BOSS_AHEAD + 12.0
        if self.kind == "asteroid_mining":
            return self.approach_age < ASTEROID_BOSS_APPROACH_TIME * 0.90
        if self.kind in ("moon_tower", "siege_mortar"):
            return self.approach_ahead > 0.0
        return False


@dataclass(slots=True)
class MoonTank:
    """Tiny rounded 4-legged patrol tank near a lunar plant firing harmless autocannon tracers."""

    tank_id: int
    plant_id: int
    anchor_x: float
    anchor_z: float
    orbit_radius: float
    orbit_angle: float
    orbit_speed: float
    position: Vec3
    normal: Vec3
    facing: Vec3
    radius: float = MOON_TANK_RADIUS
    hp: int = 1
    alive: bool = True
    fire_timer: float = 0.75
    burst_left: int = 0
    burst_timer: float = 0.0
    walk_phase: float = 0.0
    is_boss_escort: bool = False
    aim_player: bool = True


LAUNCHED_BEACON_TINT = (1.9, 0.75, 0.38)
WORN_TINT = (1.35, 0.70, 0.60)  # Of boss parts that are about to break
TOUGH_TURRET_TINT = (1.25, 0.78, 0.66)
WRECK_BLAST_TIME = 0.75  # Of the further explosions of large wrecks
WRECK_BLAST_COLOR = (1.0, 0.62, 0.25, 1.0)
BLAST_MIN_DURATION = 0.28  # Shorter bursts are hits
BLAST_MAX_RADIUS = 2.7
BLAST_PACE = 2.0 / 3.0  # Explosions take this share of the duration of their burst


@dataclass(slots=True)
class BurstEffect:
    """Short-lived ball of light of an explosion, or an expanding ring where a shot hits without destroying."""

    position: Vec3
    age: float = 0.0
    duration: float = 0.42
    color: tuple[float, float, float, float] = (1.0, 0.78, 0.30, 1.0)
    velocity: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    is_ring: bool = False  # Never a ball, however long it lasts
    mount: Vec3 | None = None  # Place on the giant asteroid that carries it along, instead of a velocity
    hull_mount: HullMount | None = None  # The same on a ship of the fleet

    @property
    def is_blast(self) -> bool:
        """Return True for an explosion. A ball at a mere hit would be hidden inside the target."""
        return not self.is_ring and self.duration >= BLAST_MIN_DURATION

    @property
    def blast_radius(self) -> float:
        """Return the final size of the explosion. Longer ones are larger."""
        return min(BLAST_MAX_RADIUS, 0.13 + 3.33 * self.duration)

    @property
    def lifetime(self) -> float:
        return self.duration * BLAST_PACE if self.is_blast else self.duration


@dataclass(slots=True)
class TowerLaserStrike:
    """Telegraphed intermittent laser cannon strike from the distant lunar tower."""

    strike_id: int
    ridge_id: int
    origin: Vec3
    target_pos: Vec3
    s: float
    u: float
    v: float
    radius: float = TOWER_STRIKE_RADIUS
    age: float = 0.0
    charge_duration: float = TOWER_STRIKE_CHARGE_TIME
    fire_duration: float = TOWER_STRIKE_FIRE_TIME
    hit_player: bool = False
    burst_spawned: bool = False
    source_pod_id: int = 0
    source_turret_id: int = 0  # Gun on the shaft wall that fires it, or 0
    beam_scale: float = 1.0

    @property
    def is_firing(self) -> bool:
        return self.charge_duration <= self.age < self.charge_duration + self.fire_duration

    @property
    def is_done(self) -> bool:
        return self.age >= self.charge_duration + self.fire_duration

    @property
    def charge_progress(self) -> float:
        return max(0.0, min(1.0, self.age / self.charge_duration))


@dataclass(slots=True)
class TowerBladeLaser:
    """Continuously firing sweeping laser blade from the distant lunar tower."""

    origin: Vec3
    target_pos: Vec3
    u: float = -24.0
    y: float = 21.5
    radius: float = TOWER_BLADE_RADIUS
    cycle_time: float = 0.0
    slash_index: int = 0
    prev_u: float = -24.0
    prev_y: float = 21.5
    start_u: float = -24.0
    start_y: float = 21.5
    end_u: float = 24.0
    end_y: float = 9.0
    is_slashing: bool = False
    is_rotary: bool = False
    sweep_angle: float = 0.0
    sweep_y: float = 15.0
    trail_uv: list[tuple[float, float]] = field(default_factory=list)


@dataclass(slots=True)
class FleetGunBeam:
    """Thick anti-ship beam of finite length racing away from a warship main gun."""

    origin: Vec3
    direction: Vec3
    age: float = 0.0

    @property
    def head(self) -> Vec3:
        return self.origin + self.direction * min(FLEET_GUN_BEAM_RANGE, self.age * FLEET_GUN_BEAM_SPEED)

    @property
    def tail(self) -> Vec3:
        return self.origin + self.direction * max(0.0, (self.age - FLEET_GUN_BEAM_DURATION) * FLEET_GUN_BEAM_SPEED)

    @property
    def is_done(self) -> bool:
        return (self.age - FLEET_GUN_BEAM_DURATION) * FLEET_GUN_BEAM_SPEED >= FLEET_GUN_BEAM_RANGE


@dataclass(slots=True)
class LaserBeam:
    """Instant-hit forward laser beam visual effect."""

    start: Vec3
    end: Vec3
    hit_target: bool = False
    age: float = 0.0
    duration: float = LASER_DURATION


@dataclass(frozen=True, slots=True)
class LockedTarget:
    """Enemy, beacon, or station turret currently locked inside the tilted cylinder."""

    target_kind: TargetKind
    target_id: int
    position: Vec3
    distance: float
    hp: int = 1
    held: float = 0.0

    @property
    def key(self) -> tuple[TargetKind, int]:
        return self.target_kind, self.target_id

    @property
    def missile_limit(self) -> int:
        return math.ceil(self.hp / MISSILE_DAMAGE)


@dataclass(slots=True)
class Missile:
    """Homing missile fired toward a locked target."""

    position: Vec3
    prev_position: Vec3
    velocity: Vec3
    target_kind: TargetKind
    target_id: int
    ttl: float = 5.5
    radius: float = 0.55
    age: float = 0.0
    min_target_dist: float = float("inf")


@dataclass(slots=True)
class Enemy:
    """Low-poly enemy unit with archetype-specific entry, movement, and attack behaviors."""

    enemy_id: int
    kind: str  # "flank", "swoop", "choke", "spiral", "charger", "chain", "bomber", "howitzer", "sentry", ...
    trigger_s: float
    base_s: float
    s: float
    u: float
    v: float
    spawn_u: float
    spawn_v: float
    target_u: float
    target_v: float
    close_speed: float
    position: Vec3
    facing: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 1.0))
    radius: float = 1.5
    hp: int = 2
    max_hp: int = 2
    alive: bool = True
    active: bool = False
    entry_t: float = 0.0
    age: float = 0.0
    fire_timer: float = 0.9
    phase: float = 0.0
    formation_id: int = 0
    spiral_radius_u: float = 0.0
    spiral_radius_v: float = 0.0
    spiral_speed: float = 0.0
    hold_dist: float = 0.0
    hold_timer: float = 0.0
    hold_duration: float = CHARGER_HOLD_DURATION
    charger_state: ChargerState = "rush"
    spin_angle: float = 0.0
    chain_pattern: str = ""
    chain_delay: float = 0.0
    chain_duration: float = 0.0
    chain_started: bool = False
    chain_index: int = 0
    host_meteor_id: int = 0
    host_face_index: int = 0
    host_cylinder_id: int = 0
    host_base_angle: float = 0.0
    host_hatch_id: int = 0
    hatch_slot: int = 0
    hatch_launched: bool = False
    hatch_launch_age: float = 0.0
    crab_state: CrabState = "perched"
    surface_normal: Vec3 = field(default_factory=lambda: Vec3(0.0, 1.0, 0.0))
    crab_velocity: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    crab_leap_age: float = 0.0
    crab_visible_time: float = 0.0
    host_pillar_id: int = 0
    last_position: Vec3 | None = None  # In the previous step, while active
    velocity: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))  # Measured, for its wreck


ENEMY_FORMATIONS: dict[str, tuple[tuple[float, float, float], ...]] = {
    # Tight (ds, du, dv) offsets sized to fit inside the tilted lock-on cylinder for multi-lock salvos
    "tri_wing": (
        (0.0, 0.0, 1.1),
        (3.0, -2.5, -0.9),
        (3.0, 2.5, -0.9),
    ),
    "v_wedge": (
        (0.0, 0.0, -0.6),
        (2.8, -2.0, 0.3),
        (2.8, 2.0, 0.3),
        (5.6, -3.8, 1.2),
        (5.6, 3.8, 1.2),
    ),
    "diamond": (
        (0.0, 0.0, 1.7),
        (2.8, -2.9, 0.0),
        (2.8, 2.9, 0.0),
        (5.6, 0.0, -1.7),
    ),
    "echelon_right": (
        (0.0, -3.3, -1.6),
        (2.4, -1.1, -0.53),
        (4.8, 1.1, 0.53),
        (7.2, 3.3, 1.6),
    ),
    "echelon_left": (
        (0.0, -3.3, 1.6),
        (2.4, -1.1, 0.53),
        (4.8, 1.1, -0.53),
        (7.2, 3.3, -1.6),
    ),
    "line_abreast": (
        (0.0, -3.75, 0.0),
        (0.0, -1.25, 0.0),
        (0.0, 1.25, 0.0),
        (0.0, 3.75, 0.0),
    ),
    "wall_box": (
        (0.0, -3.2, 1.4),
        (0.0, 0.0, 1.4),
        (0.0, 3.2, 1.4),
        (3.0, -3.2, -1.4),
        (3.0, 0.0, -1.4),
        (3.0, 3.2, -1.4),
    ),
}


def _point_to_segment_distance(point: Vec3, seg_a: Vec3, seg_b: Vec3) -> float:
    """Return shortest Euclidean distance from point to segment [seg_a, seg_b]."""
    ab = seg_b - seg_a
    ab_len_sq = ab.dot(ab)
    if ab_len_sq <= 1e-8:  # noqa: PLR2004
        return (point - seg_a).length()
    t = max(0.0, min(1.0, (point - seg_a).dot(ab) / ab_len_sq))
    closest = seg_a + ab * t
    return (point - closest).length()


@dataclass(frozen=True, slots=True)
class StrikeBeamGeometry:
    """Resolved 3D geometry of a lunar tower laser beam clipped against crater walls and ground."""

    plane_hit: Vec3 | None
    beam_end: Vec3
    terrain_hit: RayHit | None = None
    reaches_player_plane: bool = True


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


def compute_strike_beam_geometry(
    origin: Vec3,
    target_pos: Vec3,
    plane_origin: Vec3,
    plane_normal: Vec3,
    *,
    near_extension: float = TOWER_BEAM_NEAR_EXTENSION,
) -> tuple[Vec3, Vec3] | None:
    """Return (plane_hit, beam_end) where a tower laser crosses the player's perpendicular plane."""
    geom = compute_moon_beam_geometry(
        origin,
        target_pos,
        plane_origin,
        plane_normal,
        near_extension=near_extension,
        clip_terrain=False,
    )
    if geom is None or geom.plane_hit is None:
        return None
    return (geom.plane_hit, geom.beam_end)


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


@dataclass(slots=True)
class Projectile:
    """Laser bolt fired by the player, a wingman, or an enemy."""

    position: Vec3
    velocity: Vec3
    friendly: bool
    ttl: float
    radius: float = 0.40
    from_wingman: bool = False
    damage: int = ATTACK_DAMAGE  # HP taken from the player; 0 only jolts the ship
    is_ballistic: bool = False  # Bent by the planet's gravity
    impact_point: Vec3 | None = None  # Where a ballistic shell was aimed, for the warning ring
    source: str = "shot"


@dataclass(slots=True)
class RoomSweep:
    """Stronghold boss attack that sweeps the whole room; only a pillar in between protects the player."""

    age: float = 0.0
    hit_player: bool = False
    beams: list[tuple[Vec3, Vec3]] = field(default_factory=list)
    wingmen_sent: bool = False  # Whether the wingmen have been told where to hide

    @property
    def is_firing(self) -> bool:
        return self.age >= SWEEP_CHARGE_TIME

    @property
    def is_done(self) -> bool:
        return self.age >= SWEEP_CHARGE_TIME + SWEEP_FIRE_TIME

    @property
    def charge_progress(self) -> float:
        return min(1.0, self.age / SWEEP_CHARGE_TIME)


@dataclass(frozen=True, slots=True)
class CameraView:
    """Place of the camera behind the player, and the shares of the player's movement that it follows."""

    back: float
    above: float
    follow_u: float
    follow_v: float
    look_u: float
    look_v: float

    def blend(self, other: CameraView, t: float) -> CameraView:
        """Return the view at t (0 to 1) of the way to another one."""
        return CameraView(
            self.back + (other.back - self.back) * t,
            self.above + (other.above - self.above) * t,
            self.follow_u + (other.follow_u - self.follow_u) * t,
            self.follow_v + (other.follow_v - self.follow_v) * t,
            self.look_u + (other.look_u - self.look_u) * t,
            self.look_v + (other.look_v - self.look_v) * t,
        )


# The far view shows more of the surroundings; the close one widens the lock-on cone, whose tip is the camera
FAR_VIEW = CameraView(CAMERA_BACK_DIST, CAMERA_ABOVE_OFFSET, 0.42, 0.36, 0.22, 0.18)
CLOSE_VIEW = CameraView(16.0, 4.0, 0.65, 0.65, 0.36, 0.33)
OPEN_FAR_VIEW = CameraView(SPACE_CAMERA_BACK_DIST, SPACE_CAMERA_ABOVE_OFFSET, 0.45, 0.40, 0.25, 0.22)
OPEN_CLOSE_VIEW = CameraView(13.0, 2.0, 0.65, 0.75, 0.36, 0.45)
# The camera looks at the tower. look_u and look_v shift that point; the camera also rises by a height of its own
MOON_BOSS_FAR_VIEW = CameraView(CAMERA_BACK_DIST, CAMERA_ABOVE_OFFSET + 5.4, 0.42, 0.36, 0.16, 0.14)
MOON_BOSS_CLOSE_VIEW = CameraView(16.0, 6.0, 0.65, 0.75, 0.25, 0.25)


@dataclass(slots=True)
class CameraState:
    """Smoothed behind-and-above camera state."""

    position: Vec3
    target: Vec3
    up: Vec3
    smooth_u: float = 0.0
    smooth_v: float = 0.0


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


def _build_space_wingmen() -> list[Wingman]:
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


def _build_v_wingmen() -> list[Wingman]:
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


def _build_asteroid_meteors(rail: RailPath) -> list[CrossingMeteor]:
    """Build opening small foreshadowing asteroids followed by medium-to-colossal crossing meteors.

    The stage opens with small asteroids drifting slowly across the screen while no enemies are
    present, telegraphing the approaching asteroid belt. Once combat begins after the solo spiral
    carrier exits, larger and colossal meteors sweep across the corridor at 1/3 relative speed.
    """
    total = rail.total_length
    meteors: list[CrossingMeteor] = []

    # Opening foreshadowing pebbles: 2 small, well-spaced rocks drifting gently across the forward view
    # (trigger_offset_s, lead_s, start_u, start_v, vel_u, vel_v, vel_s, radius, color)
    intro_specs: tuple[
        tuple[float, float, float, float, float, float, float, float, tuple[float, float, float, float]], ...
    ] = (
        (2.0, 38.0, -48.0, -3.0, 11.5, -1.2, 19.5, 1.65, (0.62, 0.53, 0.44, 1.0)),
        (82.0, 42.0, 56.0, 5.0, -11.0, -1.6, 19.5, 1.45, (0.64, 0.55, 0.47, 1.0)),
    )
    for idx, (trig_off, lead_s, su, sv, vu, vv, vs, radius, color) in enumerate(intro_specs, start=1):
        trigger_s = START_S + trig_off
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
        trigger_s = max(START_S, cross_s - BASE_SPEED * travel_time)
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
                rot_x=offset_idx * 0.7,
                rot_y=offset_idx * 1.1,
                spin_x=0.22 + (offset_idx % 3) * 0.14,
                spin_y=0.30 + (offset_idx % 4) * 0.12,
                has_crabs=has_crabs,
                has_chain=has_chain,
            )
        )
    return meteors


def _build_asteroid_enemies(rail: RailPath, meteors: list[CrossingMeteor]) -> list[Enemy]:
    """Build Stage 2 enemies: quiet intro, solo spiral, crab-free asteroid waves, quiet pause, then crab wave."""
    total = rail.total_length
    ring_axis_v = -SPACE_RING_RADIUS
    formation_v_bias = ring_axis_v * 0.55
    enemies: list[Enemy] = []

    # Solo spiral carrier appearing once after the opening small-asteroid foreshadowing stretch (~5.8s in)
    spiral_trig_s = START_S + 140.0
    spiral_ahead = 86.0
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
    return enemies


def _build_station_cylinders(rail: RailPath) -> list[StationCylinder]:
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
        # Wave 3: upper-right -> upper-left -> bottom and upper-left exactly side by side (fastest rotation)
        (
            ("upper_right", -STATION_SPIN_RATE * 1.30),
            ("upper_left", STATION_SPIN_RATE * 1.30),
            ("bottom", -STATION_SPIN_RATE * 1.30),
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


def _build_fleet_formation(rail: RailPath, cylinders: list[StationCylinder]) -> list[StationCylinder]:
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


def _build_station_split_pieces(cylinders: list[StationCylinder]) -> list[StationSplitPiece]:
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


def _station_hull_radius_at(s_local: float, hull_angle: float, length: float = STATION_SEGMENT_LENGTH) -> float:
    """Return the armor surface radius at axial offset s_local and hull-local (unrotated) angle."""
    return warship_hull_radius(s_local, hull_angle, STATION_RADIUS, length)


def _fleet_hold_time(cyl: StationCylinder) -> float:
    """Return the expected stage time at which the squadron settles alongside a finale ship."""
    return (cyl.s_start + FLEET_BOSS_HOLD_OFFSET - START_S) / BASE_SPEED + 2.0


def _fleet_boss_base_angle(host: StationCylinder) -> float:
    """Return the hull angle of the boss, which starts hidden and rolls into view soon after the hold begins."""
    face_angle = math.atan2(-host.center_v, -host.center_u)
    return face_angle - host.spin_rate * (_fleet_hold_time(host) + FLEET_BOSS_FIRST_FACING_DELAY)


def _fleet_escort_rows(cyl: StationCylinder) -> list[tuple[float, float]]:
    """Return (axial offset, hull angle) of the center of each mini-fighter row on the boss escort ship."""
    face_angle = math.atan2(-cyl.center_v, -cyl.center_u)
    quarter_turn = 0.5 * math.pi / abs(cyl.spin_rate)
    first_facing = _fleet_hold_time(cyl) + 2.0
    return [
        (s_off, face_angle - cyl.spin_rate * (first_facing + turns * quarter_turn))
        for s_off, turns in FLEET_ESCORT_DRONE_ROWS
    ]


def _build_fleet_boss(cylinders: list[StationCylinder]) -> DomeBoss | None:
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


def _build_station_hatches(cylinders: list[StationCylinder]) -> list[StationHatch]:
    """Build arc-elongated, end-hinged launch hatches on Wave 2 Cylinder 2 (bottom)."""
    wave2_cyls = [c for c in cylinders if c.wave_index == 2]  # noqa: PLR2004
    if len(wave2_cyls) < 2:  # noqa: PLR2004
        return []
    cyl = wave2_cyls[1]
    player_face = math.atan2(-cyl.center_v, -cyl.center_u)
    # 4 well-spaced hatches, all hinged on the left end (+1). The spin carries open doors to the left, away from the
    # ship flying abreast on the right; varied angles scatter them so they do not overlap on screen.
    # Hatch #1 opens with 1 row (5 craft), then Hatches #2-#4 escalate to 2 rows (2x5 = 10 craft)
    # (s_offset, center_arrival_angle, hinge_side, rows)
    hatch_specs: tuple[tuple[float, float, int, int], ...] = (
        (24.0, player_face + 0.06, 1, 1),
        (58.0, player_face - 0.10, 1, 2),
        (92.0, player_face + 0.12, 1, 2),
        (126.0, player_face - 0.06, 1, 2),
    )
    hatches: list[StationHatch] = []
    open_ref_ahead = 74.0
    for hid, (s_off, center_arrival_ang, hinge_side, rows) in enumerate(hatch_specs, start=1):
        s_center = cyl.s_start + s_off
        est_t = max(0.0, (s_center - open_ref_ahead - START_S) / BASE_SPEED)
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


def _angle_diff_abs(a: float, b: float) -> float:
    """Return shortest unsigned angular distance in [0, pi]."""
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def _build_station_turrets(
    cylinders: list[StationCylinder],
    hatches: list[StationHatch] | None = None,
    split_pieces: list[StationSplitPiece] | None = None,
) -> list[StationTurret]:
    """Place helical hull turrets plus Wave 2 Drum 3 heavy triple-shot turrets."""
    turrets: list[StationTurret] = []
    next_id = 1
    hatches_by_cyl: dict[int, list[StationHatch]] = {}
    for hatch in hatches or ():
        hatches_by_cyl.setdefault(hatch.cylinder_id, []).append(hatch)
    pieces_by_cyl: dict[int, list[StationSplitPiece]] = {}
    for piece in split_pieces or ():
        pieces_by_cyl.setdefault(piece.cylinder_id, []).append(piece)

    # Wave 2 Cylinder 3 (upper-right): 2 exposed heavy 3-shot turrets
    heavy_footprints_by_cyl: dict[int, list[tuple[float, float]]] = {}
    wave2_cyls = [c for c in cylinders if c.wave_index == 2]  # noqa: PLR2004
    if len(wave2_cyls) >= 3:  # noqa: PLR2004
        cyl6 = wave2_cyls[2]
        player_face = math.atan2(-cyl6.center_v, -cyl6.center_u)
        heavy_specs: tuple[tuple[float, float], ...] = (
            (30.0, player_face - 0.08),
            (140.0, player_face + 0.08),
        )
        ref_ahead = 66.0
        for h_idx, (s_off, arrival_ang) in enumerate(heavy_specs, start=1):
            s_turret = cyl6.s_start + s_off
            est_t = max(0.0, (s_turret - ref_ahead - START_S) / BASE_SPEED)
            base_ang = arrival_ang - cyl6.spin_rate * est_t
            heavy_footprints_by_cyl.setdefault(cyl6.cylinder_id, []).append((s_turret, base_ang))

            # Heavy triple-barrel turret bolted onto the hull
            t_hull_r = _station_hull_radius_at(s_off, base_ang, cyl6.length)
            t_axis = cyl6.axis_origin + cyl6.axis_dir * s_off
            t_norm = (cyl6.right * math.cos(base_ang) + cyl6.up * math.sin(base_ang)).normalize()
            t_pos = t_axis + t_norm * (t_hull_r + STATION_TURRET_HEIGHT)
            turrets.append(
                StationTurret(
                    turret_id=next_id,
                    cylinder_id=cyl6.cylinder_id,
                    s=s_turret,
                    base_angle=base_ang,
                    position=t_pos,
                    normal=t_norm,
                    radius=1.95,
                    hp=STATION_HEAVY_TURRET_HP,
                    max_hp=STATION_HEAVY_TURRET_HP,
                    fire_timer=1.35 + (h_idx % 2) * 0.45,
                    is_heavy=True,
                    pillar_base=t_axis + t_norm * t_hull_r,
                )
            )
            next_id += 1

    # Wave 3 Drum 2 (splittable): 4 geometric groups of compact small turrets mounted on 4 distinct cut faces
    # (group_id, rel_slice, cut_side, hp, base_fire_delay, points: tuple of (s_offset, cut_radial))
    cut_group_specs: tuple[
        tuple[int, int, int, int, float, tuple[tuple[float, float], ...]],
        ...,
    ] = (
        # Group 1 (easiest): 5-turret straight longitudinal column along flight direction s on upper-right wall
        (
            1,
            0,
            -1,
            1,
            1.65,
            ((22.0, 7.0), (28.0, 7.0), (34.0, 7.0), (40.0, 7.0), (46.0, 7.0)),
        ),
        # Group 2: 4-turret transverse row across the opposite lower-left cut wall at shared depth s
        (
            2,
            3,
            1,
            1,
            1.55,
            ((64.0, 2.4), (64.0, 5.4), (64.0, 8.4), (64.0, 11.4)),
        ),
        # Group 3: 4-turret diagonal line stepping uniformly in both s and radial depth on a 3rd cut face
        (
            3,
            1,
            -1,
            1,
            1.45,
            ((82.0, 2.0), (88.5, 4.6), (95.0, 7.2), (101.5, 9.8)),
        ),
        # Group 4 (hardest): 4 tougher turrets at the 4 vertices of a square on a 4th cut face
        (
            4,
            2,
            1,
            2,
            1.20,
            ((116.0, 2.2), (116.0, 9.2), (132.0, 2.2), (132.0, 9.2)),
        ),
    )
    for cyl in cylinders:
        if not cyl.is_splittable:
            continue
        for group_id, rel_slice, cut_side, hp, base_fire, pts in cut_group_specs:
            for p_idx, (s_off, cut_r) in enumerate(pts):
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
                        hp=hp,
                        max_hp=hp,
                        fire_timer=base_fire + p_idx * 0.28,
                        pillar_base=axis_pt,
                        is_cut_turret=True,
                        cut_group=group_id,
                        cut_rel_slice=rel_slice,
                        cut_side=cut_side,
                        cut_radial=cut_r,
                    )
                )
                next_id += 1

    for cyl in cylinders:
        if cyl.is_repair_ship:
            continue
        batteries_per_cylinder = 4 + cyl.wave_index  # Escalate 5 -> 6 -> 7 batteries across Waves 1-3
        cyl_hatches = hatches_by_cyl.get(cyl.cylinder_id, ())
        cyl_heavies = heavy_footprints_by_cyl.get(cyl.cylinder_id, ())
        # Direction from cylinder axis toward the player's flight corridor (0, 0)
        face_angle = math.atan2(-cyl.center_v, -cyl.center_u)
        spin_sign = 1.0 if cyl.spin_rate >= 0.0 else -1.0
        s_lo = cyl.s_start + 12.0
        s_hi = cyl.s_end - 18.0
        # Hull spots taken by the finale boss or its escort's mini-fighters: (s, angle, axial and angular half-size)
        reserved: list[tuple[float, float, float, float]] = []
        if cyl.carries_boss:
            reserved.append((cyl.s_start + FLEET_BOSS_OFFSET, _fleet_boss_base_angle(cyl), *FLEET_BOSS_FOOTPRINT))
        if cyl.is_boss_escort:
            reserved.extend(
                (cyl.s_start + s_off, ang, *FLEET_ESCORT_ROW_FOOTPRINT) for s_off, ang in _fleet_escort_rows(cyl)
            )

        for b_idx in range(batteries_per_cylinder):
            frac = b_idx / max(1, batteries_per_cylinder - 1)
            base_s = s_lo + frac * (s_hi - s_lo)
            est_t = max(0.0, (base_s - 50.0 - START_S) / BASE_SPEED)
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
                    and _angle_diff_abs(angle, h.base_angle - h.hinge_side * (h.arc_span * 0.5)) <= h.arc_span * 0.65
                    for h in cyl_hatches
                ):
                    continue
                if any(abs(s - rs) <= ds_r and _angle_diff_abs(angle, ra) <= da_r for rs, ra, ds_r, da_r in reserved):
                    continue
                if any(abs(s - hs) <= 11.5 and _angle_diff_abs(angle, ha) <= 0.45 for hs, ha in cyl_heavies):  # noqa: PLR2004
                    continue
                axis_pt = cyl.axis_origin + cyl.axis_dir * (s - cyl.s_start)
                normal = (cyl.right * math.cos(angle) + cyl.up * math.sin(angle)).normalize()
                hull_r = _station_hull_radius_at(s - cyl.s_start, angle, cyl.length)
                pos = axis_pt + normal * (hull_r + STATION_TURRET_HEIGHT)
                split_piece_id = 0
                cyl_pieces = pieces_by_cyl.get(cyl.cylinder_id)
                if cyl_pieces:
                    wrapped = (angle - STATION_SPLIT_PHASE) % (2.0 * math.pi)
                    sector_idx = int((wrapped / (2.0 * math.pi)) * len(cyl_pieces)) % len(cyl_pieces)
                    split_piece_id = cyl_pieces[sector_idx].piece_id
                turrets.append(
                    StationTurret(
                        turret_id=next_id,
                        cylinder_id=cyl.cylinder_id,
                        s=s,
                        base_angle=angle,
                        position=pos,
                        normal=normal,
                        fire_timer=1.2 + m_idx * 0.55 + (b_idx % 3) * 0.25,
                        split_piece_id=split_piece_id,
                    )
                )
                next_id += 1

    return turrets


def _build_planet_turrets(obstacles: list[Obstacle]) -> list[StationTurret]:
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


def _build_tower_turrets(towers: list[CoverPillar], layer: StrongholdLayer) -> list[StationTurret]:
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
                )
            )
    return turrets


def _build_shaft_lasers(layer: StrongholdLayer) -> list[StationTurret]:
    """Line the wall of the shaft with upright rows of laser guns that point inward."""
    guns: list[StationTurret] = []
    low, high = SHAFT_LASER_HEIGHTS
    levels = int((high - low) / SHAFT_LASER_SPACING) + 1
    mount_r = layer.dome_radius - SHAFT_RAIL_DEPTH - STATION_TURRET_HEIGHT
    for row in range(SHAFT_LASER_ROWS):
        angle = math.tau * row / SHAFT_LASER_ROWS
        inward = Vec3(-math.cos(angle), 0.0, -math.sin(angle))
        for level in range(levels):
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


def _build_station_enemies(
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
        # Wave 1: Gap 1A, Gap 1B (nothing beside the unarmed repair ship, Cyl 2), and Cyl 3 left/lower-left escorts alongside crabs
        (0, 35.0, "tri_wing", "flank", 3.1, -0.15, 0.20, -0.10, 7.5),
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
            hull_r = _station_hull_radius_at(host_s - cyl3.s_start, base_ang, cyl3.length)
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
                - cyl4.spin_rate * max(0.0, (cyl4.s_start + s_off - takeoff_ref_ahead - START_S) / BASE_SPEED),
            )
            for s_off, face_off in ((22.0, -0.08), (56.0, 0.10), (90.0, -0.06), (124.0, 0.08))
        ]
        perched_ships.append((cyl4, rows4, 15.0))
    perched_ships.extend(
        (c, _fleet_escort_rows(c), FLEET_ESCORT_DRONE_CLOSE_SPEED) for c in cylinders if c.is_boss_escort
    )
    row_arc_span = math.radians(30.0)
    for perch_cyl, perched_rows, close_speed in perched_ships:
        for r_idx, (s_off, row_angle) in enumerate(perched_rows):
            host_s = perch_cyl.s_start + s_off
            axis_pt = perch_cyl.axis_origin + perch_cyl.axis_dir * s_off
            for slot_idx in range(STATION_HATCH_COLS):
                slot_frac = (slot_idx / max(1, STATION_HATCH_COLS - 1)) * 2.0 - 1.0
                base_ang = row_angle + slot_frac * (row_arc_span * 0.5)
                hull_r = _station_hull_radius_at(s_off, base_ang, perch_cyl.length) + 0.08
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
                        hatch_slot=slot_idx,
                        hatch_launched=False,
                        surface_normal=normal,
                    )
                )

    # Wave 2 Cylinder 2 (bottom): compact mini-fighters stowed in 1x5 (hatch #1) and 2x5 (hatches #2-#4) rows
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
            trigger_s = cyl7.s_start + trig_off
            for m_idx, (ahead, su, sv, hu, hv, h_dist) in enumerate(members):
                base_s = min(total - 14.0, trigger_s + ahead)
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
    return enemies


def _build_stronghold_layers() -> tuple[StrongholdLayer, ...]:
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
            sentry_count=4,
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
            dome_radius=70.0,
            orbit_radius=50.0,
            room_tint=(0.72, 0.30, 0.33, 1.0),
            boss_name="OVERMIND CORE",
            boss_hp=120,
            boss_radius=3.6,
            pod_count=5,
            pod_hp=10,
            pod_orbit_radius=5.8,
            sentry_count=0,
            shape="shaft",
            room_height=SHAFT_HEIGHT,
        ),
    )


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


def _build_dome_boss(layer: StrongholdLayer, anchor_pos: Vec3, right: Vec3, up: Vec3) -> DomeBoss:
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


def _build_moon_tanks(
    rail: RailPath,
    plants: list[MoonPlant],
    ridges: list[CraterRidge],
) -> list[MoonTank]:
    """Place tiny 4-legged patrol tanks near valley plants plus one lone scout in the inter-wave mare."""
    tanks: list[MoonTank] = []
    tank_id = 1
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
                tank_id=tank_id,
                plant_id=plant.plant_id,
                anchor_x=plant.position.x,
                anchor_z=plant.position.z,
                orbit_radius=orbit_r,
                orbit_angle=angle0,
                orbit_speed=orbit_speed,
                position=Vec3(wx, wy, wz),
                normal=wn,
                facing=Vec3(tx, 0.0, tz).normalize(),
                fire_timer=0.45 + (tank_id % 5) * 0.22,
                walk_phase=tank_id * 1.1,
            )
        )
        tank_id += 1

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
                    tank_id=tank_id,
                    plant_id=0,
                    anchor_x=anchor_x,
                    anchor_z=anchor_z,
                    orbit_radius=orbit_r,
                    orbit_angle=angle0,
                    orbit_speed=orbit_speed,
                    position=Vec3(wx, wy, wz),
                    normal=wn,
                    facing=Vec3(-math.sin(angle0), 0.0, math.cos(angle0)).normalize(),
                    fire_timer=0.45,
                    walk_phase=0.8,
                )
            )
            tank_id += 1
            break
    return tanks


def _build_moon_enemies(rail: RailPath) -> list[Enemy]:
    """Build high-altitude enemy formations starting mid-Wave 1, pausing in the quiet mare, and resuming in Wave 2."""
    total = max(1.0, rail.total_length)
    formation_specs: list[tuple[str, str, float, float, float, float, float, float, float]] = [
        # Wave 1: aerial enemies begin partway through (after the opening valley & Ridge 1)
        ("tri_wing", "flank", 225.0 / total, 90.0, -2.5, 3.0, 0.30, 1.40, 7.5),
        ("echelon_right", "flank", 395.0 / total, 92.0, 2.5, 3.1, -0.28, 1.45, 8.0),
        # Quiet inter-wave mare pause (s = 485..755): no aerial formations
        # Wave 2: tower active + aerial overlook formations across all Wave 2 basins
        ("tri_wing", "flank", 860.0 / total, 90.0, -2.5, 3.0, 0.30, 1.40, 7.5),
        ("echelon_right", "flank", 1045.0 / total, 92.0, 2.5, 3.1, -0.28, 1.45, 8.0),
        ("tri_wing", "swoop", 1235.0 / total, 94.0, 0.15, 3.4, -0.15, 1.38, 8.0),
        ("echelon_left", "flank", 1425.0 / total, 92.0, -2.4, 2.9, 0.26, 1.48, 8.5),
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


def _build_space_beacon_carrier(anchor_pos: Vec3, frame: RailFrame) -> DomeBoss:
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


def _build_moon_tower_boss(tower_base: Vec3, ridges: Sequence[CraterRidge] = ()) -> DomeBoss:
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
        laser_timer=2.4,
        approach_ahead=1.0,
    )


def _build_asteroid_mining_boss(frame: RailFrame) -> DomeBoss:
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


def _build_space_beacons(rail: RailPath) -> list[Beacon]:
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


def _build_space_enemies(rail: RailPath) -> list[Enemy]:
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
        trigger_s = trig_frac * total
        for m_idx, (ahead, su, sv, hu, hv, h_dist) in enumerate(members):
            base_s = min(total - 14.0, trigger_s + ahead)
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


def _build_planet_enemies(rail: RailPath, planet: PlanetSurface) -> list[Enemy]:
    """Build the provisional Stage 5 roster: fighters and bombers first, then howitzer batteries on the ground."""
    enemies: list[Enemy] = []

    # (pattern, kind, trig_frac, ahead, su_m, sv_m, tu_r, tv_r, close_spd); none during the atmospheric entry
    formation_specs: list[tuple[str, str, float, float, float, float, float, float, float]] = [
        # Air defense zone
        ("v_wedge", "flank", 0.315, 70.0, -3.2, 0.40, -0.18, 0.10, 8.0),
        ("diamond", "swoop", 0.360, 68.0, -0.30, 2.9, 0.16, 0.10, 8.0),
        ("echelon_right", "flank", 0.430, 68.0, 3.2, 0.20, 0.18, 0.10, 8.5),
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
        (0.395, (0.0,)),
        (0.465, (-7.0, 7.0)),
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


def _build_siege_mortar_boss(planet: PlanetSurface) -> DomeBoss:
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


SupplyCarrier: TypeAlias = Enemy | Beacon | StationTurret | MoonTank | BossPod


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
        start_frame = self.rail.sample(self._start_s)
        is_open_space = stage in ("space", "asteroid", "fleet")
        self.ring_radius = SPACE_RING_RADIUS if is_open_space else 0.0
        start_player_v = -2.4 if stage == "moon" else 0.0
        self.ring_center_u = 0.0
        self.ring_center_v = start_player_v - self.ring_radius

        # Disjoint rotating cylindrical alien warships (bottom, upper-left, upper-right)
        self.station_cylinders: list[StationCylinder] = _build_station_cylinders(self.rail) if stage == "fleet" else []
        self.fleet_formation: list[StationCylinder] = (
            _build_fleet_formation(self.rail, self.station_cylinders) if stage == "fleet" else []
        )
        self.repair_pillars: list[RepairPillar] = [
            pillar for cyl in self.station_cylinders if cyl.is_repair_ship for pillar in build_repair_pillars(cyl)
        ]
        self._station_cyl_by_id: dict[int, StationCylinder] = {c.cylinder_id: c for c in self.station_cylinders}
        self.station_split_pieces: list[StationSplitPiece] = (
            _build_station_split_pieces(self.station_cylinders) if stage == "fleet" else []
        )
        self._station_split_by_id: dict[int, StationSplitPiece] = {p.piece_id: p for p in self.station_split_pieces}
        self.station_hatches: list[StationHatch] = (
            _build_station_hatches(self.station_cylinders) if stage == "fleet" else []
        )
        self._station_hatch_by_id: dict[int, StationHatch] = {h.hatch_id: h for h in self.station_hatches}

        # Lunar crater rim walls, unarmed valley plants, tiny patrol tanks & distant laser tower
        self.crater_ridges: list[CraterRidge] = (
            build_moon_crater_ridges(self.rail, self._rng) if stage == "moon" else []
        )
        self.moon_plants: list[MoonPlant] = (
            build_moon_plants(self.rail, self.crater_ridges, self._rng) if stage == "moon" else []
        )
        self.moon_tanks: list[MoonTank] = (
            _build_moon_tanks(self.rail, self.moon_plants, self.crater_ridges) if stage == "moon" else []
        )
        end_frame = self.rail.sample(self.rail.total_length)
        self.moon_tower_base: Vec3 = Vec3(end_frame.position.x, 0.0, end_frame.position.z - 42.0)
        self.moon_tower_emitter: Vec3 = Vec3(self.moon_tower_base.x, MOON_TOWER_EMITTER_HEIGHT, self.moon_tower_base.z)
        self.tower_strikes: list[TowerLaserStrike] = []
        self.fleet_gun_beams: list[FleetGunBeam] = []
        self._fleet_guns_fired = False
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

        # Stronghold multi-layer dome boss rush state
        self.stronghold_layers: tuple[StrongholdLayer, ...] = (
            _build_stronghold_layers() if stage == "stronghold" else ()
        )
        self.stronghold_layer_idx: int = 0
        self.stronghold_phase: StrongholdPhase = "orbit"
        self.stronghold_angle: float = 0.0
        self.stronghold_radius: float = (
            self.stronghold_layers[0].orbit_radius if self.stronghold_layers else STRONGHOLD_ORBIT_RADIUS
        )
        self.stronghold_y: float = (
            self.stronghold_layers[0].orbit_y if self.stronghold_layers else STRONGHOLD_ORBIT_HEIGHT
        )
        self.stronghold_pitch: float = 0.0
        self._descent_start_y: float = self.stronghold_y
        self._descent_delay = 0.0  # Seconds until the dive to the next room begins
        self._descent_start_radius: float = self.stronghold_radius
        self.stronghold_cleared: bool = False
        self.active_boss: DomeBoss | None = (
            _build_moon_tower_boss(self.moon_tower_base, self.crater_ridges) if stage == "moon" else None
        )
        if stage == "fleet":
            self.active_boss = _build_fleet_boss(self.station_cylinders)
        self.fleet_cleared: bool = False
        self.fleet_scroll: float = 0.0  # Distance flown while the ships keep pace, for the space dust
        self.descent_enemies: list[Enemy] = []
        self._descent_angle_start: float = 0.0

        self.planet: PlanetSurface | None = PlanetSurface() if stage == "planet" else None
        self.obstacles: list[Obstacle] = build_prototype_obstacles(self.rail) if stage == "planet" else []
        self.beacons: list[Beacon] = _build_space_beacons(self.rail) if stage == "space" else []
        self.meteors: list[CrossingMeteor] = _build_asteroid_meteors(self.rail) if stage == "asteroid" else []
        self._meteor_by_id: dict[int, CrossingMeteor] = {m.meteor_id: m for m in self.meteors}
        if stage == "fleet":
            self.turrets: list[StationTurret] = _build_station_turrets(
                self.station_cylinders, self.station_hatches, self.station_split_pieces
            )
        elif stage == "planet":
            self.turrets = _build_planet_turrets(self.obstacles)
        else:
            self.turrets = []
        if stage == "space":
            self.enemies = _build_space_enemies(self.rail)
        elif stage == "asteroid":
            self.enemies = _build_asteroid_enemies(self.rail, self.meteors)
        elif stage == "fleet":
            self.enemies = _build_station_enemies(self.rail, self.station_cylinders, self.station_hatches)
        elif stage == "moon":
            self.enemies = _build_moon_enemies(self.rail)
        elif stage == "stronghold":
            self.enemies = []
        elif self.planet is not None:
            self.enemies = _build_planet_enemies(self.rail, self.planet)
        if self.stage in ("planet", "moon", "stronghold"):
            self.wingmen: list[Wingman] = _build_v_wingmen()
        else:
            self.wingmen = _build_space_wingmen()
        self._reset_mission_state()
        self._frame = start_frame
        self.projectiles: list[Projectile] = []
        self.lasers: list[LaserBeam] = []
        self.missiles: list[Missile] = []
        self.locked_targets: list[LockedTarget] = []
        self.bursts: list[BurstEffect] = []
        self.wrecks: list[Wreck] = []
        self._wreck_variants: dict[str, int] = {}  # Latest sequence of each shape
        self._wreck_rng = random.Random(0)  # noqa: S311  (Apart from the one that decides the course of the game)
        self.boss_rocks: list[BossRock] = []
        self.elapsed: float = 0.0
        self.hit_flash_timer: float = 0.0
        self._prev_fire: tuple[bool, frozenset[str]] = (False, frozenset())
        self.laser_sight_locked: bool = False
        self.space_boss_spawned: bool = False
        self.space_cleared: bool = False
        self.asteroid_boss_spawned: bool = False
        self.asteroid_cleared: bool = False
        self.asteroid_clear_age: float = 0.0
        self.asteroid_evade_sign: float = -1.0  # -1 = veer left around rock, +1 = veer right
        self.asteroid_evade_turn: float = 0.0
        self._asteroid_evade_start_u: float = 0.0
        self._asteroid_evade_start_v: float = 0.0
        self._next_beacon_id: int = 100
        self._next_boss_rock_id: int = 1

        if stage == "stronghold":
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
            base_v=start_player_v,
            offset_u=0.0,
            offset_v=0.0,
            u=0.0,
            v=start_player_v,
            world_pos=start_frame.to_world(0.0, start_player_v),
            forward=start_frame.forward,
            right=start_frame.right,
            up=start_frame.up,
            outward_dir=start_frame.up,
            aim_dir=start_frame.forward,
            section_name=start_frame.section_name,
            hp=self.squadron.hp,
        )

        cam_back = SPACE_CAMERA_BACK_DIST if is_open_space else CAMERA_BACK_DIST
        cam_above = SPACE_CAMERA_ABOVE_OFFSET if is_open_space else CAMERA_ABOVE_OFFSET
        cam_down = SPACE_CAMERA_LOOK_DOWN_OFFSET if is_open_space else CAMERA_LOOK_DOWN_OFFSET
        if stage == "stronghold":
            cam_frame = sample_stronghold_frame(
                self.stronghold_angle + cam_back / self.stronghold_radius,
                self.stronghold_y,
                0.0,
                radius=self.stronghold_radius,
            )
            look_frame = sample_stronghold_frame(
                self.stronghold_angle - CAMERA_LOOK_AHEAD / self.stronghold_radius,
                self.stronghold_y,
                0.0,
                radius=self.stronghold_radius,
            )
        else:
            cam_frame = self.rail.sample(max(0.0, self._start_s - cam_back))
            look_frame = self.rail.sample(min(self.rail.total_length, self._start_s + CAMERA_LOOK_AHEAD))
        self.camera = CameraState(
            position=cam_frame.to_world(0.0, cam_above),
            target=look_frame.to_world(0.0, cam_down),
            up=cam_frame.up,
            smooth_u=0.0,
            smooth_v=0.0,
        )
        self._update_formation(start_frame, dt=0.0)
        self._update_player_frame(start_frame)
        self._update_moon_cover()
        self._update_camera(dt=1.0)

    def reset(self) -> None:
        """Reset player, wingmen, beacons, meteors, turrets, craters, bosses, enemies, and projectiles."""
        self.projectiles.clear()
        self.lasers.clear()
        self.missiles.clear()
        self.locked_targets.clear()
        self.bursts.clear()
        self.wrecks.clear()
        self.boss_rocks.clear()
        self.tower_strikes.clear()
        self.fleet_gun_beams.clear()
        self._fleet_guns_fired = False
        self._triggered_ridge_ids.clear()
        self._next_strike_id = 1
        self._exposed_strike_cooldown = 1.6
        self.stronghold_layer_idx = 0
        self.stronghold_phase = "orbit"
        self.stronghold_angle = 0.0
        self.stronghold_radius = (
            self.stronghold_layers[0].orbit_radius if self.stronghold_layers else STRONGHOLD_ORBIT_RADIUS
        )
        self.stronghold_y = self.stronghold_layers[0].orbit_y if self.stronghold_layers else STRONGHOLD_ORBIT_HEIGHT
        self.stronghold_pitch = 0.0
        self._descent_start_y = self.stronghold_y
        self._descent_start_radius = self.stronghold_radius
        self.stronghold_cleared = False
        self.space_boss_spawned = False
        self.space_cleared = False
        self.asteroid_boss_spawned = False
        self.asteroid_cleared = False
        self.asteroid_clear_age = 0.0
        self.asteroid_evade_sign = -1.0
        self.asteroid_evade_turn = 0.0
        self._asteroid_evade_start_u = 0.0
        self._asteroid_evade_start_v = 0.0
        self._next_beacon_id = 100
        self._next_boss_rock_id = 1
        self.moon_boss_engaged = False
        self.moon_boss_tanks_spawned = False
        self.moon_boss_age = 0.0
        self.moon_cleared = False
        self.crater_ridges = build_moon_crater_ridges(self.rail, self._rng) if self.stage == "moon" else []
        self.moon_plants = build_moon_plants(self.rail, self.crater_ridges, self._rng) if self.stage == "moon" else []
        self.moon_tanks = (
            _build_moon_tanks(self.rail, self.moon_plants, self.crater_ridges) if self.stage == "moon" else []
        )
        self.active_boss = (
            _build_moon_tower_boss(self.moon_tower_base, self.crater_ridges) if self.stage == "moon" else None
        )
        self.fleet_cleared = False
        self.fleet_scroll = 0.0
        self.descent_enemies.clear()
        if self.stage == "stronghold":
            self.obstacles = []
        self.beacons = _build_space_beacons(self.rail) if self.stage == "space" else []
        self.meteors = _build_asteroid_meteors(self.rail) if self.stage == "asteroid" else []
        self._meteor_by_id = {m.meteor_id: m for m in self.meteors}
        self.station_cylinders = _build_station_cylinders(self.rail) if self.stage == "fleet" else []
        self.fleet_formation = (
            _build_fleet_formation(self.rail, self.station_cylinders) if self.stage == "fleet" else []
        )
        self._station_cyl_by_id = {c.cylinder_id: c for c in self.station_cylinders}
        self.station_split_pieces = _build_station_split_pieces(self.station_cylinders) if self.stage == "fleet" else []
        self._station_split_by_id = {p.piece_id: p for p in self.station_split_pieces}
        self.station_hatches = _build_station_hatches(self.station_cylinders) if self.stage == "fleet" else []
        self._station_hatch_by_id = {h.hatch_id: h for h in self.station_hatches}
        if self.stage == "fleet":
            self.active_boss = _build_fleet_boss(self.station_cylinders)
            self.turrets = _build_station_turrets(
                self.station_cylinders, self.station_hatches, self.station_split_pieces
            )
        elif self.stage == "planet":
            self.turrets = _build_planet_turrets(self.obstacles)
        else:
            self.turrets = []
        if self.stage == "space":
            self.enemies = _build_space_enemies(self.rail)
        elif self.stage == "asteroid":
            self.enemies = _build_asteroid_enemies(self.rail, self.meteors)
        elif self.stage == "fleet":
            self.enemies = _build_station_enemies(self.rail, self.station_cylinders, self.station_hatches)
        elif self.stage == "moon":
            self.enemies = _build_moon_enemies(self.rail)
        elif self.stage == "stronghold":
            self.enemies = []
        elif self.planet is not None:
            self.enemies = _build_planet_enemies(self.rail, self.planet)
        if self.stage in ("planet", "moon", "stronghold"):
            self.wingmen = _build_v_wingmen()
        else:
            self.wingmen = _build_space_wingmen()
        self._reset_mission_state()
        self._frame = self.rail.sample(self._start_s)
        self.elapsed = 0.0
        self.hit_flash_timer = 0.0
        self._prev_fire = (False, frozenset())
        self.laser_sight_locked = False
        start_frame = self.rail.sample(self._start_s)
        self.moon_tower_active = False
        self.moon_blade_laser = None
        is_open_space = self.stage in ("space", "asteroid", "fleet")
        self.ring_radius = SPACE_RING_RADIUS if is_open_space else 0.0
        start_player_v = -2.4 if self.stage == "moon" else 0.0
        self.ring_center_u = 0.0
        self.ring_center_v = start_player_v - self.ring_radius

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
            base_v=start_player_v,
            offset_u=0.0,
            offset_v=0.0,
            u=0.0,
            v=start_player_v,
            world_pos=start_frame.to_world(0.0, start_player_v),
            forward=start_frame.forward,
            right=start_frame.right,
            up=start_frame.up,
            outward_dir=start_frame.up,
            aim_dir=start_frame.forward,
            section_name=start_frame.section_name,
            hp=self.squadron.hp,
        )
        self.camera.smooth_u = 0.0
        self.camera.smooth_v = 0.0
        self._update_formation(start_frame, dt=0.0)
        self._update_player_frame(start_frame)
        self._update_moon_cover()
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
        self.wingmen = self.wingmen[: self.wingmen_left]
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
            self.active_boss = _build_siege_mortar_boss(self.planet)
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

        self.elapsed += dt
        self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
        self.player.invuln_timer = max(0.0, self.player.invuln_timer - dt)
        self.player.collision_timer = max(0.0, self.player.collision_timer - dt)
        self.player.fire_cooldown = max(0.0, self.player.fire_cooldown - dt)
        self.player.missile_cooldown = max(0.0, self.player.missile_cooldown - dt)
        self._reload_missiles(dt)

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

        if self.stage == "stronghold":
            frame = self._advance_stronghold_path(dt)
        elif self.stage == "moon" and (self.moon_boss_engaged or self.player.s >= MOON_BOSS_TRIGGER_S):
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
            frame = RailFrame(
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
        else:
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
                if in_space_boss or in_asteroid_boss:
                    # Seamlessly loop inside the straight boss corridor without resetting the boss
                    old_frame = self.rail.sample(self.player.s)
                    loop_s = (
                        self.rail.total_length * SPACE_BOSS_LOOP_FRAC
                        if in_space_boss
                        else min(self.rail.total_length - 120.0, ASTEROID_BOSS_LOOP_S)
                    )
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
                else:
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
            else:
                self.player.s = next_s
            frame = self.rail.sample(self.player.s)

        self.player.in_choke_zone = frame.u_half < CHOKE_WIDTH_THRESHOLD
        self.player.section_name = frame.section_name
        if self.fleet_boss_engaged and self.active_boss is not None:
            self.player.section_name = f"BOSS: {self.active_boss.name}"

        # Move player strictly in the (u, v) plane
        self._frame = frame
        self.turbulence = entry_turbulence(frame.position.y) if self.stage == "planet" else 0.0
        if self.stage == "planet" and self.player.s < self._entry_end_s:
            self._update_entry_debris()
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

        has_manual_aim = abs(inp.aim_x) > MANUAL_AIM_DEADBAND or abs(inp.aim_y) > MANUAL_AIM_DEADBAND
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
        was_firing, previous_buttons = self._prev_fire
        released = (was_firing and not inp.fire) or bool(previous_buttons - inp.fire_buttons)
        self._prev_fire = (inp.fire, inp.fire_buttons)
        aiming_stick = has_manual_aim and inp.stick_aim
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

    def _is_turret_visible_to_player(self, turret: StationTurret) -> bool:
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
            if turret.alive and self._is_turret_visible_to_player(turret):
                if turret.is_cut_turret:
                    check_grazing_candidate("turret", turret.turret_id, turret.position, turret.radius)
                else:
                    check_candidate("turret", turret.turret_id, turret.position, turret.radius)

        for rock in self.boss_rocks:
            if rock.alive:
                check_candidate("boss_rock", rock.rock_id, rock.position, rock.radius)

        for tank in self.moon_tanks:
            if tank.alive:
                check_candidate("moon_tank", tank.tank_id, tank.position + tank.normal * 0.55, tank.radius)

        if self.active_boss is not None and self.active_boss.alive and not self.active_boss.is_approaching:
            boss = self.active_boss
            if self._is_boss_core_targetable(boss):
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
        if kind == "enemy":
            for enemy in self.enemies:
                if enemy.enemy_id == target_id and enemy.alive and enemy.active:
                    self._apply_damage_to_enemy(enemy, damage=1, from_wingman=False)
                    break
        elif kind == "beacon":
            for beacon in self.beacons:
                if beacon.beacon_id == target_id and beacon.alive:
                    self._apply_damage_to_beacon(beacon, damage=1, from_wingman=False)
                    break
        elif kind == "turret":
            for turret in self.turrets:
                if turret.turret_id == target_id and turret.alive:
                    self._apply_damage_to_turret(turret, damage=1, from_wingman=False)
                    break
        elif kind == "boss_rock":
            for rock in self.boss_rocks:
                if rock.rock_id == target_id and rock.alive:
                    self._apply_damage_to_boss_rock(rock, damage=1, from_wingman=False)
                    break
        elif kind == "moon_tank":
            for tank in self.moon_tanks:
                if tank.tank_id == target_id and tank.alive:
                    self._apply_damage_to_moon_tank(tank, damage=1)
                    break
        elif kind == "boss_pod" and self.active_boss is not None:
            for pod in self.active_boss.pods:
                if pod.pod_id == target_id and pod.alive:
                    self._apply_damage_to_boss_pod(pod, damage=1, from_wingman=False)
                    break
        elif kind == "boss" and self.active_boss is not None and self.active_boss.alive:
            self._apply_damage_to_boss(self.active_boss, damage=1, from_wingman=False)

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
            if depth is not None and self._is_turret_visible_to_player(turret):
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
            tank_center = tank.position + tank.normal * 0.55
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
            if self._is_boss_core_targetable(boss):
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

    def _find_locked_position(self, kind: TargetKind, target_id: int) -> tuple[Vec3, float, float] | None:
        """Return (position, radius, forward_speed_boost) for a locked target."""
        if kind == "enemy":
            for enemy in self.enemies:
                if enemy.enemy_id == target_id and enemy.alive and enemy.active:
                    if enemy.kind == "chain" or (enemy.kind == "charger" and enemy.charger_state == "hold"):
                        fwd_boost = self.player.speed
                    elif enemy.kind == "crab":
                        if enemy.crab_state == "leaping":
                            fwd_boost = max(0.0, enemy.crab_velocity.dot(self.player.forward))
                        else:
                            host = self._meteor_by_id.get(enemy.host_meteor_id)
                            fwd_boost = max(0.0, host.vel_s) if host is not None else 0.0
                    else:
                        fwd_boost = max(0.0, -enemy.close_speed)
                    return (enemy.position, enemy.radius, fwd_boost)
            return None
        if kind == "beacon":
            for beacon in self.beacons:
                if beacon.beacon_id == target_id and beacon.alive:
                    return (beacon.position, beacon.radius, 0.0)
            return None
        if kind == "turret":
            for turret in self.turrets:
                if turret.turret_id == target_id and turret.alive:
                    return (turret.position, turret.radius, 0.0)
            return None
        if kind == "boss_rock":
            for rock in self.boss_rocks:
                if rock.rock_id == target_id and rock.alive:
                    fwd_boost = max(0.0, rock.velocity.dot(self.player.forward))
                    return (rock.position, rock.radius, fwd_boost)
            return None
        if kind == "moon_tank":
            for tank in self.moon_tanks:
                if tank.tank_id == target_id and tank.alive:
                    return (tank.position + tank.normal * 0.55, tank.radius, 0.0)
            return None
        if kind == "boss":
            if self.active_boss is not None and self.active_boss.alive and self.active_boss.boss_id == target_id:
                boss_boost = 0.0 if self.active_boss.kind == "hull_parasite" else self.player.speed
                return (self.active_boss.position, self.active_boss.radius, boss_boost)
            return None
        if self.active_boss is not None and self.active_boss.alive:
            pod_boost = 0.0 if self.active_boss.kind == "moon_tower" else self.player.speed
            for pod in self.active_boss.pods:
                if pod.pod_id == target_id and pod.alive:
                    return (pod.position, pod.radius, pod_boost)
        return None

    def _update_missiles(self, dt: float) -> None:
        remaining: list[Missile] = []
        for missile in self.missiles:
            missile.ttl -= dt
            missile.age += dt
            if missile.ttl <= 0.0:
                continue

            target_info = self._find_locked_position(missile.target_kind, missile.target_id)
            if target_info is None:
                # Target was destroyed or left the area; discard the stray missile
                continue

            target_pos, _, forward_boost = target_info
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
                eff_speed = MISSILE_SPEED + min(26.0, forward_boost)
                missile.velocity = blended * eff_speed

            missile.position = missile.position + missile.velocity * dt

            if self._try_missile_hit(missile):
                continue

            if self._hits_obstacle(missile.position, missile.radius):
                self.bursts.append(BurstEffect(position=missile.position, duration=0.28, color=(1.0, 0.55, 0.25, 1.0)))
                continue

            if (missile.position - self.player.world_pos).dot(self.player.forward) < -4.0:  # noqa: PLR2004
                continue

            remaining.append(missile)
        self.missiles = remaining

    def _try_missile_hit(self, missile: Missile) -> bool:
        if missile.target_kind == "enemy":
            for enemy in self.enemies:
                if enemy.enemy_id == missile.target_id and enemy.alive and enemy.active:
                    hit_dist = _point_to_segment_distance(enemy.position, missile.prev_position, missile.position)
                    if hit_dist <= enemy.radius + missile.radius + 0.65:
                        self._apply_damage_to_enemy(enemy, damage=MISSILE_DAMAGE, from_wingman=False)
                        return True
                    return False
            return False

        if missile.target_kind == "beacon":
            for beacon in self.beacons:
                if beacon.beacon_id == missile.target_id and beacon.alive:
                    hit_dist = _point_to_segment_distance(beacon.position, missile.prev_position, missile.position)
                    if hit_dist <= beacon.radius + missile.radius + 0.65:
                        self._apply_damage_to_beacon(beacon, damage=MISSILE_DAMAGE, from_wingman=False)
                        return True
                    return False
            return False

        if missile.target_kind == "turret":
            for turret in self.turrets:
                if turret.turret_id == missile.target_id and turret.alive:
                    hit_dist = _point_to_segment_distance(turret.position, missile.prev_position, missile.position)
                    if hit_dist <= turret.radius + missile.radius + 0.65:
                        self._apply_damage_to_turret(turret, damage=MISSILE_DAMAGE, from_wingman=False)
                        return True
                    return False
            return False

        if missile.target_kind == "boss_rock":
            for rock in self.boss_rocks:
                if rock.rock_id == missile.target_id and rock.alive:
                    hit_dist = _point_to_segment_distance(rock.position, missile.prev_position, missile.position)
                    if hit_dist <= rock.radius + missile.radius + 0.70:
                        self._apply_damage_to_boss_rock(rock, damage=MISSILE_DAMAGE, from_wingman=False)
                        return True
                    return False
            return False

        if missile.target_kind == "moon_tank":
            for tank in self.moon_tanks:
                if tank.tank_id == missile.target_id and tank.alive:
                    center = tank.position + tank.normal * 0.55
                    hit_dist = _point_to_segment_distance(center, missile.prev_position, missile.position)
                    if hit_dist <= tank.radius + missile.radius + 0.65:
                        self._apply_damage_to_moon_tank(tank, damage=MISSILE_DAMAGE)
                        return True
                    return False
            return False

        if missile.target_kind == "boss":
            if (
                self.active_boss is not None
                and self.active_boss.alive
                and self.active_boss.boss_id == missile.target_id
            ):
                hit_dist = _point_to_segment_distance(
                    self.active_boss.position, missile.prev_position, missile.position
                )
                if hit_dist <= self.active_boss.radius + missile.radius + 0.85:
                    self._apply_damage_to_boss(self.active_boss, damage=MISSILE_DAMAGE, from_wingman=False)
                    return True
            return False

        if self.active_boss is not None and self.active_boss.alive:
            for pod in self.active_boss.pods:
                if pod.pod_id == missile.target_id and pod.alive:
                    hit_dist = _point_to_segment_distance(pod.position, missile.prev_position, missile.position)
                    if hit_dist <= pod.radius + missile.radius + 0.70:
                        self._apply_damage_to_boss_pod(pod, damage=MISSILE_DAMAGE, from_wingman=False)
                        return True
                    return False
        return False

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
                        key=lambda k: _angle_diff_abs(seam_base + k * sector_step, face_angle),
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
            if turret.fire_timer > 0.0 or not self._is_turret_visible_to_player(turret):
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
                        hull_r = _station_hull_radius_at(s_local, turret.base_angle, split_piece.length)
                        turret.position = axis_pt + normal * (hull_r + STATION_TURRET_HEIGHT)
                    else:
                        angle = turret.base_angle + t_cyl.angle
                        s_local = turret.s - t_cyl.s_start
                        axis_pt = t_cyl.axis_origin + t_cyl.axis_dir * s_local
                        normal = (t_cyl.right * math.cos(angle) + t_cyl.up * math.sin(angle)).normalize()
                        turret.normal = normal
                        hull_r = _station_hull_radius_at(s_local, turret.base_angle, t_cyl.length)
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
                    if not self._is_turret_visible_to_player(turret):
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

    def _is_fleet_boss_exposed(self) -> bool:
        """Return True while the rotation of the host ship leaves the boss in the player's line of sight."""
        boss = self.active_boss
        return boss is not None and not self._is_point_occluded_by_station(boss.position)

    def _is_boss_core_targetable(self, boss: DomeBoss) -> bool:
        """Return True when the boss body itself can currently be aimed at."""
        if not boss.alive or boss.is_approaching or boss.kind in ("asteroid_mining", "moon_tower"):
            return False
        if boss.kind == "hull_parasite":
            return self._is_fleet_boss_exposed()
        return not boss.has_active_barrier

    def _update_fleet_boss(self, dt: float) -> None:
        """Roll the hull-clinging boss with its host ship, and let it fire when exposed."""
        boss = self.active_boss
        if boss is None or not boss.alive or boss.kind != "hull_parasite":
            return
        host = next((c for c in self.station_cylinders if c.carries_boss), None)
        if host is None:
            return
        base_angle = _fleet_boss_base_angle(host)
        angle = base_angle + host.angle
        boss.surface_normal = (host.right * math.cos(angle) + host.up * math.sin(angle)).normalize()
        boss.surface_forward = host.axis_dir
        hull_r = _station_hull_radius_at(FLEET_BOSS_OFFSET, base_angle, host.length)
        boss.position = (
            host.axis_origin
            + host.axis_dir * FLEET_BOSS_OFFSET
            + boss.surface_normal * (hull_r + FLEET_BOSS_MOUNT_HEIGHT)
        )
        if not self.fleet_boss_engaged:
            return
        if not self._is_fleet_boss_exposed():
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
            self.turrets = _build_shaft_lasers(layer)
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
                self.turrets = _build_tower_turrets(self.cover_pillars, layer)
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
        self.active_boss = _build_dome_boss(layer, anchor, b_frame.right, b_frame.up)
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
            self.active_boss = _build_space_beacon_carrier(anchor, frame)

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
            self.active_boss = _build_asteroid_mining_boss(frame)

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
            if (
                turret.alive
                and ("turret", turret.turret_id) not in chased
                and self._is_turret_visible_to_player(turret)
            ):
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
            if self._is_boss_core_targetable(self.active_boss):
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
                    enemy.position = axis_pt + normal * _station_hull_radius_at(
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
            self.active_boss = _build_fleet_boss(self.station_cylinders)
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
                hull_r = _station_hull_radius_at(s_local, enemy.host_base_angle, cyl.length) + 0.08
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
        hull_r = _station_hull_radius_at(enemy.base_s - cyl.s_start, enemy.host_base_angle, cyl.length)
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
                if (
                    self._try_hit_beacon(proj)
                    or self._try_hit_turret(proj)
                    or self._try_hit_boss_rock(proj)
                    or self._try_hit_boss(proj)
                    or self._try_hit_enemy(proj)
                    or self._try_hit_moon_tank(proj)
                ):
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
            self.bursts.append(BurstEffect(position=tank.position + tank.normal * 0.55, duration=0.32))
            if tank is not self.supply_carrier or self.stage_cleared:  # That one falls apart into voxels on the spot
                self._add_wreck(
                    "tank", tank.position, perched_orientation(tank.normal, tank.facing), Vec3(0.0, 0.0, 0.0)
                )
            self._count_kill(tank, tank.facing)

    def _try_hit_moon_tank(self, proj: Projectile) -> bool:
        for tank in self.moon_tanks:
            if not tank.alive:
                continue
            center = tank.position + tank.normal * 0.55
            if (proj.position - center).length() <= tank.radius + proj.radius:
                self._apply_damage_to_moon_tank(tank, damage=1)
                return True
        return False

    def _try_hit_boss_rock(self, proj: Projectile) -> bool:
        for rock in self.boss_rocks:
            if not rock.alive:
                continue
            if (proj.position - rock.position).length() <= rock.radius + proj.radius:
                self._apply_damage_to_boss_rock(rock, damage=1, from_wingman=proj.from_wingman)
                return True
        return False

    def _try_hit_boss(self, proj: Projectile) -> bool:
        if self.active_boss is None or not self.active_boss.alive:
            return False
        for pod in self.active_boss.pods:
            if not pod.alive:
                continue
            if (proj.position - pod.position).length() <= pod.radius + proj.radius:
                self._apply_damage_to_boss_pod(pod, damage=1, from_wingman=proj.from_wingman)
                return True
        if (
            self.active_boss.kind not in ("asteroid_mining", "moon_tower")
            and (proj.position - self.active_boss.position).length() <= self.active_boss.radius + proj.radius
        ):
            self._apply_damage_to_boss(self.active_boss, damage=1, from_wingman=proj.from_wingman)
            return True
        return False

    def _try_hit_turret(self, proj: Projectile) -> bool:
        for turret in self.turrets:
            if not turret.alive:
                continue
            if (proj.position - turret.position).length() <= turret.radius + proj.radius:
                self._apply_damage_to_turret(turret, damage=1, from_wingman=proj.from_wingman)
                return True
        return False

    def _try_hit_beacon(self, proj: Projectile) -> bool:
        for beacon in self.beacons:
            if not beacon.alive:
                continue
            if (proj.position - beacon.position).length() <= beacon.radius + proj.radius:
                self._apply_damage_to_beacon(beacon, damage=1, from_wingman=proj.from_wingman)
                return True
        return False

    def _try_hit_enemy(self, proj: Projectile) -> bool:
        for enemy in self.enemies:
            if not enemy.alive or not enemy.active:
                continue
            if (proj.position - enemy.position).length() <= enemy.radius + proj.radius:
                self._apply_damage_to_enemy(enemy, damage=1, from_wingman=proj.from_wingman)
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
                if radial.length() <= _station_hull_radius_at(axial, hull_angle, cyl.length) + radius:
                    return True
        for piece in self.station_split_pieces:
            rel = point - piece.axis_origin
            axial = rel.dot(piece.axis_dir)
            if 0.0 <= axial <= piece.length:
                radial_u = rel.dot(piece.right)
                radial_v = rel.dot(piece.up)
                hull_angle = math.atan2(radial_v, radial_u) - piece.angle + (piece.slice_index + 0.5) * math.pi / 3.0
                if math.hypot(radial_u, radial_v) > _station_hull_radius_at(axial, hull_angle, piece.length) + radius:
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
