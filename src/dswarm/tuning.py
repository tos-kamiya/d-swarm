# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Numbers of the game rules: speeds, sizes, hit points, and timings, stage by stage."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pyglet.math import Vec3

from dswarm.geometry import WARSHIP_FACETS

if TYPE_CHECKING:
    from dswarm.entities import BossKind, ShipType, StageId, TargetKind

STAGE_ORDER: tuple[StageId, ...] = ("space", "asteroid", "moon", "fleet", "planet", "stronghold")

START_S = 50.0
ASTEROID_START_S = 110.0  # Further along the course, which keeps the opening of the asteroid belt short
END_MARGIN_S = 26.0
BASE_SPEED = 24.0
PLAYER_STRAFE_SPEED = 17.0
PLAYER_RADIUS = 0.90
PLAYER_FIRE_INTERVAL = 0.14
LASER_RANGE = 170.0
LASER_DURATION = 0.11
LASER_SIGHT_PADDING = 1.15
LASER_SIGHT_CONE_TAN = 0.024
LASER_SIGHT_MAX_PAD = 2.6
MISSILE_COOLDOWN = 0.55
MISSILE_CAPACITY = 20
MISSILE_RELOAD_TIME = 1.0  # Seconds until one more missile is ready
MISSILE_RESPAWN_BONUS = 10  # Brought along by the wingman that replaces the ship
MISSILE_SPEED = 82.0 / 3.0
MISSILE_DAMAGE = 3
MISSILE_HIT_MARGIN = 0.65  # Added to the radii of the missile and its target
LOCKON_FRAME_DIST = 12.0  # Distance of the tilted 3D lock-on circle ahead of the player
LOCKON_RADIUS = 5.75  # Approximately the same area as the former 12.48 x 8.32 sight
LOCKON_MIN_DIST = 4.0
LOCKON_MAX_DIST = 115.0  # Maximum lock-on range, measured from the player along the aim
MAX_LOCKONS = 6
# Each spiral shot down improves the missiles, until the ship is lost
MAX_MISSILE_UPGRADES = 3
UPGRADE_LOCKONS = 2  # More targets locked at once
UPGRADE_MISSILES = 2  # More missiles ready at a time
MULTI_LOCK_INTERVAL = 0.3
WINGMAN_SHOT_SPEED = 120.0
ENEMY_SHOT_SPEED = 32.0
CHOKE_WIDTH_THRESHOLD = 8.2
ENEMY_DESPAWN_BEHIND = 12.0

# Special enemy parameters (spiral power-up carrier & close-range kamikaze charger)
SPIRAL_CLOSE_SPEED = -15.5  # Moves slowly forward along s so relative approach is ~8.5 u/s
SPIRAL_ANGULAR_SPEED = 0.42  # Slow, graceful helical rotation concentric with the formation ring (rad/s)
SPIRAL_RADIUS_U = 13.0
SPIRAL_RADIUS_V = 13.0
SPIRAL_EXPAND_TIME = 3.5
MOON_SPIRAL_V = 4.0  # Above the flight path, so that the circle stays clear of the ground
MOON_SPIRAL_RADIUS = 7.0
PLANET_SPIRAL_V = 2.0
PLANET_SPIRAL_RADIUS = 8.0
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
ASTEROID_CHARGER_TRIGGER_S = 2520.0  # The last enemies before the boss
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
# A long fight must not end in a stalemate in which the laser of an idle player shoots down every rock of the Mass Driver
ASTEROID_BOSS_FAST_ROCK_RAMP_START = 60.0  # Seconds after the boss appears; every usual fight is over by then
ASTEROID_BOSS_FAST_ROCK_RAMP_TIME = 60.0  # Seconds until the rocks reach their top speed
ASTEROID_BOSS_FAST_ROCK_MAX_SCALE = 2.0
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
OUTWARD_FLARE_RAD = math.radians(34.0)  # Wingmen on the ring point their noses away from its center
LEVEL_FLARE_RAD = math.radians(8.0)  # The player, and the wingmen in the V: just enough to show the shape of the ship
SPACE_RING_RADIUS = 19.25  # Fixed wide radius (1.1x of 17.5) for the deep-space circular formation
PLAYER_MAX_PLANAR_OFFSET = 6.5  # Max shift from the 12 o'clock base point within the space circle plane
WINGMAN_MAX_PLANAR_OFFSET = 2.8  # Max autonomous shift from each wingman's base point in the circle plane
METEOR_DODGE_SLIP_MAX = 5.5  # Subtle forward/back longitudinal dodge assist when steering away from giant meteors
WINGMAN_ENGAGE_DIST = 105.0
WINGMAN_FIRE_STAGGER = 0.22  # Between the first shots of two wingmen at a target that comes into range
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
STATION_HATCH_DRONE_RADIUS = 0.88
STATION_PERCHED_DRONE_TAKEOFF_AHEAD = 76.0  # Distance at which hull-perched Wave 2 Drum 1 mini-fighters take off
STATION_HEAVY_TURRET_HP = 5
STATION_HEAVY_TURRET_RANGE = 210.0  # Long-range engagement: rear-mounted heavy turrets fire from far downrange
STATION_HEAVY_SHOT_SPEED = 42.0  # Faster heavy plasma bolts that cross long range cleanly
STATION_HEAVY_TURRET_SPREAD_RAD = math.radians(6.0)  # 3-bullet simultaneous spread angle
STATION_TURRET_HEIGHT = 0.55
# Rings of guns around the third ship of Wave 2, whose places are measured along the hull
HEAVY_BATTERY_RING_SIZE = 4
HEAVY_BATTERY_FRONT = 30.0
HEAVY_BATTERY_REAR = 140.0
HEAVY_BATTERY_INNER_GAP = 24.0  # From the rings at the ends to the next ones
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
STATION_SPLIT_OPEN_DIST = 100.0  # Flown from there until the roads of the crossing are open, just before the entry
STATION_SPLIT_ROAD_HALF_WIDTH = 3.5  # Narrow enough to hide from one road in the other
STATION_SPLIT_DISPLACEMENT = STATION_SPLIT_ROAD_HALF_WIDTH * math.sqrt(2.0)  # Of each piece away from the center
STATION_SPLIT_SLOW_AHEAD = 70.0  # Distance ahead of the split ship where the slowdown for the crossing begins
# Guns at the far end of the four arms of the crossing. The two roads take turns to be swept from both of their ends,
# and hide the squadron from each other
CROSSFIRE_GUN_OFFSET = 146.0  # From the bow
CROSSFIRE_GUN_RADIAL = 13.5  # From the edge of the wedge, along its cut face
CROSSFIRE_GUN_HP = 12
CROSSFIRE_GUN_GROUP = 3  # Cut group of the first road, followed by that of the second one
CROSSFIRE_GUN_HEIGHT = 1.2  # Hit-sphere center above the cut face
CROSSFIRE_MUZZLE_HEIGHT = 2.8  # Above the cut face, so close to the middle of the road
CROSSFIRE_START_AHEAD = 8.0  # Distance ahead of the bow at which the first warning begins
CROSSFIRE_END_AHEAD = 16.0  # Distance ahead of the guns at which they stop
CROSSFIRE_WARN_TIME = 1.6
CROSSFIRE_FIRE_TIME = 0.9
CROSSFIRE_CYCLE_TIME = 2.8  # From one warning to the next one, on the other road
CROSSFIRE_BEAM_REACH = 30.0  # Beyond the point aimed at
CROSSFIRE_BEAM_RADIUS = 0.85
CROSSFIRE_CORE_RADIUS = 0.34
CROSSING_WINGMAN_RADIUS = 28.0  # The wingmen pass the crossing outside of the ship, this far from its axis
CROSSING_WINGMAN_RAMP = (70.0, 12.0)  # Distances ahead of the bow, and in turn past the stern, between which they move
STATION_SMALL_TURRET_HEIGHT = 0.42  # Hit-sphere center offset above the flat cut face for small pillbox turrets
PARKED_DRONE_SPACING = 4.0  # Between the fighters of a row on a cut face, along the ship
PARKED_DRONE_FIRST_OFFSET = 54.0  # Of the first fighter of the row on each piece, from the bow
PARKED_DRONE_RADIAL = 5.5  # From the edge of the wedge, along its cut face
# Guns on every piece of the ship that splits, so that a quarter turn changes nothing
SPLIT_SMALL_GUN_OFFSETS = (34.0, 92.0)  # On the cut faces, from the bow
SPLIT_SMALL_GUN_RADIAL = 7.0
SPLIT_HULL_GUNS = tuple(  # On the armor: distance from the bow, and angle from the middle of the piece
    (offset, math.radians(angle))
    for offset, angle in ((20.0, -30.0), (45.0, 0.0), (68.0, 30.0), (87.0, -30.0), (107.0, 0.0), (132.0, 30.0))
)
STATION_SMALL_TURRET_RADIUS = 1.05  # Compact hitbox radius for cut-face small turrets
# Anti-ship main guns sunk into the near end caps of the first warship and its battle formation. Their single salvo passes the squadron while the
# ship itself is still hidden in the fog, and deals no damage: the guns are meant for ships, not small fighters.
FLEET_GUN_COUNT = 4
FLEET_GUN_MOUNT_RADIUS = 11.0  # Distance of each gun port from the hull axis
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
# Stage 4 Wave 2: slow rail progress while passing the carriers and escort so mini-fighters stay in view longer
FLEET_SLOW_SPEED = BASE_SPEED * 0.5  # Half rail speed while passing Wave 2 and the crossing (12 u/s)
FLEET_WAVE2_SLOW_AHEAD = 116.0  # Distance ahead of Wave 2 Ship 1 where the slowdown begins
FLEET_SLOW_RAMP_DIST = 36.0  # Distance over which rail speed eases down into and back out of them
# Stage 4 finale: once the squadron is partway along the last two ships, they match its speed until the boss dies
FLEET_BOSS_HOLD_OFFSET = 45.0  # Distance past the front caps at which both ships start keeping pace
FLEET_BOSS_BRAKE_RATE = 1.2  # Closing speed per meter left to the hold point (1/s), for a smooth match
FLEET_BOSS_RELEASE_ACCEL = 9.0  # How quickly the ships fall behind again after the boss dies (u/s^2)
FLEET_BOSS_OFFSET = 85.0  # Axial position of the boss along its host hull, 40 m ahead of the holding player
FLEET_BOSS_HP = 160  # It is always in view, but must not outlast the last boss of the stronghold
# The ship of the boss rolls slowly while the squadron draws near, brings the boss round, and stops with it in view
FLEET_BOSS_ROLL_SPEED = 0.2  # rad/s
FLEET_BOSS_ROLL_BRAKE_TIME = 4.0
FLEET_BOSS_ROLL_STOP_DELAY = 5.5  # Seconds after the hold starts
FLEET_BOSS_MODEL_SCALE = 1.45
FLEET_BOSS_RADIUS = 5.0
FLEET_BOSS_MOUNT_HEIGHT = 3.0  # Hit-sphere center above the hull surface
FLEET_BOSS_FIRE_INTERVAL = 2.0
FLEET_BOSS_FAN_STEP_RAD = math.radians(7.0)
FLEET_BOSS_BURST_SPEEDS = (28.0, 36.0, 44.0)  # Aimed shots launched together that string out into a line
# The rolling ship beside the one of the boss carries four rows of guns, a quarter turn apart. Between two rows, and close to
# the hull, the player is out of their sight
FLEET_ROW_FIRST_FACING_DELAY = 8.0  # Seconds after the hold starts until a row faces the player
FLEET_ROW_COUNT = 4
FLEET_ROW_OFFSETS = (62.0, 78.0, 94.0, 110.0, 126.0, 142.0)  # Of the guns of a row along the hull
FLEET_ROW_MIN_ELEVATION = math.radians(30.0)  # The guns cannot aim lower across the hull
FLEET_ROW_AIM_TIME = 0.6  # From the sight of the player to the first shot, enough to slip through the line of fire
FLEET_ROW_STAGGER = 0.12  # From one gun of a row to the next one
FLEET_ESCORT_DRONE_CLOSE_SPEED = 26.0  # Faster than usual, since the player no longer flies toward the drones
# (axial offset, quarter turns behind the first row): one row crests the horizon about every five seconds
FLEET_ESCORT_DRONE_ROWS = ((114.0, 0), (82.0, 1), (98.0, 2), (66.0, 3))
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
# Robots in a hurry, counted from the front of the ship: near the front, the middle, and the rear, on pillars that
# stay in view for long. The others creep.
REPAIR_BUSY_BOTS = (5, 15, 24)
REPAIR_BUSY_SPOTS = (-1.6, 0.9, -0.5, 2.0, 0.2, 1.5)  # Heights on the pillar at which they stop to work, in turn
REPAIR_BUSY_STEP_TIME = 1.2  # Seconds from one spot to the next one, with the work there
REPAIR_BUSY_MOVE_SHARE = 0.6  # Part of that time spent on the way

# Moon crater-cover & distant laser tower parameters
MOON_TOWER_EMITTER_HEIGHT = 45.6
MOON_TERRAIN_SEED = 342  # Of the ridges, plants, and gas bags, which never change
MOON_WAVE2_TRIGGER_S = 675.0
MOON_BOSS_TRIGGER_S = 1505.0
MOON_BOSS_STANDOFF_S = 1564.0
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
MOON_START_S = 27.0
MOON_BUILDING_SCALE = 0.8
MOON_ROOF = (-9.0, 15.2 * MOON_BUILDING_SCALE, -76.0)  # Center of the surviving roof in world coordinates
MOON_INFANTRY_RADIUS = 1.35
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
# Traps on the ground of the moon: folded gas bags, which fill up and jump at the player who passes over them
SPRINGER_RADIUS = 1.3
SPRINGER_HEIGHT = 1.6  # Of the model, filled up at rest
SPRINGER_HP = 4  # Most shots pass through the bag, as there is only gas inside
SPRINGER_ROWS = (0, 0, 1, 2, 1, 2)  # In the valleys between the crater rims: none in Wave 1 and the quiet mare
SPRINGER_COLUMNS = 9  # Places in a row across the whole course, some of which stay empty
SPRINGER_SPACING = 3.0
SPRINGER_GAPS = 2  # In every row
SPRINGER_GAP_COLUMNS = 2  # Width of a gap
SPRINGER_PLANT_GAP = 4.2  # Distance from the plants
SPRINGER_TANK_GAP = 8.6  # The same, outside of the tanks that circle them
SPRINGER_TRIGGER_U = 3.0  # Sideways distance from the player at which they still go off, so that the gaps are safe
SPRINGER_MIN_AHEAD = 4.0
SPRINGER_INFLATE_TIME = 0.24  # Gas rushes in, and its momentum carries them up
SPRINGER_LEAP_TIME = 0.72  # Until they are at the height of the player
SPRINGER_GRAVITY = 20.0
SPRINGER_DESPAWN_BEHIND = 40.0  # Behind the camera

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
# Between the bursts of three shots of the first and the last boss. The last one also has the lasers of the wall
WARDEN_BURST_INTERVAL = 2.5
OVERMIND_BURST_INTERVAL = 3.5
# The second boss lashes out with a whip of shots from each of its claws
WHIP_CLAWS = 4
WHIP_CLAW_TIP = (4.1, 1.2)  # In front of the boss and away from its middle, as in the model
WHIP_SHOTS = 10  # From each claw
WHIP_SHOT_INTERVAL = 0.07
WHIP_REACH = (0.7, 16.0)  # Distances from the aim at which the first and the last shots pass the player
WHIP_FLARE = 0.6  # Below 1, the whips part early, so that they can be told from each other
WHIP_CURL = 1.0  # Angle by which the end of a whip runs ahead of its claw
WHIP_PAUSE = 2.0  # Between the last shot of a lash and the next lash
# The pods of the last boss take turns. Each fires its own salvos, one after another, given as the places
# (right, up) relative to the player at which the shots pass. The fifth pod lashes out with whips instead
OVERMIND_POD_SALVOS: tuple[tuple[tuple[tuple[float, float], ...], ...], ...] = (
    (((0.0, 0.0),),),  # A single shot
    (((-2.4, 0.0), (2.4, 0.0)),),  # A pair on both sides, against dodging sideways
    (((0.0, 0.0),), ((0.0, 0.0),), ((0.0, 0.0),)),  # Three in a row, which follow the player
    (((0.0, -3.0), (0.0, 0.0), (0.0, 3.0)),),  # Upright, unlike the bursts of the core
)
OVERMIND_POD_SHOT_INTERVAL = 0.25  # Between the salvos of a turn
OVERMIND_POD_TURN_PAUSE = 1.5  # Between the turns of two pods
OVERMIND_POD_MIN_ROUND = 4.0  # The last pods left do not get their turns more often than this
OVERMIND_WHIPS = 2  # Of the fifth pod, on opposite sides
OVERMIND_WHIP_SHOTS = 4  # In each whip
OVERMIND_WHIP_SHOT_INTERVAL = 0.12
OVERMIND_WHIP_REACH = (0.7, 9.0)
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
STRONGHOLD_DROP_TURNS = (5.83, 9.74)  # Angles flown from the end of a fight until the arrival in the next room
STRONGHOLD_BOSS_START_TIME = 1.2  # For a waiting boss to settle at its usual distance ahead of the player
# Each wave of gun columns rises at this share of the boss HP, or after this many seconds in the second room
GUN_COLUMN_WAVES = ((0.85, 10.0), (0.60, 28.0), (0.35, 46.0))
GUN_COLUMN_WAVE_SIZE = 3
GUN_COLUMN_WAVE_GUNS = (2, 3, 4)  # Guns on each column of a wave
GUN_COLUMN_OFFSETS = (-6.0, 5.5, -3.0, 7.0, 3.0, -7.0, 0.5)  # Repeating offsets from the flight path
GUN_COLUMN_FIRST_ARC = 62.0  # Well beyond the boss
GUN_COLUMN_SPACING_ARC = 26.0
GUN_COLUMN_LATE_SPOTS = (1,)  # Those of each wave that stay below the floor until the squadron is close
GUN_COLUMN_LATE_ARC = 52.0  # How close; a column takes 21 m of flight to rise, and its guns need time to be shot
GUN_COLUMN_MIN_GAP_ARC = 14.0  # Between neighboring columns
GUN_COLUMN_RETRACT_TIME = 1.8
GUN_COLUMN_GUN_HP = 3
GUN_COLUMN_GUN_SIDE = 1.35  # Sideways distance of both guns from the middle of a notch
# Notch and side of the guns in the order in which they are added
GUN_COLUMN_GUN_SPOTS = ((0, -1), (1, 1), (0, 1), (1, -1))
# Third room: a deep shaft, whose wall carries upright rows of laser guns that never run out
SHAFT_HEIGHT = 288.0
SHAFT_LASER_ROWS = 6
# Between the levels, close enough for a sweep to leave no free height. Neighboring rows take turns to have a gun there
SHAFT_LASER_SPACING = 4.4
# Range covered by each row, relative to the flight level. It ends out of view, and the camera shows more of what is below
SHAFT_LASER_HEIGHTS = (-44.0, 26.4)
SHAFT_RAIL_DEPTH = 1.2  # How far the rails that carry the guns stand out from the wall
SHAFT_LASER_BEARING = (0.95, 2.0)  # Angle ahead on the circular track between which a row fires
SHAFT_LASER_INTERVAL = 3.4  # Between volleys
# Points in a line and the distance between them, from volley to volley. After these, two such lines form a cross
SHAFT_LASER_VOLLEYS = ((3, 5.0), (4, 4.0), (5, 3.0), (6, 2.6))
SHAFT_LASER_STAGGER = 0.28  # From the middle of a volley to the next points on both sides
SHAFT_LASER_RADIUS = 1.3
SHAFT_LASER_BEAM_SCALE = 0.4  # Thickness of the beam, relative to that of the lunar tower
SHAFT_LASER_RESPAWN_TIME = 5.0
SHAFT_LASER_EMERGE_TIME = 1.0
# After some volleys, the guns of the same height, on every other row, sweep their level together, one level after another from the top down
SHAFT_SWEEP_VOLLEYS = 4  # Before each sweep
SHAFT_SWEEP_STEP = 0.4  # Between the levels; what is left of it after the beams is the time to change places
SHAFT_SWEEP_CHARGE_TIME = 1.2
SHAFT_SWEEP_FIRE_TIME = 0.25  # Shorter than the step, so that only one level fires at a time
SHAFT_SWEEP_YAW = math.radians(65.0)  # To both sides; enough for three rows to cover the track between them
SHAFT_SWEEP_REACH = 62.0  # Only one or two of the guns of a level reach any place on the track
SHAFT_SWEEP_RADIUS = 1.3
FALLING_GUN_GRAVITY = 20.0
SENTRY_HP = 2
SENTRY_RANGE = (9.0, 44.0)
SENTRY_FIRE_INTERVAL = 2.4
# While the second boss sweeps the room, they come out and fire past the pillar that shields the player
SENTRY_SORTIE_AHEAD = 15.0
SENTRY_SORTIE_OFFSETS = (7.0, -7.0, 9.0, -9.0, 11.0, -11.0)  # Places to try, to the right of the player
SENTRY_SORTIE_SPEED = 30.0
SENTRY_SORTIE_RANGE = 85.0  # They also come from a pillar this far ahead, the distance between two of them
SENTRY_SORTIE_FIRE_INTERVAL = 1.1
SENTRY_CLEARANCE = 1.2  # Kept from the pillars on the way
# Sentries that wait on the floor of the first room, at the only towers where its boss sweeps the room
AMBUSH_TOWER_IDS = (5, 9, 12)  # On the track, near its middle, and farther apart than the boss flies between its sweeps
AMBUSH_SPOTS = ((6.5, -1.3), (6.5, 1.3), (9.0, 0.0))  # Behind the tower as the squadron sees it, and to the right
AMBUSH_VIEW_ARC = 18.0  # Distance of the squadron from the tower for which that applies
AMBUSH_LEAVE_ASIDE = 9.0  # How far they swerve to the side at first, to come out from behind the tower
AMBUSH_REFILL_ARC = 190.0  # Others take the place of those that are gone while the squadron is this far away
AMBUSH_SWING_TIME = 1.4  # From the floor to their stations behind the player
AMBUSH_SWING_ASIDE = 13.0  # Distance at which those on the sides pass the player
AMBUSH_STATIONS = ((-13.0, -7.5, 1.5), (-13.0, 7.5, 1.5), (-8.0, 0.0, -4.5))  # Ahead of the player, right, and up
AMBUSH_MIN_HEIGHT = 1.8  # Above the floor, once in the air
AMBUSH_FOLLOW_RATE = 1.5  # How quickly they follow the player to the side (1/s)
AMBUSH_TAIL_TIME = 3.0  # Time behind the player
AMBUSH_FIRE_DELAY = 0.1  # From the arrival behind the player to the first shot, soon after the sweep
AMBUSH_FIRE_STAGGER = 0.35  # Between the shots of the three
AMBUSH_FIRE_INTERVAL = 1.9
AMBUSH_SHOT_SPEED = 12.0  # Relative to the player. Slow, as the shots come from behind and close by
AMBUSH_WARNING_TIME = 0.5  # The lamps flicker before each shot
AMBUSH_DODGE_SPEED = 30.0  # Sideways, past the towers
AMBUSH_ESCAPE_SPEED = 15.0  # Relative to the player, whom they overtake in the end
AMBUSH_ESCAPE_ARC = 95.0  # Distance ahead at which they are gone, around the bend
SWEEP_CHARGE_TIME = 2.4  # Time to get behind a pillar before the boss sweeps the room
SWEEP_FIRE_TIME = 0.9
SWEEP_COVER_ARC = (9.0, 14.0)  # Distance to the sheltering pillar at which the boss starts charging
SWEEP_MIN_SHADOW = 4.5  # Width of the shadow that the player can reach
SWEEP_FREE_MARGIN = 1.0  # Kept from the pillars all along the way to it
SWEEP_COOLDOWNS = (5.0, 6.5, 6.0)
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


LAUNCHED_BEACON_TINT = (1.9, 0.75, 0.38)
WORN_TINT = (1.35, 0.70, 0.60)  # Of boss parts that are about to break
CROSSFIRE_GUN_TINT = (1.25, 0.78, 0.66)
WRECK_BLAST_TIME = 0.75  # Of the further explosions of large wrecks
WRECK_BLAST_COLOR = (1.0, 0.62, 0.25, 1.0)
BLAST_MIN_DURATION = 0.28  # Shorter bursts are hits
BLAST_MAX_RADIUS = 2.7
BLAST_PACE = 2.0 / 3.0  # Explosions take this share of the duration of their burst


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


# What a shot can hit, in the order of the checks. The first one touched takes the damage
SHOT_TARGET_ORDER: tuple[TargetKind, ...] = (
    "beacon",
    "turret",
    "boss_rock",
    "boss_pod",
    "boss",
    "enemy",
)
MISSILE_HIT_MARGINS: dict[TargetKind, float] = {"boss_rock": 0.70, "boss_pod": 0.70, "boss": 0.85}  # Others than usual
BOSSES_WITHOUT_CORE: tuple[BossKind, ...] = ("asteroid_mining", "moon_tower")  # Only their pods can be hit by shots

# Points shown where the player destroys a target
SCORE_POPUP_TIME = 0.8
BONUS_POPUP_TIME = 1.5
SQUAD_KINDS = ("flank", "swoop", "choke", "charger", "chain")  # They come in squadrons worth a bonus
SQUAD_BONUS = 100  # For each ship of a squadron of which none got away; half for those the wingmen shot down
SPEED_BONUS = 500  # For a boss shot down within its par time. It falls to nothing at twice that time
SPEED_BONUS_STEP = 10
BOSS_PAR_TIMES: dict[BossKind, float] = {  # Seconds from when the boss has reached its place
    "beacon_carrier": 10.0,
    "asteroid_mining": 25.0,
    "moon_tower": 25.0,
    "hull_parasite": 30.0,
    "siege_mortar": 40.0,
}
DOME_PAR_TIMES = (20.0, 40.0, 60.0)  # Of the bosses of the stronghold, by room
MAX_SCORE_POPUPS = 12  # The oldest ones make room for new ones
