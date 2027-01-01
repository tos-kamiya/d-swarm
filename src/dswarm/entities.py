# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""What takes part in the game: the player, enemies, ships, bosses, shots, and the camera."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pyglet.math import Vec3

from dswarm.squadron import ATTACK_DAMAGE, PLAYER_MAX_HP, VOXEL_BURST_TIME
from dswarm.tuning import (
    ASTEROID_BOSS_APPROACH_TIME,
    BASE_SPEED,
    BLAST_MAX_RADIUS,
    BLAST_MIN_DURATION,
    BLAST_PACE,
    BONUS_POPUP_TIME,
    BOSS_PAR_TIMES,
    BOSS_SURROUND_MOVE_TIME,
    CHARGER_HOLD_DURATION,
    DOME_PAR_TIMES,
    FLEET_GUN_BEAM_DURATION,
    FLEET_GUN_BEAM_RANGE,
    FLEET_GUN_BEAM_SPEED,
    LASER_DURATION,
    MAX_LOCKONS,
    MAX_MISSILE_UPGRADES,
    MISSILE_CAPACITY,
    MISSILE_DAMAGE,
    MOON_TANK_RADIUS,
    SCORE_POPUP_TIME,
    SHAFT_SWEEP_CHARGE_TIME,
    SHAFT_SWEEP_FIRE_TIME,
    SHAFT_SWEEP_STEP,
    SHAFT_SWEEP_YAW,
    SPACE_BOSS_AHEAD,
    SPEED_BONUS,
    SPEED_BONUS_STEP,
    SPRINGER_HEIGHT,
    SPRINGER_HP,
    SPRINGER_INFLATE_TIME,
    SPRINGER_RADIUS,
    SQUAD_KINDS,
    START_S,
    STATION_HATCH_ARC_SPAN,
    STATION_HATCH_AXIAL_LEN,
    STATION_HATCH_MOUNT_RADIUS,
    STATION_HATCH_ROWS,
    STATION_RADIUS,
    STATION_SPLIT_HALF_ARC,
    STATION_SPLIT_INNER_RADIUS,
    STRONGHOLD_BOSS_ARC_RATIO,
    STRONGHOLD_ORBIT_SPEED,
    STRONGHOLD_VAULT_HEIGHT,
    STRONGHOLD_WALL_HEIGHT,
    SWEEP_CHARGE_TIME,
    SWEEP_FIRE_TIME,
    TOWER_BLADE_RADIUS,
    TOWER_STRIKE_CHARGE_TIME,
    TOWER_STRIKE_FIRE_TIME,
    TOWER_STRIKE_RADIUS,
    UPGRADE_LOCKONS,
    UPGRADE_MISSILES,
)

if TYPE_CHECKING:
    from typing import TypeAlias

    from dswarm.geometry import RayHit, RockFace
    from dswarm.wreck import HullMount


StageId = Literal["planet", "space", "asteroid", "moon", "fleet", "stronghold"]
ShipType = Literal["gunship", "repair_ship", "mining_ship", "carrier", "ironclad"]
TargetKind = Literal["enemy", "beacon", "turret", "boss", "boss_pod", "boss_rock"]
RoomShape = Literal["square", "dome", "shaft"]
StrongholdPhase = Literal["orbit", "descent", "cleared"]
ChargerState = Literal["rush", "hold", "lunge"]
CrabState = Literal["perched", "leaping"]
SentryState = Literal["peeking", "sortie", "returning", "parked", "swinging", "tailing", "escaping"]
TrapState = Literal["folded", "inflating", "leaping"]
EventKind = Literal[
    "laser",
    "lock",
    "missile",
    "hit",
    "scrape",
    "impact",
    "loss",
    "kill",
    "boss_kill",
    "blocked",
    "alarm",
    "mortar",
    "bomb",
    "siege_mortar",
]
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
HatchState = Literal["closed", "opening", "open", "launched"]
StationLane = Literal["bottom", "upper_left", "upper_right"]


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
    missile_upgrades: int = 0  # Spirals shot down since the last loss of the ship
    score: int = 0  # Total of all stages so far
    kills: int = 0
    beacons_destroyed: int = 0
    turrets_destroyed: int = 0  # Neither these nor the beacons are among the kills
    lap: int = 1
    in_choke_zone: bool = False
    section_name: str = "HIGH ORBIT"
    shadow_hit: RayHit | None = None
    obstacle_ahead_hit: RayHit | None = None

    @property
    def aim_yaw(self) -> float:
        """Yaw of the hull as it follows the guns, in radians."""
        return -self.aim_u * 0.28

    @property
    def max_lockons(self) -> int:
        """Return the size of a full salvo."""
        return MAX_LOCKONS + UPGRADE_LOCKONS * self.missile_upgrades

    @property
    def missile_capacity(self) -> int:
        """Return how many missiles can be ready at a time."""
        return MISSILE_CAPACITY + UPGRADE_MISSILES * self.missile_upgrades

    @property
    def lock_limit(self) -> int:
        """Return how many locks can be held: one for each missile that a salvo could launch now."""
        return min(self.max_lockons, self.missiles_ready)

    def upgrade_missiles(self) -> bool:
        """Raise the limits of locks and missiles, with the new missiles ready at once. False if they are at the top."""
        if self.missile_upgrades >= MAX_MISSILE_UPGRADES:
            return False
        self.missile_upgrades += 1
        self.missiles_ready += UPGRADE_MISSILES
        return True

    def lose_missile_upgrades(self) -> None:
        """Return to the limits of a new ship."""
        self.missile_upgrades = 0
        self.missiles_ready = min(self.missile_capacity, self.missiles_ready)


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
    """A destroyed supply carrier or spiral falling apart into voxels on the spot."""

    kind: str  # What was destroyed, for the shape: an Enemy.kind, "beacon", "turret", "tank", or "pod"
    facing: Vec3
    position: Vec3
    age: float = 0.0
    is_upgrade: bool = False  # Improves the missiles instead of repairing the player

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
    split_turn: float = 0.0  # Rotation while it opens, until the roads run across and upright
    split_seam_index: int = 0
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
    cut_group: int = 0  # 1 and 2: rings of small guns, 3 and 4: crossfire
    cut_rel_slice: int = 0  # Slice offset relative to cyl.split_seam_index (0..3)
    cut_side: int = 0  # -1 (-half_arc wall) or +1 (+half_arc wall)
    cut_radial: float = 0.0  # Distance from wedge central spine along the flat cut face (m)
    has_sight: bool = False  # Of the player, for a gun in the rows beside the boss of the fleet
    is_crossfire: bool = False  # At the end of a road through the split ship, which it sweeps
    host_pillar_id: int = 0  # Stronghold gun column that carries it
    notch_index: int = 0  # The notch of that column in which it is
    tower_id: int = 0  # Stronghold tower that carries it
    respawn_timer: float = 0.0  # Until a destroyed gun on the shaft wall is replaced
    emerge: float = 1.0  # Below 1 while a new gun on the shaft wall still comes out
    shot_down_by: Literal["", "player", "wingman"] = ""

    @property
    def squad_key(self) -> tuple[str, int, float] | None:
        """Return what all guns on its cut face, column, or tower have in common, or None for a gun elsewhere."""
        if self.cut_group > 0:
            return ("turret", self.cylinder_id, self.cut_group)
        if self.host_pillar_id > 0:
            return ("column", self.host_pillar_id, 0.0)
        return ("tower", self.tower_id, 0.0) if self.tower_id > 0 else None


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
    stake_face: RockFace  # Facet with its gravity stake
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
    whip_shots_left: int = 0  # Of each claw, in the current lash
    whip_aim: tuple[float, float] = (0.0, 0.0)  # Where the player was when the lash began
    pod_turn: int = -1  # Index of the pod whose turn it is to fire, for the last stronghold boss
    pod_turn_timer: float = 1.4  # Until the next salvo or the next turn
    pod_salvos_left: int = 0  # In the current turn
    reserve_pods: list[BossPod] = field(default_factory=list)  # Brought up once all pods are destroyed
    fight_time: float = 0.0  # Since it reached its place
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

    @property
    def speed_bonus(self) -> int:
        """Return the points for shooting it down now: all of them within the par time, and less and less after it."""
        par = DOME_PAR_TIMES[self.layer_index] if self.kind == "dome" else BOSS_PAR_TIMES[self.kind]
        share = max(0.0, min(1.0, 2.0 - self.fight_time / par))
        return round(SPEED_BONUS * share / SPEED_BONUS_STEP) * SPEED_BONUS_STEP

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


@dataclass(frozen=True, slots=True)
class WorldEvent:
    """Something that has happened in the current frame and can be heard."""

    kind: EventKind
    count: int = 1  # Of new locks or missiles
    pan: float = 0.0  # Left (-1) to right (+1) stereo placement


@dataclass(slots=True)
class ScorePopup:
    """Points of a target that the player has destroyed, shown for a moment at the place where it was seen."""

    points: int  # Or locks gained
    place: Vec3  # Relative to the camera (right, up, back), so that it does not rush past with the scenery
    is_bonus: bool = False  # For a whole squadron
    is_upgrade: bool = False  # Of the missiles
    is_speed: bool = False  # For a boss shot down quickly
    age: float = 0.0

    @property
    def progress(self) -> float:
        has_title = self.is_bonus or self.is_upgrade or self.is_speed
        return self.age / (BONUS_POPUP_TIME if has_title else SCORE_POPUP_TIME)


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
    """Telegraphed laser strike of a ground cannon of the moon, or of a gun or the last boss of the stronghold."""

    strike_id: int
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
    kind: str  # "flank", "swoop", "choke", "spiral", "charger", "chain", "bomber", "howitzer", "sentry", "tank", "springer", ...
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
    shot_down_by: Literal["", "player", "wingman"] = ""  # Empty also for one that got away or rammed a ship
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
    host_group: int = 0  # Row on the hull, hatch, battery, or ambush whose members earn a bonus together; 0 for none
    hatch_slot: int = 0
    # Place of a parked fighter on a cut face of the ship that splits, as for the guns there; a side of 0 for all others
    cut_rel_slice: int = 0
    cut_side: int = 0
    cut_radial: float = 0.0
    split_piece_id: int = 0
    hatch_launched: bool = False
    hatch_launch_age: float = 0.0
    crab_state: CrabState = "perched"
    surface_normal: Vec3 = field(default_factory=lambda: Vec3(0.0, 1.0, 0.0))
    crab_velocity: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    crab_leap_age: float = 0.0
    crab_visible_time: float = 0.0
    host_pillar_id: int = 0
    is_busy: bool = False  # A repair robot that hurries from one spot of its pillar to the next
    # The ones in an ambush wait on the floor, get behind the player, and overtake in the end; s is their distance ahead
    sentry_state: SentryState = "peeking"
    ambush_slot: int = 0
    last_position: Vec3 | None = None  # In the previous step, while active
    velocity: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))  # Measured, for its wreck

    @property
    def center(self) -> Vec3:
        """Return the point to aim at."""
        return self.position

    @property
    def is_visible(self) -> bool:
        """Return True if it is to be drawn. One that still waits on the floor cannot be aimed at."""
        return self.alive and (self.active or self.sentry_state == "parked")

    @property
    def squad_key(self) -> tuple[str, int, float] | None:
        """Return what all ships of its squadron have in common, or None for a kind that comes on its own."""
        if self.host_group > 0:
            return (self.kind, self.host_cylinder_id, self.host_group)
        return (self.kind, self.formation_id, self.trigger_s) if self.kind in SQUAD_KINDS else None

    @property
    def is_entering(self) -> bool:
        """Return True while it still sweeps into place, too fast for a shot at where it is now."""
        if self.kind == "charger":
            return self.charger_state == "rush"
        return self.kind in ("flank", "swoop", "choke", "ambush") and self.entry_t < 1.0


@dataclass(slots=True, kw_only=True)
class MoonTank(Enemy):
    """Lunar autocannon unit. Tanks patrol the ground and the infantry guard holds its rooftop."""

    enemy_id: int
    kind: str = "tank"
    trigger_s: float = 0.0
    base_s: float = 0.0
    s: float = 0.0
    u: float = 0.0
    v: float = 0.0
    spawn_u: float = 0.0
    spawn_v: float = 0.0
    target_u: float = 0.0
    target_v: float = 0.0
    close_speed: float = 0.0
    position: Vec3
    radius: float = MOON_TANK_RADIUS
    hp: int = 1
    max_hp: int = 1
    active: bool = True
    fire_timer: float = 0.75
    number: int  # Counted from 1 among the tanks. Varies their timing and spread
    plant_id: int
    anchor_x: float
    anchor_z: float
    orbit_radius: float
    orbit_angle: float
    orbit_speed: float
    burst_left: int = 0
    burst_timer: float = 0.0
    walk_phase: float = 0.0
    is_boss_escort: bool = False
    aim_player: bool = True

    @property
    def center(self) -> Vec3:
        """Return the middle of the hull, as the position is on the ground."""
        return self.position + self.surface_normal * (self.radius if self.kind == "infantry" else 0.55)

    @property
    def muzzle(self) -> Vec3:
        """The infantry carries its gun at chest height."""
        if self.kind == "infantry":
            return self.center + self.surface_normal * 0.15 + self.facing * 1.45
        return self.position + self.surface_normal * 0.82 + self.facing * 0.85


@dataclass(slots=True, kw_only=True)
class SpringTrap(Enemy):
    """A gas bag with pleated sides that lies in wait on the ground of the moon and jumps at the player.

    It is there from the start of the stage, and has no place on the flight path. Its position is that of its foot.
    """

    enemy_id: int
    kind: str = "springer"
    trigger_s: float = 0.0
    base_s: float
    s: float
    u: float
    v: float = 0.0
    spawn_u: float = 0.0
    spawn_v: float = 0.0
    target_u: float = 0.0
    target_v: float = 0.0
    close_speed: float = 0.0
    position: Vec3
    radius: float = SPRINGER_RADIUS
    hp: int = SPRINGER_HP
    max_hp: int = SPRINGER_HP
    active: bool = True
    home: Vec3  # Where it lies in wait
    home_normal: Vec3
    trap_state: TrapState = "folded"
    state_age: float = 0.0
    leap_velocity: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))

    @property
    def stretch(self) -> float:
        """Return its height relative to that of the model, which tells how much gas is in the bag."""
        if self.trap_state == "folded":
            return 0.30
        if self.trap_state == "inflating":
            return 0.30 + 0.50 * min(1.0, self.state_age / SPRINGER_INFLATE_TIME) ** 2
        leaked = min(0.5, 0.6 * max(0.0, self.state_age - 0.8))
        return 1.15 - 0.35 * math.exp(-4.0 * self.state_age) * math.cos(16.0 * self.state_age) - leaked

    @property
    def girth(self) -> float:
        """Return its width relative to that of the model: the pleats spread out when they are pressed flat."""
        return 1.0 + 0.18 * max(0.0, 1.0 - self.stretch)

    @property
    def center(self) -> Vec3:
        """Return the middle of the bag."""
        return self.position + self.surface_normal * (0.5 * SPRINGER_HEIGHT * self.stretch)

    def rearm(self) -> None:
        """Put it back in its place."""
        self.alive = True
        self.active = True
        self.hp = self.max_hp
        self.position = self.home
        self.surface_normal = self.home_normal
        self.trap_state = "folded"
        self.state_age = 0.0
        self.last_position = None


@dataclass(frozen=True, slots=True)
class StrikeBeamGeometry:
    """Resolved 3D geometry of a lunar tower laser beam clipped against crater walls and ground."""

    plane_hit: Vec3 | None
    beam_end: Vec3
    terrain_hit: RayHit | None = None
    reaches_player_plane: bool = True


_shot_ids = itertools.count(1)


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
    shot_id: int = field(default_factory=lambda: next(_shot_ids))


@dataclass(slots=True)
class RoomSweep:
    """Stronghold boss attack that sweeps the whole room; only a pillar in between protects the player."""

    age: float = 0.0
    hit_player: bool = False
    beams: list[tuple[Vec3, Vec3]] = field(default_factory=list)
    wingmen_sent: bool = False  # Whether the wingmen have been told where to hide
    ambush_tower_id: int = 0  # Tower whose sentries take off when the boss fires; 0 for none

    @property
    def is_firing(self) -> bool:
        return self.age >= SWEEP_CHARGE_TIME

    @property
    def is_done(self) -> bool:
        return self.age >= SWEEP_CHARGE_TIME + SWEEP_FIRE_TIME

    @property
    def charge_progress(self) -> float:
        return min(1.0, self.age / SWEEP_CHARGE_TIME)


@dataclass(slots=True)
class ShaftSweep:
    """Attack of the guns on the shaft wall: they sweep one level after another, from the top down."""

    levels: list[tuple[StationTurret, ...]]  # From the top down
    age: float = 0.0
    hit_player: bool = False

    @property
    def is_done(self) -> bool:
        last_start = (len(self.levels) - 1) * SHAFT_SWEEP_STEP
        return self.age >= last_start + SHAFT_SWEEP_CHARGE_TIME + SHAFT_SWEEP_FIRE_TIME

    def charge_progress(self, level: int) -> float:
        """Return how far a level has charged, from 0 to 1."""
        return max(0.0, min(1.0, (self.age - level * SHAFT_SWEEP_STEP) / SHAFT_SWEEP_CHARGE_TIME))

    def time_to_fire(self, level: int) -> float:
        """Return the seconds until a level fires, negative once it does."""
        return level * SHAFT_SWEEP_STEP + SHAFT_SWEEP_CHARGE_TIME - self.age

    def is_firing(self, level: int) -> bool:
        return -SHAFT_SWEEP_FIRE_TIME < self.time_to_fire(level) <= 0.0

    def yaw(self, level: int) -> float:
        """Return how far the beams of a level are turned from straight inward. The levels take turns in direction."""
        progress = max(0.0, min(1.0, -self.time_to_fire(level) / SHAFT_SWEEP_FIRE_TIME))
        return (2.0 * progress - 1.0) * SHAFT_SWEEP_YAW * (1.0 if level % 2 == 0 else -1.0)


@dataclass(frozen=True, slots=True)
class ShaftBeam:
    """Laser of a gun in a sweep of the shaft or the crossing. While it charges, it only shows where it will start."""

    gun_id: int
    start: Vec3
    end: Vec3
    charge: float | None  # From 0 to 1, or None when it fires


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


@dataclass(slots=True)
class CameraState:
    """Smoothed behind-and-above camera state."""

    position: Vec3
    target: Vec3
    up: Vec3
    smooth_u: float = 0.0
    smooth_v: float = 0.0


SupplyCarrier: TypeAlias = Enemy | Beacon | StationTurret | BossPod
Target: TypeAlias = SupplyCarrier | BossRock | DomeBoss  # Whatever the squadron can shoot
