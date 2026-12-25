# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3

from dswarm.cover import (
    arc_ahead,
    cover_between,
    find_clear_offset,
    point_hits_cover,
    tower_exit_shift,
)
from dswarm.enemies import EnemyMotion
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
    TowerBladeLaser,
    TowerLaserStrike,
    VoxelBurst,
)
from dswarm.geometry import (
    MOON_RIDGE_WALL_THRESHOLD,
    Obstacle,
    PlanetSurface,
    RayHit,
    build_moon_crater_ridges,
    build_moon_plants,
    build_prototype_obstacles,
    compute_rock_surface_pose,
    moon_ridges_elevation,
    moon_terrain_height,
    moon_terrain_normal,
    point_hits_obstacle,
    ray_cylinder_intersect,
    raycast_moon_terrain,
    rock_surface_distance,
)
from dswarm.placement import (
    build_asteroid_enemies,
    build_asteroid_meteors,
    build_fleet_boss,
    build_fleet_formation,
    build_moon_enemies,
    build_moon_tanks,
    build_moon_tower_boss,
    build_planet_enemies,
    build_planet_turrets,
    build_repair_pillars,
    build_siege_mortar_boss,
    build_space_beacons,
    build_space_enemies,
    build_space_wingmen,
    build_station_cylinders,
    build_station_enemies,
    build_station_hatches,
    build_station_split_pieces,
    build_station_turrets,
    build_stronghold_layers,
    build_v_wingmen,
    closest_point_to_split_piece,
    station_hull_radius_at,
)
from dswarm.planet import (
    ENTRY_AIM_SHAKE,
    ENTRY_STEER_LAG,
    ENTRY_STEER_LOSS,
    entry_buffet_velocity,
    entry_turbulence,
)
from dswarm.poses import (
    enemy_orientation,
    leech_placement,
    tower_part_placement,
    turret_placement,
    worn_tint,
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
from dswarm.stages.asteroid import AsteroidStage
from dswarm.stages.fleet import FleetStage
from dswarm.stages.moon import MoonStage
from dswarm.stages.planet import PlanetStage
from dswarm.stages.space import SpaceStage
from dswarm.stages.stronghold import StrongholdStage, sample_stronghold_frame
from dswarm.tuning import (
    AIM_AHEAD_DIST,
    AIM_MOVE_LEAD_X,
    AIM_MOVE_LEAD_Y,
    AIM_RETURN_TIME,
    AIM_STICK_DEFLECT_X,
    AIM_STICK_DEFLECT_Y,
    ASTEROID_BOSS_LOOP_S,
    BASE_SPEED,
    BOSS_SURROUND_DELAY,
    BOSS_SURROUND_MOVE_TIME,
    BOSS_SURROUND_PLANET,
    BOSS_SURROUND_STRONGHOLD,
    CAMERA_ABOVE_OFFSET,
    CAMERA_BACK_DIST,
    CAMERA_LOOK_AHEAD,
    CAMERA_LOOK_DOWN_OFFSET,
    CHOKE_WIDTH_THRESHOLD,
    END_MARGIN_S,
    LAUNCHED_BEACON_TINT,
    LOCKON_FRAME_DIST,
    METEOR_CONTACT_RADIUS,
    MOON_BOSS_SWAY_AMP,
    MOON_BOSS_SWAY_SPEED,
    MOON_BOSS_TRIGGER_S,
    MOON_CAMERA_CLEARANCE,
    MOON_FLOOR_CLEARANCE,
    MOON_GENERATOR_SPIN,
    MOON_TOWER_EMITTER_HEIGHT,
    OUTWARD_FLARE_RAD,
    PLANET_ENTRY_END,
    PLAYER_MAX_PLANAR_OFFSET,
    PLAYER_RADIUS,
    PLAYER_STRAFE_SPEED,
    REPAIR_DOCK_OFFSET,
    SIEGE_BOSS_CORE_HEIGHT,
    SIEGE_STANDOFF_Z,
    SPACE_BOSS_LOOP_FRAC,
    SPACE_CAMERA_ABOVE_OFFSET,
    SPACE_CAMERA_BACK_DIST,
    SPACE_CAMERA_LOOK_DOWN_OFFSET,
    SPACE_RING_RADIUS,
    STAGE_ORDER,
    START_S,
    STATION_HULL_CLEARANCE,
    STATION_SPLIT_SLICE_COUNT,
    STRONGHOLD_BOSS_SHAPES,
    STRONGHOLD_CHASE_FORM_TIME,
    STRONGHOLD_CHASE_U_LIMITS,
    STRONGHOLD_CHASE_V_SCALE,
    STRONGHOLD_DESCENT_SPEED,
    STRONGHOLD_ORBIT_HEIGHT,
    STRONGHOLD_ORBIT_RADIUS,
    SUPPLY_MARK_AHEAD,
    SUPPLY_MARK_ASIDE,
    SUPPLY_MARK_DELAY,
    SUPPLY_NEW_MARK_AHEAD,
    VIEW_SWITCH_TIME,
    WINGMAN_GHOST_BEHIND,
    WINGMAN_MAX_PLANAR_OFFSET,
    WRECK_BLAST_COLOR,
    WRECK_BLAST_TIME,
)
from dswarm.weapons import Weapons, compute_lockon_frame, is_aiming
from dswarm.wreck import (
    WRECK_MAX_SPEED,
    WRECK_SEQUENCES,
    WRECK_SLOWDOWN,
    Wreck,
    beacon_orientation,
    carrier_orientation,
    facing_orientation,
    generator_orientation,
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
        Wingman,
    )
    from dswarm.geometry import CraterRidge, MoonPlant
    from dswarm.input import InputState
    from dswarm.rail import RailPath
    from dswarm.squadron import DamageCause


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
        self.rng = random.Random(seed)  # Lunar terrain; a fixed seed repeats it  # noqa: S311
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
        self.enemy_motion = EnemyMotion(self)
        self.weapons = Weapons(self)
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
        self.prev_fire: tuple[bool, frozenset[str]] = (False, frozenset())
        self.laser_sight_locked: bool = False
        self._reset_effects()
        self._reset_boss_progress()
        self._place_scenery()
        self._create_stages()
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
        self.fleet_guns_fired = False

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
        self.asteroid_evade_start_u: float = 0.0
        self.asteroid_evade_start_v: float = 0.0
        # Moon
        self.moon_tower_active: bool = False
        self.moon_boss_engaged: bool = False
        self.moon_boss_tanks_spawned: bool = False
        self.moon_boss_age: float = 0.0
        self.moon_cleared: bool = False
        self.moon_blade_laser: TowerBladeLaser | None = None
        self.player_in_crater_cover: bool = False
        self.triggered_ridge_ids: set[int] = set()
        self.next_strike_id: int = 1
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
        self.station_cyl_by_id: dict[int, StationCylinder] = {c.cylinder_id: c for c in self.station_cylinders}
        self.station_split_pieces: list[StationSplitPiece] = (
            build_station_split_pieces(self.station_cylinders) if stage == "fleet" else []
        )
        self.station_hatches: list[StationHatch] = (
            build_station_hatches(self.station_cylinders) if stage == "fleet" else []
        )

        # Lunar crater rim walls and unarmed valley plants
        self.crater_ridges: list[CraterRidge] = build_moon_crater_ridges(self.rail, self.rng) if stage == "moon" else []
        self.moon_plants: list[MoonPlant] = (
            build_moon_plants(self.rail, self.crater_ridges, self.rng) if stage == "moon" else []
        )

        self.obstacles: list[Obstacle] = build_prototype_obstacles(self.rail) if stage == "planet" else []
        self.meteors: list[CrossingMeteor] = build_asteroid_meteors(self.rail) if stage == "asteroid" else []
        self.meteor_by_id: dict[int, CrossingMeteor] = {m.meteor_id: m for m in self.meteors}

    def _create_stages(self) -> None:
        """Start the rules of the single stages. All of them are there, but do nothing in the other stages."""
        self.space_stage = SpaceStage(self)
        self.asteroid_stage = AsteroidStage(self)
        self.moon_stage = MoonStage(self)
        self.fleet_stage = FleetStage(self)
        self.stronghold_stage = StrongholdStage(self)
        self.planet_stage = PlanetStage(self)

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
            self.stronghold_stage.begin_stronghold_entry()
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
        self.update_player_frame(start_frame)
        self.moon_stage.update_moon_cover()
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
        self._kills_until_supply = self.rng.randint(*SUPPLY_FIRST_KILLS)
        self.repair_wingman: Wingman | None = None  # The one falling apart next to the player
        self.wingmen_left = self.squadron.wingmen
        full_squadron = build_v_wingmen() if self.stage in ("planet", "moon", "stronghold") else build_space_wingmen()
        self.wingmen: list[Wingman] = full_squadron[: self.wingmen_left]
        self.boss_surrounded = False  # Planet and stronghold; the lunar tower has its own surround
        self.surround_center = Vec3(0.0, 0.0, 0.0)
        self._surround_timer = 0.0
        # Target Planet
        self.turbulence = 0.0  # Atmospheric entry intensity in [0, 1]
        self.entry_end_s = planet_course_s(self.rail, PLANET_ENTRY_END) if self.planet is not None else 0.0
        self._steer_u = 0.0  # Actual strafe velocity, which lags behind the stick during the entry
        self._steer_v = 0.0
        self.planet_cleared = False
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
        self.cover_layer_idx = -1  # Room that the current obstacles belong to
        self.falling_guns: list[FallingGun] = []
        self._chase_weight = 0.0  # 1 in the wide V of a chase, 0 in the narrow one of the dives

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
        if self.fleet_stage.fleet_boss_engaged and self.active_boss is not None:
            self.player.section_name = f"BOSS: {self.active_boss.name}"

        self._frame = frame
        self.turbulence = entry_turbulence(frame.position.y) if self.stage == "planet" else 0.0
        if self.stage == "planet" and self.player.s < self.entry_end_s:
            self.planet_stage.update_entry_debris()
        self._steer_player(dt, inp, frame)
        self._update_aim(dt, inp)
        self._update_attitude(dt, inp)

        self.asteroid_stage.update_meteors(dt)
        self.asteroid_stage.update_meteor_dodge_slip(dt, inp)
        self._update_formation(frame, dt)
        self.update_player_frame(frame)
        if self.fleet_stage.fleet_boss_engaged:
            self.fleet_stage.regrow_fleet_hull_units()  # Before the turret update, which moves them to their current spots
        if self.stage == "stronghold":
            self.stronghold_stage.update_tower_turrets(dt)
        else:
            self.fleet_stage.update_station_turrets(dt)
        self.fleet_stage.update_fleet_boss(dt)
        self.fleet_stage.update_fleet_guns(dt)
        self.moon_stage.update(dt)
        self.planet_stage.update_siege_mortar(dt)
        self.stronghold_stage.update(dt, frame)
        self.space_stage.update_space_boss(dt, frame)
        self.asteroid_stage.update_asteroid_boss(dt, frame)
        self.enemy_motion.update_enemies(dt)
        self.enemy_motion.measure_enemy_velocities(dt)
        self._update_beacons(dt)
        self.asteroid_stage.update_boss_rocks(dt)
        self.weapons.update_player_weapons(dt, inp)

        self._check_player_collisions(frame)
        self._update_debrief(dt)
        self.weapons.update_wingman_fire(dt)
        self.weapons.update_projectiles(dt)
        self.weapons.update_missiles(dt)
        self.weapons.update_lasers(dt)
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
        self.weapons.reload_missiles(dt)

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
            self.fleet_stage.update_fleet_pace(dt)
        elif self.stage == "planet":
            self.planet_stage.update_planet_pace(dt)
        else:
            blend = min(1.0, dt * 6.0)
            self.player.speed += (target_speed - self.player.speed) * blend

    def _advance_along_course(self, dt: float) -> RailFrame:
        """Move the squadron along its course and return the frame there."""
        if self.stage == "stronghold":
            return self.stronghold_stage.advance_stronghold_path(dt)
        if self.stage == "moon" and (self.moon_boss_engaged or self.player.s >= MOON_BOSS_TRIGGER_S):
            return self.moon_stage.advance_to_moon_boss(dt)
        return self._advance_on_rail(dt)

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
        for voxel_burst in self.voxel_bursts:
            voxel_burst.position = voxel_burst.position + shift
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
        self.triggered_ridge_ids.clear()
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
        has_manual_aim = is_aiming(inp)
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

    def _update_formation(self, frame: RailFrame, dt: float) -> None:
        """Update stage-specific formation: fixed 2x circle in space, gentle V-chevron, or 6-way boss surround."""
        if self.stage == "moon" and self.moon_boss_engaged:
            self.moon_stage.update_moon_boss_surround_formation(frame, dt)
            return
        if self.stage in ("planet", "moon", "stronghold"):
            previous = [wm.position for wm in self.wingmen]
            self._update_v_formation(frame, dt)
            if self.stage != "moon" and dt > 0.0:
                self._update_boss_surround(frame, dt, previous)
                self.stronghold_stage.update_wingman_hiding(dt, previous)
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
                shift_u, shift_v = self.fleet_stage.repair_pillar_evasion(wm)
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
            return self.planet_stage.siege_engaged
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
                position = self.stronghold_stage.steer_around_cover(wm, position, dt, surrounding=surrounding)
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

    def _update_v_formation(self, frame: RailFrame, dt: float) -> None:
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

    def update_player_frame(self, frame: RailFrame) -> None:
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
                        s_dist, qu, qv, nu, nv = closest_point_to_split_piece(piece, self.player.u, self.player.v)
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

    def damage_target(self, target: Target, *, damage: int, from_wingman: bool) -> None:
        if isinstance(target, Enemy):
            self._apply_damage_to_enemy(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, Beacon):
            self._apply_damage_to_beacon(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, StationTurret):
            self._apply_damage_to_turret(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, BossRock):
            self.asteroid_stage.apply_damage_to_boss_rock(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, MoonTank):
            self.moon_stage.apply_damage_to_moon_tank(target, damage=damage)
        elif isinstance(target, DomeBoss):
            self._apply_damage_to_boss(target, damage=damage, from_wingman=from_wingman)
        else:
            self._apply_damage_to_boss_pod(target, damage=damage, from_wingman=from_wingman)

    def _apply_damage_to_turret(self, turret: StationTurret, *, damage: int, from_wingman: bool) -> None:
        turret.hp -= damage
        if turret.hp <= 0:
            turret.alive = False
            self.player.turrets_destroyed += 1
            pts = 340 if turret.is_heavy else 180
            self.player.score += pts if not from_wingman else pts // 2
            self.bursts.append(BurstEffect(position=turret.position, color=(1.0, 0.58, 0.22, 1.0)))
            # The supply carrier falls apart into voxels, and the guns of the shaft drop down it in one piece
            falls_down = self.stage == "stronghold" and self.cover_layer_idx == 2  # noqa: PLR2004
            if not falls_down and (turret is not self.supply_carrier or self.stage_cleared):
                shape, foot, orientation, tint = turret_placement(turret)
                self.add_wreck(shape, foot, orientation, Vec3(0.0, 0.0, 0.0), tint=tint)
                self.fleet_stage.mount_last_wreck_on_hull(turret.cylinder_id, turret.split_piece_id)
            self.count_kill(turret, turret.normal)
        else:
            self.bursts.append(BurstEffect(position=turret.position, duration=0.18, color=(0.55, 0.95, 1.0, 1.0)))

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
                    self.add_wreck("moon_tower", self.moon_tower_base, Mat4(), Vec3(0.0, 0.0, 0.0))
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
                    self.asteroid_stage.add_mining_wreck(pod, boss, burst)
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
                    self.asteroid_stage.add_mining_wreck(pod, boss, burst)
                    if pod.pod_kind == "mining_robot":
                        self.asteroid_stage.spawn_mining_robot_crabs(pod.position)
                    boss.hp = sum(
                        max(0, u.hp) for u in boss.pods if u.alive and u.pod_kind in ("mining_robot", "mass_driver")
                    )
                    if boss.hp <= 0:
                        boss.alive = False
                        self.asteroid_cleared = True
                        self.asteroid_clear_age = 0.0
                        cur_f = self.rail.sample(self.player.s)
                        rel_ast = boss.asteroid_pos - cur_f.position
                        self.asteroid_evade_start_u = rel_ast.dot(cur_f.right)
                        self.asteroid_evade_start_v = rel_ast.dot(cur_f.up)
                        # Veer away from whichever side the giant asteroid currently sits on
                        self.asteroid_evade_sign = -1.0 if self.asteroid_evade_start_u >= 0.0 else 1.0
                        self.player.score += 1500
                        for rem in boss.pods:
                            if rem.alive:
                                rem.alive = False
                                burst = BurstEffect(rem.position, duration=0.42, color=(0.50, 0.95, 1.0, 1.0))
                                self.bursts.append(burst)
                                self.asteroid_stage.add_mining_wreck(rem, boss, burst)
                        for rock in self.boss_rocks:
                            if rock.alive:
                                rock.alive = False
                                self.bursts.append(
                                    BurstEffect(position=rock.position, duration=0.42, color=(1.0, 0.64, 0.26, 1.0))
                                )
            elif boss is not None and boss.alive and boss.kind == "siege_mortar":
                self.player.score += 300 if not from_wingman else 150
                shape = "siege_reserve" if pod.pod_kind == "reserve_mortar" else "siege_mortar"
                self.add_wreck(shape, pod.position, Mat4(), Vec3(0.0, 0.0, 0.0), tint=worn_tint(pod))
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
                self.add_generator_wreck(pod, boss, drift)
                if not boss.has_active_barrier and not boss.barrier_broken:
                    boss.barrier_broken = True
                    boss.beacon_launch_timer = 0.85
                    self.bursts.append(BurstEffect(position=boss.position, duration=0.70, color=(0.55, 0.98, 1.0, 1.0)))
            else:
                self.player.score += 250 if not from_wingman else 120
                self.bursts.append(BurstEffect(position=pod.position, duration=0.45, color=(1.0, 0.65, 0.22, 1.0)))
                if pod is not self.supply_carrier or self.stage_cleared:  # That one falls apart into voxels on the spot
                    self.stronghold_stage.add_stronghold_wreck(
                        "boss_pod", pod.position, self.facing_player_orientation(pod.position), worn_tint(pod)
                    )
                self.count_kill(pod, self.player.forward * -1.0)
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
                        self.stronghold_stage.add_stronghold_wreck(
                            "boss_pod", pod.position, self.facing_player_orientation(pod.position), worn_tint(pod)
                        )
            self.bursts.append(BurstEffect(position=boss.position, duration=0.65, color=(1.0, 0.35, 0.22, 1.0)))
            if boss.kind == "dome":
                self.stronghold_stage.add_stronghold_wreck(
                    STRONGHOLD_BOSS_SHAPES[boss.layer_index],
                    boss.position,
                    self.stronghold_stage.stronghold_boss_orientation(boss),
                    (1.0, 1.0, 1.0),
                )
            self.tower_strikes.clear()

            if boss.kind == "beacon_carrier":
                self.space_cleared = True
                p = self.player
                self.add_wreck(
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
                self.add_wreck("leech", *leech_placement(boss), Vec3(0.0, 0.0, 0.0))
                host = next((c for c in self.station_cylinders if c.carries_boss), None)
                self.fleet_stage.mount_last_wreck_on_hull(host.cylinder_id if host is not None else 0)
            elif boss.kind == "siege_mortar":
                self.projectiles = [proj for proj in self.projectiles if proj.friendly]
                # All of the fortress falls into the shaft, which it opens to the squadron
                ground = boss.position - Vec3(0.0, SIEGE_BOSS_CORE_HEIGHT, 0.0)
                self.add_wreck("siege_fortress", ground, Mat4(), Vec3(0.0, 0.0, 0.0))
                self.add_wreck("siege_core", boss.position, Mat4(), Vec3(0.0, 0.0, 0.0))
            elif self.stronghold_layer_idx + 1 < len(self.stronghold_layers):
                self.stronghold_layer_idx += 1
                self.stronghold_phase = "descent"
                self.stronghold_stage.spawn_descent_gauntlet(self.stronghold_layer_idx)
            else:
                self.stronghold_phase = "cleared"
                self.stronghold_cleared = True
        else:
            color = (0.55, 0.95, 1.0, 1.0) if not from_wingman else (0.55, 0.95, 0.72, 1.0)
            self.bursts.append(BurstEffect(position=boss.position, duration=0.18, color=color))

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
            self.count_kill(beacon, self.player.forward * -1.0)
        else:
            self.bursts.append(BurstEffect(position=beacon.position, duration=0.20, color=(0.55, 0.95, 1.0, 1.0)))

    def count_kill(self, source: SupplyCarrier, facing: Vec3) -> None:
        """Count an enemy shot down, and repair the player at once if it was the marked supply carrier."""
        if self.stage_cleared or self.mission_failed:
            return
        if source is not self.supply_carrier:
            self._kills_until_supply -= 1
            return
        self.supply_carrier = None
        self._kills_until_supply = self.rng.randint(*SUPPLY_KILLS)
        self._supply_mark_delay = SUPPLY_INTERVAL
        self.supplies_taken += 1
        max_hp = 1 if isinstance(source, MoonTank) else 2 if isinstance(source, Beacon) else source.max_hp
        p = self.player
        p.hp = min(p.max_hp, p.hp + (SUPPLY_HEAL_SMALL if max_hp <= 1 else SUPPLY_HEAL))
        self.voxel_bursts.append(VoxelBurst(kind=_supply_kind(source), facing=facing, position=source.position))

    def update_supply_carrier(self, dt: float) -> None:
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
                and not self.fleet_stage.is_enemy_occluded_by_station(enemy)
                and not (enemy.host_meteor_id > 0 and self.enemy_motion.is_enemy_occluded_by_meteor(enemy))
            ):
                yield enemy
        for beacon in self.beacons:
            if beacon.alive and ("beacon", beacon.beacon_id) not in chased:
                yield beacon
        for turret in self.turrets:
            if (
                turret.alive
                and ("turret", turret.turret_id) not in chased
                and self.weapons.is_turret_visible_to_player(turret)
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
            self.count_kill(enemy, enemy.facing)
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
            self.update_player_frame(frame)
            self.damage_player_by_collision("obstacle")

        for beacon in self.beacons:
            if not beacon.alive:
                continue
            if (self.player.world_pos - beacon.position).length() <= beacon.radius + PLAYER_RADIUS:
                beacon.alive = False
                self.bursts.append(BurstEffect(position=beacon.position, color=(1.0, 0.55, 0.20, 1.0)))
                if beacon.is_launched:
                    self.damage_player("beacon")
                else:
                    self.damage_player_by_collision("beacon")

        for rock in self.boss_rocks:
            if not rock.alive:
                continue
            if (self.player.world_pos - rock.position).length() <= rock.radius + PLAYER_RADIUS:
                rock.alive = False
                self.bursts.append(BurstEffect(position=rock.position, color=(1.0, 0.58, 0.24, 1.0)))
                self.damage_player("thrown rock")

        for enemy in self.enemies:
            if not enemy.alive or not enemy.active:
                continue
            if enemy.kind == "repair_bot":
                continue  # Harmless by itself; only its pillar can hurt
            if (self.player.world_pos - enemy.position).length() <= enemy.radius + PLAYER_RADIUS:
                enemy.alive = False
                self.bursts.append(BurstEffect(position=enemy.position, color=(1.0, 0.36, 0.16, 1.0)))
                self.damage_player(f"{enemy.kind} ram")

        if self.stage == "moon":
            px, py, pz = self.player.world_pos.x, self.player.world_pos.y, self.player.world_pos.z
            terrain_y = moon_terrain_height(px, pz, self.crater_ridges)
            ridge_lift = moon_ridges_elevation(px, pz, self.crater_ridges)
            # Colliding into a raised crater-rim terrain wall damages and lifts the ship over the crest
            if ridge_lift >= 2.2 and py - PLAYER_RADIUS <= terrain_y:  # noqa: PLR2004
                self.player.v = max(self.player.v + 1.6, (terrain_y + MOON_FLOOR_CLEARANCE) - frame.position.y)
                self.player.v = min(frame.v_half - PLAYER_RADIUS, self.player.v)
                self.player.offset_v = self.player.v - self.player.base_v
                self.update_player_frame(frame)
                self.damage_player_by_collision("ridge")
            else:
                # Prevent diving below the lunar basin floor
                min_v = (terrain_y + MOON_FLOOR_CLEARANCE) - frame.position.y
                if self.player.v < min_v:
                    self.player.v = min(frame.v_half - PLAYER_RADIUS, min_v)
                    self.player.offset_v = self.player.v - self.player.base_v
                    self.update_player_frame(frame)

        for piece in self.station_split_pieces:
            if not (piece.s_start - 1.0 <= self.player.s <= piece.s_end + 1.0):
                continue
            signed_dist, _qu, _qv, nu, nv = closest_point_to_split_piece(piece, self.player.u, self.player.v)
            if signed_dist < PLAYER_RADIUS:
                push = (PLAYER_RADIUS - signed_dist) + 0.45
                self.player.u += nu * push
                self.player.v += nv * push
                self.player.u = max(-frame.u_half + PLAYER_RADIUS, min(frame.u_half - PLAYER_RADIUS, self.player.u))
                self.player.v = max(-frame.v_half + PLAYER_RADIUS, min(frame.v_half - PLAYER_RADIUS, self.player.v))
                self.player.offset_u = self.player.u - self.player.base_u
                self.player.offset_v = self.player.v - self.player.base_v
                self.update_player_frame(frame)
                self.damage_player_by_collision("hull")

        self.fleet_stage.check_repair_pillar_collisions(frame)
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
                self.update_player_frame(frame)
                self.apply_ship_jolt(push_dir, strength=0.85)
                self.damage_player_by_collision("meteor")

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
        self.update_player_frame(frame)
        if self.player.collision_timer <= 0.0:
            self.apply_ship_jolt(push, strength=0.7)
        if self.sweep_pause is None:  # Touching a pillar while looking for the way out is harmless
            self.damage_player_by_collision("pillar")

    def apply_ship_jolt(self, impulse_dir: Vec3, *, strength: float = 0.65) -> None:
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
        self.update_player_frame(self._frame)

    def damage_player(self, source: str) -> None:
        """Take a heavy hit from an enemy attack."""
        if self.player.invuln_timer > 0.0 or self.stage_cleared:
            return
        self.player.invuln_timer = ATTACK_INVULN_TIME
        self._lose_hp(ATTACK_DAMAGE, "attack", source)

    def damage_player_by_collision(self, source: str) -> None:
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
        self.fleet_guns_fired = False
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
            p_cyl = self.station_cyl_by_id.get(piece.cylinder_id)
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
                host = self.meteor_by_id.get(enemy.host_meteor_id)
                if host is not None:
                    pos, normal, tangent = compute_rock_surface_pose(
                        host.position, host.rot_x, host.rot_y, host.scale, enemy.host_face_index
                    )
                    enemy.position = pos
                    enemy.surface_normal = normal
                    enemy.facing = tangent
                    continue
                host_cyl = self.station_cyl_by_id.get(enemy.host_cylinder_id)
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
            self.asteroid_evade_start_u = 0.0
            self.asteroid_evade_start_v = 0.0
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

    def predict_player_position(self, flight_time: float, du: float = 0.0, dv: float = 0.0) -> Vec3:
        """Return where the player will be after flight_time seconds if it holds its place on the screen."""
        s = self.player.s + self.player.speed * flight_time
        return self.rail.sample(s).to_world(self.player.u + du, self.player.v + dv)

    def wingman_ghosting(self, wingman: Wingman) -> float:
        """Return how see-through a wingman is drawn: 1 behind the player in V formation, 0 beside or ahead of it."""
        if self.stage in ("space", "asteroid", "fleet"):
            return 0.0  # Ring formation, in one plane with the player
        behind = -(wingman.position - self.player.world_pos).dot(self.player.forward)
        near, far = WINGMAN_GHOST_BEHIND
        return max(0.0, min(1.0, (behind - near) / (far - near)))

    def _update_bursts(self, dt: float) -> None:
        self.fleet_stage.carry_effects_on_hulls()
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
                    self.mount_on_asteroid(burst)
                if wreck.hull_mount is not None:
                    self.fleet_stage.mount_on_hull(burst, wreck.hull_mount.cylinder_id, wreck.hull_mount.piece_id)
                self.bursts.append(burst)
        self.wrecks = [wreck for wreck in self.wrecks if not wreck.is_over]

    def _add_enemy_wreck(self, enemy: Enemy) -> None:
        shape = wreck_shape(enemy.kind)
        self.add_wreck(shape, enemy.position, enemy_orientation(enemy), _wreck_velocity(enemy))
        is_attached = (
            enemy.kind == "repair_bot"
            or (enemy.kind == "hatch_drone" and not enemy.hatch_launched)
            or (enemy.kind == "crab" and enemy.crab_state == "perched")
        )
        if is_attached:
            self.fleet_stage.mount_last_wreck_on_hull(enemy.host_cylinder_id)

    def _add_beacon_wreck(self, beacon: Beacon) -> None:
        self.add_wreck(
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

    def add_generator_wreck(self, pod: BossPod, boss: DomeBoss, velocity: Vec3) -> None:
        self.add_wreck("generator", pod.position, self.generator_orientation(pod, boss), velocity)

    def facing_player_orientation(self, position: Vec3, roll: float = 0.0) -> Mat4:
        """Return how a model at some position looks at the player, rolled about its line of sight."""
        away = position - self.player.world_pos
        away = away.normalize() if away.length() > 1e-4 else self.player.forward  # noqa: PLR2004
        ref = Vec3(0.0, 1.0, 0.0) if abs(away.y) < 0.95 else self.player.up  # noqa: PLR2004
        return facing_orientation(away, ref, roll)

    def _add_tower_part_wreck(self, pod: BossPod, boss: DomeBoss) -> None:
        still = Vec3(0.0, 0.0, 0.0)
        if pod.pod_kind == "barrier_gen":
            self.add_generator_wreck(pod, boss, still)
        elif pod.pod_kind != "tower_pillar":
            position, orientation = tower_part_placement(pod)
            self.add_wreck(pod.pod_kind, position, orientation, still, tint=worn_tint(pod))
        elif pod.barrier_group > 0:  # The lowest pillar is part of the tower itself
            self.add_wreck("tower_pillar", pod.position, Mat4(), still)

    def mount_on_asteroid(self, effect: Wreck | BurstEffect) -> None:
        if self.active_boss is not None:
            offset, frame = effect.position - self.active_boss.asteroid_pos, self._frame
            effect.mount = Vec3(offset.dot(frame.right), offset.dot(frame.up), offset.dot(frame.forward))

    def carry_mounted_effects(self, boss: DomeBoss, frame: RailFrame) -> None:
        effects: list[Wreck | BurstEffect] = [*self.wrecks, *self.bursts]
        for effect in effects:
            if effect.mount is not None:
                place = effect.mount
                effect.position = (
                    boss.asteroid_pos + frame.right * place.x + frame.up * place.y + frame.forward * place.z
                )

    def add_wreck(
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
