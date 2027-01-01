# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3, Vec4

from dswarm.cover import (
    arc_ahead,
    cover_between,
    find_clear_offset,
    point_hits_cover,
    tower_exit_shift,
)
from dswarm.damage import Damage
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
    ScorePopup,
    ShaftSweep,
    SpringTrap,
    StationTurret,
    TowerBladeLaser,
    TowerLaserStrike,
    VoxelBurst,
    WorldEvent,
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
    build_spring_traps,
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
    ENTRY_ALTITUDES,
    ENTRY_SPEED,
    ENTRY_STEER_LAG,
    ENTRY_STEER_LOSS,
    GLIDE_VIEW_DROP,
    GLIDE_VIEW_FOV,
    GLIDE_VIEW_RISE,
    engine_power,
    entry_buffet_velocity,
    entry_turbulence,
    glide_view,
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
    RESPAWN_INVULN_TIME,
    RESPAWN_TIME,
    SUPPLY_FIRST_KILLS,
    SUPPLY_HEAL,
    SUPPLY_HEAL_SMALL,
    SUPPLY_INTERVAL,
    SUPPLY_KILLS,
    DamageEvent,
    SquadronState,
    StageDebrief,
    StageResult,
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
    ASTEROID_START_S,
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
    LOCKON_FRAME_DIST,
    MAX_SCORE_POPUPS,
    METEOR_CONTACT_RADIUS,
    MISSILE_RESPAWN_BONUS,
    MOON_BOSS_SWAY_AMP,
    MOON_BOSS_SWAY_SPEED,
    MOON_BOSS_TRIGGER_S,
    MOON_CAMERA_CLEARANCE,
    MOON_FLOOR_CLEARANCE,
    MOON_GENERATOR_SPIN,
    MOON_START_S,
    MOON_TERRAIN_SEED,
    MOON_TOWER_EMITTER_HEIGHT,
    OUTWARD_FLARE_RAD,
    PLANET_ENTRY_END,
    PLAYER_MAX_PLANAR_OFFSET,
    PLAYER_RADIUS,
    PLAYER_STRAFE_SPEED,
    REPAIR_DOCK_OFFSET,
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
    UPGRADE_LOCKONS,
    VIEW_SWITCH_TIME,
    WINGMAN_GHOST_BEHIND,
    WINGMAN_MAX_PLANAR_OFFSET,
    WRECK_BLAST_COLOR,
    WRECK_BLAST_TIME,
)
from dswarm.weapons import Weapons, compute_lockon_frame, is_aiming
from dswarm.wreck import (
    PLAYER_WRECK_SEQUENCES,
    WRECK_SEQUENCES,
    WRECK_SLOWDOWN,
    Wreck,
    facing_orientation,
    generator_orientation,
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
        Wingman,
    )
    from dswarm.geometry import CraterRidge, MoonPlant
    from dswarm.input import InputState
    from dswarm.rail import RailPath
    from dswarm.squadron import DamageCause


STRAFE_BANK = 0.35  # Radians that the craft leans into a full strafe where there is weight or air
WINGMAN_RADIUS = 1.32  # Enclose the tips of the wings even when banking
ENTRY_FOV_GAIN = 13.0
PLANET_VIEW_FAR = 70000.0

# The far view shows more of the surroundings; the close one widens the lock-on cone, whose tip is the camera
FAR_VIEW = CameraView(CAMERA_BACK_DIST, CAMERA_ABOVE_OFFSET, 0.42, 0.36, 0.22, 0.18)
CLOSE_VIEW = CameraView(10.0, 3.3, 0.80, 0.85, 0.45, 0.42)
OPEN_FAR_VIEW = CameraView(SPACE_CAMERA_BACK_DIST, SPACE_CAMERA_ABOVE_OFFSET, 0.45, 0.40, 0.25, 0.22)
OPEN_CLOSE_VIEW = CameraView(8.0, 2.2, 0.80, 0.85, 0.45, 0.50)
STRONGHOLD_CLOSE_MIN_BACK = 6.5  # The narrowest rooms put the far view only slightly farther back
# The camera looks at the tower. look_u and look_v shift that point; the camera also rises by a height of its own
MOON_BOSS_FAR_VIEW = CameraView(CAMERA_BACK_DIST, CAMERA_ABOVE_OFFSET + 5.4, 0.42, 0.36, 0.16, 0.14)
MOON_BOSS_CLOSE_VIEW = CameraView(10.0, 4.4, 0.80, 0.85, 0.25, 0.25)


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


def _supply_kind(source: SupplyCarrier) -> str:
    """Return the shape name of the voxels a supply carrier leaves."""
    if isinstance(source, Enemy):
        return source.kind
    if isinstance(source, Beacon):
        return "beacon"
    if isinstance(source, StationTurret):
        return "turret"
    return "pod"


class GameWorld:
    """Headless 3D rail-shooter simulation of all stages."""

    def __init__(
        self,
        rail: RailPath | None = None,
        *,
        stage: StageId = "planet",
        squadron: SquadronState | None = None,
        seed: int | None = None,
        close_view: bool = False,
    ) -> None:
        self.view_aspect = 16 / 9
        self.close_view = close_view
        self._view_t = 1.0 if close_view else 0.0  # Goes to 1 for the close view and to 0 for the far one
        self.stage: StageId = stage
        self.squadron = squadron if squadron is not None else SquadronState()  # As it entered this stage
        self.rng = random.Random(seed)  # noqa: S311  (For what happens during play; the places are always the same)
        self.player_wreck_variant = -1  # Cycle across losses, including retries.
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
        self.damage = Damage(self)
        start_s = {"asteroid": ASTEROID_START_S, "moon": MOON_START_S}.get(stage, START_S)
        self._start_s = min(start_s, self.rail.total_length * 0.12)
        self.planet: PlanetSurface | None = PlanetSurface() if stage == "planet" else None
        self.stronghold_layers: tuple[StrongholdLayer, ...] = build_stronghold_layers() if stage == "stronghold" else ()
        end_frame = self.rail.sample(self.rail.total_length)
        self.moon_tower_base: Vec3 = Vec3(end_frame.position.x, 0.0, end_frame.position.z - 42.0)
        self.moon_tower_emitter: Vec3 = Vec3(self.moon_tower_base.x, MOON_TOWER_EMITTER_HEIGHT, self.moon_tower_base.z)
        self.reset()

    def reset(self) -> None:
        """Start the stage from its beginning, with the squadron as it entered. The view stays as it is.

        The random numbers continue, so that the first supply carrier changes with every try.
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
        self.score_popups: list[ScorePopup] = []
        self.squadron_bonus = 0  # Share of the stage score won for squadrons shot down whole
        self.boss_results: list[tuple[int, int]] = []  # Seconds and speed bonus for each boss shot down
        self.events: list[WorldEvent] = []  # Of the last frame, for the sounds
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
        """Build the ships, rocks, and terrain of the stage."""
        stage = self.stage
        self._terrain_rng = random.Random(MOON_TERRAIN_SEED)  # noqa: S311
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
        self.crater_ridges: list[CraterRidge] = (
            build_moon_crater_ridges(self.rail, self._terrain_rng) if stage == "moon" else []
        )
        self.moon_plants: list[MoonPlant] = (
            build_moon_plants(self.rail, self.crater_ridges, self._terrain_rng) if stage == "moon" else []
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
        self.turrets: list[StationTurret] = []
        self.enemies: list[Enemy] = []
        self.active_boss: DomeBoss | None = None  # The planet's comes with the mission state
        if stage == "space":
            self.enemies = build_space_enemies(self.rail)
        elif stage == "asteroid":
            self.enemies = build_asteroid_enemies(self.rail, self.meteors)
        elif stage == "moon":
            formations = build_moon_enemies(self.rail)
            first_id = max(e.enemy_id for e in formations) + 1
            tanks = build_moon_tanks(self.rail, self.moon_plants, self.crater_ridges, first_id)
            traps = build_spring_traps(
                self.rail, self.moon_plants, self.crater_ridges, first_id + len(tanks), self._terrain_rng
            )
            self.enemies = [*tanks, *traps, *formations]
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
        self.ring_radius = SPACE_RING_RADIUS if is_open_space else 0.0
        self.ring_center_u = 0.0
        self.ring_center_v = -self.ring_radius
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
            score=self.squadron.score,
            s=self._start_s,
            base_u=0.0,
            base_v=0.0,
            offset_u=0.0,
            offset_v=0.0,
            u=0.0,
            v=0.0,
            world_pos=start_frame.to_world(0.0, 0.0),
            forward=start_frame.forward,
            right=start_frame.right,
            up=start_frame.up,
            outward_dir=start_frame.up,
            aim_dir=start_frame.forward,
            section_name=start_frame.section_name,
            hp=self.squadron.hp,
            missile_upgrades=self.squadron.missile_upgrades,
        )
        self.player.missiles_ready = self.player.missile_capacity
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
        self.respawn_timer = 0.0
        self.respawn_protected = False
        self.replacement_offset: Vec3 | None = None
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
        self.jet_rate = 0.0  # Radians per second for the jets; those for strafing count as the tilt they replace
        self._strafe_u = 0.0  # Thrust of the jets that push the level ship sideways in open space, in [-1, 1]
        self._strafe_v = 0.0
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
        self.old_pillars: list[CoverPillar] = []  # Of the last room, out of reach. Only for show
        self.room_sweep: RoomSweep | None = None
        self.shaft_sweep: ShaftSweep | None = None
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
        """Return the HP, wingmen, score, and missile upgrades to carry into the next stage."""
        p = self.player
        return SquadronState(hp=p.hp, wingmen=self.wingmen_left, score=p.score, missile_upgrades=p.missile_upgrades)

    @property
    def stage_score(self) -> int:
        """Return the points won in this stage alone."""
        return self.player.score - self.squadron.score

    @property
    def enemy_score(self) -> int:
        """Return the points won in this stage for what was shot down, without the bonuses."""
        return self.stage_score - self.squadron_bonus - sum(points for _, points in self.boss_results)

    @property
    def stage_result(self) -> StageResult:
        """Return what the squadron has achieved in this stage so far."""
        p = self.player
        return StageResult(self.stage, self.stage_score, p.kills + p.beacons_destroyed + p.turrets_destroyed)

    def _update_debrief(self, dt: float) -> None:
        """After a clear, spend one wingman to repair a badly damaged player before the next stage."""
        if not self.stage_cleared or self.respawn_timer > 0.0 or self.mission_failed:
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
    def in_open_space(self) -> bool:
        """Return True in the stages without ground, where neither air nor weight makes the ships lean."""
        return self.stage in ("space", "asteroid", "fleet")

    @property
    def hover_power(self) -> float:
        """How strongly the engines hold the ship up over the ground, from 0 to 1."""
        if self.mission_failed or self.respawn_timer > 0.0 or self.player.hp <= 0:
            return 0.0
        if self.stage == "planet":
            return engine_power(self._frame.position.y)
        return 1.0 if self.stage == "stronghold" else 0.0

    def sound_pan(self, position: Vec3) -> float:
        """Return the left-to-right stereo pan (-1 to 1) of a world position relative to the player."""
        delta = position - self.player.world_pos
        lateral = delta.dot(self.player.right)
        ahead = abs(delta.dot(self.player.forward))
        return max(-1.0, min(1.0, lateral / math.hypot(lateral, max(12.0, ahead))))

    @property
    def boss_beam_active(self) -> bool:
        """Return True while any stronghold laser beam is firing: the boss sweep, its strike, or the shaft guns."""
        return self.stage == "stronghold" and (
            (self.room_sweep is not None and bool(self.room_sweep.beams))
            or any(s.is_firing for s in self.tower_strikes)
            or any(beam.charge is None for beam in self.stronghold_stage.shaft_sweep_beams())
        )

    @property
    def boss_beam_pan(self) -> float:
        """Return the stereo pan of the active stronghold laser beam, or 0 when none is firing."""
        if self.stage != "stronghold":
            return 0.0
        if self.room_sweep is not None and self.room_sweep.beams and self.active_boss is not None:
            return self.sound_pan(self.active_boss.position)
        origins = [s.origin for s in self.tower_strikes if s.is_firing]
        origins += [beam.start for beam in self.stronghold_stage.shaft_sweep_beams() if beam.charge is None]
        if not origins:
            return 0.0
        center = sum(origins, Vec3(0.0, 0.0, 0.0)) * (1.0 / len(origins))
        return self.sound_pan(center)

    @property
    def has_air(self) -> bool:
        """Return True where explosions can be heard: in the stronghold, and from the entry into the atmosphere on."""
        return self.stage == "stronghold" or (self.stage == "planet" and self.altitude < ENTRY_ALTITUDES[0])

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

    @property
    def ship_loss_age(self) -> float:
        """Time since destruction, including the last ship, or infinity during normal flight."""
        if self.mission_failed:
            return self.mission_failed_age
        return RESPAWN_TIME - self.respawn_timer if self.respawn_timer > 0.0 else math.inf

    def update(self, dt: float, inp: InputState) -> None:
        """Advance the stage simulation by dt seconds."""
        self.events.clear()
        self.jet_rate = 0.0
        if dt <= 0.0:
            return
        if self.mission_failed:
            self.mission_failed_age += dt
            self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
            self._update_bursts(dt)
            self._update_score_popups(dt)
            return

        self._update_timers(dt)
        if self.respawn_timer > 0.0:
            self.respawn_timer = 0.0 if self.respawn_timer <= dt + 1e-9 else self.respawn_timer - dt
            if self.respawn_timer == 0.0:
                self.player.hp = self.player.max_hp
                self.player.missiles_ready = min(
                    self.player.missile_capacity, self.player.missiles_ready + MISSILE_RESPAWN_BONUS
                )
                self.player.invuln_timer = RESPAWN_INVULN_TIME
            else:
                inp = type(inp)()
                # Return to the normal flight path through the usual terrain constraints.
                blend = max(0.0, 1.0 - dt / self.respawn_timer)
                self.player.offset_u *= blend
                self.player.offset_v *= blend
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
        p = self.player
        bank, pitch, yaw = p.bank_angle, p.pitch_angle, p.aim_yaw
        self._update_aim(dt, inp)
        self._update_attitude(dt, inp)
        strafe_change = self._update_strafe_jets(dt, inp) if self.in_open_space else 0.0
        has_jets = self.in_open_space or self.stage == "moon"
        if has_jets and not (self.respawn_timer or p.jolt_amp or self.stage_cleared):
            turn = math.hypot(p.bank_angle - bank, p.pitch_angle - pitch, p.aim_yaw - yaw)
            self.jet_rate = math.hypot(turn, strafe_change * STRAFE_BANK) / dt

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
        self._time_boss_fight(dt)
        self.weapons.update_player_weapons(dt, inp)

        self._check_player_collisions(frame)
        self._update_debrief(dt)
        self.weapons.update_wingman_fire(dt)
        self.weapons.update_projectiles(dt)
        self.weapons.update_missiles(dt)
        self.weapons.update_lasers(dt)
        self._update_bursts(dt)
        self._update_score_popups(dt)
        for voxel_burst in self.voxel_bursts:
            voxel_burst.age += dt
        self.voxel_bursts = [voxel_burst for voxel_burst in self.voxel_bursts if voxel_burst.progress < 1.0]
        if self.stage_cleared:
            self._remove_shots()
        self._update_camera(dt)

    def _remove_shots(self) -> None:
        """Remove all shots and lasers, also those that enemies have just fired. The fight is over after a clear."""
        self.projectiles.clear()
        self.missiles.clear()
        self.lasers.clear()
        self.locked_targets.clear()
        self.boss_rocks.clear()
        self.tower_strikes.clear()
        self.shaft_sweep = None
        self.fleet_gun_beams.clear()
        self.moon_blade_laser = None

    def _update_timers(self, dt: float) -> None:
        """Run down the timers of the player and load the missiles."""
        self.elapsed += dt
        self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
        self.player.invuln_timer = max(0.0, self.player.invuln_timer - dt)
        if self.player.invuln_timer < 1e-9:  # noqa: PLR2004
            self.player.invuln_timer = 0.0
            self.respawn_protected = False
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
        self.shaft_sweep = None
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

    def _update_strafe_jets(self, dt: float, inp: InputState) -> float:
        """Let the thrust of the strafing jets follow the stick, and return how much it changed."""
        blend = min(1.0, dt * 10.0)
        change_u = (inp.move_x - self._strafe_u) * blend
        change_v = (inp.move_y - self._strafe_v) * blend
        self._strafe_u += change_u
        self._strafe_v += change_v
        return math.hypot(change_u, change_v)

    def _update_attitude(self, dt: float, inp: InputState) -> None:
        """Bank and pitch the craft with its movement, and shake it after a blow.

        In open space, nothing is gained by leaning into a move: the craft stays level, and only its nose follows the aim.
        """
        target_bank = 0.0
        target_pitch = self.player.aim_v * 0.20
        if not self.in_open_space:
            target_bank = -(inp.move_x * STRAFE_BANK + self.player.aim_u * 0.22)
            target_pitch -= inp.move_y * 0.14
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
            if self.stage == "fleet":
                wm.base_u, wm.base_v = self.fleet_stage.crossing_wingman_place(wm.base_u, wm.base_v)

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

            w_blend = min(1.0, dt * 4.5) if dt > 0.0 else 1.0
            wm.offset_u += (target_ou - wm.offset_u) * w_blend
            wm.offset_v += (target_ov - wm.offset_v) * w_blend

            # Level like the player, except for the turn around the colossal asteroid
            target_wm_bank = -self.asteroid_evade_sign * 0.62 * evade_turn
            wm.bank_angle += (target_wm_bank - wm.bank_angle) * min(1.0, dt * 8.0)

            wm.u = wm.base_u + wm.offset_u
            wm.v = wm.base_v + wm.offset_v
            wm.position = frame.to_world(wm.u, wm.v)

            # Outward from its place on the ring, so that drifting and dodging do not roll it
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
                wm_frame = self.rail.sample(self.rail.s_behind(self.player.s, -wm.v_offset_s))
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

        self.player.outward_dir = frame.up  # Its place on the ring is the top, wherever it strafes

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
        max_hp = 2 if isinstance(source, Beacon) else source.max_hp
        p = self.player
        if self.respawn_timer == 0.0:
            p.hp = min(p.max_hp, p.hp + (SUPPLY_HEAL_SMALL if max_hp <= 1 else SUPPLY_HEAL))
        self.voxel_bursts.append(VoxelBurst(kind=_supply_kind(source), facing=facing, position=source.position))

    def take_missile_upgrade(self, spiral: Enemy) -> bool:
        """Improve the missiles for a spiral shot down, which falls apart into voxels. False if nothing is gained."""
        if self.stage_cleared or self.mission_failed or not self.player.upgrade_missiles():
            return False
        self.voxel_bursts.append(
            VoxelBurst(kind=spiral.kind, facing=spiral.facing, position=spiral.position, is_upgrade=True)
        )
        self._add_popup(ScorePopup(UPGRADE_LOCKONS, self._place_on_view(spiral.center), is_upgrade=True))
        return True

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
                and enemy.kind != "spiral"  # Has a gift of its own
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
        boss = self.active_boss
        if self.stage == "stronghold" and boss is not None and boss.alive and not boss.is_approaching:
            for pod in boss.pods:
                if pod.alive and ("boss_pod", pod.pod_id) not in chased and not boss.is_pod_shielded(pod):
                    yield pod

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

        if self.respawn_timer == 0.0 and not self.mission_failed:
            self._check_ramming()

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

    def _check_ramming(self) -> None:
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
            if enemy.kind in ("repair_bot", "tank", "infantry"):
                continue  # Harmless by themselves; only the pillar of the robot can hurt
            if enemy.cut_side != 0:
                continue  # Parked on a wall that already hurts, like the guns there
            if (self.player.world_pos - enemy.center).length() <= enemy.radius + PLAYER_RADIUS:
                enemy.alive = False
                self.bursts.append(BurstEffect(position=enemy.center, color=(1.0, 0.36, 0.16, 1.0)))
                self.damage_player(f"{enemy.kind} ram")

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

    @property
    def glide_view(self) -> float:
        """How far the camera has turned to the view of the glide at the end of the entry, from 0 to 1."""
        return glide_view(self.entry_end_s - self.player.s) if self.stage == "planet" else 0.0

    def camera_projection(self) -> Mat4:
        """Use the same field of view for drawing and choosing a replacement."""
        planet = self.stage == "planet"
        rush = max(0.0, self.player.speed - BASE_SPEED) / (ENTRY_SPEED - BASE_SPEED) if planet else 0.0
        return Mat4.perspective_projection(
            self.view_aspect,
            z_near=0.2,
            z_far=PLANET_VIEW_FAR if planet else 2200.0,
            fov=62.0 + ENTRY_FOV_GAIN * min(1.0, rush) + GLIDE_VIEW_FOV * self.glide_view,
        )

    def _choose_replacement(self) -> Wingman:
        cam = self.camera
        view = Mat4.look_at(cam.position, cam.target, cam.up)
        projection = self.camera_projection()

        def visible(wm: Wingman) -> bool:
            # Test the bounding sphere against the four side planes in camera space.
            eye = view @ Vec4(*wm.position, 1.0)
            return all(
                abs(coord * scale) + eye.z <= WINGMAN_RADIUS * math.hypot(scale, 1.0)
                for coord, scale in ((eye.x, projection[0]), (eye.y, projection[5]))
            )

        outside = [wm for wm in self.wingmen if not visible(wm)]
        replacement = min(outside or self.wingmen, key=lambda wm: (wm.position - self.player.world_pos).length())
        # An unseen wingman should not cross the screen on its way out.
        self.replacement_offset = None if outside else replacement.position - self.player.world_pos
        return replacement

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
        is_lost = not self.invincible and self.player.hp <= amount
        self.events.append(WorldEvent("loss" if is_lost else "hit" if cause == "attack" else "scrape"))
        if self.invincible:
            return
        self.player.hp = max(0, self.player.hp - amount)
        if self.player.hp == 0:
            self.player_wreck_variant = (self.player_wreck_variant + 1) % len(PLAYER_WRECK_SEQUENCES)
            self.locked_targets.clear()
            self.player.lose_missile_upgrades()
            self.laser_sight_locked = False
            self.prev_fire = (False, frozenset())
            self.player.invuln_timer = RESPAWN_TIME + RESPAWN_INVULN_TIME
            if self.wingmen:
                self.wingmen.remove(self._choose_replacement())
                self.wingmen_left -= 1
                self.respawn_timer = RESPAWN_TIME
                self.respawn_protected = True
            else:
                self.replacement_offset = None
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
            cyl.split_seam_index = 0
            cyl.split_turn = 0.0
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
            if isinstance(enemy, MoonTank):  # Goes on with its patrol
                enemy.hp = enemy.max_hp
                enemy.burst_left = 0
                enemy.burst_timer = 0.0
                continue
            if isinstance(enemy, SpringTrap):
                enemy.rearm()
                continue
            enemy.active = False
            enemy.shot_down_by = ""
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
            turret.shot_down_by = ""
            turret.hp = turret.max_hp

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

    def add_score(self, points: int, position: Vec3, *, from_wingman: bool, is_bonus: bool = False) -> None:
        """Add the points of a target destroyed at the position, and show those that the player has earned."""
        self.player.score += points
        if is_bonus:
            self.squadron_bonus += points
        if not from_wingman:
            self._add_popup(ScorePopup(points, self._place_on_view(position), is_bonus))

    def _time_boss_fight(self, dt: float) -> None:
        """Measure how long the boss has been fought, from when it has reached its place."""
        boss = self.active_boss
        if boss is None or not boss.alive or boss.is_approaching:
            return
        if boss.kind == "hull_parasite" and not self.fleet_stage.has_fleet_boss_settled:
            return  # Its ship still rolls it into view
        boss.fight_time += dt

    def add_speed_bonus(self, boss: DomeBoss, position: Vec3) -> None:
        """Add the points for a boss that has been shot down quickly, no matter who fired the last shot."""
        points = boss.speed_bonus
        self.boss_results.append((boss.fight_seconds, points))
        if points > 0:
            self.player.score += points
            self._add_popup(ScorePopup(points, self._place_on_view(position), is_speed=True))

    def _place_on_view(self, position: Vec3) -> Vec3:
        """Return a position relative to the camera (right, up, back)."""
        camera = self.camera
        back = (camera.position - camera.target).normalize()
        right = camera.up.cross(back).normalize()
        offset = position - camera.position
        return Vec3(offset.dot(right), offset.dot(back.cross(right)), offset.dot(back))

    def _add_popup(self, popup: ScorePopup) -> None:
        self.score_popups = [*self.score_popups, popup][-MAX_SCORE_POPUPS:]

    def _update_score_popups(self, dt: float) -> None:
        for popup in self.score_popups:
            popup.age += dt
        self.score_popups = [popup for popup in self.score_popups if popup.progress < 1.0]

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
        step = dt / VIEW_SWITCH_TIME
        self._view_t = min(1.0, self._view_t + step) if self.close_view else max(0.0, self._view_t - step)
        closeness = self._view_t * self._view_t * (3.0 - 2.0 * self._view_t)
        # So close, the ship would leave the screen if the camera lagged as much as in the far view
        cam_blend = min(1.0, dt * (5.0 + 5.0 * closeness))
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
            # On the inside of a bend of the rail, the close camera would come too near to the ship
            sight = (self.camera.target - self.camera.position).normalize()
            depth = (self.player.world_pos - self.camera.position).dot(sight)
            self.camera.position -= sight * (max(0.0, view.back - depth) * closeness)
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
            # Not so short in the close view that the ship itself would fill the screen
            back_arc += max(0.0, STRONGHOLD_CLOSE_MIN_BACK - back_arc) * closeness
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

        cam_frame = self.rail.sample(self.rail.s_behind(self.player.s, view.back))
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
            # Keep the level stretch ahead from pulling the view up before the ship, especially at close range.
            if self._frame.forward.y < 0.0:
                tangent = (
                    self._frame.to_world(
                        self.camera.smooth_u * view.look_u, self.camera.smooth_v * view.look_v + CAMERA_LOOK_DOWN_OFFSET
                    )
                    + self._frame.forward * CAMERA_LOOK_AHEAD
                )
                self.camera.target = self.camera.target.lerp(tangent, 0.45 + 0.55 * closeness)
            eye = self.camera.position
            floor = moon_terrain_height(eye.x, eye.z, self.crater_ridges) + MOON_CAMERA_CLEARANCE
            self.camera.position = Vec3(eye.x, max(eye.y, floor), eye.z)
        glide = self.glide_view
        if glide > 0.0:
            reach = (self.camera.target - self.camera.position).length()
            self.camera.position -= cam_frame.up * (GLIDE_VIEW_DROP * view.above * glide)
            self.camera.target += cam_frame.up * (GLIDE_VIEW_RISE * reach * glide)
        if self.turbulence > 0.0:
            shake = 0.34 * self.turbulence
            offset = cam_frame.right * (shake * math.sin(self.elapsed * 31.0) * math.sin(self.elapsed * 5.3))
            offset = offset + cam_frame.up * (
                shake * math.sin(self.elapsed * 37.0 + 1.1) * math.sin(self.elapsed * 4.1)
            )
            self.camera.position = self.camera.position + offset
            self.camera.target = self.camera.target + offset * 2.4
