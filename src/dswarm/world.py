# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pyglet.math import Vec3

from dswarm.geometry import (
    Obstacle,
    PlanetSurface,
    RayHit,
    build_prototype_obstacles,
    point_hits_obstacle,
)
from dswarm.rail import RailFrame, RailPath, build_prototype_rail, build_space_rail

if TYPE_CHECKING:
    from dswarm.input import InputState

StageId = Literal["planet", "space"]

START_S = 50.0
END_MARGIN_S = 26.0
BASE_SPEED = 24.0
BOOST_SPEED = 42.0
BRAKE_SPEED = 12.0
PLAYER_STRAFE_SPEED = 17.0
PLAYER_RADIUS = 0.90
PLAYER_FIRE_INTERVAL = 0.14
PLAYER_SHOT_SPEED = 140.0
WINGMAN_SHOT_SPEED = 120.0
ENEMY_SHOT_SPEED = 40.0
CHOKE_WIDTH_THRESHOLD = 8.2
INVULN_DURATION = 1.1
ENEMY_DESPAWN_BEHIND = 12.0

# Ring formation geometry (perpendicular to travel direction, all 6 ships on the circle angled outward)
WINGMAN_COUNT = 5
OUTWARD_FLARE_RAD = math.radians(34.0)
RING_RADIUS_RATIO = 1.25
SPACE_RING_RADIUS = 17.5  # Fixed 2x radius of the planet stage's initial ring (~8.75 * 2)
WINGMAN_ENGAGE_DIST = 105.0

# Camera framing
CAMERA_BACK_DIST = 25.0
CAMERA_ABOVE_OFFSET = 3.2
CAMERA_LOOK_AHEAD = 50.0
CAMERA_LOOK_DOWN_OFFSET = -1.6
SPACE_CAMERA_BACK_DIST = 20.0
SPACE_CAMERA_ABOVE_OFFSET = 2.8
SPACE_CAMERA_LOOK_DOWN_OFFSET = -1.0

AIM_AHEAD_DIST = 54.0
AIM_STICK_DEFLECT_X = 0.48
AIM_STICK_DEFLECT_Y = 0.42
AIM_MOVE_LEAD_X = 0.22
AIM_MOVE_LEAD_Y = 0.18
MANUAL_AIM_DEADBAND = 0.05


@dataclass(slots=True)
class PlayerState:
    """Mutable state of the player craft within the outward-facing ring formation."""

    s: float = START_S
    u: float = 0.0
    v: float = 3.8
    world_pos: Vec3 = field(default_factory=lambda: Vec3(0.0, 196.0, 0.0))
    forward: Vec3 = field(default_factory=lambda: Vec3(0.0, -0.5, -0.866))
    right: Vec3 = field(default_factory=lambda: Vec3(1.0, 0.0, 0.0))
    up: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.866, -0.5))
    outward_dir: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.866, -0.5))
    aim_u: float = 0.0
    aim_v: float = 0.0
    aim_dir: Vec3 = field(default_factory=lambda: Vec3(0.0, -0.5, -0.866))
    bank_angle: float = 0.0
    pitch_angle: float = 0.0
    speed: float = BASE_SPEED
    hp: int = 5
    max_hp: int = 5
    invuln_timer: float = 0.0
    fire_cooldown: float = 0.0
    score: int = 0
    kills: int = 0
    beacons_destroyed: int = 0
    lap: int = 1
    in_choke_zone: bool = False
    section_name: str = "HIGH ORBIT"
    shadow_hit: RayHit | None = None
    obstacle_ahead_hit: RayHit | None = None


@dataclass(slots=True)
class Wingman:
    """Allied wingman flying on the circular ring perpendicular to the travel direction."""

    slot_index: int
    angle_rad: float
    u: float = 0.0
    v: float = 0.0
    position: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    outward_dir: Vec3 = field(default_factory=lambda: Vec3(1.0, 0.0, 0.0))
    fire_cooldown: float = 0.6


@dataclass(slots=True)
class Beacon:
    """Destructible enemy space relay beacon scattered intermittently along the space course."""

    beacon_id: int
    s: float
    u: float
    v: float
    position: Vec3
    radius: float = 2.0
    hp: int = 2
    alive: bool = True
    spin: float = 0.0


@dataclass(slots=True)
class BurstEffect:
    """Short-lived expanding low-poly burst ring when a beacon or enemy is destroyed."""

    position: Vec3
    age: float = 0.0
    duration: float = 0.42
    color: tuple[float, float, float, float] = (1.0, 0.78, 0.30, 1.0)


@dataclass(slots=True)
class Enemy:
    """Low-poly enemy unit that swoops in from off-screen or ambushes from behind terrain."""

    enemy_id: int
    kind: str  # "flank", "swoop", "ambush", "choke"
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
    alive: bool = True
    active: bool = False
    entry_t: float = 0.0
    fire_timer: float = 0.9
    phase: float = 0.0


@dataclass(slots=True)
class Projectile:
    """Laser bolt fired by the player, a wingman, or an enemy."""

    position: Vec3
    velocity: Vec3
    friendly: bool
    ttl: float
    radius: float = 0.40
    from_wingman: bool = False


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


def _build_wingmen() -> list[Wingman]:
    """Create 5 wingmen occupying a 6-slot circle (leaving 90 deg / top-center for the player)."""
    total_slots = WINGMAN_COUNT + 1
    wingmen: list[Wingman] = []
    for slot in range(1, total_slots):
        angle = (math.pi * 0.5) + (2.0 * math.pi * slot) / total_slots
        wingmen.append(
            Wingman(
                slot_index=slot,
                angle_rad=angle,
                fire_cooldown=0.45 + slot * 0.18,
            )
        )
    return wingmen


def _build_space_beacons(rail: RailPath) -> list[Beacon]:
    """Place destructible enemy beacons sparsely as intermittent landmarks along the space course."""
    total = rail.total_length
    # (rail_frac, u_ratio, v_ratio) — spaced ~90-100m apart
    specs: list[tuple[float, float, float]] = [
        (0.17, -0.32, 0.16),
        (0.31, 0.38, -0.22),
        (0.46, -0.18, 0.30),
        (0.61, 0.42, 0.12),
        (0.75, -0.36, -0.24),
        (0.89, 0.20, 0.22),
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
    """Build multi-ship off-screen enemy waves defending the deep-space corridor."""
    total = rail.total_length
    wave_specs: list[tuple[str, float, float, float, float, float, float, float]] = [
        # Wave 1: Left & right pincer pair
        ("flank", 0.11, 60.0, -3.0, 0.35, -0.40, 0.22, 8.0),
        ("flank", 0.12, 66.0, -3.2, -0.10, -0.18, -0.05, 8.0),
        ("flank", 0.14, 64.0, 3.0, 0.20, 0.36, 0.15, 8.0),
        # Wave 2: Beacon 1 escort (top dive + right flank)
        ("swoop", 0.18, 66.0, -0.5, 2.9, -0.30, 0.30, 8.5),
        ("swoop", 0.19, 72.0, 0.4, 3.0, 0.15, 0.22, 8.5),
        ("flank", 0.21, 66.0, 3.1, -0.35, 0.35, -0.20, 8.5),
        # Wave 3: 3-ship cross sweep from bottom & sides
        ("swoop", 0.26, 68.0, -0.6, -2.8, -0.35, -0.18, 9.0),
        ("swoop", 0.27, 72.0, 0.6, -2.8, 0.30, -0.12, 9.0),
        ("flank", 0.29, 64.0, -3.2, 0.40, -0.10, 0.28, 9.0),
        # Wave 4: Beacon 2 heavy defense (4-ship pincer)
        ("flank", 0.33, 62.0, 3.1, 0.45, 0.42, 0.24, 9.0),
        ("flank", 0.34, 68.0, 3.3, -0.25, 0.18, -0.18, 9.0),
        ("flank", 0.36, 64.0, -3.1, 0.20, -0.36, 0.12, 9.0),
        ("swoop", 0.38, 70.0, 0.0, 2.9, 0.00, 0.32, 9.5),
        # Wave 5: Mid-sector high-speed interceptors
        ("flank", 0.44, 64.0, -3.2, -0.30, -0.32, -0.22, 9.5),
        ("flank", 0.45, 70.0, 3.2, 0.30, 0.32, 0.22, 9.5),
        ("swoop", 0.48, 68.0, -0.5, -2.8, -0.22, -0.10, 9.5),
        ("swoop", 0.50, 72.0, 0.5, 2.9, 0.24, 0.18, 9.5),
        # Wave 6: Beacon 4 defense squadron
        ("flank", 0.56, 62.0, 3.2, 0.10, 0.38, 0.05, 9.5),
        ("flank", 0.57, 68.0, 3.3, -0.40, 0.16, -0.26, 9.5),
        ("flank", 0.59, 66.0, -3.2, 0.35, -0.30, 0.24, 9.5),
        ("swoop", 0.62, 70.0, -0.3, 2.9, -0.12, 0.26, 10.0),
        # Wave 7: Late-sector crossfire
        ("flank", 0.68, 64.0, -3.1, -0.20, -0.38, -0.15, 10.0),
        ("flank", 0.69, 68.0, 3.1, 0.25, 0.36, 0.18, 10.0),
        ("swoop", 0.72, 68.0, 0.4, -2.8, 0.20, -0.20, 10.0),
        ("flank", 0.75, 64.0, -3.2, 0.40, -0.20, 0.25, 10.0),
        # Wave 8: Final beacon swarm
        ("flank", 0.80, 62.0, 3.2, 0.35, 0.34, 0.22, 10.0),
        ("flank", 0.82, 66.0, -3.2, -0.25, -0.32, -0.18, 10.0),
        ("swoop", 0.85, 68.0, 0.0, 2.9, 0.05, 0.20, 10.0),
    ]
    enemies: list[Enemy] = []
    for idx, (kind, trig_frac, ahead, su_m, sv_m, tu_r, tv_r, close_spd) in enumerate(wave_specs, start=1):
        trigger_s = trig_frac * total
        base_s = min(total - 20.0, trigger_s + ahead)
        frame = rail.sample(base_s)
        spawn_u = su_m * frame.u_half
        spawn_v = sv_m * frame.v_half
        target_u = tu_r * frame.u_half
        target_v = tv_r * frame.v_half
        enemies.append(
            Enemy(
                enemy_id=idx,
                kind=kind,
                trigger_s=trigger_s,
                base_s=base_s,
                s=base_s,
                u=spawn_u,
                v=spawn_v,
                spawn_u=spawn_u,
                spawn_v=spawn_v,
                target_u=target_u,
                target_v=target_v,
                close_speed=close_spd,
                position=frame.to_world(spawn_u, spawn_v),
                facing=frame.forward * -1.0,
                hp=2,
                fire_timer=1.05 + (idx % 4) * 0.30,
                phase=idx * 0.9,
            )
        )
    return enemies


def _build_planet_enemies(rail: RailPath, obstacles: list[Obstacle]) -> list[Enemy]:
    total = rail.total_length
    enemies: list[Enemy] = []
    next_id = 1

    wave_specs: list[tuple[str, float, float, float, float, float, float, float]] = [
        ("flank", 0.14, 62.0, -3.2, 0.4, -0.35, 0.15, 7.5),
        ("flank", 0.16, 68.0, 3.2, -0.2, 0.35, -0.10, 7.5),
        ("swoop", 0.22, 66.0, -0.4, 3.0, -0.20, 0.25, 8.5),
        ("swoop", 0.26, 70.0, 0.6, -2.9, 0.30, -0.15, 8.5),
        ("flank", 0.32, 66.0, -3.3, -0.3, -0.15, 0.05, 9.0),
        ("flank", 0.34, 72.0, 3.3, 0.4, 0.25, 0.20, 9.0),
        ("choke", 0.44, 60.0, 3.0, 0.1, 0.20, 0.10, 6.5),
        ("choke", 0.51, 60.0, -3.0, 0.2, -0.20, 0.18, 6.5),
        ("choke", 0.58, 62.0, 3.0, -0.2, 0.05, -0.12, 6.5),
        ("flank", 0.67, 65.0, -3.2, 0.5, -0.30, 0.18, 8.5),
        ("swoop", 0.71, 66.0, 0.5, -2.8, 0.28, -0.10, 9.0),
        ("flank", 0.76, 65.0, 3.2, 0.3, 0.20, 0.15, 9.0),
        ("choke", 0.82, 58.0, -2.9, -0.1, -0.15, 0.05, 7.0),
        ("choke", 0.85, 58.0, 2.9, 0.1, 0.18, -0.10, 7.0),
    ]
    for kind, trig_frac, ahead, su_m, sv_m, tu_r, tv_r, close_spd in wave_specs:
        trigger_s = trig_frac * total
        base_s = min(total - 20.0, trigger_s + ahead)
        frame = rail.sample(base_s)
        spawn_u = su_m * frame.u_half
        spawn_v = sv_m * frame.v_half
        target_u = tu_r * frame.u_half
        target_v = tv_r * frame.v_half
        enemies.append(
            Enemy(
                enemy_id=next_id,
                kind=kind,
                trigger_s=trigger_s,
                base_s=base_s,
                s=base_s,
                u=spawn_u,
                v=spawn_v,
                spawn_u=spawn_u,
                spawn_v=spawn_v,
                target_u=target_u,
                target_v=target_v,
                close_speed=close_spd,
                position=frame.to_world(spawn_u, spawn_v),
                facing=frame.forward * -1.0,
                hp=3 if kind == "choke" else 2,
                fire_timer=0.85,
                phase=next_id * 0.9,
            )
        )
        next_id += 1

    ambush_obs_indices = [0, 2, 4, 6, 8]
    for obs_idx in ambush_obs_indices:
        if obs_idx >= len(obstacles):
            continue
        obs = obstacles[obs_idx]
        ambush_s = min(total - 22.0, obs.s + 6.5)
        frame = rail.sample(ambush_s)
        pop_dir = -1.0 if obs.u >= 0.0 else 1.0
        target_u = max(-frame.u_half * 0.65, min(frame.u_half * 0.65, obs.u + pop_dir * 4.5))
        target_v = max(-frame.v_half * 0.60, min(frame.v_half * 0.60, obs.v + 0.5))
        enemies.append(
            Enemy(
                enemy_id=next_id,
                kind="ambush",
                trigger_s=max(0.0, ambush_s - 82.0),
                base_s=ambush_s,
                s=ambush_s,
                u=obs.u,
                v=obs.v,
                spawn_u=obs.u,
                spawn_v=obs.v,
                target_u=target_u,
                target_v=target_v,
                close_speed=4.5,
                position=frame.to_world(obs.u, obs.v),
                facing=frame.forward * -1.0,
                hp=2,
                fire_timer=0.65,
                phase=next_id * 0.8,
            )
        )
        next_id += 1

    return enemies


class GameWorld:
    """Headless 3D rail-shooter simulation supporting both Planet Descent and Deep Space demos."""

    def __init__(self, rail: RailPath | None = None, *, stage: StageId = "planet") -> None:
        self.stage: StageId = stage
        if rail is not None:
            self.rail = rail
        elif stage == "space":
            self.rail = build_space_rail()
        else:
            self.rail = build_prototype_rail()

        self.planet: PlanetSurface | None = PlanetSurface() if stage == "planet" else None
        self.obstacles: list[Obstacle] = build_prototype_obstacles(self.rail) if stage == "planet" else []
        self.beacons: list[Beacon] = _build_space_beacons(self.rail) if stage == "space" else []
        self.enemies: list[Enemy] = (
            _build_space_enemies(self.rail) if stage == "space" else _build_planet_enemies(self.rail, self.obstacles)
        )
        self.wingmen: list[Wingman] = _build_wingmen()
        self.projectiles: list[Projectile] = []
        self.bursts: list[BurstEffect] = []
        self.elapsed: float = 0.0
        self.hit_flash_timer: float = 0.0

        self._start_s = min(START_S, self.rail.total_length * 0.12)
        start_frame = self.rail.sample(self._start_s)
        if stage == "space":
            self.ring_radius = SPACE_RING_RADIUS
            start_player_v = 0.0
            self.ring_center_u = 0.0
            self.ring_center_v = start_player_v - self.ring_radius
        else:
            self.ring_radius = min(start_frame.u_half, start_frame.v_half) * RING_RADIUS_RATIO
            start_player_v = min(start_frame.v_half - PLAYER_RADIUS - 0.5, self.ring_radius * 0.62)
            self.ring_center_u = 0.0
            self.ring_center_v = start_player_v - self.ring_radius

        self.player = PlayerState(
            s=self._start_s,
            u=0.0,
            v=start_player_v,
            world_pos=start_frame.to_world(0.0, start_player_v),
            forward=start_frame.forward,
            right=start_frame.right,
            up=start_frame.up,
            outward_dir=start_frame.up,
            aim_dir=start_frame.forward,
            section_name=start_frame.section_name,
        )

        cam_back = SPACE_CAMERA_BACK_DIST if stage == "space" else CAMERA_BACK_DIST
        cam_above = SPACE_CAMERA_ABOVE_OFFSET if stage == "space" else CAMERA_ABOVE_OFFSET
        cam_down = SPACE_CAMERA_LOOK_DOWN_OFFSET if stage == "space" else CAMERA_LOOK_DOWN_OFFSET
        cam_frame = self.rail.sample(max(0.0, self._start_s - cam_back))
        look_frame = self.rail.sample(min(self.rail.total_length, self._start_s + CAMERA_LOOK_AHEAD))
        self.camera = CameraState(
            position=cam_frame.to_world(0.0, cam_above),
            target=look_frame.to_world(0.0, cam_down),
            up=cam_frame.up,
            smooth_u=0.0,
            smooth_v=0.0 if stage == "space" else self.ring_center_v,
        )
        self._update_formation(start_frame, dt=0.0)
        self._update_player_frame(start_frame)
        self._update_camera(dt=1.0)

    def reset(self) -> None:
        """Reset player, wingman ring, beacons, enemies, and projectiles back to stage start."""
        self.projectiles.clear()
        self.bursts.clear()
        self.beacons = _build_space_beacons(self.rail) if self.stage == "space" else []
        self.enemies = (
            _build_space_enemies(self.rail)
            if self.stage == "space"
            else _build_planet_enemies(self.rail, self.obstacles)
        )
        self.wingmen = _build_wingmen()
        self.elapsed = 0.0
        self.hit_flash_timer = 0.0
        start_frame = self.rail.sample(self._start_s)
        if self.stage == "space":
            self.ring_radius = SPACE_RING_RADIUS
            start_player_v = 0.0
        else:
            self.ring_radius = min(start_frame.u_half, start_frame.v_half) * RING_RADIUS_RATIO
            start_player_v = min(start_frame.v_half - PLAYER_RADIUS - 0.5, self.ring_radius * 0.62)
        self.ring_center_u = 0.0
        self.ring_center_v = start_player_v - self.ring_radius

        self.player = PlayerState(
            s=self._start_s,
            u=0.0,
            v=start_player_v,
            world_pos=start_frame.to_world(0.0, start_player_v),
            forward=start_frame.forward,
            right=start_frame.right,
            up=start_frame.up,
            outward_dir=start_frame.up,
            aim_dir=start_frame.forward,
            section_name=start_frame.section_name,
        )
        self.camera.smooth_u = 0.0
        self.camera.smooth_v = 0.0 if self.stage == "space" else self.ring_center_v
        self._update_formation(start_frame, dt=0.0)
        self._update_player_frame(start_frame)
        self._update_camera(dt=1.0)

    @property
    def aim_point(self) -> Vec3:
        """World-space aim point ahead/diagonally into depth for reticle projection."""
        return self.player.world_pos + self.player.aim_dir * AIM_AHEAD_DIST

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

        self.elapsed += dt
        self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
        self.player.invuln_timer = max(0.0, self.player.invuln_timer - dt)
        self.player.fire_cooldown = max(0.0, self.player.fire_cooldown - dt)

        target_speed = BASE_SPEED
        if inp.boost and not inp.brake:
            target_speed = BOOST_SPEED
        elif inp.brake and not inp.boost:
            target_speed = BRAKE_SPEED
        blend = min(1.0, dt * 6.0)
        self.player.speed += (target_speed - self.player.speed) * blend

        next_s = self.player.s + self.player.speed * dt
        end_s = max(self._start_s + 10.0, self.rail.total_length - END_MARGIN_S)
        if next_s >= end_s:
            self.player.lap += 1
            self.player.s = self._start_s
            self.projectiles.clear()
            self._respawn_stage_entities()
        else:
            self.player.s = next_s

        frame = self.rail.sample(self.player.s)
        self.player.in_choke_zone = frame.u_half < CHOKE_WIDTH_THRESHOLD
        self.player.section_name = frame.section_name

        # Move across screen plane (u, v)
        self.player.u += inp.move_x * PLAYER_STRAFE_SPEED * dt
        self.player.v += inp.move_y * PLAYER_STRAFE_SPEED * dt

        max_u = max(1.0, frame.u_half - PLAYER_RADIUS)
        max_v = max(1.0, frame.v_half - PLAYER_RADIUS)
        self.player.u = max(-max_u, min(max_u, self.player.u))
        self.player.v = max(-max_v, min(max_v, self.player.v))

        has_manual_aim = abs(inp.aim_x) > MANUAL_AIM_DEADBAND or abs(inp.aim_y) > MANUAL_AIM_DEADBAND
        if has_manual_aim:
            target_aim_u = inp.aim_x * AIM_STICK_DEFLECT_X
            target_aim_v = inp.aim_y * AIM_STICK_DEFLECT_Y
        else:
            target_aim_u = inp.move_x * AIM_MOVE_LEAD_X
            target_aim_v = inp.move_y * AIM_MOVE_LEAD_Y

        aim_blend = min(1.0, dt * 12.0)
        self.player.aim_u += (target_aim_u - self.player.aim_u) * aim_blend
        self.player.aim_v += (target_aim_v - self.player.aim_v) * aim_blend

        target_bank = -(inp.move_x * 0.35 + self.player.aim_u * 0.22)
        target_pitch = -inp.move_y * 0.14 + self.player.aim_v * 0.20
        att_blend = min(1.0, dt * 10.0)
        self.player.bank_angle += (target_bank - self.player.bank_angle) * att_blend
        self.player.pitch_angle += (target_pitch - self.player.pitch_angle) * att_blend

        self._update_formation(frame, dt)
        self._update_player_frame(frame)

        if inp.fire and self.player.fire_cooldown <= 0.0:
            self._spawn_player_shot()
            self.player.fire_cooldown = PLAYER_FIRE_INTERVAL

        self._check_player_collisions(frame)
        self._update_beacons(dt)
        self._update_enemies(dt)
        self._update_wingman_fire(dt)
        self._update_projectiles(dt)
        self._update_bursts(dt)
        self._update_camera(dt)

    def _update_formation(self, frame: RailFrame, dt: float) -> None:
        """Keep the 6-slot circle anchored so the player sits near the 12 o'clock (1/6) vertex."""
        if self.stage == "space":
            # Deep space stage keeps a fixed 2x-scale ring so wingmen frame the wide horizon & extend off-screen
            self.ring_radius = SPACE_RING_RADIUS
        else:
            target_radius = min(frame.u_half, frame.v_half) * RING_RADIUS_RATIO
            rad_blend = min(1.0, dt * 4.0) if dt > 0.0 else 1.0
            self.ring_radius += (target_radius - self.ring_radius) * rad_blend

        target_cu = self.player.u
        target_cv = self.player.v - self.ring_radius
        c_blend = min(1.0, dt * 2.4) if dt > 0.0 else 1.0
        self.ring_center_u += (target_cu - self.ring_center_u) * c_blend
        self.ring_center_v += (target_cv - self.ring_center_v) * c_blend

        for wm in self.wingmen:
            bob = math.sin(self.elapsed * 2.0 + wm.slot_index * 1.3) * 0.24
            r = self.ring_radius + bob
            wm.u = self.ring_center_u + math.cos(wm.angle_rad) * r
            wm.v = self.ring_center_v + math.sin(wm.angle_rad) * r
            wm.position = frame.to_world(wm.u, wm.v)

            radial_world = frame.right * math.cos(wm.angle_rad) + frame.up * math.sin(wm.angle_rad)
            wm.outward_dir = radial_world.normalize()

    def _update_player_frame(self, frame: RailFrame) -> None:
        self.player.world_pos = frame.to_world(self.player.u, self.player.v)
        self.player.forward = frame.forward
        self.player.right = frame.right
        self.player.up = frame.up

        du = self.player.u - self.ring_center_u
        dv = self.player.v - self.ring_center_v
        dist = math.hypot(du, dv)
        if dist > 0.45:  # noqa: PLR2004
            raw_out = frame.right * (du / dist) + frame.up * (dv / dist)
            weight = min(1.0, (dist - 0.45) / 1.4)
            self.player.outward_dir = (frame.up * (1.0 - weight) + raw_out * weight).normalize()
        else:
            self.player.outward_dir = frame.up

        raw_aim = frame.forward + frame.right * self.player.aim_u + frame.up * self.player.aim_v
        self.player.aim_dir = raw_aim.normalize()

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
        else:
            self.player.shadow_hit = None
            self.player.obstacle_ahead_hit = None

    def _spawn_player_shot(self) -> None:
        spawn_pos = self.player.world_pos + self.player.aim_dir * 1.9
        velocity = self.player.aim_dir * PLAYER_SHOT_SPEED
        self.projectiles.append(
            Projectile(
                position=spawn_pos,
                velocity=velocity,
                friendly=True,
                ttl=2.0,
                radius=0.45,
                from_wingman=False,
            )
        )

    def _update_beacons(self, dt: float) -> None:
        for beacon in self.beacons:
            if beacon.alive:
                beacon.spin += dt * 1.6

    def _update_wingman_fire(self, dt: float) -> None:
        """Allow nearby wingmen on the ring to provide light covering fire against enemies."""
        targets: list[Vec3] = [e.position for e in self.enemies if e.alive and e.active and e.s > self.player.s + 10.0]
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
                wm.fire_cooldown = 1.85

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
            self._update_player_frame(frame)
            self._damage_player(1)

        for beacon in self.beacons:
            if not beacon.alive:
                continue
            if (self.player.world_pos - beacon.position).length() <= beacon.radius + PLAYER_RADIUS:
                beacon.alive = False
                self.bursts.append(BurstEffect(position=beacon.position, color=(1.0, 0.55, 0.20, 1.0)))
                self._damage_player(1)

    def _damage_player(self, amount: int) -> None:
        if self.player.invuln_timer > 0.0:
            return
        self.player.hp = max(0, self.player.hp - amount)
        self.player.invuln_timer = INVULN_DURATION
        self.hit_flash_timer = 0.25
        if self.player.hp == 0:
            self.player.hp = self.player.max_hp
            self.player.score = max(0, self.player.score - 200)

    def _respawn_stage_entities(self) -> None:
        for enemy in self.enemies:
            enemy.alive = True
            enemy.active = False
            enemy.entry_t = 0.0
            enemy.hp = 3 if enemy.kind == "choke" else 2
            enemy.s = enemy.base_s
            enemy.u = enemy.spawn_u
            enemy.v = enemy.spawn_v
            frame = self.rail.sample(enemy.s)
            enemy.position = frame.to_world(enemy.u, enemy.v)
            enemy.facing = frame.forward * -1.0
        for beacon in self.beacons:
            beacon.alive = True
            beacon.hp = 2

    def _update_enemies(self, dt: float) -> None:
        for enemy in self.enemies:
            if not enemy.alive:
                continue

            if not enemy.active:
                if self.player.s >= enemy.trigger_s:
                    enemy.active = True
                    enemy.entry_t = 0.0
                else:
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
            weave_u = math.sin(self.elapsed * 2.1 + enemy.phase) * 1.6 * ease
            weave_v = math.cos(self.elapsed * 1.6 + enemy.phase) * 0.9 * ease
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
                    enemy.fire_timer = 1.15 if enemy.kind == "choke" else 1.55

    def _spawn_enemy_shot(self, enemy: Enemy) -> None:
        lead_target = self.player.world_pos + self.player.forward * (self.player.speed * 0.30)
        to_target = lead_target - enemy.position
        dist = to_target.length()
        if dist < 1e-4:  # noqa: PLR2004
            return
        direction = to_target * (1.0 / dist)
        self.projectiles.append(
            Projectile(
                position=enemy.position + direction * (enemy.radius + 0.5),
                velocity=direction * ENEMY_SHOT_SPEED,
                friendly=False,
                ttl=3.2,
                radius=0.45,
            )
        )

    def _update_projectiles(self, dt: float) -> None:
        remaining: list[Projectile] = []
        for proj in self.projectiles:
            proj.ttl -= dt
            if proj.ttl <= 0.0:
                continue
            proj.position = proj.position + proj.velocity * dt

            if self._hits_obstacle(proj.position, proj.radius):
                continue

            if proj.friendly:
                if self._try_hit_beacon(proj) or self._try_hit_enemy(proj):
                    continue
            elif (proj.position - self.player.world_pos).length() <= PLAYER_RADIUS + proj.radius:
                self._damage_player(1)
                continue

            remaining.append(proj)

        self.projectiles = remaining

    def _try_hit_beacon(self, proj: Projectile) -> bool:
        for beacon in self.beacons:
            if not beacon.alive:
                continue
            if (proj.position - beacon.position).length() <= beacon.radius + proj.radius:
                beacon.hp -= 1
                if beacon.hp <= 0:
                    beacon.alive = False
                    self.player.beacons_destroyed += 1
                    self.player.score += 200 if not proj.from_wingman else 100
                    self.bursts.append(BurstEffect(position=beacon.position, color=(1.0, 0.80, 0.30, 1.0)))
                return True
        return False

    def _try_hit_enemy(self, proj: Projectile) -> bool:
        for enemy in self.enemies:
            if not enemy.alive or not enemy.active:
                continue
            if (proj.position - enemy.position).length() <= enemy.radius + proj.radius:
                enemy.hp -= 1
                if enemy.hp <= 0:
                    enemy.alive = False
                    self.player.kills += 1
                    bonus = 150 if enemy.kind in ("ambush", "choke") else 100
                    self.player.score += bonus if not proj.from_wingman else bonus // 2
                    self.bursts.append(BurstEffect(position=enemy.position, color=(1.0, 0.45, 0.25, 1.0)))
                return True
        return False

    def _update_bursts(self, dt: float) -> None:
        alive_bursts: list[BurstEffect] = []
        for burst in self.bursts:
            burst.age += dt
            if burst.age < burst.duration:
                alive_bursts.append(burst)
        self.bursts = alive_bursts

    def _hits_obstacle(self, point: Vec3, radius: float) -> bool:
        return any(point_hits_obstacle(point, radius, obs) for obs in self.obstacles)

    def _update_camera(self, dt: float) -> None:
        cam_blend = min(1.0, dt * 5.0)
        if self.stage == "space":
            # Center camera on the player near the 12 o'clock arc of the giant 2x fixed ring
            # so flanking wingmen appear near screen edges while the far side extends off-screen.
            self.camera.smooth_u += (self.player.u - self.camera.smooth_u) * cam_blend
            self.camera.smooth_v += (self.player.v - self.camera.smooth_v) * cam_blend
            cam_frame = self.rail.sample(max(0.0, self.player.s - SPACE_CAMERA_BACK_DIST))
            look_frame = self.rail.sample(min(self.rail.total_length, self.player.s + CAMERA_LOOK_AHEAD))
            self.camera.position = cam_frame.to_world(
                self.camera.smooth_u * 0.45,
                self.camera.smooth_v * 0.40 + SPACE_CAMERA_ABOVE_OFFSET,
            )
            self.camera.target = look_frame.to_world(
                self.camera.smooth_u * 0.25,
                self.camera.smooth_v * 0.22 + SPACE_CAMERA_LOOK_DOWN_OFFSET,
            )
            self.camera.up = cam_frame.up
            return

        self.camera.smooth_u += (self.ring_center_u - self.camera.smooth_u) * cam_blend
        self.camera.smooth_v += (self.ring_center_v - self.camera.smooth_v) * cam_blend

        cam_frame = self.rail.sample(max(0.0, self.player.s - CAMERA_BACK_DIST))
        look_frame = self.rail.sample(min(self.rail.total_length, self.player.s + CAMERA_LOOK_AHEAD))

        self.camera.position = cam_frame.to_world(
            self.camera.smooth_u * 0.55,
            self.camera.smooth_v * 0.65 + CAMERA_ABOVE_OFFSET,
        )
        self.camera.target = look_frame.to_world(
            self.camera.smooth_u * 0.35,
            self.camera.smooth_v * 0.35 + CAMERA_LOOK_DOWN_OFFSET,
        )
        self.camera.up = cam_frame.up
