# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyglet.math import Vec3

from dswarm.geometry import (
    Obstacle,
    PlanetSurface,
    RayHit,
    build_prototype_obstacles,
    point_hits_obstacle,
)
from dswarm.rail import RailFrame, RailPath, build_prototype_rail

if TYPE_CHECKING:
    from dswarm.input import InputState

START_S = 50.0
END_MARGIN_S = 26.0
BASE_SPEED = 24.0
BOOST_SPEED = 42.0
BRAKE_SPEED = 12.0
PLAYER_STRAFE_SPEED = 17.0
PLAYER_RADIUS = 0.90
PLAYER_FIRE_INTERVAL = 0.14
PLAYER_SHOT_SPEED = 140.0
ENEMY_SHOT_SPEED = 40.0
CHOKE_WIDTH_THRESHOLD = 8.2
INVULN_DURATION = 1.1
ENEMY_DESPAWN_BEHIND = 12.0

# Shallower behind-and-above camera over the hovering aircraft
CAMERA_BACK_DIST = 16.5
CAMERA_ABOVE_OFFSET = 5.6
CAMERA_LOOK_AHEAD = 46.0
CAMERA_LOOK_DOWN_OFFSET = -2.2
AIM_AHEAD_DIST = 54.0
AIM_STICK_DEFLECT_X = 0.48
AIM_STICK_DEFLECT_Y = 0.42
AIM_MOVE_LEAD_X = 0.22
AIM_MOVE_LEAD_Y = 0.18
MANUAL_AIM_DEADBAND = 0.05


@dataclass(slots=True)
class PlayerState:
    """Mutable state of the hovering descending player craft."""

    s: float = START_S
    u: float = 0.0
    v: float = 0.0
    world_pos: Vec3 = field(default_factory=lambda: Vec3(0.0, 196.0, 0.0))
    forward: Vec3 = field(default_factory=lambda: Vec3(0.0, -0.5, -0.866))
    right: Vec3 = field(default_factory=lambda: Vec3(1.0, 0.0, 0.0))
    up: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.866, -0.5))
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
    lap: int = 1
    in_choke_zone: bool = False
    section_name: str = "HIGH ORBIT"
    shadow_hit: RayHit | None = None
    obstacle_ahead_hit: RayHit | None = None


@dataclass(slots=True)
class Enemy:
    """Low-poly enemy unit that swoops in from off-screen or ambushes from behind terrain."""

    enemy_id: int
    kind: str  # "flank", "swoop", "ambush", "choke"
    trigger_s: float  # Player s position that triggers this enemy's entry
    base_s: float  # Initial s along the rail
    s: float
    u: float
    v: float
    spawn_u: float  # Off-screen or behind-cover starting offset
    spawn_v: float
    target_u: float  # Combat lane offset
    target_v: float
    close_speed: float  # Speed moving toward the player along -s once active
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
    """Laser bolt fired by the player or an enemy."""

    position: Vec3
    velocity: Vec3
    friendly: bool
    ttl: float
    radius: float = 0.40


@dataclass(slots=True)
class CameraState:
    """Smoothed shallow behind-and-above camera state."""

    position: Vec3
    target: Vec3
    up: Vec3
    smooth_u: float = 0.0
    smooth_v: float = 0.0


def _build_prototype_enemies(rail: RailPath, obstacles: list[Obstacle]) -> list[Enemy]:
    total = rail.total_length
    enemies: list[Enemy] = []
    next_id = 1

    # 1) Off-screen flankers & high/low swoopers approaching from outside the viewport
    # (kind, trigger_frac, ahead_offset, spawn_u_mult, spawn_v_mult, target_u_ratio, target_v_ratio, close_speed)
    wave_specs: list[tuple[str, float, float, float, float, float, float, float]] = [
        # Early orbit wave: sweep in from left & right screen edges
        ("flank", 0.12, 62.0, -3.2, 0.4, -0.35, 0.15, 7.5),
        ("flank", 0.14, 68.0, 3.2, -0.2, 0.35, -0.10, 7.5),
        # Asteroid layer: swoop down from off-screen top & rise from off-screen bottom
        ("swoop", 0.21, 66.0, -0.4, 3.0, -0.20, 0.25, 8.5),
        ("swoop", 0.25, 70.0, 0.6, -2.9, 0.30, -0.15, 8.5),
        ("flank", 0.31, 66.0, -3.3, -0.3, -0.15, 0.05, 9.0),
        ("flank", 0.33, 72.0, 3.3, 0.4, 0.25, 0.20, 9.0),
        # Orbital station choke interceptors rushing in from off-screen sides
        ("choke", 0.44, 60.0, 3.0, 0.1, 0.20, 0.10, 6.5),
        ("choke", 0.51, 60.0, -3.0, 0.2, -0.20, 0.18, 6.5),
        ("choke", 0.58, 62.0, 3.0, -0.2, 0.05, -0.12, 6.5),
        # Crater approach & planet surface waves swooping from edges & rising from below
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

    # 2) Terrain blind-spot ambushers hiding behind rocks/station decks until player approaches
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
    """Headless shallow-descent hover-shooter simulation with off-screen approaching enemies."""

    def __init__(self, rail: RailPath | None = None) -> None:
        self.rail = rail if rail is not None else build_prototype_rail()
        self.planet = PlanetSurface()
        self.obstacles: list[Obstacle] = build_prototype_obstacles(self.rail)
        self.enemies: list[Enemy] = _build_prototype_enemies(self.rail, self.obstacles)
        self.projectiles: list[Projectile] = []
        self.elapsed: float = 0.0
        self.hit_flash_timer: float = 0.0

        self._start_s = min(START_S, self.rail.total_length * 0.12)
        start_frame = self.rail.sample(self._start_s)
        self.player = PlayerState(
            s=self._start_s,
            u=0.0,
            v=0.0,
            world_pos=start_frame.position,
            forward=start_frame.forward,
            right=start_frame.right,
            up=start_frame.up,
            aim_dir=start_frame.forward,
            section_name=start_frame.section_name,
        )
        cam_frame = self.rail.sample(max(0.0, self._start_s - CAMERA_BACK_DIST))
        look_frame = self.rail.sample(min(self.rail.total_length, self._start_s + CAMERA_LOOK_AHEAD))
        self.camera = CameraState(
            position=cam_frame.to_world(0.0, CAMERA_ABOVE_OFFSET),
            target=look_frame.to_world(0.0, CAMERA_LOOK_DOWN_OFFSET),
            up=cam_frame.up,
        )
        self._update_player_frame(start_frame)

    def reset(self) -> None:
        """Reset player, enemies, and projectiles back to high orbit."""
        self.projectiles.clear()
        self.enemies = _build_prototype_enemies(self.rail, self.obstacles)
        self.elapsed = 0.0
        self.hit_flash_timer = 0.0
        start_frame = self.rail.sample(self._start_s)
        self.player = PlayerState(
            s=self._start_s,
            u=0.0,
            v=0.0,
            world_pos=start_frame.position,
            forward=start_frame.forward,
            right=start_frame.right,
            up=start_frame.up,
            aim_dir=start_frame.forward,
            section_name=start_frame.section_name,
        )
        self.camera.smooth_u = 0.0
        self.camera.smooth_v = 0.0
        self._update_player_frame(start_frame)
        self._update_camera(dt=1.0)

    @property
    def aim_point(self) -> Vec3:
        """World-space aim point ahead/diagonally into depth for reticle projection."""
        return self.player.world_pos + self.player.aim_dir * AIM_AHEAD_DIST

    @property
    def altitude(self) -> float:
        """Current altitude above the planet surface datum (y = 0)."""
        return max(0.0, self.player.world_pos.y)

    @property
    def below_distance(self) -> float | None:
        """Distance to the surface or obstacle directly beneath the hovering craft."""
        if self.player.shadow_hit is not None:
            return self.player.shadow_hit.distance
        if self.player.obstacle_ahead_hit is not None:
            return self.player.obstacle_ahead_hit.distance
        return None

    def update(self, dt: float, inp: InputState) -> None:
        """Advance the shallow-descent hover-shooter simulation by dt seconds."""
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
            self._respawn_enemies()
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

        # Diagonal aim: explicit right-stick / arrow keys override gentle movement lead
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

        # Hovering VTOL attitude: bank on strafe, tilt nose slightly down when moving up-screen
        target_bank = -(inp.move_x * 0.40 + self.player.aim_u * 0.25)
        target_pitch = -inp.move_y * 0.16 + self.player.aim_v * 0.22
        att_blend = min(1.0, dt * 10.0)
        self.player.bank_angle += (target_bank - self.player.bank_angle) * att_blend
        self.player.pitch_angle += (target_pitch - self.player.pitch_angle) * att_blend

        self._update_player_frame(frame)

        if inp.fire and self.player.fire_cooldown <= 0.0:
            self._spawn_player_shot()
            self.player.fire_cooldown = PLAYER_FIRE_INTERVAL

        self._check_player_obstacle_collisions(frame)
        self._update_enemies(dt)
        self._update_projectiles(dt)
        self._update_camera(dt)

    def _update_player_frame(self, frame: RailFrame) -> None:
        self.player.world_pos = frame.to_world(self.player.u, self.player.v)
        self.player.forward = frame.forward
        self.player.right = frame.right
        self.player.up = frame.up

        raw_aim = frame.forward + frame.right * self.player.aim_u + frame.up * self.player.aim_v
        self.player.aim_dir = raw_aim.normalize()

        # 1) True vertical downward hover shadow (-Y) onto decks/rocks/planet directly beneath the craft
        self.player.shadow_hit = self.planet.raycast(
            self.player.world_pos,
            Vec3(0.0, -1.0, 0.0),
            obstacles=self.obstacles,
            max_distance=240.0,
        )
        # 2) Forward glide-path warning ray onto obstacles directly ahead on the descent trajectory
        ahead_hit = self.planet.raycast(
            self.player.world_pos,
            frame.forward,
            obstacles=self.obstacles,
            max_distance=110.0,
        )
        self.player.obstacle_ahead_hit = ahead_hit if (ahead_hit is not None and ahead_hit.is_obstacle) else None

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
            )
        )

    def _check_player_obstacle_collisions(self, frame: RailFrame) -> None:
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

    def _damage_player(self, amount: int) -> None:
        if self.player.invuln_timer > 0.0:
            return
        self.player.hp = max(0, self.player.hp - amount)
        self.player.invuln_timer = INVULN_DURATION
        self.hit_flash_timer = 0.25
        if self.player.hp == 0:
            self.player.hp = self.player.max_hp
            self.player.score = max(0, self.player.score - 200)

    def _respawn_enemies(self) -> None:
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
            # Smooth ease-out swoop from outside screen (or behind cover) into combat lane
            ease = 1.0 - (1.0 - enemy.entry_t) ** 3

            # Close in steadily toward the player along the rail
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

            # Start firing once swooped well into the player's view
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
                hit_enemy = False
                for enemy in self.enemies:
                    if not enemy.alive or not enemy.active:
                        continue
                    if (proj.position - enemy.position).length() <= enemy.radius + proj.radius:
                        enemy.hp -= 1
                        if enemy.hp <= 0:
                            enemy.alive = False
                            self.player.kills += 1
                            self.player.score += 150 if enemy.kind in ("ambush", "choke") else 100
                        hit_enemy = True
                        break
                if hit_enemy:
                    continue
            elif (proj.position - self.player.world_pos).length() <= PLAYER_RADIUS + proj.radius:
                self._damage_player(1)
                continue

            remaining.append(proj)

        self.projectiles = remaining

    def _hits_obstacle(self, point: Vec3, radius: float) -> bool:
        return any(point_hits_obstacle(point, radius, obs) for obs in self.obstacles)

    def _update_camera(self, dt: float) -> None:
        cam_blend = min(1.0, dt * 6.0)
        self.camera.smooth_u += (self.player.u - self.camera.smooth_u) * cam_blend
        self.camera.smooth_v += (self.player.v - self.camera.smooth_v) * cam_blend

        cam_frame = self.rail.sample(max(0.0, self.player.s - CAMERA_BACK_DIST))
        look_frame = self.rail.sample(min(self.rail.total_length, self.player.s + CAMERA_LOOK_AHEAD))

        # Shallow behind-and-above camera looking across the hovering aircraft toward the planet below
        self.camera.position = cam_frame.to_world(
            self.camera.smooth_u * 0.42,
            self.camera.smooth_v * 0.36 + CAMERA_ABOVE_OFFSET,
        )
        self.camera.target = look_frame.to_world(
            self.camera.smooth_u * 0.22,
            self.camera.smooth_v * 0.18 + CAMERA_LOOK_DOWN_OFFSET,
        )
        self.camera.up = cam_frame.up
