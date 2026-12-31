# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""How the enemies that several stages share move and fire."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from dswarm.entities import (
    Enemy,
    MoonTank,
    Projectile,
    SpringTrap,
)
from dswarm.geometry import (
    compute_rock_surface_pose,
    moon_terrain_height,
    ray_sphere_intersect,
)
from dswarm.placement import (
    sample_chain_path,
)
from dswarm.tuning import (
    BASE_SPEED,
    CHARGER_BRAKE_BAND,
    CHARGER_HOLD_DIST,
    CHARGER_LUNGE_SPEED,
    CRAB_LEAP_CLOSING_SPEED,
    CRAB_LEAP_TTL,
    CRAB_MIN_SEPARATION_SPEED,
    CRAB_ONSCREEN_NDC_X,
    CRAB_ONSCREEN_NDC_Y,
    ENEMY_DESPAWN_BEHIND,
    ENEMY_SHOT_SPEED,
    METEOR_CHAIN_DIAG_STEP,
    METEOR_SOLID_CORE_RATIO,
    MOON_ENEMY_MIN_ALTITUDE,
    MOON_ENEMY_OVERLOOK_OFFSET,
    MOON_ENEMY_PULLUP_AHEAD,
    MOON_ENEMY_TERRAIN_CLEARANCE,
    REPAIR_BOT_ACTIVE_AHEAD,
    REPAIR_BUSY_MOVE_SHARE,
    REPAIR_BUSY_SPOTS,
    REPAIR_BUSY_STEP_TIME,
    REPAIR_PILLAR_RADIUS,
    SPIRAL_EXPAND_TIME,
    STATION_CHAIN_CLEARANCE,
    STRONGHOLD_SHOT_SPEED,
)

if TYPE_CHECKING:
    from pyglet.math import Vec3

    from dswarm.world import GameWorld


def repair_bot_shift(bot: Enemy, elapsed: float) -> float:
    """Return how far a repair robot is from the middle of its beat on the pillar, outward from the hull."""
    if not bot.is_busy:
        return math.sin(elapsed * 0.9 + bot.phase) * 1.2
    step, progress = divmod(elapsed / REPAIR_BUSY_STEP_TIME + bot.phase, 1.0)
    count = len(REPAIR_BUSY_SPOTS)
    start, end = REPAIR_BUSY_SPOTS[int(step) % count], REPAIR_BUSY_SPOTS[(int(step) + 1) % count]
    t = min(1.0, progress / REPAIR_BUSY_MOVE_SHARE)
    return start + (end - start) * t * t * (3.0 - 2.0 * t)


class EnemyMotion:
    """Moves the enemies and lets them fire. The state is in the world."""

    def __init__(self, world: GameWorld) -> None:
        self.world = world

    def update_enemies(self, dt: float) -> None:
        world = self.world
        if world.stage == "stronghold":
            # Descent gauntlet enemies hover along the helical descent shaft and fire as player dives past
            for enemy in world.enemies:
                if not enemy.alive:
                    continue
                if enemy.kind == "sentry":
                    world.stronghold_stage.update_sentry(enemy, dt)
                    continue
                rel = enemy.position - world.player.world_pos
                ahead = rel.dot(world.player.forward)
                if ahead < -ENEMY_DESPAWN_BEHIND:
                    enemy.alive = False
                    continue
                if 10.0 < ahead < 90.0:  # noqa: PLR2004
                    enemy.fire_timer -= dt
                    if enemy.fire_timer <= 0.0:
                        self.spawn_enemy_shot(enemy)
                        enemy.fire_timer = 2.05
            return

        for enemy in world.enemies:
            if not enemy.alive:
                continue

            if isinstance(enemy, MoonTank):
                world.moon_stage.update_tank(enemy, dt)
                continue
            if isinstance(enemy, SpringTrap):
                world.moon_stage.update_springer(enemy, dt)
                continue
            if enemy.kind == "chain":
                self._update_chain_enemy(enemy, dt)
                continue
            if enemy.kind == "crab":
                self._update_crab_enemy(enemy, dt)
                continue
            if enemy.kind == "hatch_drone":
                world.fleet_stage.update_hatch_drone_enemy(enemy, dt)
                continue
            if enemy.kind == "repair_bot":
                self._update_repair_bot(enemy)
                continue

            if not enemy.active:
                if world.player.s >= enemy.trigger_s:
                    enemy.active = True
                    enemy.entry_t = 0.0
                    enemy.age = 0.0
                    enemy.hold_timer = 0.0
                    enemy.charger_state = "rush"
                else:
                    continue

            enemy.age += dt
            if enemy.kind == "bomber":
                world.planet_stage.update_bomber(enemy, dt)
                continue
            if enemy.kind == "howitzer":
                world.planet_stage.update_howitzer(enemy, dt)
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
            ahead_dist = enemy.s - world.player.s
            if ahead_dist < -ENEMY_DESPAWN_BEHIND:
                enemy.alive = False
                continue

            frame = world.rail.sample(enemy.s)
            if world.stage == "moon":
                # High-altitude overlook arc: descend from high above crater walls, sweep across while
                # looking down at the player, then pull up overhead without ever clipping terrain ridges
                weave_u = math.sin(world.elapsed * 1.45 + enemy.phase) * 2.4 * ease
                weave_v = math.cos(world.elapsed * 1.25 + enemy.phase) * 0.9 * ease
                pullup_v = (
                    ((MOON_ENEMY_PULLUP_AHEAD - ahead_dist) ** 1.35) * 0.14
                    if ahead_dist < MOON_ENEMY_PULLUP_AHEAD
                    else 0.0
                )
                enemy.u = enemy.spawn_u + (enemy.target_u - enemy.spawn_u) * ease + weave_u
                enemy.v = enemy.spawn_v + (enemy.target_v - enemy.spawn_v) * ease + weave_v + pullup_v
                raw_pos = frame.to_world(enemy.u, enemy.v)
                terrain_y = moon_terrain_height(raw_pos.x, raw_pos.z, world.crater_ridges)
                min_world_y = max(
                    MOON_ENEMY_MIN_ALTITUDE,
                    terrain_y + MOON_ENEMY_TERRAIN_CLEARANCE,
                    world.player.world_pos.y + MOON_ENEMY_OVERLOOK_OFFSET,
                )
                if raw_pos.y < min_world_y:
                    enemy.v += min_world_y - raw_pos.y
                    raw_pos = frame.to_world(enemy.u, enemy.v)
                enemy.position = raw_pos

                move_delta = enemy.position - prev_pos
                move_dir = move_delta.normalize() if move_delta.length() > 1e-3 else frame.forward * -1.0  # noqa: PLR2004
                to_player = world.player.world_pos - enemy.position
                if ahead_dist > 8.0 and to_player.length() > 1e-3:  # noqa: PLR2004
                    look_dir = to_player.normalize()
                    blended = move_dir * 0.35 + look_dir * 0.65
                    enemy.facing = blended.normalize() if blended.length() > 1e-4 else look_dir  # noqa: PLR2004
                else:
                    enemy.facing = move_dir
            else:
                weave_amp_u = 1.15 if enemy.formation_id > 0 else 1.6
                weave_amp_v = 0.65 if enemy.formation_id > 0 else 0.9
                weave_u = math.sin(world.elapsed * 1.85 + enemy.phase) * weave_amp_u * ease
                weave_v = math.cos(world.elapsed * 1.45 + enemy.phase) * weave_amp_v * ease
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
                    self.spawn_enemy_shot(enemy)
                    if world.stage == "asteroid":
                        enemy.fire_timer = 2.65
                    elif enemy.formation_id > 0:
                        enemy.fire_timer = 1.95 if enemy.kind == "choke" else 2.25
                    else:
                        enemy.fire_timer = 1.15 if enemy.kind == "choke" else 1.55

    def _update_spiral_enemy(self, enemy: Enemy, dt: float) -> None:
        """Move a power-up carrier slowly along a smooth helix emerging from deep ahead."""
        world = self.world
        enemy.s = min(world.rail.total_length - 8.0, max(0.0, enemy.s - enemy.close_speed * dt))
        ahead_dist = enemy.s - world.player.s
        if ahead_dist < -ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            return

        radius_scale = 0.35 + 0.65 * min(1.0, enemy.age / SPIRAL_EXPAND_TIME)
        theta = enemy.phase + enemy.age * enemy.spiral_speed
        enemy.u = enemy.target_u + math.cos(theta) * enemy.spiral_radius_u * radius_scale
        enemy.v = enemy.target_v + math.sin(theta) * enemy.spiral_radius_v * radius_scale

        frame = world.rail.sample(enemy.s)
        enemy.position = frame.to_world(enemy.u, enemy.v)
        enemy.facing = frame.forward * -1.0
        spin_dir = 1.0 if enemy.spiral_speed >= 0.0 else -1.0
        enemy.spin_angle += dt * 1.9 * spin_dir

    def _update_charger_enemy(self, enemy: Enemy, dt: float) -> None:
        """Rush down the formation ring axis at high speed, brake and fan out around the ring, then lunge."""
        world = self.world
        hold_dist = enemy.hold_dist if enemy.hold_dist > 0.0 else CHARGER_HOLD_DIST
        ahead_dist = enemy.s - world.player.s

        if enemy.charger_state == "rush":
            if ahead_dist > hold_dist + CHARGER_BRAKE_BAND:
                enemy.s = max(0.0, enemy.s - enemy.close_speed * dt)
            else:
                frac = max(0.0, (ahead_dist - hold_dist) / CHARGER_BRAKE_BAND)
                rel_close = max(4.0, (world.player.speed + enemy.close_speed) * (frac**0.75))
                new_ahead = max(hold_dist, ahead_dist - rel_close * dt)
                enemy.s = min(world.rail.total_length - 6.0, world.player.s + new_ahead)
                if new_ahead <= hold_dist + 0.35:
                    enemy.charger_state = "hold"
                    enemy.hold_timer = 0.0

            frame = world.rail.sample(enemy.s)
            blend = min(1.0, dt * 2.4)
            enemy.u += (enemy.target_u - enemy.u) * blend
            enemy.v += (enemy.target_v - enemy.v) * blend
            enemy.spin_angle += dt * 4.5
        elif enemy.charger_state == "hold":
            enemy.hold_timer += dt
            bob_s = math.sin(enemy.hold_timer * 3.6 + enemy.phase) * 1.1
            desired_s = min(world.rail.total_length - 6.0, world.player.s + hold_dist + bob_s)
            # Match player forward speed first so hold_dist has zero steady-state lag
            enemy.s = min(world.rail.total_length - 6.0, enemy.s + world.player.speed * dt)
            enemy.s += (desired_s - enemy.s) * min(1.0, dt * 8.0)

            frame = world.rail.sample(enemy.s)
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
                self.spawn_enemy_shot(enemy)
                enemy.fire_timer = 1.45

            if enemy.hold_timer >= enemy.hold_duration:
                enemy.charger_state = "lunge"
        else:
            enemy.s = max(0.0, enemy.s - CHARGER_LUNGE_SPEED * dt)
            ahead_dist = enemy.s - world.player.s
            if ahead_dist < -ENEMY_DESPAWN_BEHIND:
                enemy.alive = False
                return
            frame = world.rail.sample(enemy.s)
            if ahead_dist > 5.0:  # noqa: PLR2004
                # Lunge radially outward from the ring center toward the formation rim
                du = enemy.target_u - world.ring_center_u
                dv = enemy.target_v - world.ring_center_v
                rad = math.hypot(du, dv)
                if rad > 1e-3:  # noqa: PLR2004
                    rim_u = world.ring_center_u + (du / rad) * world.ring_radius
                    rim_v = world.ring_center_v + (dv / rad) * world.ring_radius
                else:
                    rim_u = world.player.u
                    rim_v = world.player.v
                blend = min(1.0, dt * 2.0)
                enemy.u += (rim_u - enemy.u) * blend
                enemy.v += (rim_v - enemy.v) * blend
            enemy.spin_angle += dt * 7.5

        enemy.position = frame.to_world(enemy.u, enemy.v)
        to_player = world.player.world_pos - enemy.position
        if to_player.length() > 1e-3:  # noqa: PLR2004
            enemy.facing = to_player.normalize()
        else:
            enemy.facing = frame.forward * -1.0

    def _update_chain_enemy(self, enemy: Enemy, dt: float) -> None:
        """Advance a Gaplus-style chain drone along a shared parametric curve or asteroid wake."""
        world = self.world
        if not enemy.chain_started:
            if world.player.s > enemy.trigger_s + 40.0:
                enemy.alive = False
                return
            if world.player.s >= enemy.trigger_s:
                enemy.chain_started = True
                enemy.age = 0.0
            else:
                return

        enemy.age += dt
        tau = enemy.age - enemy.chain_delay
        if tau < 0.0:
            return

        if enemy.chain_pattern == "station_helix":
            cyl = world.station_cyl_by_id.get(enemy.host_cylinder_id)
            if cyl is None:
                enemy.alive = False
                enemy.active = False
                return
            drone_s = enemy.base_s - enemy.close_speed * tau
            ahead = drone_s - world.player.s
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
            enemy.s = max(0.0, min(world.rail.total_length - 4.0, drone_s))
            enemy.u = cyl.center_u + math.cos(theta) * orbit_r
            enemy.v = cyl.center_v + math.sin(theta) * orbit_r
            enemy.position = pos
            enemy.facing = vel_helix.normalize() if vel_helix.length() > 1e-4 else cyl.axis_dir * -1.0  # noqa: PLR2004
            enemy.spin_angle = 0.0
            if ahead > 12.0 and not world.fleet_stage.is_enemy_occluded_by_station(enemy):  # noqa: PLR2004
                enemy.fire_timer -= dt
                if enemy.fire_timer <= 0.0:
                    self.spawn_enemy_shot(enemy)
                    enemy.fire_timer = 3.6
            return

        if enemy.chain_pattern == "meteor_trail":
            host = world.meteor_by_id.get(enemy.host_meteor_id)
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

            frame = world.rail.sample(world.player.s)
            pos = frame.position + frame.forward * ahead + frame.right * u + frame.up * v
            # Point nose-to-tail along the 45-degree diagonal chain toward the lead drone / asteroid
            chain_fwd = (frame.forward * -1.0 - frame.right * in_u - frame.up * in_v).normalize()
            enemy.s = max(0.0, min(world.rail.total_length - 4.0, world.player.s + ahead))
            enemy.u = u
            enemy.v = v
            enemy.position = pos
            enemy.facing = chain_fwd
            enemy.spin_angle = 0.0
            if ahead > 12.0 and not self.is_enemy_occluded_by_meteor(enemy):  # noqa: PLR2004
                enemy.fire_timer -= dt
                if enemy.fire_timer <= 0.0:
                    self.spawn_enemy_shot(enemy)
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

        frame = world.rail.sample(world.player.s)
        pos = frame.position + frame.forward * ahead + frame.right * u + frame.up * v
        pos_n = frame.position + frame.forward * ahead_n + frame.right * u_n + frame.up * v_n

        enemy.s = min(world.rail.total_length - 4.0, world.player.s + ahead)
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
                self.spawn_enemy_shot(enemy)
                enemy.fire_timer = 3.6

    def _update_crab_enemy(self, enemy: Enemy, dt: float) -> None:
        """Ride a spinning asteroid facet or station drum until visible, then leap in zero-G."""
        world = self.world
        if enemy.crab_state == "perched":
            if enemy.host_cylinder_id > 0:
                world.fleet_stage.update_station_crab_perched(enemy, dt)
                return
            meteor = world.meteor_by_id.get(enemy.host_meteor_id)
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

            to_player = world.player.world_pos - pos
            dist = to_player.length()
            face_aim = to_player - normal * to_player.dot(normal)
            enemy.facing = face_aim.normalize() if face_aim.length() > 1e-4 else tangent  # noqa: PLR2004

            rel = pos - world.player.world_pos
            ahead = rel.dot(world.player.forward)
            facing_player = dist > 1e-4 and normal.dot(to_player * (1.0 / dist)) > 0.15  # noqa: PLR2004
            if ahead >= 5.0 and facing_player and self.is_point_on_screen(pos):  # noqa: PLR2004
                enemy.crab_visible_time += dt
                leap_delay = 0.16 + (enemy.host_face_index % 3) * 0.10
                if enemy.crab_visible_time >= leap_delay:
                    flight_time = max(0.50, min(1.35, dist / CRAB_LEAP_CLOSING_SPEED))
                    future_s = min(world.rail.total_length - 2.0, world.player.s + world.player.speed * flight_time)
                    intercept = world.rail.sample(future_s).to_world(world.player.u, world.player.v)
                    v_crab = (intercept - pos) * (1.0 / flight_time)
                    m_frame = world.rail.sample(meteor.s)
                    v_meteor = m_frame.right * meteor.vel_u + m_frame.up * meteor.vel_v + m_frame.forward * meteor.vel_s
                    if (v_crab - v_meteor).dot(normal) >= CRAB_MIN_SEPARATION_SPEED:
                        enemy.crab_state = "leaping"
                        enemy.crab_velocity = v_crab
                        enemy.crab_leap_age = 0.0
                        enemy.position = pos + normal * 0.25
                        rel_vel = v_crab - world.player.forward * world.player.speed
                        enemy.facing = (
                            rel_vel.normalize() if rel_vel.length() > 1e-4 else (to_player * (1.0 / dist))  # noqa: PLR2004
                        )
            return

        # Zero-G ballistic flight: sail straight at constant velocity toward the player's path
        enemy.crab_leap_age += dt
        enemy.position = enemy.position + enemy.crab_velocity * dt
        rel = enemy.position - world.player.world_pos
        ahead = rel.dot(world.player.forward)
        enemy.s = max(0.0, world.player.s + ahead)
        enemy.spin_angle += dt * 3.6
        if ahead < -ENEMY_DESPAWN_BEHIND or enemy.crab_leap_age > CRAB_LEAP_TTL:
            enemy.alive = False
            enemy.active = False

    def _update_repair_bot(self, enemy: Enemy) -> None:
        """Carry an unarmed repair robot around with its pillar while it works its way up and down the shaft."""
        world = self.world
        cyl = world.station_cyl_by_id.get(enemy.host_cylinder_id)
        ahead = enemy.base_s - world.player.s
        if cyl is None or ahead < -ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            enemy.active = False
            return
        enemy.active = ahead <= REPAIR_BOT_ACTIVE_AHEAD
        angle = enemy.host_base_angle + cyl.angle
        outward = cyl.right * math.cos(angle) + cyl.up * math.sin(angle)
        height = enemy.spiral_radius_u + repair_bot_shift(enemy, world.elapsed)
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
        world = self.world
        cam = world.camera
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

    def is_enemy_occluded_by_meteor(self, enemy: Enemy) -> bool:
        """Return True if an active asteroid core lies directly between the player and enemy."""
        world = self.world
        to_enemy = enemy.position - world.player.world_pos
        dist = to_enemy.length()
        if dist < 1e-4:  # noqa: PLR2004
            return False
        ray_dir = to_enemy * (1.0 / dist)
        for meteor in world.meteors:
            if not meteor.active or meteor.passed:
                continue
            hit = ray_sphere_intersect(
                world.player.world_pos,
                ray_dir,
                meteor.position,
                meteor.radius * METEOR_SOLID_CORE_RATIO,
            )
            if hit is not None and hit.distance < dist - 0.5:
                return True
        return False

    def spawn_enemy_shot(self, enemy: Enemy) -> None:
        world = self.world
        if world.stage == "asteroid":
            # Looser non-homing scatter in the asteroid belt so enemies don't focus-fire the player
            spread_u = math.sin(enemy.phase * 2.3 + world.elapsed) * 5.0
            spread_v = math.cos(enemy.phase * 1.7 + world.elapsed) * 3.0
            lead_target = (
                world.player.world_pos
                + world.player.forward * (world.player.speed * 0.25)
                + world.player.right * spread_u
                + world.player.up * spread_v
            )
        else:
            lead_target = world.player.world_pos + world.player.forward * (world.player.speed * 0.30)
        to_target = lead_target - enemy.position
        dist = to_target.length()
        if dist < 1e-4:  # noqa: PLR2004
            return
        direction = to_target * (1.0 / dist)
        world.projectiles.append(
            Projectile(
                position=enemy.position + direction * (enemy.radius + 0.5),
                velocity=direction * (STRONGHOLD_SHOT_SPEED if world.stage == "stronghold" else ENEMY_SHOT_SPEED),
                friendly=False,
                ttl=3.8,
                radius=0.45,
                source=f"{enemy.kind} shot",
            )
        )

    def measure_enemy_velocities(self, dt: float) -> None:
        world = self.world
        for enemy in world.enemies:
            if not enemy.alive or not enemy.active:
                enemy.last_position = None
                continue
            if enemy.last_position is not None:
                enemy.velocity = (enemy.position - enemy.last_position) * (1.0 / dt)
            enemy.last_position = enemy.position
