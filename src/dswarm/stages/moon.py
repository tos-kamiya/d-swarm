# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Rules of the cover, the tanks, the spring traps, and the laser tower of the moon."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3

from dswarm.entities import (
    BurstEffect,
    MoonTank,
    Projectile,
    SpringTrap,
    StrikeBeamGeometry,
    TowerBladeLaser,
    TowerLaserStrike,
)
from dswarm.geometry import (
    moon_terrain_height,
    moon_terrain_normal,
    point_to_segment_distance,
    raycast_moon_terrain,
)
from dswarm.poses import enemy_orientation, tower_part_placement, worn_tint
from dswarm.rail import RailFrame
from dswarm.tuning import (
    MOON_BOSS_GROUND_CANNON_INTERVAL,
    MOON_BOSS_GROUND_CANNON_MUZZLE_Y,
    MOON_BOSS_SEARCHLIGHT_SPEED,
    MOON_BOSS_STANDOFF_S,
    MOON_BOSS_SURROUND_RADIUS,
    MOON_BOSS_SWAY_AMP,
    MOON_BOSS_SWAY_SPEED,
    MOON_BOSS_TANK_BURST_COUNT,
    MOON_BOSS_TANK_COOLDOWN_MAX,
    MOON_BOSS_TANK_COOLDOWN_MIN,
    MOON_BOSS_TANK_FIRE_RANGE,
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
    PLAYER_RADIUS,
    SPRINGER_DESPAWN_BEHIND,
    SPRINGER_GRAVITY,
    SPRINGER_INFLATE_TIME,
    SPRINGER_LEAP_TIME,
    SPRINGER_MIN_AHEAD,
    SPRINGER_TRIGGER_U,
    TOWER_BEAM_NEAR_EXTENSION,
    TOWER_BLADE_CYCLE_TIME,
    TOWER_BLADE_SLASH_TIME,
    TOWER_BLADE_TRAIL_LEN,
    TOWER_BLADE_WINDUP_TIME,
)

if TYPE_CHECKING:
    from dswarm.entities import BossPod, DomeBoss, Enemy
    from dswarm.geometry import CraterRidge
    from dswarm.world import GameWorld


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


class MoonStage:
    """Rules of the cover, the tanks, the spring traps, and the laser tower of the moon. A new one is made for every try."""

    def __init__(self, world: GameWorld) -> None:
        self.world = world

    def advance_to_moon_boss(self, dt: float) -> RailFrame:
        """Close in on the lunar tower, and hover in front of it."""
        world = self.world
        world.moon_boss_engaged = True
        world.moon_boss_age += dt
        if not world.moon_boss_tanks_spawned:
            world.moon_boss_tanks_spawned = True
            self._spawn_moon_boss_tank_ring()
        if world.active_boss is not None and world.active_boss.kind == "moon_tower":
            world.active_boss.approach_ahead = 0.0
        remaining_s = max(0.0, MOON_BOSS_STANDOFF_S - world.player.s)
        if remaining_s > 0.05:  # noqa: PLR2004
            step_s = min(remaining_s, max(6.0, remaining_s * 1.4) * dt)
            world.player.s += step_s
        else:
            world.player.s = MOON_BOSS_STANDOFF_S
        base_frame = world.rail.sample(world.player.s)
        engage_t = min(1.0, world.moon_boss_age / 2.2)
        sway_u = math.sin(world.moon_boss_age * MOON_BOSS_SWAY_SPEED) * MOON_BOSS_SWAY_AMP * engage_t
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
            section_name="STAGE 3 CLEARED" if world.moon_cleared else "BOSS: LASER TOWER",
        )

    def update_moon_boss_surround_formation(self, frame: RailFrame, dt: float) -> None:
        """Spread the 5 wingmen away from the player to encircle the lunar tower from 6 directions."""
        world = self.world
        world.ring_radius = 0.0
        world.player.base_u = 0.0
        world.player.base_v = 0.0

        tower = world.moon_tower_base
        aim_center = tower + Vec3(0.0, 18.0, 0.0)
        move_blend = min(1.0, dt * 1.75) if dt > 0.0 else 1.0
        bank_blend = min(1.0, dt * 5.0) if dt > 0.0 else 1.0
        blade = world.moon_blade_laser
        rotary_beam = blade is not None and blade.is_rotary

        for wm in world.wingmen:
            sway_ang = math.sin(world.elapsed * 0.45 + wm.slot_index * 1.1) * 0.08
            angle = wm.angle_rad + sway_ang
            abs_deg = abs(math.degrees(wm.angle_rad))
            if abs_deg >= 170.0:  # noqa: PLR2004
                base_y = 38.0
            elif abs_deg >= 100.0:  # noqa: PLR2004
                base_y = 22.5
            else:
                base_y = 15.5
            bob_y = math.sin(world.elapsed * 1.35 + wm.slot_index * 1.3) * 1.6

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
            target_bank = math.sin(world.elapsed * 0.9 + wm.slot_index) * 0.18 + dodge_bank
            wm.bank_angle += (target_bank - wm.bank_angle) * bank_blend

    def is_behind_moon_tower(self, point: Vec3) -> bool:
        world = self.world
        if point.y >= MOON_TOWER_EMITTER_HEIGHT:
            return False  # On top of it
        axis, start, end = (Vec3(spot.x, 0.0, spot.z) for spot in (world.moon_tower_base, world.camera.position, point))
        return point_to_segment_distance(axis, start, end) < MOON_TOWER_COVER_RADIUS

    def _is_point_sheltered_from_tower(self, point: Vec3) -> bool:
        """Return True if lunar terrain blocks the line of sight between point and moon_tower_emitter."""
        world = self.world
        to_tower = world.moon_tower_emitter - point
        dist = to_tower.length()
        if dist < 1e-4:  # noqa: PLR2004
            return False
        direction = to_tower * (1.0 / dist)
        hit = raycast_moon_terrain(point, direction, world.crater_ridges, max_distance=dist)
        return hit is not None and hit.distance < dist - 1.0

    def update_moon_cover(self) -> None:
        world = self.world
        if world.stage != "moon":
            world.player_in_crater_cover = False
            return
        world.player_in_crater_cover = self._is_point_sheltered_from_tower(world.player.world_pos)

    def _spawn_cannon_strike(self, cannon: BossPod) -> None:
        """Let a ground cannon announce a strike at where the player is now, and fire it a little later."""
        world = self.world
        frame = world.rail.sample(min(world.rail.total_length - 4.0, world.player.s))
        u = max(-frame.u_half * 0.78, min(frame.u_half * 0.78, world.player.u))
        v = max(5.5, world.player.world_pos.y) - frame.position.y
        world.tower_strikes.append(
            TowerLaserStrike(
                strike_id=world.next_strike_id,
                origin=cannon.position + Vec3(0.0, MOON_BOSS_GROUND_CANNON_MUZZLE_Y, 0.0),
                target_pos=frame.to_world(u, v),
                s=world.player.s,
                u=u,
                v=v,
                source_pod_id=cannon.pod_id,
            )
        )
        world.next_strike_id += 1

    def _create_moon_blade_laser(self, frame: RailFrame) -> TowerBladeLaser:
        """Create the continuously active sweeping laser blade originating from the lunar tower."""
        init_u = -24.0
        init_y = 21.5
        init_v = init_y - frame.position.y
        return TowerBladeLaser(
            origin=self.world.moon_tower_emitter,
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
        world = self.world
        pattern = blade.slash_index % 4
        p_u = world.player.u
        p_y = world.player.world_pos.y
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
        world = self.world
        blade = world.moon_blade_laser
        if blade is None:
            return

        frame = world.rail.sample(world.player.s)
        blade.origin = world.moon_tower_emitter

        if world.moon_boss_engaged:
            # Boss battle: constant-speed 360-degree searchlight rotation sweeping across player & wingmen
            if not blade.is_rotary:
                rel0 = blade.target_pos - blade.origin
                blade.sweep_angle = math.atan2(rel0.x, rel0.z) % math.tau
                blade.sweep_y = max(9.5, min(23.0, world.player.world_pos.y))
                blade.is_rotary = True
            blade.is_slashing = True
            blade.sweep_angle = (blade.sweep_angle + MOON_BOSS_SEARCHLIGHT_SPEED * dt) % math.tau
            desired_y = max(9.0, min(23.0, world.player.world_pos.y))
            blade.sweep_y += (desired_y - blade.sweep_y) * min(1.0, dt * 0.65)
            ref_dist = max(
                36.0,
                math.hypot(world.player.world_pos.x - blade.origin.x, world.player.world_pos.z - blade.origin.z),
            )
            blade.target_pos = Vec3(
                blade.origin.x + math.sin(blade.sweep_angle) * ref_dist,
                blade.sweep_y,
                blade.origin.z + math.cos(blade.sweep_angle) * ref_dist,
            )
            blade_geom = compute_moon_beam_geometry(
                blade.origin,
                blade.target_pos,
                world.player.world_pos,
                world.player.forward,
                world.crater_ridges,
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
                dist_on_plane = (world.player.world_pos - blade_geom.plane_hit).length()
                if dist_on_plane <= blade.radius + PLAYER_RADIUS:
                    world.damage_player("laser")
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
            world.player.world_pos,
            world.player.forward,
            world.crater_ridges,
        )
        if blade_geom is not None and blade_geom.reaches_player_plane and blade_geom.plane_hit is not None:
            blade.trail_uv.append((u, blade_v))
            if len(blade.trail_uv) > TOWER_BLADE_TRAIL_LEN:
                del blade.trail_uv[: len(blade.trail_uv) - TOWER_BLADE_TRAIL_LEN]
            if not world.player_in_crater_cover:
                dist_on_plane = (world.player.world_pos - blade_geom.plane_hit).length()
                if dist_on_plane <= blade.radius + PLAYER_RADIUS:
                    world.damage_player("laser")
        else:
            blade.trail_uv.clear()

    def _spawn_moon_boss_tank_ring(self) -> None:
        """Spawn dozens of tiny 4-legged patrol tanks encircling the tower, player, and wingmen."""
        world = self.world
        tower = world.moon_tower_base
        next_id = max(e.enemy_id for e in world.enemies) + 1
        next_number = max(e.number for e in world.enemies if isinstance(e, MoonTank)) + 1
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
                wy = moon_terrain_height(wx, wz, world.crater_ridges)
                wn = moon_terrain_normal(wx, wz, world.crater_ridges)
                tx = math.cos(ang) * direction_sign
                tz = -math.sin(ang) * direction_sign
                # Mix of tanks targeting the player (~40%, disrupting aim) and surrounding wingmen (~60%)
                targets_player = spawn_idx % 5 in (0, 2)
                world.enemies.append(
                    MoonTank(
                        enemy_id=next_id + spawn_idx,
                        number=next_number + spawn_idx,
                        plant_id=-1,
                        anchor_x=tower.x,
                        anchor_z=tower.z,
                        orbit_radius=radius,
                        orbit_angle=ang,
                        orbit_speed=orbit_speed,
                        position=Vec3(wx, wy, wz),
                        surface_normal=wn,
                        facing=Vec3(tx, 0.0, tz).normalize(),
                        fire_timer=0.35 + ((spawn_idx * 29) % 14) * 0.16,
                        walk_phase=spawn_idx * 0.9,
                        is_boss_escort=True,
                        aim_player=targets_player,
                    )
                )
                spawn_idx += 1

    def _select_boss_tank_target(self, tank: MoonTank) -> Vec3:
        """Choose either the player or the nearest surrounding wingman for a boss-ring tank to pepper."""
        world = self.world
        if tank.aim_player or not world.wingmen:
            return world.player.world_pos
        nearest_wm = min(world.wingmen, key=lambda wm: (wm.position - tank.position).length())
        return nearest_wm.position

    def _patrol(self, tank: MoonTank, dt: float) -> None:
        """Follow the terrain around the patrol anchor."""
        world = self.world
        tank.orbit_angle += tank.orbit_speed * dt
        tank.walk_phase += dt * 9.5
        if tank.is_boss_escort:
            wx = tank.anchor_x + math.sin(tank.orbit_angle) * tank.orbit_radius
            wz = tank.anchor_z + math.cos(tank.orbit_angle) * tank.orbit_radius
        else:
            wx = tank.anchor_x + math.cos(tank.orbit_angle) * tank.orbit_radius
            wz = tank.anchor_z + math.sin(tank.orbit_angle) * tank.orbit_radius
        wy = moon_terrain_height(wx, wz, world.crater_ridges)
        wn = moon_terrain_normal(wx, wz, world.crater_ridges)
        bob = abs(math.sin(tank.walk_phase)) * 0.06
        tank.position = Vec3(wx, wy + bob, wz)
        tank.surface_normal = wn

    def update_tank(self, tank: MoonTank, dt: float) -> None:
        """Share the tank autocannon with the stationary rooftop guard."""
        world = self.world
        p_pos = world.player.world_pos
        p_fwd = world.player.forward
        if tank.kind != "infantry":
            self._patrol(tank, dt)
        wn = tank.surface_normal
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
            in_fire_zone = not world.moon_cleared and MOON_TANK_MIN_FIRE_DIST <= dist <= MOON_BOSS_TANK_FIRE_RANGE
        else:
            in_fire_zone = (
                MOON_TANK_MIN_AHEAD < ahead < MOON_TANK_FIRE_RANGE
                and MOON_TANK_MIN_FIRE_DIST <= dist <= MOON_TANK_FIRE_RANGE
            )
        if not in_fire_zone:
            tank.burst_left = 0
            return

        if tank.burst_left > 0:
            tank.burst_timer -= dt
            if tank.burst_timer <= 0.0:
                self._spawn_moon_tank_shot(tank, target_pos)
                tank.burst_left -= 1
                tank.burst_timer = MOON_TANK_BURST_INTERVAL
                if tank.burst_left == 0:
                    if tank.is_boss_escort:
                        span = MOON_BOSS_TANK_COOLDOWN_MAX - MOON_BOSS_TANK_COOLDOWN_MIN
                        tank.fire_timer = MOON_BOSS_TANK_COOLDOWN_MIN + ((tank.number * 37) % 10) / 9.0 * span
                    else:
                        span = MOON_TANK_COOLDOWN_MAX - MOON_TANK_COOLDOWN_MIN
                        tank.fire_timer = MOON_TANK_COOLDOWN_MIN + ((tank.number * 37) % 10) / 9.0 * span
        else:
            tank.fire_timer -= dt
            if tank.fire_timer <= 0.0:
                muzzle = tank.muzzle if tank.kind == "infantry" else tank.position + tank.surface_normal * 0.85
                ray = target_pos - muzzle
                ray_len = ray.length()
                if ray_len > 1e-3:  # noqa: PLR2004
                    hit = raycast_moon_terrain(muzzle, ray * (1.0 / ray_len), world.crater_ridges, max_distance=ray_len)
                    if hit is None or hit.distance >= ray_len - 1.5:
                        tank.burst_left = MOON_BOSS_TANK_BURST_COUNT if tank.is_boss_escort else MOON_TANK_BURST_COUNT
                        tank.burst_timer = 0.0
                    else:
                        tank.fire_timer = 0.55

    def update_springer(self, trap: SpringTrap, dt: float) -> None:
        """Let a trap lie in wait, fill up when the player is about to pass over it, and shoot up into the way."""
        world = self.world
        player = world.player
        rel = trap.center - player.world_pos
        ahead = rel.dot(player.forward)
        if ahead < -SPRINGER_DESPAWN_BEHIND:
            trap.alive = False
            return
        trap.state_age += dt
        if trap.trap_state == "folded":
            reach = player.speed * (SPRINGER_INFLATE_TIME + SPRINGER_LEAP_TIME)
            if (
                SPRINGER_MIN_AHEAD < ahead <= reach
                and abs(rel.dot(player.right)) <= SPRINGER_TRIGGER_U
                and not world.moon_cleared
            ):
                trap.trap_state = "inflating"
                trap.state_age = 0.0
        elif trap.trap_state == "inflating":
            if trap.state_age >= SPRINGER_INFLATE_TIME:
                # Aims at where the player will be, and does not follow a change of course from here on
                future_s = min(world.rail.total_length - 2.0, player.s + player.speed * SPRINGER_LEAP_TIME)
                way = world.rail.sample(future_s).to_world(player.u, player.v) - trap.center
                trap.leap_velocity = way * (1.0 / SPRINGER_LEAP_TIME)
                trap.leap_velocity += Vec3(0.0, 0.5 * SPRINGER_GRAVITY * SPRINGER_LEAP_TIME, 0.0)
                trap.trap_state = "leaping"
                # Spent gas blows out of the base
                world.bursts.append(
                    BurstEffect(position=trap.position, duration=0.32, color=(0.80, 0.92, 1.0, 1.0), is_ring=True)
                )
                trap.state_age = 0.0
        else:
            fall = Vec3(0.0, -SPRINGER_GRAVITY * dt, 0.0)
            trap.position += (trap.leap_velocity + fall * 0.5) * dt
            trap.leap_velocity += fall
            # Its lid leads the way up, and it stays upright on the way down
            heading = Vec3(trap.leap_velocity.x, max(8.0, trap.leap_velocity.y), trap.leap_velocity.z).normalize()
            trap.surface_normal = (
                trap.surface_normal + (heading - trap.surface_normal) * min(1.0, dt * 8.0)
            ).normalize()
            trap.s = max(0.0, player.s + ahead)
            ground = moon_terrain_height(trap.position.x, trap.position.z, world.crater_ridges)
            if trap.leap_velocity.y < 0.0 and trap.position.y <= ground:
                trap.alive = False

    def _spawn_moon_tank_shot(self, tank: MoonTank, target_pos: Vec3 | None = None) -> None:
        """Fire a weak harmless autocannon tracer round toward the player or a wingman."""
        world = self.world
        muzzle = tank.muzzle
        aim_base = world.player.world_pos if target_pos is None else target_pos
        if not tank.is_boss_escort:
            flight_t = min(1.4, (aim_base - muzzle).length() / MOON_TANK_SHOT_SPEED)
            lead_pos = aim_base + world.player.forward * (world.player.speed * flight_t * 0.45)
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
        spread_phase = world.elapsed * 19.0 + tank.number * 1.7 + tank.burst_left * 2.1
        spread_r = math.sin(spread_phase) * spread_scale
        spread_u = math.cos(spread_phase * 1.3) * (spread_scale * 0.85)
        shot_dir = (base_dir + right * spread_r + up * spread_u).normalize()
        world.projectiles.append(
            Projectile(
                position=muzzle,
                velocity=shot_dir * MOON_TANK_SHOT_SPEED,
                friendly=False,
                ttl=3.6,
                radius=0.22,
                damage=0,
            )
        )

    def update(self, dt: float) -> None:
        """Evaluate Wave 1 (silent tower) -> quiet pause -> Wave 2 (active laser tower) -> Tower Boss."""
        world = self.world
        if world.stage != "moon":
            return

        self.update_moon_cover()

        if world.moon_cleared:
            world.moon_blade_laser = None
            world.tower_strikes.clear()
            return

        if not world.moon_tower_active:
            if world.player.s >= MOON_WAVE2_TRIGGER_S:
                world.moon_tower_active = True
                world.moon_blade_laser = self._create_moon_blade_laser(world.rail.sample(world.player.s))
            else:
                world.moon_blade_laser = None
                world.tower_strikes.clear()
                return

        self._update_moon_blade_laser(dt)

        if world.moon_boss_engaged and world.active_boss is not None and world.active_boss.alive:
            # Boss standoff phase: the 4 NSEW ground cannons concentrate intermittent fire on the player,
            # while the top cannon only sweeps its continuous beam
            boss = world.active_boss
            boss.spin += dt * 1.6
            top_cannon = next((p for p in boss.pods if p.pod_kind == "laser_cannon" and p.vertex_index == 0), None)
            if top_cannon is not None and not top_cannon.alive:
                world.moon_blade_laser = None

            for cannon in boss.pods:
                if cannon.pod_kind != "laser_cannon" or cannon.vertex_index <= 0 or not cannon.alive:
                    continue
                cannon.fire_timer -= dt
                if cannon.fire_timer <= 0.0:
                    cannon.fire_timer = MOON_BOSS_GROUND_CANNON_INTERVAL + (cannon.vertex_index - 1) * 0.25
                    self._spawn_cannon_strike(cannon)

        # Advance the telegraphed strikes of the ground cannons
        remaining: list[TowerLaserStrike] = []
        for strike in world.tower_strikes:
            strike.age += dt
            if strike.is_done:
                continue

            if strike.is_firing:
                beam_geom = compute_moon_beam_geometry(
                    strike.origin,
                    strike.target_pos,
                    world.player.world_pos,
                    world.player.forward,
                    world.crater_ridges,
                )
                if not strike.burst_spawned:
                    strike.burst_spawned = True
                    if beam_geom is not None:
                        burst_pos = beam_geom.plane_hit if beam_geom.plane_hit is not None else beam_geom.beam_end
                    else:
                        burst_pos = strike.target_pos
                    world.bursts.append(BurstEffect(position=burst_pos, duration=0.45, color=(1.0, 0.28, 0.20, 1.0)))

                if not strike.hit_player and not world.player_in_crater_cover:
                    if beam_geom is not None:
                        if beam_geom.reaches_player_plane and beam_geom.plane_hit is not None:
                            dist_to_zone = (world.player.world_pos - beam_geom.plane_hit).length()
                            beam_dist = point_to_segment_distance(
                                world.player.world_pos, strike.origin, beam_geom.beam_end
                            )
                            if dist_to_zone <= strike.radius + PLAYER_RADIUS or beam_dist <= strike.radius * 0.55:
                                strike.hit_player = True
                                world.damage_player("laser")
                    else:
                        dist_to_zone = (world.player.world_pos - strike.target_pos).length()
                        beam_dist = point_to_segment_distance(world.player.world_pos, strike.origin, strike.target_pos)
                        if dist_to_zone <= strike.radius + PLAYER_RADIUS or beam_dist <= strike.radius * 0.55:
                            strike.hit_player = True
                            world.damage_player("laser")

            remaining.append(strike)
        world.tower_strikes = remaining

    def apply_damage_to_tank(self, tank: Enemy, *, damage: int, from_wingman: bool) -> None:
        world = self.world
        tank.hp -= damage
        if tank.hp <= 0:
            tank.alive = False
            world.player.kills += 1
            world.add_score(50, tank.center, from_wingman=from_wingman)
            world.bursts.append(BurstEffect(position=tank.center, duration=0.32))
            if tank is not world.supply_carrier or world.stage_cleared:
                world.add_wreck(tank.kind, tank.position, enemy_orientation(tank), Vec3(0.0, 0.0, 0.0))
            world.count_kill(tank, tank.facing)

    def is_behind_terrain(self, point: Vec3) -> bool:
        """Return True if a crater rim lies between the player and a point close above the ground."""
        world = self.world
        to_point = point - world.player.world_pos
        dist = to_point.length()
        if dist <= 1e-4:  # noqa: PLR2004
            return False
        hit = raycast_moon_terrain(
            world.player.world_pos, to_point * (1.0 / dist), world.crater_ridges, max_distance=dist
        )
        return hit is not None and hit.distance < dist - 1.5

    def apply_damage_to_tower_part(self, pod: BossPod, boss: DomeBoss, *, damage: int, from_wingman: bool) -> None:
        """Hurt a part of the laser tower. All of its pillars share the HP of the boss."""
        world = self.world
        if pod.pod_kind == "tower_pillar":
            boss.hp = max(0, boss.hp - damage)
            for other in boss.pods:
                if other.pod_kind == "tower_pillar":
                    other.hp = boss.hp
            if boss.hp <= 0:
                boss.alive = False
                world.moon_cleared = True
                world.moon_blade_laser = None
                world.tower_strikes.clear()
                world.player.kills += 1
                world.add_score(2000 if not from_wingman else 1000, pod.position, from_wingman=from_wingman)
                world.add_wreck("moon_tower", world.moon_tower_base, Mat4(), Vec3(0.0, 0.0, 0.0))
                # Pillars behind armor cannot be seen
                visible = [rem for rem in boss.pods if rem.alive and not boss.is_pod_shielded(rem)]
                for rem in visible:
                    world.bursts.append(BurstEffect(position=rem.position, duration=0.55, color=(1.0, 0.56, 0.22, 1.0)))
                    self._add_tower_part_wreck(rem, boss)
                for rem in boss.pods:
                    rem.alive = False
            else:
                world.bursts.append(BurstEffect(position=pod.position, duration=0.22, color=(1.0, 0.62, 0.22, 1.0)))
            return

        pod.hp -= damage
        if pod.hp <= 0:
            pod.alive = False
            world.player.kills += 1
            self._add_tower_part_wreck(pod, boss)
            if pod.pod_kind == "barrier_gen":
                world.add_score(180 if not from_wingman else 90, pod.position, from_wingman=from_wingman)
                world.bursts.append(BurstEffect(position=pod.position, duration=0.42, color=(0.45, 0.96, 1.0, 1.0)))
                if boss.barrier_group_alive_count(0) == 0:
                    boss.barrier_broken = True
                    world.bursts.append(
                        BurstEffect(
                            position=world.moon_tower_base + Vec3(0.0, 7.8, 5.5),
                            duration=0.70,
                            color=(0.55, 0.98, 1.0, 1.0),
                        )
                    )
            elif pod.pod_kind == "tower_panel":
                world.add_score(320 if not from_wingman else 160, pod.position, from_wingman=from_wingman)
                world.bursts.append(BurstEffect(position=pod.position, duration=0.58, color=(1.0, 0.68, 0.28, 1.0)))
            elif pod.pod_kind == "laser_cannon":
                world.add_score(400 if not from_wingman else 200, pod.position, from_wingman=from_wingman)
                world.bursts.append(BurstEffect(position=pod.position, duration=0.64, color=(1.0, 0.30, 0.18, 1.0)))
                world.tower_strikes = [s for s in world.tower_strikes if s.source_pod_id != pod.pod_id]
                if pod.vertex_index == 0:
                    world.moon_blade_laser = None
        else:
            world.bursts.append(BurstEffect(position=pod.position, duration=0.18, color=(0.72, 0.88, 1.0, 1.0)))

    def _add_tower_part_wreck(self, pod: BossPod, boss: DomeBoss) -> None:
        world = self.world
        still = Vec3(0.0, 0.0, 0.0)
        if pod.pod_kind == "barrier_gen":
            world.add_generator_wreck(pod, boss, still)
        elif pod.pod_kind != "tower_pillar":
            position, orientation = tower_part_placement(pod)
            world.add_wreck(pod.pod_kind, position, orientation, still, tint=worn_tint(pod))
        elif pod.barrier_group > 0:  # The lowest pillar is part of the tower itself
            world.add_wreck("tower_pillar", pod.position, Mat4(), still)
