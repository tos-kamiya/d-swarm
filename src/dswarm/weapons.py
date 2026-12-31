# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Aiming, lock-on, and shots: how the weapons of the squadron and the shots of the enemies find their targets."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from pyglet.math import Vec3

from dswarm.cover import (
    cover_between,
    point_hits_cover,
    raycast_cover,
)
from dswarm.entities import (
    BossPod,
    BossRock,
    BurstEffect,
    DomeBoss,
    Enemy,
    LaserBeam,
    LockedTarget,
    Missile,
    Projectile,
    StationTurret,
    WorldEvent,
)
from dswarm.geometry import (
    WARSHIP_CORE_RATIO,
    moon_terrain_height,
    point_hits_obstacle,
    point_to_segment_distance,
    ray_aabb_intersect,
    ray_annular_sector_prism_intersect,
    ray_cylinder_intersect,
    ray_sphere_intersect,
    raycast_moon_terrain,
)
from dswarm.placement import (
    closest_point_to_split_piece,
    split_hull_radius_at,
    station_hull_radius_at,
)
from dswarm.planet import (
    PLANET_GRAVITY,
)
from dswarm.tuning import (
    BOSSES_WITHOUT_CORE,
    LASER_RANGE,
    LASER_SIGHT_CONE_TAN,
    LASER_SIGHT_MAX_PAD,
    LASER_SIGHT_PADDING,
    LOCKON_FRAME_DIST,
    LOCKON_MAX_DIST,
    LOCKON_MIN_DIST,
    LOCKON_RADIUS,
    MANUAL_AIM_DEADBAND,
    MAX_LOCKONS,
    METEOR_SOLID_CORE_RATIO,
    MISSILE_COOLDOWN,
    MISSILE_DAMAGE,
    MISSILE_HIT_MARGIN,
    MISSILE_HIT_MARGINS,
    MISSILE_RELOAD_TIME,
    MISSILE_SPEED,
    MULTI_LOCK_INTERVAL,
    PLAYER_FIRE_INTERVAL,
    PLAYER_RADIUS,
    SHOT_TARGET_ORDER,
    WINGMAN_ENGAGE_DIST,
    WINGMAN_FIRE_STAGGER,
    WINGMAN_SHOT_SPEED,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from dswarm.entities import Target, TargetKind
    from dswarm.input import InputState
    from dswarm.world import GameWorld


def target_center(target: Target) -> Vec3:
    """Return the point to aim at."""
    return target.center if isinstance(target, Enemy) else target.position


def is_aiming(inp: InputState) -> bool:
    """Return True while the player aims by hand."""
    return abs(inp.aim_x) > MANUAL_AIM_DEADBAND or abs(inp.aim_y) > MANUAL_AIM_DEADBAND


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
    tx, ty, tz = target_pos
    fx, fy, fz = lock_forward
    depth = (tx - origin[0]) * fx + (ty - origin[1]) * fy + (tz - origin[2]) * fz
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


class Weapons:
    """Aims and moves lasers, missiles, and shots. The state is in the world."""

    def __init__(self, world: GameWorld) -> None:
        self.world = world

    def update_player_weapons(self, dt: float, inp: InputState) -> None:
        """Lock on to targets, and fire the laser or the missiles."""
        world = self.world
        was_firing, previous_buttons = world.prev_fire
        released = (was_firing and not inp.fire) or bool(previous_buttons - inp.fire_buttons)
        world.prev_fire = (inp.fire, inp.fire_buttons)
        if world.stage_cleared or world.respawn_timer > 0.0 or world.mission_failed:
            world.locked_targets.clear()
            world.laser_sight_locked = False
            world.update_supply_carrier(dt)
            return
        aiming_stick = is_aiming(inp) and inp.stick_aim
        acquiring = inp.fire or aiming_stick
        # Keep valid locks during the thumb transfer, without scanning for new targets on return.
        retaining = not released and world.player.aim_return_remaining > 0.0 and bool(world.locked_targets)
        if acquiring or retaining or released:
            self._update_lockon_targets(dt, acquire=acquiring and not released)
        world.update_supply_carrier(dt)

        sight_origin = world.player.world_pos + world.player.aim_dir * 1.4
        sight_target = self._find_laser_sight_target(sight_origin, world.player.aim_dir)
        world.laser_sight_locked = sight_target is not None

        fired_missile = False
        if (
            released
            and world.player.missile_cooldown <= 0.0
            and world.player.missiles_ready > 0
            and world.locked_targets
        ):
            self._fire_missile_salvo()
            world.player.missile_cooldown = MISSILE_COOLDOWN
            fired_missile = True
        if not acquiring and not retaining:
            world.locked_targets.clear()

        if inp.fire and not fired_missile and world.player.fire_cooldown <= 0.0 and sight_target is not None:
            self._fire_instant_laser()
            world.player.fire_cooldown = PLAYER_FIRE_INTERVAL

    def _raycast_blocker_distance(self, origin: Vec3, direction: Vec3, max_dist: float) -> float:
        """Return distance to the nearest solid obstacle, meteor, ridge, station hull, or planet."""
        world = self.world
        nearest = max_dist
        for obs in world.obstacles:
            hit = (
                ray_sphere_intersect(origin, direction, obs.position, obs.radius)
                if obs.kind == "rock"
                else ray_aabb_intersect(origin, direction, obs.position, obs.half_extents)
            )
            if hit is not None and hit.distance < nearest:
                nearest = hit.distance
        if world.stage == "moon":
            moon_hit = raycast_moon_terrain(origin, direction, world.crater_ridges, max_distance=nearest)
            if moon_hit is not None and moon_hit.distance < nearest:
                nearest = moon_hit.distance
        else:
            for ridge in world.crater_ridges:
                r_hit = ray_aabb_intersect(origin, direction, ridge.aabb_center, ridge.half_extents)
                if r_hit is not None and r_hit.distance < nearest:
                    nearest = r_hit.distance
        for meteor in world.meteors:
            if not meteor.active or meteor.passed:
                continue
            hit = ray_sphere_intersect(origin, direction, meteor.position, meteor.radius * METEOR_SOLID_CORE_RATIO)
            if hit is not None and hit.distance < nearest:
                nearest = hit.distance
        for cyl in (*world.station_cylinders, *world.fleet_stage.visible_fleet_formation()):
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
        for piece in world.station_split_pieces:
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
        if world.cover_pillars:
            cover_hit = raycast_cover(origin, direction, world.cover_pillars, nearest)
            if cover_hit is not None:
                nearest = cover_hit[0]
        if world.planet is not None:
            p_hit = world.planet.raycast(origin, direction, max_distance=nearest)
            if p_hit is not None and p_hit.distance < nearest:
                nearest = p_hit.distance
        return nearest

    def is_turret_visible_to_player(self, turret: StationTurret) -> bool:
        """Return True when a hull or tower turret is in unobstructed line-of-sight of the player."""
        world = self.world
        if world.stage == "stronghold":
            to_player = world.player.world_pos - turret.position
            ceiling_y = world.stronghold_layers[world.stronghold_layer_idx].ceiling_y
            host = world.stronghold_stage.gun_column_by_id(turret.host_pillar_id)
            return (
                world.player.world_pos.y < ceiling_y  # Not through the roof
                and (host is None or host.rise >= 1.0)
                and turret.emerge >= 1.0
                and turret.normal.dot(to_player) > 0.0
                and cover_between(turret.position, world.player.world_pos, world.cover_pillars) is None
            )
        if turret.cylinder_id == 0:
            return True
        cyl = world.station_cyl_by_id.get(turret.cylinder_id)
        if cyl is None:
            return False
        if turret.is_cut_turret and not cyl.split_triggered:
            return False
        # Plain numbers instead of vectors, as this runs for hundreds of guns in each frame
        px, py, pz = world.player.world_pos
        tx, ty, tz = turret.position
        dx = px - tx
        dy = py - ty
        dz = pz - tz
        dist = math.sqrt(dx**2 + dy**2 + dz**2)
        if dist < 1e-4:  # noqa: PLR2004
            return True
        inv = 1.0 / dist
        # The guns of the crossfire stand upright beside the line of sight, which only the hull can block
        if not turret.is_crossfire:
            nx, ny, nz = turret.normal
            if nx * (dx * inv) + ny * (dy * inv) + nz * (dz * inv) <= 0.02:  # noqa: PLR2004
                return False
        # Verify the solid cylinder or split hull slabs do not block the ray from player to turret
        ray_dir = Vec3((tx - px) * inv, (ty - py) * inv, (tz - pz) * inv)
        if cyl.is_splittable:
            for piece in world.station_split_pieces:
                if piece.cylinder_id != cyl.cylinder_id:
                    continue
                p_hit = ray_annular_sector_prism_intersect(
                    world.player.world_pos,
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
            world.player.world_pos,
            ray_dir,
            cyl.axis_origin,
            cyl.axis_dir,
            cyl.radius * WARSHIP_CORE_RATIO,
            cyl.length,
        )
        return hull_hit is None or hull_hit.distance >= dist - 0.5

    def is_boss_core_targetable(self, boss: DomeBoss) -> bool:
        """Return True when the boss body itself can currently be aimed at."""
        world = self.world
        if not boss.alive or boss.is_approaching or boss.kind in ("asteroid_mining", "moon_tower"):
            return False
        if boss.kind == "hull_parasite":
            return world.fleet_stage.is_fleet_boss_exposed()
        return not boss.has_active_barrier

    def _find_laser_sight_target(
        self,
        origin: Vec3,
        direction: Vec3,
    ) -> tuple[TargetKind, int, Vec3] | None:
        """Return the nearest unobstructed target inside the player's forward laser sight."""
        world = self.world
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

        def is_near_sight_line(pos: Vec3, radius: float) -> bool:
            rel = pos - origin
            depth = rel.dot(direction)
            if not 0.5 < depth < LASER_RANGE:  # noqa: PLR2004
                return False
            pad = min(LASER_SIGHT_MAX_PAD, max(LASER_SIGHT_PADDING, depth * LASER_SIGHT_CONE_TAN))
            return max(0.0, rel.dot(rel) - depth * depth) <= (radius + pad) * (radius + pad)

        for enemy in world.enemies:
            if enemy.alive and enemy.active:
                check_candidate("enemy", enemy.enemy_id, enemy.center, enemy.radius)

        for beacon in world.beacons:
            if beacon.alive:
                check_candidate("beacon", beacon.beacon_id, beacon.position, beacon.radius)

        for turret in world.turrets:
            # What is in the way takes long to find, so only for the few guns near the line
            if (
                turret.alive
                and is_near_sight_line(turret.position, turret.radius)
                and self.is_turret_visible_to_player(turret)
            ):
                if turret.is_cut_turret:
                    check_grazing_candidate("turret", turret.turret_id, turret.position, turret.radius)
                else:
                    check_candidate("turret", turret.turret_id, turret.position, turret.radius)

        for rock in world.boss_rocks:
            if rock.alive:
                check_candidate("boss_rock", rock.rock_id, rock.position, rock.radius)

        if world.active_boss is not None and world.active_boss.alive and not world.active_boss.is_approaching:
            boss = world.active_boss
            if self.is_boss_core_targetable(boss):
                check_boss = check_grazing_candidate if boss.kind == "hull_parasite" else check_candidate
                check_boss("boss", boss.boss_id, boss.position, boss.radius)
            for pod in boss.pods:
                if pod.alive and not boss.is_pod_shielded(pod):
                    check_candidate("boss_pod", pod.pod_id, pod.position, pod.radius)

        return best_hit

    def _fire_instant_laser(self) -> bool:
        """Fire an instant-hit laser line directly from the player ship to the sighted target."""
        world = self.world
        origin = world.player.world_pos + world.player.aim_dir * 1.4
        direction = world.player.aim_dir
        target = self._find_laser_sight_target(origin, direction)
        if target is None:
            return False

        kind, target_id, target_pos = target
        hit = self._find_target(kind, target_id)
        if hit is not None:
            world.damage.damage_target(hit, damage=1, from_wingman=False)
        world.lasers.append(LaserBeam(start=origin, end=target_pos, hit_target=True))
        world.events.append(WorldEvent("laser"))
        return True

    def _lock_depth(self, point: Vec3, radius: float) -> float | None:
        world = self.world
        p = world.player
        return is_inside_lockon_cone(world.camera.position, p.world_pos, p.lock_forward, point, radius)

    def _update_lockon_targets(self, dt: float = 0.0, *, acquire: bool = True) -> None:
        """Scan visible enemies, beacons, and hull turrets that appear in the lock-on circle."""
        world = self.world
        p = world.player
        candidates: list[LockedTarget] = []

        for enemy in world.enemies:
            if not enemy.alive or not enemy.active:
                continue
            if enemy.kind == "crab" and enemy.crab_state == "perched":
                to_p = p.world_pos - enemy.position
                if to_p.length() > 1e-4 and enemy.surface_normal.dot(to_p.normalize()) <= -0.05:  # noqa: PLR2004
                    continue
                if enemy.host_cylinder_id > 0 and world.fleet_stage.is_enemy_occluded_by_station(enemy):
                    continue
            if (
                enemy.kind == "hatch_drone"
                and not enemy.hatch_launched
                and world.fleet_stage.is_enemy_occluded_by_station(enemy)
            ):
                continue
            if (
                enemy.kind == "chain"
                and enemy.host_meteor_id > 0
                and world.enemy_motion.is_enemy_occluded_by_meteor(enemy)
            ):
                continue
            if (
                enemy.kind == "chain"
                and enemy.host_cylinder_id > 0
                and world.fleet_stage.is_enemy_occluded_by_station(enemy)
            ):
                continue
            center = enemy.center
            depth = self._lock_depth(center, enemy.radius)
            if depth is None or (
                enemy.kind in ("tank", "infantry", "springer") and world.moon_stage.is_behind_terrain(center)
            ):
                continue
            candidates.append(LockedTarget("enemy", enemy.enemy_id, center, depth, enemy.hp))

        for beacon in world.beacons:
            if not beacon.alive:
                continue
            depth = self._lock_depth(beacon.position, beacon.radius)
            if depth is not None:
                candidates.append(LockedTarget("beacon", beacon.beacon_id, beacon.position, depth, beacon.hp))

        for turret in world.turrets:
            if not turret.alive:
                continue
            depth = self._lock_depth(turret.position, turret.radius)
            if depth is not None and self.is_turret_visible_to_player(turret):
                candidates.append(LockedTarget("turret", turret.turret_id, turret.position, depth, turret.hp))

        for rock in world.boss_rocks:
            if not rock.alive:
                continue
            r_depth = self._lock_depth(rock.position, rock.radius)
            if r_depth is not None:
                candidates.append(LockedTarget("boss_rock", rock.rock_id, rock.position, r_depth, rock.hp))

        if world.active_boss is not None and world.active_boss.alive and not world.active_boss.is_approaching:
            boss = world.active_boss
            if self.is_boss_core_targetable(boss):
                b_depth = self._lock_depth(boss.position, boss.radius)
                if b_depth is not None:
                    candidates.append(LockedTarget("boss", boss.boss_id, boss.position, b_depth, boss.hp))
            for pod in boss.pods:
                if not pod.alive or boss.is_pod_shielded(pod):
                    continue
                if pod.pod_kind == "laser_cannon" and world.moon_stage.is_behind_moon_tower(pod.position):
                    p_depth = is_inside_lockon_cylinder(  # Out of sight: only by aiming straight at it
                        p.world_pos, p.lock_right, p.lock_up, p.lock_forward, pod.position, pod.radius
                    )
                else:
                    p_depth = self._lock_depth(pod.position, pod.radius)
                if p_depth is not None:
                    candidates.append(LockedTarget("boss_pod", pod.pod_id, pod.position, p_depth, pod.hp))

        if world.cover_pillars:
            candidates = [
                cand for cand in candidates if cover_between(p.world_pos, cand.position, world.cover_pillars) is None
            ]

        # Keep one entry per missile in launch order, trimming excess after laser damage.
        by_key = {candidate.key: candidate for candidate in candidates}
        counts: dict[tuple[TargetKind, int], int] = {}
        locks: list[LockedTarget] = []
        limit = p.lock_limit
        for prev in world.locked_targets[:limit]:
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

        world.locked_targets = locks
        kept = len(locks)
        if not acquire or len(locks) >= limit:
            return

        # Give new targets their first lock before allocating additional rounds.
        new = sorted((t for t in candidates if t.key not in counts), key=lambda t: t.distance)
        locks.extend(new[: limit - len(locks)])
        for key, existing in counts.items():
            count = existing
            target = by_key[key]
            while (
                len(locks) < limit
                and count < target.missile_limit
                and target.held + 1e-9 >= count * MULTI_LOCK_INTERVAL
            ):
                locks.append(target)
                count += 1
        if len(locks) > kept:
            world.events.append(WorldEvent("lock", len(locks) - kept))

    def reload_missiles(self, dt: float) -> None:
        """Make missiles ready one at a time."""
        world = self.world
        p = world.player
        if p.missiles_ready < p.missile_capacity:
            p.missile_reload += dt / MISSILE_RELOAD_TIME
            loaded = int(p.missile_reload)
            p.missiles_ready += loaded
            p.missile_reload -= loaded
        if p.missiles_ready >= p.missile_capacity:
            p.missiles_ready = p.missile_capacity
            p.missile_reload = 0.0

    def _fire_missile_salvo(self) -> None:
        """Launch a homing missile for each lock, and drop the locks for which no further missile is ready."""
        world = self.world
        p = world.player
        targets = world.locked_targets[: p.missiles_ready]
        count = len(targets)
        p.missiles_ready -= count
        world.events.append(WorldEvent("missile", count))
        # Larger salvos are packed closer, as the outer missiles would start too far to the side
        gap = 0.42 * min(1.0, (MAX_LOCKONS - 1) / max(1, count - 1))
        for idx, locked in enumerate(targets):
            spread = (idx - (count - 1) * 0.5) * gap
            side_sign = 1.0 if idx % 2 == 0 else -1.0
            up_kick = 0.28 if idx % 2 == 0 else 0.08
            spawn_pos = p.world_pos + p.lock_right * (side_sign * 1.1) + p.lock_forward * 1.2
            launch_dir = (p.lock_forward + p.lock_right * (spread * 0.60) + p.lock_up * up_kick).normalize()
            world.missiles.append(
                Missile(
                    position=spawn_pos,
                    prev_position=spawn_pos,
                    velocity=launch_dir * MISSILE_SPEED,
                    target_kind=locked.target_kind,
                    target_id=locked.target_id,
                )
            )
        del world.locked_targets[p.lock_limit :]

    def _targets_of_kind(self, kind: TargetKind) -> Iterator[tuple[int, Target]]:
        """Yield the ID and the object of everything of one kind that can be hit now."""
        world = self.world
        boss = world.active_boss if world.active_boss is not None and world.active_boss.alive else None
        if kind == "enemy":
            yield from ((enemy.enemy_id, enemy) for enemy in world.enemies if enemy.alive and enemy.active)
        elif kind == "beacon":
            yield from ((beacon.beacon_id, beacon) for beacon in world.beacons if beacon.alive)
        elif kind == "turret":
            yield from ((turret.turret_id, turret) for turret in world.turrets if turret.alive)
        elif kind == "boss_rock":
            yield from ((rock.rock_id, rock) for rock in world.boss_rocks if rock.alive)
        elif boss is None:
            return
        elif kind == "boss":
            yield boss.boss_id, boss
        else:
            yield from ((pod.pod_id, pod) for pod in boss.pods if pod.alive)

    def _find_target(self, kind: TargetKind, target_id: int) -> Target | None:
        return next((target for found_id, target in self._targets_of_kind(kind) if found_id == target_id), None)

    def _missile_speed_boost(self, target: Target) -> float:
        """Return the extra speed a missile needs to catch up with a target that flies ahead."""
        world = self.world
        p = world.player
        if isinstance(target, Enemy):
            if target.kind == "chain" or (target.kind == "charger" and target.charger_state == "hold"):
                return p.speed
            if target.kind != "crab":
                return max(0.0, -target.close_speed)
            if target.crab_state == "leaping":
                return max(0.0, target.crab_velocity.dot(p.forward))
            host = world.meteor_by_id.get(target.host_meteor_id)
            return max(0.0, host.vel_s) if host is not None else 0.0
        if isinstance(target, BossRock):
            return max(0.0, target.velocity.dot(p.forward))
        if isinstance(target, DomeBoss):
            return 0.0 if target.kind == "hull_parasite" else p.speed
        if isinstance(target, BossPod):
            return 0.0 if world.active_boss is not None and world.active_boss.kind == "moon_tower" else p.speed
        return 0.0

    def update_missiles(self, dt: float) -> None:
        world = self.world
        remaining: list[Missile] = []
        for missile in world.missiles:
            missile.ttl -= dt
            missile.age += dt
            if missile.ttl <= 0.0:
                continue

            target = self._find_target(missile.target_kind, missile.target_id)
            if target is None:
                # Target was destroyed or left the area; discard the stray missile
                continue

            target_pos = target_center(target)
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
                eff_speed = MISSILE_SPEED + min(26.0, self._missile_speed_boost(target))
                missile.velocity = blended * eff_speed

            missile.position = missile.position + missile.velocity * dt

            if self._try_missile_hit(missile, target):
                continue

            if self._hits_obstacle(missile.position, missile.radius):
                world.bursts.append(BurstEffect(position=missile.position, duration=0.28, color=(1.0, 0.55, 0.25, 1.0)))
                continue

            if (missile.position - world.player.world_pos).dot(world.player.forward) < -4.0:  # noqa: PLR2004
                continue

            remaining.append(missile)
        world.missiles = remaining

    def _try_missile_hit(self, missile: Missile, target: Target) -> bool:
        world = self.world
        margin = MISSILE_HIT_MARGINS.get(missile.target_kind, MISSILE_HIT_MARGIN)
        distance = point_to_segment_distance(target_center(target), missile.prev_position, missile.position)
        if distance > target.radius + missile.radius + margin:
            return False
        world.damage.damage_target(target, damage=MISSILE_DAMAGE, from_wingman=False)
        return True

    def update_lasers(self, dt: float) -> None:
        world = self.world
        alive_lasers: list[LaserBeam] = []
        for beam in world.lasers:
            beam.age += dt
            if beam.age < beam.duration:
                alive_lasers.append(beam)
        world.lasers = alive_lasers

    def update_wingman_fire(self, dt: float) -> None:
        """Allow nearby wingmen on the ring to provide light covering fire against enemies and boss pods."""
        world = self.world
        if world.stage_cleared:
            return
        targets: list[Vec3] = [
            e.position
            for e in world.enemies
            if e.alive
            and e.active
            and e.kind not in ("spiral", "chain", "repair_bot", "tank", "infantry", "springer")
            and not (e.kind == "crab" and e.crab_state == "perched")
            and not e.is_entering
            and e.s > world.player.s + 10.0
            and e is not world.supply_carrier  # Left to the player
        ]
        if world.active_boss is not None and world.active_boss.alive and not world.active_boss.is_approaching:
            if self.is_boss_core_targetable(world.active_boss):
                targets.append(world.active_boss.position)
            targets.extend(
                p.position
                for p in world.active_boss.pods
                if p.alive and not world.active_boss.is_pod_shielded(p) and p is not world.supply_carrier
            )
        for order, wm in enumerate(world.wingmen):
            wm.fire_cooldown -= dt
            nearest: Vec3 | None = None
            nearest_dist = WINGMAN_ENGAGE_DIST
            for target_pos in targets:
                d = (target_pos - wm.position).length()
                if d < nearest_dist:
                    nearest_dist = d
                    nearest = target_pos
            if nearest is None:
                # Wait with a delay of its own, so that they do not all fire at once when a target comes into range
                wm.fire_cooldown = max(wm.fire_cooldown, order * WINGMAN_FIRE_STAGGER)
            elif wm.fire_cooldown <= 0.0:
                direction = (nearest - wm.position).normalize()
                world.projectiles.append(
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

    def update_projectiles(self, dt: float) -> None:
        world = self.world
        remaining: list[Projectile] = []
        for proj in world.projectiles:
            proj.ttl -= dt
            if proj.ttl <= 0.0:
                continue
            if proj.is_ballistic:
                proj.position = proj.position + proj.velocity * dt + PLANET_GRAVITY * (0.5 * dt * dt)
                proj.velocity = proj.velocity + PLANET_GRAVITY * dt
                if world.planet is not None and proj.velocity.y < 0.0:
                    ground_y = world.planet.height_at(proj.position.x, proj.position.z)
                    if proj.position.y <= ground_y:
                        world.bursts.append(
                            BurstEffect(position=proj.position, duration=0.45, color=(1.0, 0.62, 0.28, 1.0))
                        )
                        continue
            else:
                proj.position = proj.position + proj.velocity * dt

            if self._hits_obstacle(proj.position, proj.radius):
                continue

            if proj.friendly:
                if self._try_hit_target(proj):
                    continue
            elif (
                world.respawn_timer == 0.0
                and (proj.position - world.player.world_pos).length() <= PLAYER_RADIUS + proj.radius
            ):
                if proj.damage > 0:
                    world.damage_player(proj.source)
                else:
                    # Weak autocannon round deals no HP damage but jolts the ship and disrupts shooting
                    vel_len = proj.velocity.length()
                    imp_dir = proj.velocity * (1.0 / vel_len) if vel_len > 1e-4 else world.player.right  # noqa: PLR2004
                    jolt_strength = 0.55 if world.moon_boss_engaged else 0.65
                    world.apply_ship_jolt(imp_dir, strength=jolt_strength)
                    world.bursts.append(
                        BurstEffect(position=proj.position, duration=0.16, color=(0.96, 0.90, 0.62, 1.0))
                    )
                continue
            elif proj.damage == 0 and world.moon_boss_engaged:
                # Weak rounds from surrounding boss-ring tanks also ping off the encircling wingmen
                hit_wingman = False
                for wm in world.wingmen:
                    if (proj.position - wm.position).length() <= 1.25 + proj.radius:
                        wm.bank_angle = max(
                            -0.85, min(0.85, wm.bank_angle + (0.35 if wm.slot_index % 2 == 0 else -0.35))
                        )
                        world.bursts.append(
                            BurstEffect(position=proj.position, duration=0.14, color=(0.96, 0.90, 0.62, 1.0))
                        )
                        hit_wingman = True
                        break
                if hit_wingman:
                    continue

            remaining.append(proj)

        world.projectiles = remaining

    def _try_hit_target(self, proj: Projectile) -> bool:
        """Damage the first target that a shot of the squadron touches."""
        world = self.world
        for kind in SHOT_TARGET_ORDER:
            if kind == "boss" and world.active_boss is not None and world.active_boss.kind in BOSSES_WITHOUT_CORE:
                continue
            for _, target in self._targets_of_kind(kind):
                if (proj.position - target_center(target)).length() <= target.radius + proj.radius:
                    world.damage.damage_target(target, damage=1, from_wingman=proj.from_wingman)
                    return True
        return False

    def _hits_obstacle(self, point: Vec3, radius: float) -> bool:
        world = self.world
        if any(point_hits_obstacle(point, radius, obs) for obs in world.obstacles):
            return True
        if world.cover_pillars and point_hits_cover(point, radius, world.cover_pillars, through_notch=True):
            return True
        if world.stage == "moon" and point.y - radius <= moon_terrain_height(point.x, point.z, world.crater_ridges):
            return True
        for cyl in (*world.station_cylinders, *world.fleet_stage.visible_fleet_formation()):
            if cyl.is_splittable:
                continue
            rel = point - cyl.axis_origin
            axial = rel.dot(cyl.axis_dir)
            if 0.0 <= axial <= cyl.length:
                radial = rel - cyl.axis_dir * axial
                hull_angle = math.atan2(radial.dot(cyl.up), radial.dot(cyl.right)) - cyl.angle
                if radial.length() <= station_hull_radius_at(axial, hull_angle, cyl.length) + radius:
                    return True
        for piece in world.station_split_pieces:
            rel = point - piece.axis_origin
            axial = rel.dot(piece.axis_dir)
            if 0.0 <= axial <= piece.length:
                radial_u = rel.dot(piece.right)
                radial_v = rel.dot(piece.up)
                from_middle = math.atan2(radial_v, radial_u) - piece.angle
                if math.hypot(radial_u, radial_v) > split_hull_radius_at(axial, from_middle, piece.length) + radius:
                    continue
                signed_dist, _qu, _qv, _nu, _nv = closest_point_to_split_piece(
                    piece, piece.center_u + radial_u, piece.center_v + radial_v
                )
                if signed_dist <= radius:
                    return True
        return any(
            m.active and not m.passed and (point - m.position).length() <= m.radius * METEOR_SOLID_CORE_RATIO + radius
            for m in world.meteors
        )
