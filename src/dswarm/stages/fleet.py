# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Rules of the ships of the alien fleet, what is mounted on them, and the boss."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3

from dswarm.entities import BurstEffect, FleetGunBeam, Projectile
from dswarm.geometry import WARSHIP_CORE_RATIO, ray_annular_sector_prism_intersect, ray_cylinder_intersect
from dswarm.placement import (
    angle_diff_abs,
    compute_hatch_drone_pose,
    fleet_boss_base_angle,
    fleet_cruise_speed,
    station_hull_radius_at,
)
from dswarm.poses import leech_placement
from dswarm.tuning import (
    BASE_SPEED,
    CRAB_LEAP_CLOSING_SPEED,
    END_MARGIN_S,
    ENEMY_DESPAWN_BEHIND,
    ENEMY_SHOT_SPEED,
    FLEET_BOSS_BRAKE_RATE,
    FLEET_BOSS_BURST_SPEEDS,
    FLEET_BOSS_FAN_STEP_RAD,
    FLEET_BOSS_FIRE_INTERVAL,
    FLEET_BOSS_HOLD_OFFSET,
    FLEET_BOSS_MOUNT_HEIGHT,
    FLEET_BOSS_OFFSET,
    FLEET_BOSS_RELEASE_ACCEL,
    FLEET_GUN_BEAM_SPEED,
    FLEET_GUN_COUNT,
    FLEET_GUN_FIRE_AHEAD,
    FLEET_GUN_GRAZE_DIST,
    FLEET_GUN_MOUNT_RADIUS,
    FLEET_GUN_PORT_DEPTH,
    FLEET_GUN_SQUADRON_RANGE,
    FLEET_RESPAWN_FACING,
    PLAYER_RADIUS,
    REPAIR_PILLAR_RADIUS,
    SPACE_CAMERA_BACK_DIST,
    STATION_CRAB_DRIFT_SPEED,
    STATION_CRAB_HOMING,
    STATION_CRAB_JUMP_SPEED,
    STATION_CRAB_LEAP_AHEAD,
    STATION_HATCH_HOLD_BEFORE_LAUNCH,
    STATION_HATCH_OPEN_AHEAD,
    STATION_HATCH_OPEN_ANGLE,
    STATION_HATCH_OPEN_DURATION,
    STATION_HEAVY_SHOT_SPEED,
    STATION_HEAVY_TURRET_RANGE,
    STATION_HEAVY_TURRET_SPREAD_RAD,
    STATION_PERCHED_DRONE_TAKEOFF_AHEAD,
    STATION_SMALL_TURRET_HEIGHT,
    STATION_SPLIT_CANYON_OFFSET,
    STATION_SPLIT_CENTER_TIME,
    STATION_SPLIT_ENTRY_TIME,
    STATION_SPLIT_PERP_TAU,
    STATION_SPLIT_PHASE,
    STATION_SPLIT_RADIAL_BURST,
    STATION_SPLIT_RADIAL_SPEED,
    STATION_SPLIT_RADIAL_TAU,
    STATION_SPLIT_SLICE_COUNT,
    STATION_SPLIT_TRIGGER_AHEAD,
    STATION_TURRET_HEIGHT,
    STATION_VIS_RANGE,
)
from dswarm.wreck import HullMount, Wreck, basis_orientation

if TYPE_CHECKING:
    from dswarm.entities import (
        DomeBoss,
        Enemy,
        StationCylinder,
        StationHatch,
        StationSplitPiece,
        StationTurret,
        Wingman,
    )
    from dswarm.rail import RailFrame
    from dswarm.world import GameWorld


class FleetStage:
    """Rules of the ships of the alien fleet, what is mounted on them, and the boss. A new one is made for every try."""

    def __init__(self, world: GameWorld) -> None:
        self.world = world
        self._station_split_by_id: dict[int, StationSplitPiece] = {p.piece_id: p for p in world.station_split_pieces}
        self._station_hatch_by_id: dict[int, StationHatch] = {h.hatch_id: h for h in world.station_hatches}

    def visible_station_cylinders(self, camera_s: float | None = None) -> list[StationCylinder]:
        """Return station cylinder segments currently within the camera's forward visibility window."""
        world = self.world
        if not world.station_cylinders:
            return []
        cam_s = max(0.0, world.player.s - SPACE_CAMERA_BACK_DIST) if camera_s is None else camera_s
        return [c for c in world.station_cylinders if c.s_end > cam_s and c.s_start < cam_s + STATION_VIS_RANGE]

    def visible_fleet_formation(self) -> list[StationCylinder]:
        """Return the sister ships of the first warship while its formation is within visibility range."""
        world = self.world
        cam_s = max(0.0, world.player.s - SPACE_CAMERA_BACK_DIST)
        return [c for c in world.fleet_formation if c.s_end > cam_s and c.s_start < cam_s + STATION_VIS_RANGE]

    def visible_station_split_pieces(self, camera_s: float | None = None) -> list[StationSplitPiece]:
        """Return longitudinal split hull slabs currently within the camera's forward visibility window."""
        world = self.world
        if not world.station_split_pieces:
            return []
        cam_s = max(0.0, world.player.s - SPACE_CAMERA_BACK_DIST) if camera_s is None else camera_s
        return [p for p in world.station_split_pieces if p.s_end > cam_s and p.s_start < cam_s + STATION_VIS_RANGE]

    def is_enemy_occluded_by_station(self, enemy: Enemy) -> bool:
        """Return True if a station cylinder hull lies directly between the player and enemy."""
        return self._is_point_occluded_by_station(enemy.position)

    def _is_point_occluded_by_station(self, point: Vec3) -> bool:
        """Return True if a station cylinder hull lies directly between the player and a point."""
        world = self.world
        if not world.station_cylinders:
            return False
        to_enemy = point - world.player.world_pos
        dist = to_enemy.length()
        if dist < 1e-4:  # noqa: PLR2004
            return False
        ray_dir = to_enemy * (1.0 / dist)
        for cyl in world.station_cylinders:
            if cyl.is_splittable:
                continue
            hit = ray_cylinder_intersect(
                world.player.world_pos,
                ray_dir,
                cyl.axis_origin,
                cyl.axis_dir,
                cyl.radius * WARSHIP_CORE_RATIO,
                cyl.length,
            )
            if hit is not None and hit.distance < dist - 0.6:
                return True
        for piece in world.station_split_pieces:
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
            if p_hit is not None and p_hit.distance < dist - 0.6:
                return True
        return False

    def _update_station_split_pieces(self, dt: float) -> None:
        """Crack Wave 3 Drum 2 gradually like firewood: enter the parallel trench, then pass through the 4-way center."""
        world = self.world
        if not world.station_split_pieces:
            return
        sector_step = (2.0 * math.pi) / STATION_SPLIT_SLICE_COUNT
        perp_norm = 1.0 - math.exp(-STATION_SPLIT_ENTRY_TIME / STATION_SPLIT_PERP_TAU)

        for cyl in world.station_cylinders:
            if not cyl.is_splittable:
                continue
            cyl_pieces = [p for p in world.station_split_pieces if p.cylinder_id == cyl.cylinder_id]
            if not cyl.split_triggered:
                if cyl.s_start - STATION_SPLIT_TRIGGER_AHEAD <= world.player.s <= cyl.s_end:
                    cyl.split_triggered = True
                    cyl.split_age = 0.0
                    cyl.split_base_angle = cyl.angle
                    face_angle = math.atan2(-cyl.center_v, -cyl.center_u)
                    seam_base = cyl.split_base_angle + STATION_SPLIT_PHASE
                    best_k = min(
                        range(STATION_SPLIT_SLICE_COUNT),
                        key=lambda k: angle_diff_abs(seam_base + k * sector_step, face_angle),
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
                        world.bursts.append(
                            BurstEffect(position=spark_pos, duration=0.42, color=(1.0, 0.72, 0.28, 1.0))
                        )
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

            start_frame = world.rail.sample(cyl.s_start)
            for piece in cyl_pieces:
                mid = cyl.split_base_angle + STATION_SPLIT_PHASE + (piece.slice_index + 0.5) * sector_step
                piece.split_age = cyl.split_age
                piece.angle = mid
                piece.center_u = clu + math.cos(mid) * r_disp
                piece.center_v = clv + math.sin(mid) * r_disp
                piece.axis_origin = start_frame.to_world(piece.center_u, piece.center_v)

    def _cut_face_spot(
        self, cyl: StationCylinder, unit: StationTurret | Enemy, s: float
    ) -> tuple[int, Vec3, Vec3] | None:
        """Return the piece of the split ship that carries the unit, the point on the cut face under it, and its normal."""
        slice_index = (cyl.split_seam_index + unit.cut_rel_slice) % STATION_SPLIT_SLICE_COUNT
        for piece in self.world.station_split_pieces:
            if piece.cylinder_id == cyl.cylinder_id and piece.slice_index == slice_index:
                break
        else:
            return None
        wall_ang = piece.angle + unit.cut_side * piece.half_arc
        wall_dir = (piece.right * math.cos(wall_ang) + piece.up * math.sin(wall_ang)).normalize()
        norm_ang = wall_ang + unit.cut_side * (math.pi * 0.5)
        normal = (piece.right * math.cos(norm_ang) + piece.up * math.sin(norm_ang)).normalize()
        axis_pt = piece.axis_origin + piece.axis_dir * (s - piece.s_start)
        return piece.piece_id, axis_pt + wall_dir * unit.cut_radial, normal

    def _update_parked_drone(self, enemy: Enemy, cyl: StationCylinder) -> None:
        """Carry a fighter that never takes off along with the cut face on which it is parked."""
        world = self.world
        if world.player.s > enemy.base_s + ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            enemy.active = False
            return
        spot = self._cut_face_spot(cyl, enemy, enemy.base_s) if cyl.split_triggered else None
        enemy.active = spot is not None
        if spot is None:
            return
        enemy.split_piece_id, base, normal = spot
        enemy.position = base + normal * 0.08
        enemy.surface_normal = normal
        enemy.facing = cyl.axis_dir * -1.0

    def update_station_turrets(self, dt: float) -> None:
        """Rotate station cylinder drums and fire visible hull and heavy 3-shot turrets, or those on the towers of the planet."""
        world = self.world
        if not world.turrets and not world.station_cylinders:
            return
        for cyl in world.station_cylinders:
            if not cyl.split_triggered:
                cyl.angle = world.elapsed * cyl.spin_rate
        for cyl in world.fleet_formation:
            cyl.angle = world.elapsed * cyl.spin_rate
        self._update_station_split_pieces(dt)

        sector_step = (2.0 * math.pi) / STATION_SPLIT_SLICE_COUNT
        for turret in world.turrets:
            t_cyl = world.station_cyl_by_id.get(turret.cylinder_id)
            if t_cyl is not None and turret.alive:
                if turret.is_cut_turret:
                    if not t_cyl.split_triggered:
                        continue
                    spot = self._cut_face_spot(t_cyl, turret, turret.s)
                    if spot is None:
                        continue
                    turret.split_piece_id, base_pos, normal = spot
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
                        hull_r = station_hull_radius_at(s_local, turret.base_angle, split_piece.length)
                        turret.position = axis_pt + normal * (hull_r + STATION_TURRET_HEIGHT)
                    else:
                        angle = turret.base_angle + t_cyl.angle
                        s_local = turret.s - t_cyl.s_start
                        axis_pt = t_cyl.axis_origin + t_cyl.axis_dir * s_local
                        normal = (t_cyl.right * math.cos(angle) + t_cyl.up * math.sin(angle)).normalize()
                        turret.normal = normal
                        hull_r = station_hull_radius_at(s_local, turret.base_angle, t_cyl.length)
                        if turret.is_heavy:
                            turret.pillar_base = axis_pt + normal * hull_r
                            turret.position = turret.pillar_base + normal * STATION_TURRET_HEIGHT
                        else:
                            turret.position = axis_pt + normal * (hull_r + STATION_TURRET_HEIGHT)
            else:
                normal = turret.normal

            if not turret.alive:
                continue

            ahead = turret.s - world.player.s
            base_ahead = 88.0 if turret.is_cut_turret else (105.0 if t_cyl is not None else 120.0)
            max_ahead = STATION_HEAVY_TURRET_RANGE if turret.is_heavy else base_ahead
            if not (14.0 < ahead < max_ahead):  # noqa: PLR2004
                continue
            to_player = world.player.world_pos - turret.position
            dist = to_player.length()
            if dist < 1e-4:  # noqa: PLR2004
                continue
            dir_to_player = to_player * (1.0 / dist)
            # Station hull turrets only fire once rotated clearly over the cylinder horizon into view;
            # heavy turrets check facing in the cylinder cross-section so they can engage from far downrange
            if t_cyl is not None:
                if turret.is_cut_turret:
                    if not world.weapons.is_turret_visible_to_player(turret):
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
                lead = world.player.world_pos + world.player.forward * (world.player.speed * 0.28)
                aim = lead - turret.position
                aim_len = aim.length()
                if aim_len > 1e-4:  # noqa: PLR2004
                    shot_dir = aim * (1.0 / aim_len)
                    if turret.is_heavy:
                        muzzle_pos = turret.position + normal * 2.25
                        spread_raw = shot_dir.cross(world.player.up)
                        spread_axis = world.player.right if spread_raw.length() < 1e-4 else spread_raw.normalize()  # noqa: PLR2004
                        for fan_idx in (-1.0, 0.0, 1.0):
                            ang = fan_idx * STATION_HEAVY_TURRET_SPREAD_RAD
                            d_vec = (shot_dir * math.cos(ang) + spread_axis * math.sin(ang)).normalize()
                            world.projectiles.append(
                                Projectile(
                                    position=muzzle_pos + spread_axis * (fan_idx * 0.55),
                                    velocity=d_vec * STATION_HEAVY_SHOT_SPEED,
                                    friendly=False,
                                    ttl=5.5,
                                    radius=0.50,
                                )
                            )
                    elif turret.is_cut_turret:
                        world.projectiles.append(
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
                        world.projectiles.append(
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

    def update_fleet_guns(self, dt: float) -> None:
        """Fire the first warship's anti-ship salvo from inside the fog and advance the passing beams."""
        world = self.world
        for beam in world.fleet_gun_beams:
            beam.age += dt
        world.fleet_gun_beams = [b for b in world.fleet_gun_beams if not b.is_done]
        if world.fleet_guns_fired:
            return
        for cyl in world.station_cylinders:
            if cyl.has_main_guns and STATION_VIS_RANGE < cyl.s_start - world.player.s <= FLEET_GUN_FIRE_AHEAD:
                world.fleet_guns_fired = True
                self._fire_fleet_guns(cyl)

    def _fire_fleet_guns(self, cyl: StationCylinder) -> None:
        """Fire a massed salvo: the lead ship narrowly misses four fighters, nearby sister ships fire straight ahead."""
        world = self.world

        def gun_muzzles(ship: StationCylinder) -> list[Vec3]:
            base = ship.axis_origin + ship.axis_dir * FLEET_GUN_PORT_DEPTH
            angles = [ship.angle + (k + 0.5) * math.tau / FLEET_GUN_COUNT for k in range(FLEET_GUN_COUNT)]
            return [base + (ship.right * math.cos(a) + ship.up * math.sin(a)) * FLEET_GUN_MOUNT_RADIUS for a in angles]

        muzzles = gun_muzzles(cyl)

        # Aim at the plane the squadron will have reached when the beam heads arrive
        gap = cyl.s_start - world.player.s
        frame = world.rail.sample(
            world.player.s + world.player.speed * gap / (FLEET_GUN_BEAM_SPEED + world.player.speed)
        )

        def near_miss(u: float, v: float, turn: float) -> Vec3:
            # Pass on the inner side of the ring, turned sideways for the player to stay out of the camera's way
            ang = math.atan2(world.ring_center_v - v, world.ring_center_u - u) + turn
            return frame.to_world(u + math.cos(ang) * FLEET_GUN_GRAZE_DIST, v + math.sin(ang) * FLEET_GUN_GRAZE_DIST)

        player_aim = near_miss(world.player.u, world.player.v, math.radians(40.0))
        # Prefer the upper wingmen: those low on the ring fly below the screen, where a near miss goes unseen
        upper_wingmen = sorted(world.wingmen, key=lambda wm: wm.v, reverse=True)[: FLEET_GUN_COUNT - 1]
        aims = [player_aim, *(near_miss(wm.u, wm.v, 0.0) for wm in upper_wingmen)]
        # Guns whose wingman was spent on repairs fire past the empty place on the ring
        for gap_index in range(FLEET_GUN_COUNT - len(aims)):
            slot_angle = math.pi * (0.5 + (gap_index + 1) / 3.0)
            aims.append(
                near_miss(
                    world.ring_center_u + math.cos(slot_angle) * world.ring_radius,
                    world.ring_center_v + math.sin(slot_angle) * world.ring_radius,
                    0.0,
                )
            )
        # Give every gun its own fighter with the least total deflection, so the beams do not cross
        best = min(
            itertools.permutations(aims),
            key=lambda order: sum((aim - muzzle).length() for aim, muzzle in zip(order, muzzles, strict=True)),
        )
        world.fleet_gun_beams = [
            FleetGunBeam(origin=muzzle, direction=(aim - muzzle).normalize())
            for aim, muzzle in zip(best, muzzles, strict=True)
        ]
        fighters = [(world.player.u, world.player.v), *((wm.u, wm.v) for wm in world.wingmen)]
        for ship in world.fleet_formation:
            if min(math.hypot(ship.center_u - u, ship.center_v - v) for u, v in fighters) <= FLEET_GUN_SQUADRON_RANGE:
                world.fleet_gun_beams.extend(
                    FleetGunBeam(origin=muzzle, direction=ship.axis_dir * -1.0) for muzzle in gun_muzzles(ship)
                )

    @property
    def fleet_boss_engaged(self) -> bool:
        """Return True from the moment the squadron reaches the last two warships until their boss dies."""
        world = self.world
        boss = world.active_boss
        if boss is None or not boss.alive or boss.kind != "hull_parasite":
            return False
        return any(c.carries_boss and world.player.s >= c.s_start for c in world.station_cylinders)

    def update_fleet_pace(self, dt: float) -> None:
        """Set the speed relative to the ships, slowing through Wave 2 and keeping pace from the boss hold point on.

        The rail position slows or stands still while the ships follow; fleet_scroll keeps the space dust streaming past.
        """
        world = self.world
        p = world.player
        cruise = fleet_cruise_speed(p.s, world.station_cylinders)
        hold_s: float | None = None
        if world.active_boss is not None and world.active_boss.alive:
            hold_s = next((c.s_start + FLEET_BOSS_HOLD_OFFSET for c in world.station_cylinders if c.carries_boss), None)
        elif world.fleet_cleared:
            # Victory cruise through empty space at the end of the course, as after the other bosses
            hold_s = world.rail.total_length - END_MARGIN_S - 1.0
        p.speed = min(cruise, p.speed + FLEET_BOSS_RELEASE_ACCEL * dt)
        if hold_s is not None:
            p.speed = min(p.speed, max(0.0, hold_s - p.s) * FLEET_BOSS_BRAKE_RATE)
        world.fleet_scroll += (BASE_SPEED - p.speed) * dt

    def is_fleet_boss_exposed(self) -> bool:
        """Return True while the rotation of the host ship leaves the boss in the player's line of sight."""
        boss = self.world.active_boss
        return boss is not None and not self._is_point_occluded_by_station(boss.position)

    def update_fleet_boss(self, dt: float) -> None:
        """Roll the hull-clinging boss with its host ship, and let it fire when exposed."""
        world = self.world
        boss = world.active_boss
        if boss is None or not boss.alive or boss.kind != "hull_parasite":
            return
        host = next((c for c in world.station_cylinders if c.carries_boss), None)
        if host is None:
            return
        base_angle = fleet_boss_base_angle(host, world.station_cylinders)
        angle = base_angle + host.angle
        boss.surface_normal = (host.right * math.cos(angle) + host.up * math.sin(angle)).normalize()
        boss.surface_forward = host.axis_dir
        hull_r = station_hull_radius_at(FLEET_BOSS_OFFSET, base_angle, host.length)
        boss.position = (
            host.axis_origin
            + host.axis_dir * FLEET_BOSS_OFFSET
            + boss.surface_normal * (hull_r + FLEET_BOSS_MOUNT_HEIGHT)
        )
        if not self.fleet_boss_engaged:
            return
        if not self.is_fleet_boss_exposed():
            return
        boss.fire_timer -= dt
        if boss.fire_timer <= 0.0:
            boss.fire_timer = FLEET_BOSS_FIRE_INTERVAL
            boss.volley_count += 1
            self._fire_fleet_boss_volley(boss)

    def _fire_fleet_boss_volley(self, boss: DomeBoss) -> None:
        """Alternate a five-way fan with three aimed shots of different speeds."""
        world = self.world
        muzzle = boss.position + boss.surface_normal - boss.surface_forward * 5.0
        to_player = world.player.world_pos - muzzle
        if to_player.length() < 1e-4:  # noqa: PLR2004
            return
        aim = to_player.normalize()
        shots: list[tuple[Vec3, float]] = []
        if boss.volley_count % 2 == 1:
            side = world.player.right
            for k in range(-2, 3):
                ang = k * FLEET_BOSS_FAN_STEP_RAD
                shots.append(((aim * math.cos(ang) + side * math.sin(ang)).normalize(), ENEMY_SHOT_SPEED))
        else:
            shots.extend((aim, speed) for speed in FLEET_BOSS_BURST_SPEEDS)
        world.projectiles.extend(
            Projectile(position=muzzle, velocity=direction * speed, friendly=False, ttl=4.0, radius=0.45)
            for direction, speed in shots
        )

    def regrow_fleet_hull_units(self) -> None:
        """Restore destroyed turrets and mini-fighters of the finale ships once their spot has rolled out of sight."""
        world = self.world
        hidden_facing: dict[int, tuple[StationCylinder, float]] = {}
        for cyl in world.station_cylinders:
            if cyl.carries_boss or cyl.is_boss_escort:
                to_player = math.atan2(world.player.v - cyl.center_v, world.player.u - cyl.center_u)
                hidden_facing[cyl.cylinder_id] = (cyl, to_player)

        def is_hidden(cylinder_id: int, base_angle: float) -> bool:
            entry = hidden_facing.get(cylinder_id)
            return entry is not None and math.cos(base_angle + entry[0].angle - entry[1]) < FLEET_RESPAWN_FACING

        for turret in world.turrets:
            if not turret.alive and is_hidden(turret.cylinder_id, turret.base_angle):
                turret.alive = True
                turret.hp = turret.max_hp
        for enemy in world.enemies:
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
        world = self.world
        if not world.station_hatches:
            return
        for hatch in world.station_hatches:
            cyl = world.station_cyl_by_id.get(hatch.cylinder_id)
            if cyl is None:
                continue
            ahead = hatch.s_center - world.player.s
            if hatch.state == "closed":
                if not (18.0 <= ahead <= STATION_HATCH_OPEN_AHEAD):  # noqa: PLR2004
                    continue
                mid_angle = hatch.base_angle + cyl.angle - hatch.hinge_side * (hatch.arc_span * 0.5)
                axis_pt = cyl.axis_origin + cyl.axis_dir * (hatch.s_center - cyl.s_start)
                outward_mid = (cyl.right * math.cos(mid_angle) + cyl.up * math.sin(mid_angle)).normalize()
                mid_pos = axis_pt + outward_mid * hatch.mount_radius
                to_player = world.player.world_pos - mid_pos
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
        world = self.world
        frame = world.rail.sample(world.player.s)
        for enemy in world.enemies:
            if not enemy.alive or enemy.kind != "hatch_drone" or enemy.host_hatch_id != hatch.hatch_id:
                continue
            if enemy.hatch_launched:
                continue
            pos, normal, _fwd = compute_hatch_drone_pose(cyl, hatch, enemy.hatch_slot)
            rel = pos - frame.position
            enemy.position = pos
            enemy.s = max(0.0, min(world.rail.total_length - 4.0, world.player.s + rel.dot(frame.forward)))
            enemy.spawn_u = rel.dot(frame.right)
            enemy.spawn_v = rel.dot(frame.up)
            enemy.u = enemy.spawn_u
            enemy.v = enemy.spawn_v
            enemy.hatch_launched = True
            enemy.hatch_launch_age = 0.0
            enemy.active = True
            enemy.facing = normal
            world.bursts.append(BurstEffect(position=pos, duration=0.26, color=(1.0, 0.72, 0.24, 1.0)))

    def check_repair_pillar_collisions(self, frame: RailFrame) -> None:
        """Knock the player aside when a sweeping repair ship pillar strikes the craft."""
        world = self.world
        reach = REPAIR_PILLAR_RADIUS + PLAYER_RADIUS
        for cyl in world.station_cylinders:
            if not cyl.is_repair_ship or not (cyl.s_start <= world.player.s <= cyl.s_end):
                continue
            du = world.player.u - cyl.center_u
            dv = world.player.v - cyl.center_v
            for pillar in world.repair_pillars:
                if abs(cyl.s_start + pillar.s_local - world.player.s) > reach:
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
                world.player.u += nu * push
                world.player.v += nv * push
                world.player.u = max(-frame.u_half + PLAYER_RADIUS, min(frame.u_half - PLAYER_RADIUS, world.player.u))
                world.player.v = max(-frame.v_half + PLAYER_RADIUS, min(frame.v_half - PLAYER_RADIUS, world.player.v))
                world.player.offset_u = world.player.u - world.player.base_u
                world.player.offset_v = world.player.v - world.player.base_v
                world.update_player_frame(frame)
                world.apply_ship_jolt(frame.right * nu + frame.up * nv, strength=0.85)
                world.damage_player_by_collision("pillar")
                return

    def repair_pillar_evasion(self, wm: Wingman) -> tuple[float, float]:
        """Return the planar shift that takes a wingman clear of pillars about to sweep through its slot."""
        world = self.world
        safe_dist = 4.6
        look_ahead = 18.0
        shift_u = shift_v = 0.0
        for cyl in world.station_cylinders:
            if not cyl.is_repair_ship or not (cyl.s_start - look_ahead <= world.player.s <= cyl.s_end):
                continue
            # Measure from the formation slot, so the shift does not shrink as the wingman moves aside
            du = wm.base_u - cyl.center_u
            dv = wm.base_v - cyl.center_v
            for pillar in world.repair_pillars:
                ahead = cyl.s_start + pillar.s_local - world.player.s
                if not (-PLAYER_RADIUS <= ahead <= look_ahead):
                    continue
                # Pillar direction at the moment the squadron reaches its row
                angle = pillar.base_angle + cyl.angle + cyl.spin_rate * ahead / max(1.0, world.player.speed)
                along = du * math.cos(angle) + dv * math.sin(angle)
                side = dv * math.cos(angle) - du * math.sin(angle)
                if 0.0 < along < pillar.tip_radius + 1.5 and abs(side) < safe_dist:
                    push = (safe_dist - abs(side)) * (1.0 if side >= 0.0 else -1.0)
                    shift_u -= math.sin(angle) * push
                    shift_v += math.cos(angle) * push
        return shift_u, shift_v

    def update_hatch_drone_enemy(self, enemy: Enemy, dt: float) -> None:
        """Keep mini-fighters clung to their station hull or swinging hatch door until launch, then swarm."""
        world = self.world
        if not enemy.hatch_launched:
            cyl = world.station_cyl_by_id.get(enemy.host_cylinder_id)
            if cyl is None:
                enemy.alive = False
                enemy.active = False
                return

            if enemy.cut_side != 0:
                self._update_parked_drone(enemy, cyl)
                return

            if enemy.host_hatch_id == 0:
                # Wave 2 Cylinder 1: perched directly on the rotating cylinder exterior, taking off on approach
                if world.player.s > enemy.base_s + ENEMY_DESPAWN_BEHIND:
                    enemy.alive = False
                    enemy.active = False
                    return
                cam_s = max(0.0, world.player.s - SPACE_CAMERA_BACK_DIST)
                if not (cyl.s_end > cam_s and cyl.s_start < cam_s + STATION_VIS_RANGE):
                    enemy.active = False
                    return

                s_local = enemy.base_s - cyl.s_start
                hull_r = station_hull_radius_at(s_local, enemy.host_base_angle, cyl.length) + 0.08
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

                ahead = enemy.base_s - world.player.s
                if not (16.0 <= ahead <= STATION_PERCHED_DRONE_TAKEOFF_AHEAD):  # noqa: PLR2004
                    return
                to_player = world.player.world_pos - pos
                to_player_plane = to_player - cyl.axis_dir * to_player.dot(cyl.axis_dir)
                plane_dist = to_player_plane.length()
                facing_corridor = plane_dist > 1e-4 and normal.dot(to_player_plane * (1.0 / plane_dist)) > 0.30  # noqa: PLR2004
                if not facing_corridor or self.is_enemy_occluded_by_station(enemy):
                    return

                enemy.crab_visible_time += dt
                takeoff_delay = 0.12 + (enemy.hatch_slot % 3) * 0.06
                if enemy.crab_visible_time >= takeoff_delay:
                    frame = world.rail.sample(world.player.s)
                    rel = pos - frame.position
                    enemy.s = max(0.0, min(world.rail.total_length - 4.0, world.player.s + rel.dot(frame.forward)))
                    enemy.spawn_u = rel.dot(frame.right)
                    enemy.spawn_v = rel.dot(frame.up)
                    enemy.u = enemy.spawn_u
                    enemy.v = enemy.spawn_v
                    enemy.hatch_launched = True
                    enemy.hatch_launch_age = 0.0
                    world.bursts.append(BurstEffect(position=pos, duration=0.24, color=(0.45, 0.94, 1.0, 1.0)))
                return

            hatch = self._station_hatch_by_id.get(enemy.host_hatch_id)
            if hatch is None or world.player.s > hatch.s_center + ENEMY_DESPAWN_BEHIND:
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
        ahead_dist = enemy.s - world.player.s
        if ahead_dist < -ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            enemy.active = False
            return

        ease = 1.0 - (1.0 - min(1.0, enemy.hatch_launch_age / 1.15)) ** 3
        weave_u = math.sin(enemy.hatch_launch_age * 2.6 + enemy.phase) * 0.9 * ease
        weave_v = math.cos(enemy.hatch_launch_age * 2.1 + enemy.phase) * 0.55 * ease
        enemy.u = enemy.spawn_u + (enemy.target_u - enemy.spawn_u) * ease + weave_u
        enemy.v = enemy.spawn_v + (enemy.target_v - enemy.spawn_v) * ease + weave_v
        frame = world.rail.sample(enemy.s)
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
                world.enemy_motion.spawn_enemy_shot(enemy)
                enemy.fire_timer = 2.45

    def update_station_crab_perched(self, enemy: Enemy, dt: float) -> None:
        """Ride the rotating mothership hull until in view, then jump up off its surface into the flight lanes."""
        world = self.world
        cyl = world.station_cyl_by_id.get(enemy.host_cylinder_id)
        if cyl is None or world.player.s > enemy.base_s + ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            enemy.active = False
            return

        cam_s = max(0.0, world.player.s - SPACE_CAMERA_BACK_DIST)
        if not (cyl.s_end > cam_s and cyl.s_start < cam_s + STATION_VIS_RANGE):
            enemy.active = False
            return

        enemy.active = True
        angle = enemy.host_base_angle + cyl.angle
        axis_pt = cyl.axis_origin + cyl.axis_dir * (enemy.base_s - cyl.s_start)
        normal = (cyl.right * math.cos(angle) + cyl.up * math.sin(angle)).normalize()
        hull_r = station_hull_radius_at(enemy.base_s - cyl.s_start, enemy.host_base_angle, cyl.length)
        pos = axis_pt + normal * hull_r
        enemy.position = pos
        enemy.surface_normal = normal
        enemy.s = enemy.base_s
        enemy.u = cyl.center_u + math.cos(angle) * hull_r
        enemy.v = cyl.center_v + math.sin(angle) * hull_r
        enemy.spin_angle = 0.0

        to_player = world.player.world_pos - pos
        dist = to_player.length()
        face_aim = to_player - normal * to_player.dot(normal)
        enemy.facing = face_aim.normalize() if face_aim.length() > 1e-4 else cyl.axis_dir * -1.0  # noqa: PLR2004

        ahead = enemy.base_s - world.player.s
        facing_player = dist > 1e-4 and normal.dot(to_player * (1.0 / dist)) > 0.15  # noqa: PLR2004
        if not (8.0 <= ahead <= STATION_CRAB_LEAP_AHEAD and facing_player):  # noqa: PLR2004
            return
        if self.is_enemy_occluded_by_station(enemy) or not world.enemy_motion.is_point_on_screen(pos):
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

    def _hull_frame(self, cylinder_id: int, piece_id: int) -> Mat4 | None:
        """Return the axis and the rotation of a ship, or of a piece of the one that splits."""
        hull = (
            self._station_split_by_id.get(piece_id) if piece_id > 0 else self.world.station_cyl_by_id.get(cylinder_id)
        )
        if hull is None:
            return None
        cos_a, sin_a = math.cos(hull.angle), math.sin(hull.angle)
        turned = basis_orientation(
            hull.right * cos_a + hull.up * sin_a, hull.up * cos_a - hull.right * sin_a, hull.right.cross(hull.up)
        )
        return Mat4.from_translation(hull.axis_origin) @ turned

    def mount_last_wreck_on_hull(self, cylinder_id: int, piece_id: int = 0) -> None:
        """Let the wreck that was added last and its explosion turn with the ship, if there is one under them."""
        world = self.world
        self.mount_on_hull(world.wrecks[-1], cylinder_id, piece_id)
        self.mount_on_hull(world.bursts[-1], cylinder_id, piece_id)

    def mount_on_hull(self, effect: Wreck | BurstEffect, cylinder_id: int, piece_id: int) -> None:
        frame = self._hull_frame(cylinder_id, piece_id)
        if frame is None:
            return
        place = Mat4.from_translation(effect.position)
        if isinstance(effect, Wreck):
            place = place @ effect.orientation
        effect.velocity = Vec3(0.0, 0.0, 0.0)
        effect.hull_mount = HullMount(cylinder_id, piece_id, ~frame @ place)

    def carry_effects_on_hulls(self) -> None:
        world = self.world
        effects: list[Wreck | BurstEffect] = [*world.wrecks, *world.bursts]
        for effect in effects:
            mount = effect.hull_mount
            frame = self._hull_frame(mount.cylinder_id, mount.piece_id) if mount is not None else None
            if mount is None or frame is None:
                continue
            place = frame @ mount.place
            effect.position = Vec3(place[12], place[13], place[14])
            if isinstance(effect, Wreck):
                effect.orientation = Mat4(*place[:12], 0.0, 0.0, 0.0, 1.0)

    def finish_fleet_boss(self, boss: DomeBoss) -> None:
        """Clear the stage and let the boss come apart on the hull."""
        world = self.world
        world.fleet_cleared = True
        world.add_wreck("leech", *leech_placement(boss), Vec3(0.0, 0.0, 0.0))
        host = next((c for c in world.station_cylinders if c.carries_boss), None)
        self.mount_last_wreck_on_hull(host.cylinder_id if host is not None else 0)
