# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Rules of the rooms of the enemy stronghold, its bosses, and the dives between them."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from pyglet.math import Vec3

from dswarm.cover import (
    COVER_RISE_TIME,
    arc_ahead,
    build_cover_towers,
    build_first_columns,
    build_gun_column,
    cover_between,
    find_clear_offset,
    point_hits_cover,
    raycast_cover,
    split_for_dive,
)
from dswarm.entities import (
    BurstEffect,
    Enemy,
    FallingGun,
    Projectile,
    RoomSweep,
    ShaftBeam,
    ShaftSweep,
    StationTurret,
    TowerLaserStrike,
    WorldEvent,
)
from dswarm.geometry import Obstacle, choose_stake_face, point_to_segment_distance
from dswarm.placement import build_dome_boss, build_shaft_lasers, build_tower_turrets
from dswarm.poses import worn_tint
from dswarm.rail import RailFrame
from dswarm.stages.moon import compute_moon_beam_geometry
from dswarm.tuning import (
    AMBUSH_DODGE_SPEED,
    AMBUSH_ESCAPE_ARC,
    AMBUSH_ESCAPE_SPEED,
    AMBUSH_FIRE_DELAY,
    AMBUSH_FIRE_INTERVAL,
    AMBUSH_FIRE_STAGGER,
    AMBUSH_FOLLOW_RATE,
    AMBUSH_LEAVE_ASIDE,
    AMBUSH_MIN_HEIGHT,
    AMBUSH_REFILL_ARC,
    AMBUSH_SHOT_SPEED,
    AMBUSH_SPOTS,
    AMBUSH_STATIONS,
    AMBUSH_SWING_ASIDE,
    AMBUSH_SWING_TIME,
    AMBUSH_TAIL_TIME,
    AMBUSH_TOWER_IDS,
    AMBUSH_VIEW_ARC,
    ENEMY_DESPAWN_BEHIND,
    ENEMY_FORMATIONS,
    FALLING_GUN_GRAVITY,
    GUN_COLUMN_FIRST_ARC,
    GUN_COLUMN_GUN_HP,
    GUN_COLUMN_GUN_SIDE,
    GUN_COLUMN_GUN_SPOTS,
    GUN_COLUMN_LATE_ARC,
    GUN_COLUMN_LATE_SPOTS,
    GUN_COLUMN_MIN_GAP_ARC,
    GUN_COLUMN_OFFSETS,
    GUN_COLUMN_RETRACT_TIME,
    GUN_COLUMN_SPACING_ARC,
    GUN_COLUMN_WAVE_GUNS,
    GUN_COLUMN_WAVE_SIZE,
    GUN_COLUMN_WAVES,
    OVERMIND_BURST_INTERVAL,
    OVERMIND_POD_MIN_ROUND,
    OVERMIND_POD_SALVOS,
    OVERMIND_POD_SHOT_INTERVAL,
    OVERMIND_POD_TURN_PAUSE,
    OVERMIND_WHIP_REACH,
    OVERMIND_WHIP_SHOT_INTERVAL,
    OVERMIND_WHIP_SHOTS,
    OVERMIND_WHIPS,
    PLAYER_RADIUS,
    SENTRY_CLEARANCE,
    SENTRY_FIRE_INTERVAL,
    SENTRY_HP,
    SENTRY_RANGE,
    SENTRY_SORTIE_AHEAD,
    SENTRY_SORTIE_FIRE_INTERVAL,
    SENTRY_SORTIE_OFFSETS,
    SENTRY_SORTIE_RANGE,
    SENTRY_SORTIE_SPEED,
    SHAFT_LASER_BEAM_SCALE,
    SHAFT_LASER_BEARING,
    SHAFT_LASER_EMERGE_TIME,
    SHAFT_LASER_INTERVAL,
    SHAFT_LASER_RADIUS,
    SHAFT_LASER_RESPAWN_TIME,
    SHAFT_LASER_STAGGER,
    SHAFT_LASER_VOLLEYS,
    SHAFT_SWEEP_FIRE_TIME,
    SHAFT_SWEEP_RADIUS,
    SHAFT_SWEEP_REACH,
    SHAFT_SWEEP_VOLLEYS,
    STATION_TURRET_HEIGHT,
    STRONGHOLD_BOSS_ARC_RATIO,
    STRONGHOLD_BOSS_START_TIME,
    STRONGHOLD_CORRIDOR_U_HALF,
    STRONGHOLD_DESCENT_DELAY,
    STRONGHOLD_DESCENT_PITCH,
    STRONGHOLD_DROP_TURNS,
    STRONGHOLD_ENTRY_ANGLE,
    STRONGHOLD_ENTRY_HEIGHT,
    STRONGHOLD_ENTRY_RADIUS,
    STRONGHOLD_ENTRY_TURN,
    STRONGHOLD_FLOOR_CLEARANCE,
    STRONGHOLD_JOIN_SPEED,
    STRONGHOLD_ORBIT_HEIGHT,
    STRONGHOLD_ORBIT_RADIUS,
    STRONGHOLD_POD_TURN,
    STRONGHOLD_SHAFT_RADIUS,
    STRONGHOLD_SHOT_SPEED,
    STRONGHOLD_SPIRAL_DROP,
    STRONGHOLD_WALL_HEIGHT,
    SWEEP_BEAM_RANGE,
    SWEEP_COOLDOWNS,
    SWEEP_COVER_ARC,
    SWEEP_FREE_MARGIN,
    SWEEP_MIN_SHADOW,
    SWEEP_PAUSE_LOOK_AHEAD,
    SWEEP_PAUSE_MARGIN,
    SWEEP_PAUSE_TIMES,
    TOWER_TURRET_INTERVAL,
    TOWER_TURRET_RANGE,
    WARDEN_BURST_INTERVAL,
    WHIP_CLAW_TIP,
    WHIP_CLAWS,
    WHIP_CURL,
    WHIP_FLARE,
    WHIP_PAUSE,
    WHIP_REACH,
    WHIP_SHOT_INTERVAL,
    WHIP_SHOTS,
    WINGMAN_HIDE_GAP,
    WINGMAN_HIDE_REACH,
    WINGMAN_HIDE_SLOTS,
    WINGMAN_HIDE_SPEED,
    WINGMAN_HIDE_TIME,
    WINGMAN_REJOIN_TIME,
)
from dswarm.wreck import WRECK_MAX_SPEED

if TYPE_CHECKING:
    from pyglet.math import Mat4

    from dswarm.cover import CoverPillar
    from dswarm.entities import BossPod, DomeBoss, StrongholdLayer, Wingman
    from dswarm.world import GameWorld


def sample_stronghold_frame(
    angle: float,
    y: float,
    pitch: float,
    section_name: str = "UPPER DOME",
    radius: float = STRONGHOLD_ORBIT_RADIUS,
    u_half: float = 12.5,
) -> RailFrame:
    """Compute an orthonormal frame along a horizontal circle / descending helix inside a dome."""
    ca = math.cos(angle)
    sa = math.sin(angle)
    pos = Vec3(radius * ca, y, radius * sa)
    # Decreasing angle moves clockwise looking down (at angle=0, forward = -Z, right = +X outward)
    t_horiz = Vec3(sa, 0.0, -ca)
    forward = (t_horiz * math.cos(pitch) + Vec3(0.0, 1.0, 0.0) * math.sin(pitch)).normalize()
    right = forward.cross(Vec3(0.0, 1.0, 0.0))
    right = Vec3(ca, 0.0, sa) if right.length() < 1e-4 else right.normalize()  # noqa: PLR2004
    up = right.cross(forward).normalize()
    return RailFrame(
        s=0.0,
        position=pos,
        forward=forward,
        right=right,
        up=up,
        u_half=u_half,
        v_half=7.5,
        section_name=section_name,
    )


def shaft_volley_points(volley: int) -> list[tuple[float, float, int]]:
    """Return where a volley of the wall guns hits around its middle, and how many steps from the middle each point is.

    The volleys grow denser and longer, first as a line and then as a cross, and start over.
    """
    count, gap = SHAFT_LASER_VOLLEYS[volley % len(SHAFT_LASER_VOLLEYS)]
    is_cross = volley // len(SHAFT_LASER_VOLLEYS) % 2 == 1
    points = []
    for idx in range(count):
        place = idx - (count - 1) / 2.0
        step = int(abs(place))
        points.append((place * gap, 0.0, step))
        if is_cross and place != 0.0:  # Both lines share the point in the middle
            points.append((0.0, place * gap, step))
    return points


class StrongholdStage:
    """Rules of the rooms of the enemy stronghold, its bosses, and the dives between them. A new one is made for every try."""

    def __init__(self, world: GameWorld) -> None:
        self.world = world
        self._descent_start_y: float = world.stronghold_y
        self._descent_delay = 0.0  # Seconds until the dive to the next room begins
        self._descent_start_radius: float = world.stronghold_radius
        self._sweep_timer = SWEEP_COOLDOWNS[0]
        self._shaft_laser_timer = 0.0
        self._shaft_volley_count = 0
        self._volleys_to_sweep = SHAFT_SWEEP_VOLLEYS
        self._gun_waves = 0
        self._gun_columns_built = 0
        self._room_age = 0.0  # Duration of the fight in the second room
        self._boss_wait_angle = 0.0  # Position of a waiting stronghold boss on the circular track
        self._boss_lag = 0.0  # Remaining angle between a boss that has just started moving and its usual position
        self._sentries_built = 0
        self._ambushed_tower_ids: set[int] = set()  # Towers that have had their first sentries
        self._boss_u = 0.0  # Smoothed offset of the stronghold boss, which slips past the pillars

    def steer_around_cover(self, wm: Wingman, position: Vec3, dt: float, *, surrounding: bool) -> Vec3:
        """Shift a wingman sideways past the pillars of the room, and keep it inside the walls."""
        world = self.world
        layer = world.stronghold_layers[world.stronghold_layer_idx]
        dist = math.hypot(position.x, position.z)
        if dist < 1.0:
            return position
        wanted = 0.0
        if surrounding:
            u = min(dist, layer.dome_radius - 6.0) - layer.orbit_radius
            angle = math.atan2(position.z, position.x)
            wanted = find_clear_offset(world.cover_pillars, angle, layer.orbit_radius, u, 2.2, 12.0)
            wanted += layer.orbit_radius - dist
        wm.cover_shift += (wanted - wm.cover_shift) * min(1.0, dt * 5.0)
        return position + Vec3(position.x, 0.0, position.z) * (wm.cover_shift / dist)

    def _hiding_place(self, pillar: CoverPillar, slot: tuple[float, float], height: float) -> Vec3:
        """Return a place in the shadow that a pillar casts as seen from the boss."""
        boss = self.world.active_boss
        source = boss.position if boss is not None else Vec3(0.0, 0.0, 0.0)
        away = Vec3(pillar.base.x - source.x, 0.0, pillar.base.z - source.z).normalize()
        across = Vec3(away.z, 0.0, -away.x)
        back, side = slot
        spot = pillar.base + away * (pillar.outer_radius + back) + across * side
        return Vec3(spot.x, height, spot.z)

    def _assign_hiding_places(self, seekers: list[Wingman]) -> None:
        """Send wingmen to the nearest free places behind pillars, as far as there are any within their reach."""
        world = self.world
        boss = world.active_boss
        if boss is None:
            return
        p = world.player
        by_id = {c.pillar_id: c for c in world.cover_pillars}
        taken = [
            self._hiding_place(by_id[wm.hide_pillar_id], wm.hide_slot, wm.position.y)
            for wm in world.wingmen
            if wm not in seekers and wm.hide_pillar_id in by_id
        ]
        for wm in seekers:
            wm.hide_pillar_id = 0
            best_dist = WINGMAN_HIDE_REACH
            best_spot: Vec3 | None = None
            for pillar in world.cover_pillars:
                if pillar.rise < 1.0 or pillar.retracting:
                    continue
                if (pillar.base - wm.position).length() > WINGMAN_HIDE_REACH + STRONGHOLD_WALL_HEIGHT:
                    continue
                for slot in WINGMAN_HIDE_SLOTS:
                    spot = self._hiding_place(pillar, slot, wm.position.y)
                    dist = (spot - wm.position).length()
                    # The player needs the shadow too, and still glides a little while braking
                    row_gap = (spot - p.world_pos).dot(p.forward) - p.speed / 6.0
                    if (
                        dist >= best_dist
                        or abs(row_gap) < WINGMAN_HIDE_GAP
                        or any((spot - other).length() < WINGMAN_HIDE_GAP for other in taken)
                        or point_hits_cover(spot, 1.5, world.cover_pillars) is not None
                        or cover_between(wm.position, spot, world.cover_pillars) is not None
                        or cover_between(boss.position, spot, world.cover_pillars) is None
                    ):
                        continue
                    best_dist, best_spot = dist, spot
                    wm.hide_pillar_id, wm.hide_slot = pillar.pillar_id, slot
            if best_spot is not None:
                taken.append(best_spot)

    def update_wingman_hiding(self, dt: float, previous: list[Vec3]) -> None:
        """Move the wingmen behind pillars while the boss sweeps the room, and back into formation afterwards.

        Expects their formation positions of this step.
        """
        world = self.world
        if world.stage != "stronghold":
            return
        sweep = world.room_sweep
        if sweep is not None and not sweep.wingmen_sent:
            sweep.wingmen_sent = True
            self._assign_hiding_places(world.wingmen)
        elif sweep is not None:
            # Look for another shield as soon as the current one starts to sink
            sinking = {c.pillar_id for c in world.cover_pillars if c.retracting}
            seekers = [wm for wm in world.wingmen if wm.hide_pillar_id in sinking]
            if seekers:
                self._assign_hiding_places(seekers)
        for wm, old_position in zip(world.wingmen, previous, strict=True):
            pillar = None
            if sweep is not None and wm.hide_pillar_id:
                pillar = next((c for c in world.cover_pillars if c.pillar_id == wm.hide_pillar_id), None)
            formation = wm.position
            if pillar is not None:
                wm.is_hiding = True
                wm.hide_offset = self._hiding_place(pillar, wm.hide_slot, formation.y) - formation
                wm.hide_weight = min(1.0, wm.hide_weight + dt / WINGMAN_HIDE_TIME)
            else:
                wm.hide_weight = max(0.0, wm.hide_weight - dt / WINGMAN_REJOIN_TIME)
            if not wm.is_hiding:
                continue
            t = wm.hide_weight * wm.hide_weight * (3.0 - 2.0 * wm.hide_weight)
            goal = self._pass_beside_cover(formation + wm.hide_offset * t, old_position, pillar)
            step = goal - old_position
            longest = (world.player.speed + WINGMAN_HIDE_SPEED) * dt
            if step.length() > longest:
                step = step.normalize() * longest
            wm.position = old_position + step
            if wm.hide_weight <= 0.0 and (wm.position - formation).length() < 0.3:  # noqa: PLR2004
                wm.is_hiding = False

    def _pass_beside_cover(self, position: Vec3, old_position: Vec3, shelter: CoverPillar | None) -> Vec3:
        """Lead a craft around the pillars other than its shelter, on the side where it already is."""
        world = self.world
        orbit_r = world.stronghold_layers[world.stronghold_layer_idx].orbit_radius
        dist = math.hypot(position.x, position.z)
        if dist < 1.0:
            return position
        angle = math.atan2(position.z, position.x)
        u = dist - orbit_r
        old_u = math.hypot(old_position.x, old_position.z) - orbit_r
        for pillar in world.cover_pillars:
            if pillar is shelter:
                continue
            reach = pillar.outer_radius + 1.8
            # Full distance beside the pillar, easing in and out before and behind it
            beyond = (abs(arc_ahead(angle, pillar, dist)) - reach) / (reach * 1.2)
            if beyond >= 1.0:
                continue
            ease = 1.0 - max(0.0, beyond)
            clearance = reach * ease * ease * (3.0 - 2.0 * ease)
            side = 1.0 if old_u >= pillar.u else -1.0
            if (u - pillar.u) * side < clearance and abs(old_u - pillar.u) < reach * 2.0:
                u = pillar.u + side * clearance
        return Vec3(position.x * (orbit_r + u) / dist, position.y, position.z * (orbit_r + u) / dist)

    def begin_stronghold_entry(self) -> None:
        """Start above the roof of the first room, about to dive in through its round hatch."""
        world = self.world
        layer = world.stronghold_layers[0]
        world.stronghold_phase = "descent"
        world.stronghold_angle = STRONGHOLD_ENTRY_ANGLE
        world.stronghold_radius = STRONGHOLD_ENTRY_RADIUS
        world.stronghold_y = layer.ceiling_y + STRONGHOLD_ENTRY_HEIGHT
        world.stronghold_pitch = STRONGHOLD_DESCENT_PITCH
        self._descent_start_y = world.stronghold_y
        self._descent_delay = 0.0
        self._descent_start_radius = world.stronghold_radius
        self._build_room_cover(0, STRONGHOLD_ENTRY_ANGLE - STRONGHOLD_ENTRY_TURN)
        self._place_boss(0, STRONGHOLD_ENTRY_ANGLE - STRONGHOLD_ENTRY_TURN)
        world.enemies = []
        self._post_ambushes()

    def _build_room_cover(self, layer_idx: int, arrival_angle: float) -> None:
        """Set up the obstacles and guns of a room, which are there before the squadron arrives."""
        world = self.world
        layer = world.stronghold_layers[layer_idx]
        world.cover_pillars = []
        world.turrets = []
        if layer.shape == "shaft":
            world.turrets = build_shaft_lasers(layer)
            self._shaft_laser_timer = SHAFT_LASER_INTERVAL
            self._shaft_volley_count = 0
            self._volleys_to_sweep = SHAFT_SWEEP_VOLLEYS
            world.shaft_sweep = None
        else:
            build = build_cover_towers if layer.shape == "square" else build_first_columns
            world.cover_pillars = build(
                floor_y=layer.floor_y,
                ceiling_height=layer.room_height,
                orbit_radius=layer.orbit_radius,
                start_angle=arrival_angle,
            )
            if layer.shape == "square":
                world.turrets = build_tower_turrets(world.cover_pillars, layer)
        world.cover_layer_idx = layer_idx
        self._gun_waves = 0
        self._gun_columns_built = 0
        self._room_age = 0.0

    def gun_column_by_id(self, pillar_id: int) -> CoverPillar | None:
        if pillar_id == 0:
            return None
        return next((p for p in self.world.cover_pillars if p.pillar_id == pillar_id), None)

    def _update_shaft_guns(self, dt: float) -> None:
        """Drop destroyed laser guns down the shaft and replace them without end."""
        world = self.world
        for wreck in world.falling_guns:
            wreck.velocity = wreck.velocity + Vec3(0.0, -FALLING_GUN_GRAVITY * dt, 0.0)
            wreck.position = wreck.position + wreck.velocity * dt
            wreck.spin += wreck.spin_rate * dt
        bottom = world.stronghold_layers[-1].floor_y
        world.falling_guns = [w for w in world.falling_guns if w.position.y > bottom]
        if world.cover_layer_idx != 2:  # noqa: PLR2004
            return
        for gun in world.turrets:
            if gun.alive:
                gun.emerge = min(1.0, gun.emerge + dt / SHAFT_LASER_EMERGE_TIME)
            elif gun.respawn_timer <= 0.0:
                gun.respawn_timer = SHAFT_LASER_RESPAWN_TIME
                world.falling_guns.append(
                    FallingGun(
                        position=gun.position,
                        normal=gun.normal,
                        velocity=gun.normal * 3.0 + Vec3(0.0, 1.5, 0.0),
                        spin_rate=2.2 + (gun.turret_id % 4) * 0.7,
                    )
                )
                world.tower_strikes = [s for s in world.tower_strikes if s.source_turret_id != gun.turret_id]
            else:
                gun.respawn_timer -= dt
                if gun.respawn_timer <= 0.0:
                    gun.alive = True
                    gun.hp = gun.max_hp
                    gun.emerge = 0.0
            gun.position = gun.pillar_base - gun.normal * (3.2 * (1.0 - gun.emerge))

    def _fire_shaft_lasers(self, dt: float, frame: RailFrame) -> None:
        """Let the row of guns ahead fire a volley of thin lasers, in a line or a cross around the player."""
        world = self.world
        self._shaft_laser_timer -= dt
        if self._shaft_laser_timer > 0.0:
            return
        if self._volleys_to_sweep == 0:
            if not world.tower_strikes:
                self._begin_shaft_sweep()
            return
        low, high = SHAFT_LASER_BEARING
        ready = [
            gun
            for gun in world.turrets
            if gun.alive
            and gun.emerge >= 1.0
            and low <= (world.stronghold_angle - gun.base_angle) % math.tau <= high
            and abs(gun.position.y - world.player.world_pos.y) < 32.0  # noqa: PLR2004
        ]
        if not ready:
            return
        self._shaft_laser_timer = SHAFT_LASER_INTERVAL
        points = shaft_volley_points(self._shaft_volley_count)
        self._shaft_volley_count += 1
        self._volleys_to_sweep -= 1
        guns = world.rng.sample(ready, len(ready))
        turn = world.rng.uniform(0.0, math.pi)
        right, up = math.cos(turn), math.sin(turn)
        for idx, (x, y, step) in enumerate(points):
            gun = guns[idx % len(guns)]  # A few guns fire several lasers of a large volley
            u = world.player.u + x * right - y * up
            v = world.player.v + x * up + y * right
            world.tower_strikes.append(
                TowerLaserStrike(
                    strike_id=world.next_strike_id,
                    origin=gun.position + gun.normal * 2.2,
                    target_pos=frame.to_world(u, v),
                    s=0.0,
                    u=u,
                    v=v,
                    radius=SHAFT_LASER_RADIUS,
                    age=-SHAFT_LASER_STAGGER * step,
                    source_turret_id=gun.turret_id,
                    beam_scale=SHAFT_LASER_BEAM_SCALE,
                )
            )
            world.next_strike_id += 1

    def _begin_shaft_sweep(self) -> None:
        """Get the guns ready to sweep the shaft level by level."""
        world = self.world
        self._volleys_to_sweep = SHAFT_SWEEP_VOLLEYS
        self._shaft_laser_timer = SHAFT_LASER_INTERVAL
        levels: dict[float, list[StationTurret]] = {}
        for gun in world.turrets:
            levels.setdefault(gun.pillar_base.y, []).append(gun)
        world.shaft_sweep = ShaftSweep([tuple(levels[y]) for y in sorted(levels, reverse=True)])

    def _update_shaft_sweep(self, dt: float) -> None:
        """Turn the beams of the level that fires, and hurt a player whom one of them passes."""
        world = self.world
        sweep = world.shaft_sweep
        if sweep is None:
            return
        yaws = [sweep.yaw(level) for level in range(len(sweep.levels))]
        sweep.age += dt
        p = world.player
        for level, guns in enumerate(sweep.levels):
            # Also in the step in which the beams go out, which have turned until then
            if sweep.hit_player or sweep.yaw(level) == yaws[level]:
                continue
            if abs(p.world_pos.y - guns[0].pillar_base.y) > SHAFT_SWEEP_RADIUS + PLAYER_RADIUS:
                continue
            low, high = sorted((yaws[level], sweep.yaw(level)))
            for gun in guns:
                rel = p.world_pos - gun.position
                distance = math.hypot(rel.x, rel.z)
                if not gun.alive or gun.emerge < 1.0 or distance > SHAFT_SWEEP_REACH:
                    continue
                across = gun.normal.x * rel.z - gun.normal.z * rel.x
                bearing = math.atan2(across, gun.normal.x * rel.x + gun.normal.z * rel.z)
                margin = math.atan2(SHAFT_SWEEP_RADIUS + PLAYER_RADIUS, distance)
                if low - margin <= bearing <= high + margin:
                    sweep.hit_player = True
                    world.damage_player("wall sweep")
                    break
        if sweep.is_done:
            world.shaft_sweep = None

    @property
    def is_sweep_coming(self) -> bool:
        """Return True while the guns sweep the shaft, until they are below the reach of the player."""
        sweep = self.world.shaft_sweep
        if sweep is None:
            return False
        lowest = (
            self.world.stronghold_y - 7.5 - SHAFT_SWEEP_RADIUS
        )  # The player gets no lower than 7.5 m below the track
        return any(
            guns[0].pillar_base.y >= lowest and sweep.time_to_fire(level) > -SHAFT_SWEEP_FIRE_TIME
            for level, guns in enumerate(sweep.levels)
        )

    def shaft_sweep_beams(self) -> list[ShaftBeam]:
        """Return the lasers of the guns that take part in a sweep at the moment. A destroyed gun leaves a gap."""
        sweep = self.world.shaft_sweep
        beams: list[ShaftBeam] = []
        if sweep is None:
            return beams
        for level, guns in enumerate(sweep.levels):
            charge = sweep.charge_progress(level)
            is_firing = sweep.is_firing(level)
            if charge <= 0.0 or (charge >= 1.0 and not is_firing):
                continue
            c, s = math.cos(sweep.yaw(level)), math.sin(sweep.yaw(level))
            for gun in guns:
                if gun.alive and gun.emerge >= 1.0:
                    n = gun.normal
                    aim = Vec3(n.x * c - n.z * s, 0.0, n.x * s + n.z * c)
                    beams.append(
                        ShaftBeam(
                            gun.turret_id,
                            gun.position + n * 2.2,
                            gun.position + aim * SHAFT_SWEEP_REACH,
                            None if is_firing else charge,
                        )
                    )
        return beams

    def _update_gun_columns(self, dt: float, boss: DomeBoss) -> None:
        """Bring up columns with guns as the fight in the second room goes on, and lower those without guns left."""
        world = self.world
        if boss.layer_index != 1:
            return
        self._room_age += dt
        if world.room_sweep is None and self._gun_waves < len(GUN_COLUMN_WAVES):
            hp_share, age = GUN_COLUMN_WAVES[self._gun_waves]
            if boss.hp <= boss.max_hp * hp_share or self._room_age >= age:
                self._gun_waves += 1
                self._raise_gun_columns(GUN_COLUMN_WAVE_GUNS[self._gun_waves - 1])
        if world.room_sweep is None:
            for column in world.cover_pillars:
                ahead = arc_ahead(world.stronghold_angle, column, world.stronghold_radius)
                if column.is_waiting and 0.0 < ahead <= GUN_COLUMN_LATE_ARC:
                    column.is_waiting = False
        # Even while the boss sweeps the room: destroying the guns costs the squadron this shield
        armed = {t.host_pillar_id for t in world.turrets if t.alive}
        for column in world.cover_pillars:
            if column.kind == "gun_column" and column.pillar_id not in armed:
                column.retracting = True
        world.cover_pillars = [p for p in world.cover_pillars if not (p.retracting and p.rise <= 0.0)]
        for turret in world.turrets:
            host = self.gun_column_by_id(turret.host_pillar_id)
            if host is not None:
                turret.position = Vec3(
                    turret.position.x, sum(host.notch_heights[turret.notch_index]) * 0.5, turret.position.z
                )
        # A destroyed gun still counts for the bonus until the others on its column are gone too
        world.turrets = [t for t in world.turrets if t.alive or t.host_pillar_id in armed]

    def _raise_gun_columns(self, gun_count: int) -> None:
        world = self.world
        layer = world.stronghold_layers[1]
        arc = GUN_COLUMN_FIRST_ARC
        for spot in range(GUN_COLUMN_WAVE_SIZE):
            while any(
                abs(arc_ahead(world.stronghold_angle - arc / layer.orbit_radius, p, layer.orbit_radius))
                < GUN_COLUMN_MIN_GAP_ARC
                for p in world.cover_pillars
            ):
                arc += 2.0
            self._gun_columns_built += 1
            column = build_gun_column(
                100 + self._gun_columns_built,
                floor_y=layer.floor_y,
                ceiling_height=layer.room_height,
                orbit_radius=layer.orbit_radius,
                angle=world.stronghold_angle - arc / layer.orbit_radius,
                u=GUN_COLUMN_OFFSETS[(self._gun_columns_built - 1) % len(GUN_COLUMN_OFFSETS)],
            )
            column.is_waiting = spot in GUN_COLUMN_LATE_SPOTS
            world.cover_pillars.append(column)
            across = Vec3(column.facing.z, 0.0, -column.facing.x)
            for idx, (notch, side) in enumerate(GUN_COLUMN_GUN_SPOTS[:gun_count]):
                mount = column.base + across * (side * GUN_COLUMN_GUN_SIDE) + column.facing * STATION_TURRET_HEIGHT
                world.turrets.append(
                    StationTurret(
                        turret_id=column.pillar_id * len(GUN_COLUMN_GUN_SPOTS) + idx,
                        cylinder_id=0,
                        s=0.0,
                        base_angle=0.0,
                        position=Vec3(mount.x, sum(column.notch_heights[notch]) * 0.5, mount.z),
                        normal=column.facing,
                        radius=1.4,
                        hp=GUN_COLUMN_GUN_HP,
                        max_hp=GUN_COLUMN_GUN_HP,
                        fire_timer=0.8 + idx * 3.0 / gun_count,
                        host_pillar_id=column.pillar_id,
                        notch_index=notch,
                    )
                )
            arc += GUN_COLUMN_SPACING_ARC

    def _boss_height(self, layer_idx: int) -> float:
        """Return how far a stronghold boss currently bobs above the flight level."""
        return 1.6 + math.cos(self.world.elapsed * (0.75 + layer_idx * 0.15)) * 1.6

    def _place_boss(self, layer_idx: int, arrival_angle: float) -> None:
        """Let the boss of a room wait where the fight starts, ahead of the arrival point of the squadron."""
        world = self.world
        layer = world.stronghold_layers[layer_idx]
        boss_angle = arrival_angle - layer.boss_arc / layer.orbit_radius
        b_frame = sample_stronghold_frame(boss_angle, layer.orbit_y, 0.0, layer.name, radius=layer.orbit_radius)
        base_u = (layer.boss_arc * layer.boss_arc) / (2.0 * layer.orbit_radius) * 0.40
        anchor = b_frame.to_world(base_u, self._boss_height(layer_idx))
        world.active_boss = build_dome_boss(layer, anchor, b_frame.right, b_frame.up)
        world.active_boss.waiting = True
        self._boss_u = base_u
        self._boss_wait_angle = boss_angle

    def _spawn_layer_boss(self, layer_idx: int) -> None:
        """Start the fight against the waiting boss of a room."""
        world = self.world
        layer = world.stronghold_layers[layer_idx]
        boss = world.active_boss
        if boss is None or not boss.waiting or boss.layer_index != layer_idx:
            self._place_boss(layer_idx, world.stronghold_angle)
            boss = world.active_boss
        if boss is not None:
            boss.waiting = False
        # The arrival point differs a little from the expected one; the boss makes up for it smoothly
        usual_angle = world.stronghold_angle - layer.boss_arc / layer.orbit_radius
        self._boss_lag = math.remainder(self._boss_wait_angle - usual_angle, math.tau)
        world.room_sweep = None
        world.sweep_pause = None
        self._sweep_timer = SWEEP_COOLDOWNS[layer_idx]
        if world.cover_layer_idx != layer_idx:
            self._build_room_cover(layer_idx, world.stronghold_angle)
        world.enemies += self._build_sentries(layer)

    def _build_sentries(self, layer: StrongholdLayer) -> list[Enemy]:
        """Post provisional sentry drones behind the first pillars of the second room, spread around it."""
        hosts = [p for p in self.world.cover_pillars if abs(p.u) < STRONGHOLD_CORRIDOR_U_HALF]
        sentries: list[Enemy] = []
        for idx in range(layer.sentry_count):
            host = hosts[idx * len(hosts) // layer.sentry_count]
            angle = host.angle - (host.outer_radius + 1.8) / layer.orbit_radius  # On the far side of the pillar
            frame = sample_stronghold_frame(angle, layer.orbit_y, 0.0, radius=layer.orbit_radius)
            sentries.append(
                Enemy(
                    enemy_id=1000 + layer.layer_index * 100 + idx,
                    kind="sentry",
                    trigger_s=0.0,
                    base_s=0.0,
                    s=0.0,
                    u=host.u,
                    v=0.0,
                    spawn_u=host.u,
                    spawn_v=0.0,
                    target_u=host.u,
                    target_v=0.0,
                    close_speed=0.0,
                    position=frame.to_world(host.u, 0.0),
                    radius=1.3,
                    hp=SENTRY_HP,
                    max_hp=SENTRY_HP,
                    fire_timer=0.8 + (idx % 3) * 0.4,
                    phase=idx * 1.3,
                    host_pillar_id=host.pillar_id,
                )
            )
        return sentries

    def _post_ambushes(self) -> None:
        """Hide three sentries on the floor behind each tower to which the first boss is going to pin the player."""
        world = self.world
        layer = world.stronghold_layers[0]
        orbit_r = layer.orbit_radius
        for tower in world.cover_pillars:
            if tower.pillar_id not in AMBUSH_TOWER_IDS or any(
                e.alive and e.host_pillar_id == tower.pillar_id for e in world.enemies
            ):
                continue
            world.enemies = [e for e in world.enemies if e.host_pillar_id != tower.pillar_id]
            # Those that take the place of others would earn the bonus without end
            group = 0 if tower.pillar_id in self._ambushed_tower_ids else tower.pillar_id
            self._ambushed_tower_ids.add(tower.pillar_id)
            view = tower.angle + AMBUSH_VIEW_ARC / orbit_r
            seen_from = Vec3(math.cos(view) * orbit_r, layer.floor_y, math.sin(view) * orbit_r)
            away = (tower.base - seen_from).normalize()
            right = away.cross(Vec3(0.0, 1.0, 0.0))
            for slot, (behind, aside) in enumerate(AMBUSH_SPOTS):
                spot = tower.base + away * behind + right * aside
                u, v = math.hypot(spot.x, spot.z) - orbit_r, layer.floor_y - layer.orbit_y
                self._sentries_built += 1
                world.enemies.append(
                    Enemy(
                        enemy_id=2000 + self._sentries_built,
                        kind="sentry",
                        trigger_s=0.0,
                        base_s=0.0,
                        s=0.0,
                        u=u,
                        v=v,
                        spawn_u=u,
                        spawn_v=v,
                        target_u=0.0,
                        target_v=0.0,
                        close_speed=0.0,
                        position=spot,
                        facing=away * -1.0,  # Toward the approaching squadron
                        radius=1.3,
                        hp=SENTRY_HP,
                        max_hp=SENTRY_HP,
                        phase=slot * 1.3,
                        host_pillar_id=tower.pillar_id,
                        host_group=group,
                        sentry_state="parked",
                        ambush_slot=slot,
                    )
                )

    def _refill_ambushes(self) -> None:
        """Bring up new sentries where all have left, as long as the squadron is on the other side of the room."""
        world = self.world
        if world.stronghold_phase != "orbit" or world.stronghold_layer_idx != 0:
            return
        orbit_r = world.stronghold_layers[0].orbit_radius
        if any(
            tower.pillar_id in AMBUSH_TOWER_IDS
            and abs(arc_ahead(world.stronghold_angle, tower, orbit_r)) > AMBUSH_REFILL_ARC
            and not any(e.alive and e.host_pillar_id == tower.pillar_id for e in world.enemies)
            for tower in world.cover_pillars
        ):
            self._post_ambushes()

    def _launch_ambush(self, tower_id: int) -> None:
        """Let the sentries at a tower take off all at once."""
        world = self.world
        p = world.player
        orbit_r = world.stronghold_layers[0].orbit_radius
        for sentry in world.enemies:
            if sentry.sentry_state != "parked" or sentry.host_pillar_id != tower_id:
                continue
            angle = math.atan2(sentry.position.z, sentry.position.x)
            sentry.base_s = sentry.s = math.remainder(world.stronghold_angle - angle, math.tau) * orbit_r
            sentry.target_u, sentry.target_v = p.u, p.v
            sentry.age = 0.0
            sentry.active = True
            sentry.sentry_state = "swinging"
            sentry.fire_timer = AMBUSH_SWING_TIME + AMBUSH_FIRE_DELAY + AMBUSH_FIRE_STAGGER * sentry.ambush_slot

    def _update_ambusher(self, sentry: Enemy, dt: float) -> None:
        """Take off, swing around the player to the back, fire from there, and overtake in the end."""
        world = self.world
        p = world.player
        layer = world.stronghold_layers[world.stronghold_layer_idx]
        sentry.age += dt
        sentry.fire_timer -= dt
        station_s, station_u, station_v = AMBUSH_STATIONS[sentry.ambush_slot]
        if sentry.s < 0.0 or sentry.sentry_state == "swinging":
            follow = min(1.0, dt * AMBUSH_FOLLOW_RATE)
            sentry.target_u += (p.u - sentry.target_u) * follow
            sentry.target_v += (p.v - sentry.target_v) * follow
        u, v = sentry.target_u + station_u, sentry.target_v + station_v
        host = None
        if sentry.sentry_state == "swinging":
            t = min(1.0, sentry.age / AMBUSH_SWING_TIME)
            t = t * t * (3.0 - 2.0 * t)
            host = next((c for c in world.cover_pillars if c.pillar_id == sentry.host_pillar_id), None)
            leave_u = (host.u if host is not None else sentry.spawn_u) + math.copysign(AMBUSH_LEAVE_ASIDE, station_u)
            if station_u == 0.0:  # Low past the tower, and up from below
                pass_u, pass_v = leave_u, v - 4.0
            else:
                # Beside the player, but not back through the tower
                outer = max if station_u > 0.0 else min
                pass_u, pass_v = outer(sentry.target_u + math.copysign(AMBUSH_SWING_ASIDE, station_u), leave_u), v
            # Bezier curve: up and out from behind the tower at first, and past the player before turning in
            w0, w1, w2, w3 = (1.0 - t) ** 3, 3.0 * t * (1.0 - t) ** 2, 3.0 * t * t * (1.0 - t), t**3
            sentry.s = w0 * sentry.base_s + w1 * sentry.base_s + w2 * 2.0 + w3 * station_s
            u = w0 * sentry.spawn_u + w1 * leave_u + w2 * pass_u + w3 * u
            v = w0 * sentry.spawn_v + w1 * (sentry.spawn_v + 8.0) + w2 * pass_v + w3 * v
            if t >= 1.0:
                sentry.sentry_state = "tailing"
                sentry.age = 0.0
        elif sentry.sentry_state == "tailing":
            sentry.s = station_s + 0.8 * math.sin(sentry.age * 1.7)
            v += 0.5 * math.sin(sentry.age * 2.3)
            self._fire_from_behind(sentry)
            if sentry.age >= AMBUSH_TAIL_TIME:
                sentry.sentry_state = "escaping"
                sentry.age = 0.0
        else:
            speed = AMBUSH_ESCAPE_SPEED * min(1.0, sentry.age / 0.8)
            sentry.close_speed = -(p.speed + speed)  # For the missiles that chase it
            sentry.s += speed * dt
            if sentry.s > AMBUSH_ESCAPE_ARC:
                sentry.alive = False
                return
            # Those that come from below rise once they are past the player
            v += (sentry.target_v * 0.5 + 1.5 - v) * max(0.0, min(1.0, (sentry.s - 6.0) / 14.0))
        angle = world.stronghold_angle - sentry.s / layer.orbit_radius
        airborne = min(1.0, (v - sentry.spawn_v) / AMBUSH_MIN_HEIGHT) if sentry.sentry_state == "swinging" else 1.0
        sentry.v = max(v, sentry.spawn_v + AMBUSH_MIN_HEIGHT * airborne)
        frame = sample_stronghold_frame(angle, layer.orbit_y, 0.0, radius=layer.orbit_radius)
        before = sentry.position
        beside = self._pass_beside_cover(frame.to_world(u, sentry.v), before, host)
        u = math.hypot(beside.x, beside.z) - layer.orbit_radius
        if sentry.sentry_state != "swinging":
            u = max(sentry.u - AMBUSH_DODGE_SPEED * dt, min(sentry.u + AMBUSH_DODGE_SPEED * dt, u))
        sentry.u = u
        sentry.position = frame.to_world(u, sentry.v)
        heading = p.world_pos - sentry.position if sentry.sentry_state == "tailing" else sentry.position - before
        if heading.length() > 1e-3:  # noqa: PLR2004
            turned = sentry.facing + (heading.normalize() - sentry.facing) * min(1.0, dt * 7.0)
            if turned.length() > 1e-3:  # noqa: PLR2004
                sentry.facing = turned.normalize()

    def _fire_from_behind(self, sentry: Enemy) -> None:
        """Shoot at the place that the player reaches without steering."""
        world = self.world
        p = world.player
        if sentry.fire_timer > 0.0 or cover_between(sentry.position, p.world_pos, world.cover_pillars) is not None:
            return
        sentry.fire_timer = AMBUSH_FIRE_INTERVAL
        time = (p.world_pos - sentry.position).length() / AMBUSH_SHOT_SPEED
        radius = world.stronghold_radius
        meeting = sample_stronghold_frame(
            world.stronghold_angle - p.speed * time / radius, world.stronghold_y, 0.0, radius=radius
        )
        world.projectiles.append(
            Projectile(
                position=sentry.position,
                velocity=(meeting.to_world(p.u, p.v) - sentry.position) * (1.0 / time),
                friendly=False,
                ttl=3.0,
                radius=0.45,
                source="sentry shot",
            )
        )

    def update_sentry(self, sentry: Enemy, dt: float) -> None:
        """Slip in and out from behind the host pillar while the player approaches, firing when in the open."""
        world = self.world
        if sentry.sentry_state == "parked":
            return
        if sentry.sentry_state in ("swinging", "tailing", "escaping"):
            self._update_ambusher(sentry, dt)
            return
        host = next((p for p in world.cover_pillars if p.pillar_id == sentry.host_pillar_id), None)
        if host is None:
            sentry.alive = False
            return
        orbit_r = world.stronghold_layers[world.stronghold_layer_idx].orbit_radius
        ahead = arc_ahead(world.stronghold_angle, host, orbit_r)
        is_out = world.room_sweep is not None or sentry.sentry_state != "peeking"
        reach = SENTRY_SORTIE_RANGE if is_out else SENTRY_RANGE[1] + 12.0
        sentry.active = host.rise >= 1.0 and -ENEMY_DESPAWN_BEHIND < ahead < reach
        if not sentry.active:
            sentry.sentry_state = "peeking"
            return
        sentry.age += dt
        if world.room_sweep is not None and ahead > 0.0:
            self._update_sortie(sentry, dt)
            return
        if sentry.sentry_state == "sortie":
            sentry.sentry_state = "returning"
            sentry.fire_timer = SENTRY_FIRE_INTERVAL
        # Peek out on the side of the flight path, 2 m past the pillar as seen from the player
        side = -1.0 if host.u > 0.0 else 1.0
        peek = 0.5 + 0.5 * math.sin(sentry.age * 1.5 + sentry.phase)
        sentry.u = host.u + side * (host.outer_radius + 2.0) * peek
        sentry.v = 1.0 + 1.2 * math.sin(sentry.age * 0.9 + sentry.phase)
        angle = host.angle - (host.outer_radius + 1.8) / orbit_r
        frame = sample_stronghold_frame(angle, world.stronghold_y, 0.0, radius=orbit_r)
        place = frame.to_world(sentry.u, sentry.v)
        if sentry.sentry_state == "returning":
            self._fly_beside_cover(sentry, place, dt)
            if (place - sentry.position).length() < 0.5:  # noqa: PLR2004
                sentry.sentry_state = "peeking"
        else:
            sentry.position = place
        to_player = world.player.world_pos - sentry.position
        dist = to_player.length()
        if dist > 1e-3:  # noqa: PLR2004
            sentry.facing = to_player * (1.0 / dist)
        if not (SENTRY_RANGE[0] < ahead < SENTRY_RANGE[1]):
            return
        sentry.fire_timer -= dt
        if sentry.fire_timer <= 0.0 and (
            cover_between(sentry.position, world.player.world_pos, world.cover_pillars) is None
        ):
            world.enemy_motion.spawn_enemy_shot(sentry)
            sentry.fire_timer = SENTRY_FIRE_INTERVAL

    def _fly_beside_cover(self, sentry: Enemy, goal: Vec3, dt: float) -> None:
        """Move a sentry toward a place at limited speed, first sideways and then forward past a pillar in between."""
        world = self.world
        orbit_r = world.stronghold_radius
        spot = sentry.position
        way = goal - spot
        pillars = [p for p in world.cover_pillars if p.current_height > 0.0]
        pillars.sort(key=lambda p: math.hypot(p.base.x - spot.x, p.base.z - spot.z))
        for pillar in pillars:  # The nearest one in the way comes first
            level = Vec3(pillar.base.x, spot.y, pillar.base.z)
            nearest = max(0.0, min(1.0, (level - spot).dot(way) / max(1e-6, way.dot(way))))
            if (spot + way * nearest - level).length() >= pillar.outer_radius + SENTRY_CLEARANCE:
                continue
            u = math.hypot(spot.x, spot.z) - orbit_r
            goal_u = math.hypot(goal.x, goal.z) - orbit_r
            side = 1.0 if goal_u >= pillar.u else -1.0
            beside_u = pillar.u + side * (pillar.outer_radius + SENTRY_CLEARANCE + 0.4)
            angle = math.atan2(spot.z, spot.x)
            if (beside_u - u) * side < 0.3:  # Far enough to the side to fly past it  # noqa: PLR2004
                angle = math.atan2(goal.z, goal.x)
                beside_u = max(beside_u * side, u * side) * side
            dist = orbit_r + beside_u
            way = Vec3(math.cos(angle) * dist, goal.y, math.sin(angle) * dist) - spot
            break
        longest = SENTRY_SORTIE_SPEED * dt
        spot += way if way.length() <= longest else way.normalize() * longest
        for pillar in pillars[:2]:  # Slide along the surface where two of them stand close together
            out = Vec3(spot.x - pillar.base.x, 0.0, spot.z - pillar.base.z)
            missing = pillar.outer_radius + SENTRY_CLEARANCE * 0.7 - out.length()
            if missing > 0.0 and out.length() > 1e-3:  # noqa: PLR2004
                spot += out.normalize() * missing
        sentry.position = spot

    def _update_sortie(self, sentry: Enemy, dt: float) -> None:
        """Come out to a place with a clear view of the player, who hides from the sweep, and fire from there."""
        world = self.world
        p = world.player
        if sentry.sentry_state != "sortie":
            sentry.sentry_state = "sortie"
            sentry.fire_timer = min(sentry.fire_timer, SENTRY_SORTIE_FIRE_INTERVAL)
        orbit_r = world.stronghold_radius
        frame = sample_stronghold_frame(
            world.stronghold_angle - SENTRY_SORTIE_AHEAD / orbit_r, world.stronghold_y, 0.0, radius=orbit_r
        )
        bob = 1.0 + 0.8 * math.sin(sentry.age * 1.7 + sentry.phase)
        places = [frame.to_world(p.u + offset, p.v + bob) for offset in SENTRY_SORTIE_OFFSETS]
        clear = [
            place
            for place in places
            if cover_between(place, p.world_pos, world.cover_pillars) is None
            and point_hits_cover(place, sentry.radius + 1.0, world.cover_pillars) is None
        ]
        goal = min(clear or places, key=lambda place: (place - sentry.position).length())
        self._fly_beside_cover(sentry, goal, dt)
        to_player = p.world_pos - sentry.position
        if to_player.length() > 1e-3:  # noqa: PLR2004
            sentry.facing = to_player.normalize()
        sentry.fire_timer -= dt
        if sentry.fire_timer <= 0.0 and cover_between(sentry.position, p.world_pos, world.cover_pillars) is None:
            world.enemy_motion.spawn_enemy_shot(sentry)
            sentry.fire_timer = SENTRY_SORTIE_FIRE_INTERVAL

    def _find_sweep_shelter(self) -> CoverPillar | None:
        """Return a pillar the player can hide behind if the boss starts charging its room sweep right now."""
        world = self.world
        boss = world.active_boss
        if boss is None:
            return None
        orbit_r = world.stronghold_layers[world.stronghold_layer_idx].orbit_radius
        # The squadron still glides a little while braking
        glide = world.player.speed / 6.0
        hold_angle = world.stronghold_angle - glide / orbit_r
        frame = sample_stronghold_frame(hold_angle, world.stronghold_y, 0.0, radius=orbit_r)
        boss_frame = sample_stronghold_frame(
            hold_angle - STRONGHOLD_BOSS_ARC_RATIO, world.stronghold_y, 0.0, radius=orbit_r
        )
        boss_pos = boss_frame.to_world(self._boss_u, boss.position.y - world.stronghold_y)
        steps = int((STRONGHOLD_CORRIDOR_U_HALF - PLAYER_RADIUS) / 0.5)
        spots = [frame.to_world(step * 0.5, 0.0) for step in range(-steps, steps + 1)]
        # A pillar beside the player would bar the way to the shadow
        room = PLAYER_RADIUS + SWEEP_FREE_MARGIN
        if any(point_hits_cover(spot, room, world.cover_pillars) is not None for spot in spots):
            return None
        pillars = world.cover_pillars
        if boss.layer_index == 0:
            # The first boss wants to pin the player where sentries lie in ambush
            manned = {e.host_pillar_id for e in world.enemies if e.alive and e.sentry_state == "parked"}
            pillars = [p for p in pillars if p.pillar_id in manned]
        for pillar in pillars:
            if (
                pillar.rise < 1.0
                or pillar.retracting
                or not (SWEEP_COVER_ARC[0] <= arc_ahead(world.stronghold_angle, pillar, orbit_r) <= SWEEP_COVER_ARC[1])
            ):
                continue
            hidden = sum(cover_between(boss_pos, spot, (pillar,)) is not None for spot in spots)
            if hidden * 0.5 >= SWEEP_MIN_SHADOW:
                return pillar
        return None

    @property
    def is_pillar_ahead(self) -> bool:
        """Return True when the player would soon fly into a stronghold pillar without steering."""
        world = self.world
        return any(
            -pillar.outer_radius
            < arc_ahead(world.stronghold_angle, pillar, world.stronghold_radius)
            < SWEEP_PAUSE_LOOK_AHEAD
            and abs(world.player.u - pillar.u) < pillar.outer_radius + PLAYER_RADIUS + SWEEP_PAUSE_MARGIN
            for pillar in world.cover_pillars
        )

    def _update_room_sweep(self, dt: float, boss: DomeBoss, frame: RailFrame) -> None:
        """Charge and fire the attack that only a pillar between the boss and the player can stop."""
        world = self.world
        blocker = cover_between(boss.position, world.player.world_pos, world.cover_pillars)
        world.sheltering_pillar_id = blocker.pillar_id if blocker is not None else 0
        sweep = world.room_sweep
        if world.sweep_pause is not None:
            world.sweep_pause += dt
            shortest, longest = SWEEP_PAUSE_TIMES
            if world.sweep_pause >= longest or (world.sweep_pause >= shortest and not self.is_pillar_ahead):
                world.sweep_pause = None
            return
        if sweep is None:
            self._sweep_timer -= dt
            shelter = self._find_sweep_shelter() if self._sweep_timer <= 0.0 else None
            if shelter is not None:
                world.room_sweep = RoomSweep(ambush_tower_id=shelter.pillar_id if boss.layer_index == 0 else 0)
                world.events.append(WorldEvent("alarm"))
            return
        sweep.age += dt
        if sweep.is_done:
            world.room_sweep = None
            world.sweep_pause = 0.0
            self._sweep_timer = SWEEP_COOLDOWNS[boss.layer_index]
            return
        if not sweep.is_firing:
            return
        if sweep.ambush_tower_id:
            self._launch_ambush(sweep.ambush_tower_id)
            sweep.ambush_tower_id = 0
        # Beams fan out over the whole flight corridor and stop at the pillars
        sweep.beams = []
        swing = math.sin(sweep.age * 21.0) * 1.1
        for row_v in (-4.0, 0.0, 4.0):
            for col in range(-4, 5):
                aim = frame.to_world(col * 2.6 + swing, row_v) - boss.position
                direction = aim.normalize()
                hit = raycast_cover(boss.position, direction, world.cover_pillars, SWEEP_BEAM_RANGE)
                reach = hit[0] if hit is not None else SWEEP_BEAM_RANGE
                sweep.beams.append((boss.position, boss.position + direction * reach))
        if blocker is None and not sweep.hit_player:
            sweep.hit_player = True
            world.damage_player("room sweep")

    def spawn_descent_gauntlet(self, next_layer_idx: int) -> None:
        """Spawn a short normal-stage descent gauntlet inside the R=14 central shaft between drums."""
        world = self.world
        # Nobody has seen the columns that are still waiting below the floor
        waiting = {p.pillar_id for p in world.cover_pillars if p.is_waiting}
        world.cover_pillars = [p for p in world.cover_pillars if not p.is_waiting]
        world.turrets = [t for t in world.turrets if t.host_pillar_id not in waiting]
        # Only the pillars in the way of the dive vanish, and all guns blow up with the boss
        world.old_pillars, blocking = split_for_dive(world.cover_pillars, self._dive_course(next_layer_idx))
        world.bursts.extend(BurstEffect(position=gun.position) for gun in world.turrets if gun.alive)
        world.bursts.extend(BurstEffect(position=enemy.position) for enemy in world.enemies if enemy.is_visible)
        for pillar in blocking:
            if abs(arc_ahead(world.stronghold_angle, pillar, world.stronghold_radius)) < 60.0:  # noqa: PLR2004
                world.bursts.append(
                    BurstEffect(
                        position=pillar.base + Vec3(0.0, STRONGHOLD_ORBIT_HEIGHT, 0.0),
                        duration=0.6,
                        color=(0.85, 0.62, 0.45, 1.0),
                    )
                )
        world.cover_pillars = []
        world.turrets = []
        # The squadron flies on for a moment to see the boss fall apart, and dives after that
        self._descent_delay = STRONGHOLD_DESCENT_DELAY
        start_angle = world.stronghold_angle - world.player.speed * STRONGHOLD_DESCENT_DELAY / world.stronghold_radius
        arrival_angle = start_angle - STRONGHOLD_DROP_TURNS[next_layer_idx - 1]
        self._build_room_cover(next_layer_idx, arrival_angle)
        self._place_boss(next_layer_idx, arrival_angle)
        world.room_sweep = None
        world.sweep_pause = None
        world.sheltering_pillar_id = 0
        world.obstacles = []
        world.enemies = []
        world.tower_strikes.clear()
        self._descent_start_y = world.stronghold_y
        self._descent_start_radius = world.stronghold_radius
        start_y = world.stronghold_y
        end_y = world.stronghold_layers[next_layer_idx].orbit_y
        start_r = self._descent_start_radius
        end_r = world.stronghold_layers[next_layer_idx].orbit_radius
        dy_total = start_y - end_y
        pitch = STRONGHOLD_DESCENT_PITCH
        total_arc = dy_total / max(0.1, abs(math.sin(pitch)))
        horiz_arc = total_arc * math.cos(pitch)

        def shaft_r_at(frac: float) -> float:
            # Matches the smooth inward-then-outward spiral from upper orbit_radius through R=14 opening to lower layer
            return self._descent_radius(start_r, end_r, frac, dy_total)

        # Cavern rocks placed along the tighter central descent shaft
        rock_layouts = (
            (0.30, -3.4, -1.2, 2.0),
            (0.44, 3.6, 1.5, 2.1),
            (0.58, -1.6, -2.5, 1.9),
            (0.72, 3.2, 0.8, 2.1),
        )
        stake_rng = random.Random(next_layer_idx)  # noqa: S311
        for idx, (frac, u_off, v_off, radius) in enumerate(rock_layouts):
            r_cur = shaft_r_at(frac)
            ang = start_angle - (horiz_arc * frac) / max(18.0, r_cur)
            y_pos = start_y - dy_total * frac
            f_obs = sample_stronghold_frame(ang, y_pos, pitch, radius=r_cur)
            pos = f_obs.to_world(u_off, v_off)
            scale = Vec3(radius * 1.15, radius * 0.95, radius * 1.05)
            world.obstacles.append(
                Obstacle(
                    s=frac * total_arc,
                    u=u_off,
                    v=v_off,
                    position=pos,
                    radius=radius,
                    half_extents=scale,
                    scale=scale,
                    kind="rock",
                    color=(0.45, 0.30, 0.34, 1.0),
                    yaw=idx * 0.8,
                    stake_face=choose_stake_face(stake_rng),
                )
            )

        # Spawn a 4-ship enemy escort formation midway down the central descent shaft
        pattern = "echelon_right" if next_layer_idx == 1 else "diamond"
        mid_frac = 0.50
        mid_r = shaft_r_at(mid_frac)
        mid_ang = start_angle - (horiz_arc * mid_frac) / max(18.0, mid_r)
        mid_y = start_y - dy_total * mid_frac
        f_mid = sample_stronghold_frame(mid_ang, mid_y, pitch, radius=mid_r)
        for idx, (ds, du, dv) in enumerate(ENEMY_FORMATIONS[pattern], start=1):
            ang_m = mid_ang - (ds * math.cos(pitch)) / max(18.0, mid_r)
            y_m = mid_y + ds * math.sin(pitch)
            f_m = sample_stronghold_frame(ang_m, y_m, pitch, radius=mid_r)
            pos_m = f_m.to_world(du, dv)
            world.enemies.append(
                Enemy(
                    enemy_id=100 * next_layer_idx + idx,
                    kind="flank",
                    trigger_s=0.0,
                    base_s=0.0,
                    s=0.0,
                    u=du,
                    v=dv,
                    spawn_u=du,
                    spawn_v=dv,
                    target_u=du,
                    target_v=dv,
                    close_speed=0.0,
                    position=pos_m,
                    facing=f_mid.forward * -1.0,
                    hp=2,
                    alive=True,
                    active=True,
                    entry_t=1.0,
                    fire_timer=1.1 + idx * 0.45,
                    phase=float(next_layer_idx),
                    formation_id=next_layer_idx,
                )
            )

    def _dive_course(self, next_layer_idx: int) -> list[Vec3]:
        """Return places along the coming flight from the end of a fight down to the floor of the room."""
        world = self.world
        radius, height, angle = world.stronghold_radius, world.stronghold_y, world.stronghold_angle
        floor_y = world.stronghold_layers[next_layer_idx - 1].floor_y
        layer = world.stronghold_layers[next_layer_idx]
        drop = height - layer.orbit_y
        level = world.player.speed * STRONGHOLD_DESCENT_DELAY
        course: list[Vec3] = []
        step, fallen, flown = 1.0, 0.0, 0.0
        while height - fallen > floor_y:
            r = radius
            if flown >= level:
                fallen += step * abs(math.sin(STRONGHOLD_DESCENT_PITCH))
                r = self._descent_radius(radius, layer.orbit_radius, fallen / drop, drop)
            angle -= step / max(18.0, r)
            flown += step
            course.append(Vec3(math.cos(angle) * r, height - fallen, math.sin(angle) * r))
        return course

    @staticmethod
    def _descent_radius(start_r: float, end_r: float, progress: float, drop: float) -> float:
        """Return the helix radius of the dive, tight enough to clear both floor openings."""
        f = max(0.0, min(1.0, progress))
        # A long dive falls straight through the middle instead of narrowing and widening more slowly
        reach = min(1.0, STRONGHOLD_SPIRAL_DROP / drop)
        if f < reach * 0.5:
            f /= reach
        elif f > 1.0 - reach * 0.5:
            f = 1.0 - (1.0 - f) / reach
        else:
            f = 0.5
        base_r = start_r + (end_r - start_r) * f
        return base_r - (base_r - STRONGHOLD_SHAFT_RADIUS) * (math.sin(math.pi * f) ** 0.40)

    def advance_stronghold_path(self, dt: float) -> RailFrame:
        """Advance along the current drum's horizontal circle or central-shaft descent to the next drum."""
        world = self.world
        cur_layer = world.stronghold_layers[world.stronghold_layer_idx]
        layer_orbit_r = cur_layer.orbit_radius
        if self._descent_delay > 0.0:
            self._descent_delay = max(0.0, self._descent_delay - dt)
            world.stronghold_pitch += (0.0 - world.stronghold_pitch) * min(1.0, dt * 5.0)
        elif world.stronghold_phase == "descent":
            target_y = cur_layer.orbit_y
            remaining_y = world.stronghold_y - target_y
            total_dy = max(1.0, self._descent_start_y - target_y)
            progress = max(0.0, min(1.0, (self._descent_start_y - world.stronghold_y) / total_dy))
            level = remaining_y <= 0.6  # noqa: PLR2004
            if level and abs(layer_orbit_r - world.stronghold_radius) < 0.5:  # noqa: PLR2004
                world.stronghold_y = target_y
                world.stronghold_pitch = 0.0
                world.stronghold_radius = layer_orbit_r
                world.stronghold_phase = "orbit"
                world.obstacles = []
                world.enemies = [enemy for enemy in world.enemies if enemy.sentry_state == "parked"]
                self._spawn_layer_boss(world.stronghold_layer_idx)
            elif level:
                # Drift outward onto the track before the fight starts
                world.stronghold_pitch += (0.0 - world.stronghold_pitch) * min(1.0, dt * 4.5)
                drift = (layer_orbit_r - world.stronghold_radius) * min(1.0, dt * 4.0)
                max_drift = STRONGHOLD_JOIN_SPEED * dt
                world.stronghold_radius += max(-max_drift, min(max_drift, drift))
            else:
                flare = min(1.0, remaining_y / 18.0)
                target_pitch = STRONGHOLD_DESCENT_PITCH * max(0.22, flare)
                world.stronghold_pitch += (target_pitch - world.stronghold_pitch) * min(1.0, dt * 4.5)
                # Smoothly spiral inward through the R=14 open central pit & oculus, then out to lower layer's orbit_r
                target_r = self._descent_radius(self._descent_start_radius, layer_orbit_r, progress, total_dy)
                world.stronghold_radius += (target_r - world.stronghold_radius) * min(1.0, dt * 5.0)
        else:
            world.stronghold_pitch += (0.0 - world.stronghold_pitch) * min(1.0, dt * 5.0)
            world.stronghold_y += (cur_layer.orbit_y - world.stronghold_y) * min(1.0, dt * 4.0)
            world.stronghold_radius += (layer_orbit_r - world.stronghold_radius) * min(1.0, dt * 4.0)

        v_horiz = world.player.speed * math.cos(world.stronghold_pitch)
        v_vert = world.player.speed * math.sin(world.stronghold_pitch)
        eff_r = max(18.0, world.stronghold_radius)
        world.stronghold_angle -= (v_horiz / eff_r) * dt
        world.stronghold_y += v_vert * dt
        if world.stronghold_phase == "descent":
            world.stronghold_y = max(cur_layer.orbit_y, world.stronghold_y)

        sec_name = (
            f"DESCENT TO LAYER {world.stronghold_layer_idx + 1}"
            if world.stronghold_phase == "descent"
            else ("SANCTUM CLEARED!" if world.stronghold_cleared else cur_layer.name)
        )
        corridor_u_half = 6.8 if world.stronghold_phase == "descent" else STRONGHOLD_CORRIDOR_U_HALF
        return sample_stronghold_frame(
            world.stronghold_angle,
            world.stronghold_y,
            world.stronghold_pitch,
            sec_name,
            radius=world.stronghold_radius,
            u_half=corridor_u_half,
        )

    def update(self, dt: float, frame: RailFrame) -> None:
        """Update the active dome boss, orbiting pods, final boss laser strikes, and descent escorts."""
        world = self.world
        if world.stage != "stronghold":
            return

        for pillar in world.cover_pillars:
            if pillar.retracting:
                pillar.rise = max(0.0, pillar.rise - dt / GUN_COLUMN_RETRACT_TIME)
            elif not pillar.is_waiting:
                pillar.rise = min(1.0, pillar.rise + dt / COVER_RISE_TIME)

        # Keep player safely above the current dome floor during orbit
        if world.stronghold_phase != "descent":
            floor_y = world.stronghold_layers[world.stronghold_layer_idx].floor_y
            min_v = (floor_y + STRONGHOLD_FLOOR_CLEARANCE) - frame.position.y
            if world.player.v < min_v:
                world.player.v = min_v
                world.player.offset_v = world.player.v - world.player.base_v
                world.update_player_frame(frame)

        self._update_shaft_guns(dt)

        # Advance any telegraphed laser strikes of the final boss and the guns on the shaft wall
        if world.tower_strikes:
            rem_strikes: list[TowerLaserStrike] = []
            for strike in world.tower_strikes:
                strike.age += dt
                if strike.source_turret_id == 0 and world.active_boss is not None and world.active_boss.alive:
                    strike.origin = world.active_boss.position
                strike.target_pos = frame.to_world(strike.u, strike.v)
                if strike.is_done:
                    continue
                if strike.is_firing:
                    beam_geom = compute_moon_beam_geometry(
                        strike.origin,
                        strike.target_pos,
                        world.player.world_pos,
                        world.player.forward,
                        clip_terrain=False,
                    )
                    plane_hit = (
                        beam_geom.plane_hit
                        if beam_geom is not None and beam_geom.plane_hit is not None
                        else strike.target_pos
                    )
                    beam_end = beam_geom.beam_end if beam_geom is not None else strike.target_pos
                    if not strike.burst_spawned:
                        strike.burst_spawned = True
                        world.bursts.append(
                            BurstEffect(position=plane_hit, duration=0.45, color=(1.0, 0.28, 0.20, 1.0))
                        )
                    if not strike.hit_player:
                        dist_z = (world.player.world_pos - plane_hit).length()
                        beam_d = point_to_segment_distance(world.player.world_pos, strike.origin, beam_end)
                        shielded = cover_between(strike.origin, world.player.world_pos, world.cover_pillars) is not None
                        if not shielded and (dist_z <= strike.radius + PLAYER_RADIUS or beam_d <= strike.radius * 0.55):
                            strike.hit_player = True
                            world.damage_player("laser" if strike.source_turret_id == 0 else "wall laser")
                rem_strikes.append(strike)
            world.tower_strikes = rem_strikes

        if world.active_boss is None or not world.active_boss.alive:
            world.room_sweep = None
            world.sweep_pause = None
            return

        boss = world.active_boss
        if not boss.waiting:
            self._update_room_sweep(dt, boss, frame)
            self._update_gun_columns(dt, boss)
            self._refill_ambushes()
        layer = world.stronghold_layers[boss.layer_index]
        boss.spin += dt * (1.1 + boss.layer_index * 0.28)

        # Position boss centered straight ahead along the player's curving orbit sightline
        if boss.waiting:
            boss_angle = self._boss_wait_angle
        else:
            self._boss_lag -= self._boss_lag * min(1.0, dt / STRONGHOLD_BOSS_START_TIME)
            boss_angle = world.stronghold_angle - layer.boss_arc / layer.orbit_radius + self._boss_lag
        b_frame = sample_stronghold_frame(boss_angle, layer.orbit_y, 0.0, layer.name, radius=layer.orbit_radius)
        base_u = (layer.boss_arc * layer.boss_arc) / (2.0 * layer.orbit_radius) * 0.40
        if world.room_sweep is None:
            weave_u = base_u + math.sin(world.elapsed * (0.95 + boss.layer_index * 0.18)) * 3.0
            weave_u = find_clear_offset(
                world.cover_pillars, boss_angle, layer.orbit_radius, weave_u, boss.radius + 1.6, 14.0
            )
            self._boss_u += (weave_u - self._boss_u) * min(1.0, dt * 3.2)
        boss.position = b_frame.to_world(self._boss_u, self._boss_height(boss.layer_index))
        # Pull the pods in while the boss squeezes past a pillar
        near_pillar = any(
            abs(arc_ahead(boss_angle, p, layer.orbit_radius)) < p.outer_radius + layer.pod_orbit_radius
            for p in world.cover_pillars
            if abs(p.u) < STRONGHOLD_CORRIDOR_U_HALF
        )
        pod_reach = boss.radius + 1.3 if near_pillar else layer.pod_orbit_radius

        # Orbit boss pods around the core in the plane facing the player so all are multi-lockable
        for pod in boss.pods:
            if not pod.alive:
                continue
            p_ang = pod.angle_offset + boss.spin * STRONGHOLD_POD_TURN
            pod.orbit_radius += (pod_reach - pod.orbit_radius) * min(1.0, dt * 4.0)
            pod.position = (
                boss.position
                + b_frame.right * (math.cos(p_ang) * pod.orbit_radius)
                + b_frame.up * (math.sin(p_ang) * pod.orbit_radius)
            )
            if boss.waiting:
                continue
            if world.room_sweep is not None or world.sweep_pause is not None:
                continue  # All power goes into the sweep
            if boss.layer_index == 2:  # noqa: PLR2004
                continue  # These take turns
            pod.fire_timer -= dt
            if pod.fire_timer <= 0.0:
                to_p = world.player.world_pos - pod.position
                dist = to_p.length()
                if dist > 1e-4:  # noqa: PLR2004
                    d_vec = to_p * (1.0 / dist)
                    world.projectiles.append(
                        Projectile(
                            position=pod.position + d_vec * (pod.radius + 0.5),
                            velocity=d_vec * STRONGHOLD_SHOT_SPEED,
                            friendly=False,
                            ttl=3.6,
                            radius=0.45,
                            source="pod shot",
                        )
                    )
                pod.fire_timer = 3.4 - boss.layer_index * 0.15

        # Boss core burst fire
        if boss.waiting or world.room_sweep is not None or world.sweep_pause is not None:
            boss.whip_shots_left = 0
            return
        boss.fire_timer -= dt
        if boss.layer_index == 1:
            self._lash_whips(boss, b_frame)
        elif boss.fire_timer <= 0.0:
            to_p = (world.player.world_pos + world.player.forward * 6.0) - boss.position
            dist = to_p.length()
            if dist > 1e-4:  # noqa: PLR2004
                base_dir = to_p * (1.0 / dist)
                # The first boss turns every other burst upright
                upright = boss.layer_index == 0 and boss.volley_count % 2 == 1
                spread_axis = b_frame.up if upright else b_frame.right
                boss.volley_count += 1
                for off in (-0.16, 0.0, 0.16):
                    shot_dir = (base_dir + spread_axis * off).normalize()
                    world.projectiles.append(
                        Projectile(
                            position=boss.position + shot_dir * (boss.radius + 0.6),
                            velocity=shot_dir * STRONGHOLD_SHOT_SPEED,
                            friendly=False,
                            ttl=3.6,
                            radius=0.52,
                            source="boss shot",
                        )
                    )
            boss.fire_timer = WARDEN_BURST_INTERVAL if boss.layer_index == 0 else OVERMIND_BURST_INTERVAL

        # Final Boss (Layer 3): periodic telegraphed core laser strike projected onto player's plane
        if boss.layer_index == 2:  # noqa: PLR2004
            self._update_pod_turns(dt, boss, b_frame)
            self._update_shaft_sweep(dt)
            if self.is_sweep_coming:
                return  # The guns on the wall have the room to themselves, but for the shots of the boss
            self._fire_shaft_lasers(dt, frame)
            boss.laser_timer -= dt
            if boss.laser_timer <= 0.0 and all(s.source_turret_id != 0 for s in world.tower_strikes):
                t_pos = frame.to_world(world.player.u, world.player.v)
                world.tower_strikes.append(
                    TowerLaserStrike(
                        strike_id=world.next_strike_id,
                        origin=boss.position,
                        target_pos=t_pos,
                        s=0.0,
                        u=world.player.u,
                        v=world.player.v,
                        radius=3.4,
                    )
                )
                world.next_strike_id += 1
                boss.laser_timer = 4.6

    def _lash_whips(self, boss: DomeBoss, b_frame: RailFrame) -> None:
        """Fire a chain of shots from each claw, which spreads out along the claw and curls like a whip."""
        world = self.world
        p = world.player
        while boss.fire_timer <= 0.0:
            if boss.whip_shots_left == 0:
                boss.whip_shots_left = WHIP_SHOTS
                boss.whip_aim = (p.u, p.v)
            progress = 1.0 - (boss.whip_shots_left - 1) / (WHIP_SHOTS - 1)
            reach = WHIP_REACH[0] + (WHIP_REACH[1] - WHIP_REACH[0]) * progress**WHIP_FLARE
            # The shots are laid out around the place where they meet the player, who flies on along the circle
            meeting = self._meeting_frame((boss.position - p.world_pos).length() - WHIP_CLAW_TIP[0])
            ahead = (p.world_pos - boss.position).normalize()
            for claw in range(WHIP_CLAWS):
                # The claws are between the pods, the first of which starts at the right
                angle = math.tau * (claw + 0.5) / WHIP_CLAWS + boss.spin * STRONGHOLD_POD_TURN
                side = b_frame.right * math.cos(angle) + b_frame.up * math.sin(angle)
                tip = boss.position + ahead * WHIP_CLAW_TIP[0] + side * WHIP_CLAW_TIP[1]
                bend = angle + WHIP_CURL * progress * progress
                target = meeting.to_world(
                    boss.whip_aim[0] + math.cos(bend) * reach, boss.whip_aim[1] + math.sin(bend) * reach
                )
                velocity = (target - tip).normalize() * STRONGHOLD_SHOT_SPEED
                world.projectiles.append(
                    Projectile(
                        position=tip - velocity * boss.fire_timer,  # Even gaps at any frame rate
                        velocity=velocity,
                        friendly=False,
                        ttl=3.6,
                        radius=0.45,
                        source="boss shot",
                    )
                )
            boss.whip_shots_left -= 1
            boss.fire_timer += WHIP_SHOT_INTERVAL if boss.whip_shots_left > 0 else WHIP_PAUSE

    def _meeting_frame(self, distance: float) -> RailFrame:
        """Return the place on the circle where the player meets a shot fired from this distance ahead."""
        world = self.world
        speed = world.player.speed
        lead = speed * distance / (STRONGHOLD_SHOT_SPEED + speed)
        radius = world.stronghold_radius
        return sample_stronghold_frame(world.stronghold_angle - lead / radius, world.stronghold_y, 0.0, radius=radius)

    def _update_pod_turns(self, dt: float, boss: DomeBoss, b_frame: RailFrame) -> None:
        """Let the pods of the last boss fire one after another, each in its own way."""
        p = self.world.player
        alive_count = sum(pod.alive for pod in boss.pods)
        if alive_count == 0:
            return
        pause = max(OVERMIND_POD_TURN_PAUSE, OVERMIND_POD_MIN_ROUND / alive_count)
        if boss.pod_salvos_left > 0 and not boss.pods[boss.pod_turn].alive:  # Shot down during its turn
            boss.pod_salvos_left = 0
            boss.pod_turn_timer = pause
        boss.pod_turn_timer -= dt
        while boss.pod_turn_timer <= 0.0:
            if boss.pod_salvos_left == 0:
                boss.pod_turn = next(
                    idx
                    for step in range(1, len(boss.pods) + 1)
                    if boss.pods[idx := (boss.pod_turn + step) % len(boss.pods)].alive
                )
                is_whip = boss.pod_turn >= len(OVERMIND_POD_SALVOS)
                boss.pod_salvos_left = OVERMIND_WHIP_SHOTS if is_whip else len(OVERMIND_POD_SALVOS[boss.pod_turn])
                boss.whip_aim = (p.u, p.v)
            pod = boss.pods[boss.pod_turn]
            if boss.pod_turn >= len(OVERMIND_POD_SALVOS):
                interval = OVERMIND_WHIP_SHOT_INTERVAL
                aim = boss.whip_aim
                points = self._pod_whip_points(pod, boss)
            else:
                interval = OVERMIND_POD_SHOT_INTERVAL
                aim = (p.u, p.v)
                points = OVERMIND_POD_SALVOS[boss.pod_turn][-boss.pod_salvos_left]
            self._fire_pod_salvo(pod, aim, points, b_frame, -boss.pod_turn_timer)
            boss.pod_salvos_left -= 1
            boss.pod_turn_timer += interval if boss.pod_salvos_left > 0 else pause

    @staticmethod
    def _pod_whip_points(pod: BossPod, boss: DomeBoss) -> tuple[tuple[float, float], ...]:
        """Return where the next shots of the whips of a pod pass, further out and around with every shot."""
        progress = 1.0 - (boss.pod_salvos_left - 1) / (OVERMIND_WHIP_SHOTS - 1)
        near, far = OVERMIND_WHIP_REACH
        reach = near + (far - near) * progress**WHIP_FLARE
        first = pod.angle_offset + boss.spin * STRONGHOLD_POD_TURN + WHIP_CURL * progress * progress
        angles = [first + math.tau * whip / OVERMIND_WHIPS for whip in range(OVERMIND_WHIPS)]
        return tuple((math.cos(angle) * reach, math.sin(angle) * reach) for angle in angles)

    def _fire_pod_salvo(
        self,
        pod: BossPod,
        aim: tuple[float, float],
        points: tuple[tuple[float, float], ...],
        b_frame: RailFrame,
        age: float,
    ) -> None:
        """Fire a shot at each of the points around the aim, where they meet the player. They were due `age` ago."""
        world = self.world
        muzzle = pod.position - b_frame.forward * (pod.radius + 0.5)
        meeting = self._meeting_frame((muzzle - world.player.world_pos).length())
        for u, v in points:
            velocity = (meeting.to_world(aim[0] + u, aim[1] + v) - muzzle).normalize() * STRONGHOLD_SHOT_SPEED
            world.projectiles.append(
                Projectile(
                    position=muzzle + velocity * age,  # Even gaps at any frame rate
                    velocity=velocity,
                    friendly=False,
                    ttl=3.6,
                    radius=0.45,
                    source="pod shot",
                )
            )

    def stronghold_boss_orientation(self, boss: DomeBoss) -> Mat4:
        """Return how a boss of the stronghold is turned: its shells between the pods and its eye on the player."""
        roll = boss.spin * STRONGHOLD_POD_TURN - math.pi  # The export has turned the models half around
        return self.world.facing_player_orientation(boss.position, roll)

    def add_stronghold_wreck(
        self, shape: str, position: Vec3, orientation: Mat4, tint: tuple[float, float, float]
    ) -> None:
        """Let a boss of the stronghold or one of its pods come apart, along with the explosion that was added last."""
        world = self.world
        # They flew ahead of the squadron along its circle around the shaft
        boss = world.active_boss
        layer = world.stronghold_layers[boss.layer_index if boss is not None else world.stronghold_layer_idx]
        angle = world.stronghold_angle - layer.boss_arc / layer.orbit_radius
        course = sample_stronghold_frame(angle, layer.orbit_y, 0.0, radius=layer.orbit_radius).forward
        velocity = course * min(WRECK_MAX_SPEED, world.player.speed)
        world.bursts[-1].velocity = velocity
        world.add_wreck(shape, position, orientation, velocity, tint=tint)

    def update_tower_turrets(self, dt: float) -> None:
        """Fire the turrets on the stronghold towers at the approaching player."""
        world = self.world
        if world.stronghold_phase == "descent" or world.cover_layer_idx == 2:  # noqa: PLR2004
            return  # The laser guns in the shaft fire on their own
        for turret in world.turrets:
            if not turret.alive:
                continue
            to_player = world.player.world_pos - turret.position
            ahead = -to_player.dot(world.player.forward)
            if not (TOWER_TURRET_RANGE[0] < ahead and to_player.length() < TOWER_TURRET_RANGE[1]):
                continue
            turret.fire_timer -= dt
            if turret.fire_timer > 0.0 or not world.weapons.is_turret_visible_to_player(turret):
                continue
            muzzle = turret.position + turret.normal * 2.2
            shot_dir = (world.player.world_pos + world.player.forward * 6.0 - muzzle).normalize()
            world.projectiles.append(
                Projectile(
                    position=muzzle,
                    velocity=shot_dir * STRONGHOLD_SHOT_SPEED,
                    friendly=False,
                    ttl=3.6,
                    radius=0.45,
                    source="turret shot",
                )
            )
            turret.fire_timer = TOWER_TURRET_INTERVAL

    def destroy_stronghold_pod(self, pod: BossPod, boss: DomeBoss | None, *, from_wingman: bool) -> None:
        """Count a destroyed pod, which also hurts the boss."""
        world = self.world
        world.add_score(250 if not from_wingman else 120, pod.position, from_wingman=from_wingman)
        world.bursts.append(BurstEffect(position=pod.position, duration=0.45, color=(1.0, 0.65, 0.22, 1.0)))
        if pod is not world.supply_carrier or world.stage_cleared:  # That one falls apart into voxels on the spot
            self.add_stronghold_wreck(
                "boss_pod", pod.position, world.facing_player_orientation(pod.position), worn_tint(pod)
            )
        world.count_kill(pod, world.player.forward * -1.0)
        if boss is not None and boss.alive:
            # Destroying a Stronghold pod deals bonus stagger damage to the boss core
            world.damage.apply_damage_to_boss(boss, damage=2, from_wingman=from_wingman)

    def finish_layer(self) -> None:
        """Dive to the next room after its boss is destroyed, or clear the stage after the last one."""
        world = self.world
        if world.stronghold_layer_idx + 1 < len(world.stronghold_layers):
            world.stronghold_layer_idx += 1
            world.stronghold_phase = "descent"
            self.spawn_descent_gauntlet(world.stronghold_layer_idx)
        else:
            world.stronghold_phase = "cleared"
            world.stronghold_cleared = True
