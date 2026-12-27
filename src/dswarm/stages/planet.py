# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Rules of the entry, the gunnery, and the mortar fortress of the planet."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3

from dswarm.entities import BurstEffect, EventKind, Projectile, WorldEvent
from dswarm.geometry import DEBRIS_CLOSING_SPEED
from dswarm.planet import entry_speed, free_fall_time, siege_curtain_rows, solve_ballistic_velocity
from dswarm.poses import worn_tint
from dswarm.tuning import (
    BALLISTIC_EXTRA_TTL,
    BASE_SPEED,
    BOMBER_BOMB_INTERVAL,
    BOMBER_HOLD_AHEAD,
    BOMBER_HOLD_TIME,
    END_MARGIN_S,
    ENEMY_DESPAWN_BEHIND,
    ENEMY_SHOT_SPEED,
    HOWITZER_INTERVAL,
    HOWITZER_MUZZLE_HEIGHT,
    HOWITZER_RANGE,
    HOWITZER_SHELL_TIME,
    SHELL_RADIUS,
    SIEGE_ARMOR_SINK_TIME,
    SIEGE_BOSS_CORE_HEIGHT,
    SIEGE_CORE_INTERVAL,
    SIEGE_CURTAIN_FIRST_DELAY,
    SIEGE_CURTAIN_PAUSE,
    SIEGE_CURTAIN_ROW_DELAY,
    SIEGE_CURTAIN_SPACING,
    SIEGE_DECK_HEIGHT,
    SIEGE_ENGAGE_AHEAD,
    SIEGE_MORTAR_INTERVAL,
    SIEGE_RESERVE_DEPTH,
    SIEGE_RESERVE_RISE_TIME,
    SIEGE_SHELL_TIME,
)

if TYPE_CHECKING:
    from dswarm.entities import BossPod, DomeBoss, Enemy
    from dswarm.world import GameWorld


class PlanetStage:
    """Rules of the entry, the gunnery, and the mortar fortress of the planet. A new one is made for every try."""

    def __init__(self, world: GameWorld) -> None:
        self.world = world
        self._entry_age = 0.0
        self._siege_curtain_timer = SIEGE_CURTAIN_FIRST_DELAY
        self._siege_curtain_count = 0
        self._siege_curtain_rows: list[tuple[float, list[tuple[int, Vec3]]]] = []  # (launch time, (column, target))

    def _fire_ballistic(self, origin: Vec3, target: Vec3, flight_time: float, source: str, sound: EventKind) -> None:
        """Launch a shell or bomb that gravity carries to a target in the given time."""
        self.world.projectiles.append(
            Projectile(
                position=origin,
                velocity=solve_ballistic_velocity(origin, target, flight_time),
                friendly=False,
                ttl=flight_time + BALLISTIC_EXTRA_TTL,
                radius=SHELL_RADIUS,
                is_ballistic=True,
                impact_point=target,
                source=source,
            )
        )
        self.world.events.append(WorldEvent(sound, pan=self.world.sound_pan(origin)))

    def update_bomber(self, enemy: Enemy, dt: float) -> None:
        """Slide in above the flight path, drop bombs that fall into the player's way, then climb off."""
        world = self.world
        ahead = enemy.s - world.player.s
        leaving = enemy.age > BOMBER_HOLD_TIME
        target_ahead = 170.0 if leaving else BOMBER_HOLD_AHEAD
        enemy.s = min(world.rail.total_length, enemy.s + world.player.speed * dt + (target_ahead - ahead) * dt * 0.9)
        if leaving and ahead > 130.0:  # noqa: PLR2004
            enemy.alive = False
            return
        enemy.entry_t = min(1.0, enemy.entry_t + dt * 0.5)
        ease = 1.0 - (1.0 - enemy.entry_t) ** 3
        climb = max(0.0, enemy.age - BOMBER_HOLD_TIME) * 6.0
        enemy.u = enemy.target_u + math.sin(enemy.age * 0.8 + enemy.phase) * 3.0
        enemy.v = enemy.spawn_v + (enemy.target_v - enemy.spawn_v) * ease + climb
        frame = world.rail.sample(enemy.s)
        enemy.position = frame.to_world(enemy.u, enemy.v)
        enemy.facing = frame.forward
        if leaving or enemy.entry_t < 0.8 or ahead > BOMBER_HOLD_AHEAD + 14.0:  # noqa: PLR2004
            return
        enemy.fire_timer -= dt
        if enemy.fire_timer <= 0.0:
            enemy.fire_timer = BOMBER_BOMB_INTERVAL
            origin = enemy.position - frame.up * 1.8
            fall_time = free_fall_time(origin.y - world.player.world_pos.y)
            if fall_time > 0.6:  # noqa: PLR2004
                self._fire_ballistic(origin, world.predict_player_position(fall_time), fall_time, "bomb", "bomb")

    def update_howitzer(self, enemy: Enemy, dt: float) -> None:
        """Lob shells in high arcs from the ground onto the player's predicted position."""
        world = self.world
        ahead = enemy.s - world.player.s
        if ahead < -ENEMY_DESPAWN_BEHIND:
            enemy.alive = False
            return
        to_player = world.player.world_pos - enemy.position
        flat = Vec3(to_player.x, 0.0, to_player.z)
        if flat.length() > 1e-3:  # noqa: PLR2004
            enemy.facing = flat.normalize()
        if not (HOWITZER_RANGE[0] < ahead < HOWITZER_RANGE[1]):
            return
        enemy.fire_timer -= dt
        if enemy.fire_timer <= 0.0:
            enemy.fire_timer = HOWITZER_INTERVAL
            # Every second shell goes wide on the side the player might dodge to
            shots = int(enemy.age / HOWITZER_INTERVAL)
            du = 0.0 if (shots + enemy.enemy_id) % 2 == 0 else math.copysign(4.5, math.sin(enemy.phase + shots))
            self._fire_ballistic(
                enemy.position + Vec3(0.0, HOWITZER_MUZZLE_HEIGHT - 1.4, 0.0),
                world.predict_player_position(HOWITZER_SHELL_TIME, du),
                HOWITZER_SHELL_TIME,
                "shell",
                "mortar",
            )

    @property
    def siege_engaged(self) -> bool:
        """Return True while the squadron fights the mortar fortress in front of the shaft."""
        world = self.world
        boss = world.active_boss
        return (
            boss is not None
            and boss.alive
            and boss.kind == "siege_mortar"
            and world.player.s >= world.siege_hold_s - SIEGE_ENGAGE_AHEAD
        )

    def update_planet_pace(self, dt: float) -> None:
        """Fall from orbit, brake to a hover in front of the fortress, and dive into the shaft once it is destroyed."""
        world = self.world
        p = world.player
        if p.s < world.entry_end_s:
            self._entry_age += dt
            p.speed = entry_speed(world.entry_end_s - p.s, BASE_SPEED)
            return
        p.speed += (BASE_SPEED - p.speed) * min(1.0, dt * 1.5)
        if world.active_boss is not None and world.active_boss.alive:
            p.speed = min(p.speed, max(0.0, world.siege_hold_s - p.s) * 0.9)
        elif p.s >= world.rail.total_length - END_MARGIN_S:
            p.speed = 0.0

    def update_entry_debris(self) -> None:
        """Move the debris that falls along with the squadron. It comes to rest once the squadron has slowed down."""
        world = self.world
        for idx, obs in enumerate(world.obstacles):
            if obs.pass_time is None:
                continue
            s = max(0.0, world.player.s + (obs.pass_time - self._entry_age) * DEBRIS_CLOSING_SPEED)
            world.obstacles[idx] = replace(obs, s=s, position=world.rail.sample(s).to_world(obs.u, obs.v))

    @property
    def siege_reserves_rising(self) -> bool:
        """Return True while the reserve mortars of the fortress are coming up."""
        boss = self.world.active_boss
        return self.siege_engaged and boss is not None and any(pod.rise < 1.0 for pod in boss.pods)

    def _raise_siege_reserves(self, boss: DomeBoss, dt: float) -> None:
        """Push the reserve mortars up through the deck once the first ones are destroyed."""
        if boss.reserve_pods and not any(pod.alive for pod in boss.pods):
            boss.pods.extend(boss.reserve_pods)
            boss.reserve_pods = []
        ground = boss.position - Vec3(0.0, SIEGE_BOSS_CORE_HEIGHT, 0.0)
        for pod in boss.pods:
            if pod.rise >= 1.0:
                continue
            was_waiting = pod.rise <= 0.0
            pod.rise = min(1.0, pod.rise + dt / SIEGE_RESERVE_RISE_TIME)
            t = max(0.0, pod.rise)
            depth = SIEGE_RESERVE_DEPTH * (1.0 - t * t * (3.0 - 2.0 * t))
            pod.position = ground + pod.local_offset - Vec3(0.0, depth, 0.0)
            if was_waiting and pod.rise > 0.0:
                hatch = ground + Vec3(pod.local_offset.x, SIEGE_DECK_HEIGHT, pod.local_offset.z)
                self.world.bursts.append(BurstEffect(position=hatch, duration=0.7, color=(0.95, 0.78, 0.55, 1.0)))

    def _update_siege_curtain(self, dt: float, boss: DomeBoss) -> None:
        """Throw volleys of shells in rows across the corridor; every volley fills more of the pattern."""
        world = self.world
        self._siege_curtain_timer -= dt
        if self._siege_curtain_timer <= 0.0:
            rows = siege_curtain_rows(self._siege_curtain_count)
            self._siege_curtain_timer = (len(rows) - 1) * SIEGE_CURTAIN_ROW_DELAY + SIEGE_CURTAIN_PAUSE
            # Follow the player by up to half a column: no spot between two columns stays safe, and the gaps stay in reach
            reach = 0.5 * SIEGE_CURTAIN_SPACING
            shift = max(-reach, min(reach, world.player.u)) - world.player.u
            for idx, cols in enumerate(rows):
                targets = [
                    (col, world.predict_player_position(SIEGE_SHELL_TIME, shift + col * SIEGE_CURTAIN_SPACING))
                    for col in cols
                ]
                self._siege_curtain_rows.append((world.elapsed + idx * SIEGE_CURTAIN_ROW_DELAY, targets))
            self._siege_curtain_count += 1
        while self._siege_curtain_rows and self._siege_curtain_rows[0][0] <= world.elapsed:
            _, targets = self._siege_curtain_rows.pop(0)
            for col, target in targets:
                self._fire_ballistic(
                    boss.position + Vec3(col * 1.8, 3.0, 2.0), target, SIEGE_SHELL_TIME, "shell", "siege_mortar"
                )

    def update_siege_mortar(self, dt: float) -> None:
        """Run the provisional Stage 5 boss: mortars, reserve mortars, then the core behind curtains of shells."""
        world = self.world
        boss = world.active_boss
        if boss is None or boss.kind != "siege_mortar" or not boss.alive or not self.siege_engaged:
            return
        world.player.section_name = f"BOSS: {boss.name}"
        boss.approach_ahead = 0.0
        boss.approach_age += dt
        boss.spin += dt * 0.6
        self._raise_siege_reserves(boss, dt)

        for pod in boss.pods:
            if not pod.alive or pod.rise < 1.0:
                continue
            pod.fire_timer -= dt
            if pod.fire_timer <= 0.0:
                pod.fire_timer = SIEGE_MORTAR_INTERVAL
                boss.volley_count += 1
                du = (0.0, 4.0, 0.0, -4.0)[boss.volley_count % 4]
                self._fire_ballistic(
                    pod.position + Vec3(0.0, 2.2, 0.0),
                    world.predict_player_position(SIEGE_SHELL_TIME, du),
                    SIEGE_SHELL_TIME,
                    "shell",
                    "siege_mortar",
                )

        if not boss.has_active_barrier:
            boss.core_exposure = min(1.0, boss.core_exposure + dt / SIEGE_ARMOR_SINK_TIME)
            self._update_siege_curtain(dt, boss)

        boss.fire_timer -= dt
        if boss.fire_timer <= 0.0:
            boss.fire_timer = SIEGE_CORE_INTERVAL
            to_player = world.player.world_pos - boss.position
            direction = to_player.normalize()
            for speed in (ENEMY_SHOT_SPEED, ENEMY_SHOT_SPEED * 1.3):
                world.projectiles.append(
                    Projectile(
                        position=boss.position + direction * (boss.radius + 0.6),
                        velocity=direction * speed,
                        friendly=False,
                        ttl=4.0,
                        radius=0.52,
                        source="boss shot",
                    )
                )

    def destroy_mortar(self, pod: BossPod, boss: DomeBoss, *, from_wingman: bool) -> None:
        """Count a destroyed mortar of the fortress, whose core opens after the last one."""
        world = self.world
        world.add_score(300 if not from_wingman else 150, pod.position, from_wingman=from_wingman)
        shape = "siege_reserve" if pod.pod_kind == "reserve_mortar" else "siege_mortar"
        world.add_wreck(shape, pod.position, Mat4(), Vec3(0.0, 0.0, 0.0), tint=worn_tint(pod))
        world.bursts.append(BurstEffect(position=pod.position, duration=0.55, color=(1.0, 0.62, 0.24, 1.0)))
        if not boss.has_active_barrier:
            boss.barrier_broken = True
            world.bursts.append(BurstEffect(position=boss.position, duration=0.70, color=(1.0, 0.86, 0.5, 1.0)))

    def finish_siege(self, boss: DomeBoss) -> None:
        """Let the destroyed fortress fall into the shaft."""
        world = self.world
        world.projectiles = [proj for proj in world.projectiles if proj.friendly]
        # All of the fortress falls into the shaft, which it opens to the squadron
        ground = boss.position - Vec3(0.0, SIEGE_BOSS_CORE_HEIGHT, 0.0)
        world.add_wreck("siege_fortress", ground, Mat4(), Vec3(0.0, 0.0, 0.0))
        world.add_wreck("siege_core", boss.position, Mat4(), Vec3(0.0, 0.0, 0.0))
