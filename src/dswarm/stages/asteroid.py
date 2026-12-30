# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Rules of the meteors and the boss fight of the asteroid belt."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pyglet.math import Vec3

from dswarm.entities import BossRock, BurstEffect, Enemy
from dswarm.placement import build_asteroid_mining_boss
from dswarm.tuning import (
    ASTEROID_BOSS_APPROACH_TIME,
    ASTEROID_BOSS_CENTER_AHEAD,
    ASTEROID_BOSS_DRIVER_CHARGE_TIME,
    ASTEROID_BOSS_DRIVER_OFFSET,
    ASTEROID_BOSS_ENTRY_U,
    ASTEROID_BOSS_FAST_ROCK_INTERVAL,
    ASTEROID_BOSS_FAST_ROCK_MAX_SCALE,
    ASTEROID_BOSS_FAST_ROCK_RAMP_START,
    ASTEROID_BOSS_FAST_ROCK_RAMP_TIME,
    ASTEROID_BOSS_FAST_ROCK_REL_SPEED,
    ASTEROID_BOSS_FLYBY_DURATION,
    ASTEROID_BOSS_ORBIT_RADIUS,
    ASTEROID_BOSS_ORBIT_SPEED,
    ASTEROID_BOSS_ROBOT_OFFSET,
    ASTEROID_BOSS_SLOW_ROCK_INTERVAL,
    ASTEROID_BOSS_SLOW_ROCK_REL_SPEED,
    ASTEROID_BOSS_TRIGGER_S,
    CRAB_RADIUS,
    METEOR_DODGE_SLIP_MAX,
)
from dswarm.wreck import mining_orientation

if TYPE_CHECKING:
    from dswarm.entities import BossPod, DomeBoss
    from dswarm.input import InputState
    from dswarm.rail import RailFrame
    from dswarm.world import GameWorld


def fast_rock_speed(fight_time: float) -> float:
    """Return how fast the Mass Driver hurls rocks toward the player, some time after the boss has appeared."""
    ramp = max(0.0, min(1.0, (fight_time - ASTEROID_BOSS_FAST_ROCK_RAMP_START) / ASTEROID_BOSS_FAST_ROCK_RAMP_TIME))
    return ASTEROID_BOSS_FAST_ROCK_REL_SPEED * (1.0 + (ASTEROID_BOSS_FAST_ROCK_MAX_SCALE - 1.0) * ramp)


class AsteroidStage:
    """Rules of the meteors and the boss fight of the asteroid belt. A new one is made for every try."""

    def __init__(self, world: GameWorld) -> None:
        self.world = world
        self._next_boss_rock_id: int = 1

    def update_meteor_dodge_slip(self, dt: float, inp: InputState) -> None:
        """Subtle longitudinal dodge assist: steering away from a nearby meteor's center slips
        the craft slightly forward or back along the rail so huge meteors remain fairly dodgeable."""
        world = self.world
        target_slip = 0.0
        input_mag = math.hypot(inp.move_x, inp.move_y)
        if world.meteors and input_mag > 0.15:  # noqa: PLR2004
            in_u = inp.move_x / input_mag
            in_v = inp.move_y / input_mag
            for meteor in world.meteors:
                if not meteor.active or meteor.passed:
                    continue
                ds = meteor.s - world.player.s
                if abs(ds) > meteor.radius + 18.0:
                    continue
                du = world.player.u - meteor.u
                dv = world.player.v - meteor.v
                planar_dist = math.hypot(du, dv)
                if planar_dist > meteor.radius + 9.0:
                    continue
                # Check if player is steering away from the meteor's center
                away_dot = (du / planar_dist) * in_u + (dv / planar_dist) * in_v if planar_dist > 1e-3 else 1.0  # noqa: PLR2004
                if away_dot > 0.15:  # noqa: PLR2004
                    # Slip gently behind if meteor is ahead, or slightly forward if meteor is behind
                    slip_dir = -1.0 if ds >= 0.0 else 1.0
                    urgency = max(0.25, 1.0 - abs(ds) / (meteor.radius + 18.0))
                    candidate = slip_dir * METEOR_DODGE_SLIP_MAX * away_dot * urgency
                    if abs(candidate) > abs(target_slip):
                        target_slip = candidate

        slip_rate = 7.5 if abs(target_slip) > abs(world.player.dodge_s_offset) else 3.2
        world.player.dodge_s_offset += (target_slip - world.player.dodge_s_offset) * min(1.0, dt * slip_rate)

    def update_asteroid_boss(self, dt: float, frame: RailFrame) -> None:
        """Spawn and drive the Stage 2 Boss: colossal off-screen asteroid with Pyramid, Mining Robot & Mass Driver."""
        world = self.world
        if world.stage != "asteroid":
            return

        if not world.asteroid_boss_spawned and world.player.s >= ASTEROID_BOSS_TRIGGER_S:
            world.asteroid_boss_spawned = True
            world.active_boss = build_asteroid_mining_boss(frame)

        boss = world.active_boss
        if boss is None or boss.kind != "asteroid_mining":
            return

        if not boss.alive:
            # Keep the colossal asteroid in space while the formation banks & changes course to fly around it
            world.asteroid_clear_age += dt
            phase = min(1.0, world.asteroid_clear_age / ASTEROID_BOSS_FLYBY_DURATION)
            world.asteroid_evade_turn = math.sin(math.pi * phase) ** 0.85 if phase < 1.0 else 0.0
            ahead = ASTEROID_BOSS_CENTER_AHEAD - 260.0 * (phase**2.0)
            evade_u = world.asteroid_evade_start_u - world.asteroid_evade_sign * 210.0 * (phase**1.1)
            evade_v = world.asteroid_evade_start_v - 34.0 * (phase**1.1)
            boss.asteroid_pos = frame.position + frame.forward * ahead + frame.right * evade_u + frame.up * evade_v
            world.carry_mounted_effects(boss, frame)
            return

        # Glide slowly in from off-screen right, then smoothly trace a circle on screen
        # so both the Mining Robot and Mass Driver periodically sweep right into the player's movement zone
        boss.approach_age += dt
        t_app = min(1.0, boss.approach_age / ASTEROID_BOSS_APPROACH_TIME)
        ease = 1.0 - (1.0 - t_app) ** 3
        orbit_time = max(0.0, boss.approach_age - ASTEROID_BOSS_APPROACH_TIME * 0.85)
        orbit_angle = orbit_time * ASTEROID_BOSS_ORBIT_SPEED
        target_u = math.cos(orbit_angle) * ASTEROID_BOSS_ORBIT_RADIUS
        target_v = math.sin(orbit_angle) * ASTEROID_BOSS_ORBIT_RADIUS
        cur_u = ASTEROID_BOSS_ENTRY_U + (target_u - ASTEROID_BOSS_ENTRY_U) * ease
        cur_v = target_v * ease

        boss.asteroid_pos = (
            frame.position + frame.forward * ASTEROID_BOSS_CENTER_AHEAD + frame.right * cur_u + frame.up * cur_v
        )
        world.carry_mounted_effects(boss, frame)

        def mount_world(off: Vec3) -> Vec3:
            return boss.asteroid_pos + frame.right * off.x + frame.up * off.y + frame.forward * off.z

        robot_pos = mount_world(ASTEROID_BOSS_ROBOT_OFFSET)
        driver_pos = mount_world(ASTEROID_BOSS_DRIVER_OFFSET)
        boss.position = (robot_pos + driver_pos) * 0.5
        boss.spin += dt * 0.6

        unit_centers = {0: robot_pos, 1: driver_pos}
        for pod in boss.pods:
            if pod.pod_kind == "mining_robot":
                pod.position = robot_pos
            elif pod.pod_kind == "mass_driver":
                pod.position = driver_pos
            elif pod.pod_kind == "barrier_gen" and pod.local_dir is not None:
                c = unit_centers.get(pod.barrier_group, boss.position)
                ld = pod.local_dir
                pod.position = (
                    c
                    + frame.right * (ld.x * pod.barrier_xy)
                    + frame.up * (ld.y * pod.barrier_xy)
                    - frame.forward * (ld.z * pod.barrier_z)
                )

        if boss.is_approaching:
            boss.mass_driver_charge = 0.0
            return

        # Mining Robot lobs slow boulders; Mass Driver charges and fires high-speed rocks while alive
        driver_alive = False
        for pod in boss.pods:
            if not pod.alive:
                continue
            if pod.pod_kind == "mining_robot":
                pod.fire_timer -= dt
                if pod.fire_timer <= 0.0:
                    self._launch_boss_rock(pod.position, frame, ASTEROID_BOSS_SLOW_ROCK_REL_SPEED, fast=False)
                    pod.fire_timer = ASTEROID_BOSS_SLOW_ROCK_INTERVAL
            elif pod.pod_kind == "mass_driver":
                driver_alive = True
                pod.fire_timer -= dt
                if pod.fire_timer <= ASTEROID_BOSS_DRIVER_CHARGE_TIME:
                    boss.mass_driver_charge = max(
                        0.0,
                        min(1.0, 1.0 - pod.fire_timer / ASTEROID_BOSS_DRIVER_CHARGE_TIME),
                    )
                else:
                    boss.mass_driver_charge = 0.0
                if pod.fire_timer <= 0.0:
                    self._launch_boss_rock(pod.position, frame, fast_rock_speed(boss.approach_age), fast=True)
                    boss.mass_driver_charge = 0.0
                    pod.fire_timer = ASTEROID_BOSS_FAST_ROCK_INTERVAL
        if not driver_alive:
            boss.mass_driver_charge = 0.0

    def spawn_mining_robot_crabs(self, origin: Vec3) -> None:
        """Launch 4 normal-sized 6-legged crab hoppers from underneath the destroyed giant Mining Robot."""
        world = self.world
        frame = world.rail.sample(world.player.s)
        next_id = max((e.enemy_id for e in world.enemies), default=0) + 1
        # (spawn_du, spawn_dv, target_du, target_dv, flight_time)
        layouts: tuple[tuple[float, float, float, float, float], ...] = (
            (-1.5, -1.3, 0.0, 0.0, 1.55),
            (1.5, -1.3, 2.6, 1.2, 1.75),
            (-1.3, 1.2, -2.6, 1.4, 1.95),
            (1.3, 1.2, 0.0, -2.2, 2.15),
        )
        for idx, (sdu, sdv, tdu, tdv, flight_time) in enumerate(layouts):
            spawn_pos = origin + frame.right * sdu + frame.up * sdv - frame.forward * 0.6
            future_s = min(world.rail.total_length - 2.0, world.player.s + world.player.speed * flight_time)
            intercept = world.rail.sample(future_s).to_world(world.player.u + tdu, world.player.v + tdv)
            v_crab = (intercept - spawn_pos) * (1.0 / flight_time)
            rel_vel = v_crab - world.player.forward * world.player.speed
            facing = rel_vel.normalize() if rel_vel.length() > 1e-4 else frame.forward * -1.0  # noqa: PLR2004
            world.enemies.append(
                Enemy(
                    enemy_id=next_id + idx,
                    kind="crab",
                    trigger_s=world.player.s,
                    base_s=world.player.s + ASTEROID_BOSS_CENTER_AHEAD,
                    s=world.player.s + (spawn_pos - world.player.world_pos).dot(world.player.forward),
                    u=sdu,
                    v=sdv,
                    spawn_u=sdu,
                    spawn_v=sdv,
                    target_u=tdu,
                    target_v=tdv,
                    close_speed=0.0,
                    position=spawn_pos,
                    facing=facing,
                    radius=CRAB_RADIUS,
                    hp=1,
                    max_hp=1,
                    alive=True,
                    active=True,
                    fire_timer=999.0,
                    phase=float(idx * 1.1),
                    formation_id=0,
                    host_meteor_id=0,
                    crab_state="leaping",
                    crab_velocity=v_crab,
                    crab_leap_age=0.0,
                )
            )

    def _launch_boss_rock(self, origin: Vec3, frame: RailFrame, rel_speed: float, *, fast: bool) -> None:
        """Hurl a slow boulder (Mining Robot) or high-speed rock (Mass Driver) toward the player."""
        world = self.world
        muzzle = origin - frame.forward * (5.2 if fast else 3.2)
        # Aim toward the player's current screen-plane slot while matching player forward travel speed
        to_target = world.player.world_pos - muzzle
        dist = to_target.length()
        if dist < 1e-4:  # noqa: PLR2004
            return
        rel_dir = to_target * (1.0 / dist)
        world_vel = frame.forward * world.player.speed + rel_dir * rel_speed
        self._next_boss_rock_id += 1
        world.boss_rocks.append(
            BossRock(
                rock_id=self._next_boss_rock_id,
                position=muzzle,
                velocity=world_vel,
                radius=1.45 if fast else 2.45,
                hp=1 if fast else 2,
                fast=fast,
                ttl=4.5 if fast else 7.5,
                spin_x=3.8 if fast else 1.1,
                spin_y=4.4 if fast else 1.5,
            )
        )
        flash_col = (0.45, 0.96, 1.0, 1.0) if fast else (1.0, 0.72, 0.28, 1.0)
        world.bursts.append(BurstEffect(position=muzzle, duration=0.28, color=flash_col))

    def apply_damage_to_boss_rock(self, rock: BossRock, *, damage: int, from_wingman: bool) -> None:
        world = self.world
        rock.hp -= damage
        if rock.hp <= 0:
            rock.alive = False
            world.add_score(
                (160 if rock.fast else 120) if not from_wingman else 60, rock.position, from_wingman=from_wingman
            )
            burst_col = (1.0, 0.78, 0.36, 1.0) if rock.fast else (0.78, 0.62, 0.46, 1.0)
            world.bursts.append(BurstEffect(position=rock.position, duration=0.38, color=burst_col))
        else:
            world.bursts.append(BurstEffect(position=rock.position, duration=0.18, color=(0.85, 0.76, 0.62, 1.0)))

    def update_boss_rocks(self, dt: float) -> None:
        world = self.world
        kept: list[BossRock] = []
        for rock in world.boss_rocks:
            if not rock.alive:
                continue
            rock.ttl -= dt
            if rock.ttl <= 0.0:
                continue
            rock.position = rock.position + rock.velocity * dt
            rock.rot_x += rock.spin_x * dt
            rock.rot_y += rock.spin_y * dt
            if (rock.position - world.player.world_pos).dot(world.player.forward) < -22.0:  # noqa: PLR2004
                continue
            kept.append(rock)
        world.boss_rocks = kept

    def update_meteors(self, dt: float) -> None:
        """Activate and move crossing meteors from off-screen across the asteroid belt corridor."""
        world = self.world
        for meteor in world.meteors:
            if meteor.passed:
                continue
            if not meteor.active:
                if world.player.s >= meteor.trigger_s:
                    meteor.active = True
                else:
                    continue

            meteor.u += meteor.vel_u * dt
            meteor.v += meteor.vel_v * dt
            meteor.s = min(world.rail.total_length, max(0.0, meteor.s + meteor.vel_s * dt))
            meteor.rot_x += meteor.spin_x * dt
            meteor.rot_y += meteor.spin_y * dt

            frame = world.rail.sample(meteor.s)
            meteor.position = frame.to_world(meteor.u, meteor.v)

            if meteor.s < world.player.s - 24.0 or math.hypot(meteor.u, meteor.v) > 180.0:  # noqa: PLR2004
                meteor.passed = True

    def add_mining_wreck(self, pod: BossPod, boss: DomeBoss, burst: BurstEffect) -> None:
        """Let a part of the mining asteroid come apart in its place there, along with its explosion."""
        world = self.world
        if pod.pod_kind == "barrier_gen":
            world.add_generator_wreck(pod, boss, Vec3(0.0, 0.0, 0.0))
        else:
            p = world.player
            place = mining_orientation(p.right, p.up, p.forward)
            world.add_wreck(pod.pod_kind, pod.position, place, Vec3(0.0, 0.0, 0.0))
        world.mount_on_asteroid(world.wrecks[-1])
        world.mount_on_asteroid(burst)

    def destroy_mining_part(self, pod: BossPod, boss: DomeBoss, *, from_wingman: bool) -> None:
        """Count a destroyed part of the mining asteroid, and end the fight with the last machine."""
        world = self.world
        if pod.pod_kind == "barrier_gen":
            world.add_score(150 if not from_wingman else 75, pod.position, from_wingman=from_wingman)
            burst = BurstEffect(position=pod.position, duration=0.40, color=(0.45, 0.96, 1.0, 1.0))
            world.bursts.append(burst)
            self.add_mining_wreck(pod, boss, burst)
            if boss.barrier_group_alive_count(pod.barrier_group) == 0:
                # Shatter burst on the newly exposed Mining Robot or Mass Driver
                for unit in boss.pods:
                    if unit.pod_kind in ("mining_robot", "mass_driver") and (unit.barrier_group == pod.barrier_group):
                        world.bursts.append(
                            BurstEffect(position=unit.position, duration=0.68, color=(0.55, 0.98, 1.0, 1.0))
                        )
                        break
        else:
            world.add_score(650 if not from_wingman else 325, pod.position, from_wingman=from_wingman)
            burst = BurstEffect(position=pod.position, duration=0.65, color=(1.0, 0.45, 0.20, 1.0))
            world.bursts.append(burst)
            self.add_mining_wreck(pod, boss, burst)
            if pod.pod_kind == "mining_robot":
                self.spawn_mining_robot_crabs(pod.position)
            self.update_mining_boss_hp(boss)
            if boss.hp <= 0:
                boss.alive = False
                world.asteroid_cleared = True
                world.asteroid_clear_age = 0.0
                cur_f = world.rail.sample(world.player.s)
                rel_ast = boss.asteroid_pos - cur_f.position
                world.asteroid_evade_start_u = rel_ast.dot(cur_f.right)
                world.asteroid_evade_start_v = rel_ast.dot(cur_f.up)
                # Veer away from whichever side the giant asteroid currently sits on
                world.asteroid_evade_sign = -1.0 if world.asteroid_evade_start_u >= 0.0 else 1.0
                world.add_score(1500, boss.position, from_wingman=from_wingman)
                for rem in boss.pods:
                    if rem.alive:
                        rem.alive = False
                        burst = BurstEffect(rem.position, duration=0.42, color=(0.50, 0.95, 1.0, 1.0))
                        world.bursts.append(burst)
                        self.add_mining_wreck(rem, boss, burst)
                self.clear_boss_rocks()

    @staticmethod
    def update_mining_boss_hp(boss: DomeBoss) -> None:
        """Set the HP of the boss to those that its machines have left."""
        boss.hp = sum(max(0, u.hp) for u in boss.pods if u.alive and u.pod_kind in ("mining_robot", "mass_driver"))

    def clear_boss_rocks(self) -> None:
        """Blow up the rocks that the boss has thrown."""
        world = self.world
        for rock in world.boss_rocks:
            if rock.alive:
                rock.alive = False
                world.bursts.append(BurstEffect(position=rock.position, duration=0.42, color=(1.0, 0.64, 0.26, 1.0)))
