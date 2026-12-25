# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Rules of the boss fight of the space stage."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pyglet.math import Vec3

from dswarm.entities import Beacon, BurstEffect, Projectile
from dswarm.placement import build_space_beacon_carrier, compute_barrier_basis
from dswarm.tuning import (
    ENEMY_SHOT_SPEED,
    SPACE_BOSS_AHEAD,
    SPACE_BOSS_APPROACH_TIME,
    SPACE_BOSS_BEACON_SPEED,
    SPACE_BOSS_ENTRY_AHEAD,
    SPACE_BOSS_HORN_BURST_COUNT,
    SPACE_BOSS_HORN_BURST_STEP,
    SPACE_BOSS_HORN_INTERVAL,
    SPACE_BOSS_TRIGGER_FRAC,
)
from dswarm.wreck import carrier_orientation

if TYPE_CHECKING:
    from dswarm.entities import BossPod, DomeBoss
    from dswarm.rail import RailFrame
    from dswarm.world import GameWorld


def compute_beacon_carrier_horn_positions(
    boss_pos: Vec3,
    boss_radius: float,
    boss_spin: float,
    frame_right: Vec3,
    frame_up: Vec3,
    frame_forward: Vec3,
) -> tuple[Vec3, Vec3, Vec3, Vec3]:
    """Return world-space tip positions of the Beacon Carrier's 4 stabilizer horns (Right, Top, Left, Bottom)."""
    b_scale = boss_radius * 0.65
    roll = math.sin(boss_spin * 0.5) * 0.22
    horn_r = 2.15 * b_scale
    horn_fwd = 0.15 * b_scale
    tips: list[Vec3] = []
    for horn_idx in range(4):
        ang = roll + horn_idx * (math.pi * 0.5)
        tips.append(
            boss_pos
            + frame_right * (math.cos(ang) * horn_r)
            + frame_up * (math.sin(ang) * horn_r)
            + frame_forward * horn_fwd
        )
    return (tips[0], tips[1], tips[2], tips[3])


class SpaceStage:
    """Rules of the boss fight of the space stage. A new one is made for every try."""

    def __init__(self, world: GameWorld) -> None:
        self.world = world
        self._next_beacon_id: int = 100

    def update_space_boss(self, dt: float, frame: RailFrame) -> None:
        """Spawn and drive the Stage 1 Beacon-Layer Mothership (octahedral barrier + kinetic beacons)."""
        world = self.world
        if world.stage != "space":
            return

        if not world.space_boss_spawned and world.player.s >= world.rail.total_length * SPACE_BOSS_TRIGGER_FRAC:
            world.space_boss_spawned = True
            anchor = frame.position + frame.forward * SPACE_BOSS_ENTRY_AHEAD + frame.up * (world.ring_center_v * 0.48)
            world.active_boss = build_space_beacon_carrier(anchor, frame)

        boss = world.active_boss
        if boss is None or not boss.alive or boss.kind != "beacon_carrier":
            return

        # Smoothly glide the Beacon Carrier out of deep space fog into combat distance (48m)
        boss.approach_age += dt
        t_app = min(1.0, boss.approach_age / SPACE_BOSS_APPROACH_TIME)
        ease_app = 1.0 - (1.0 - t_app) ** 3
        boss.approach_ahead = SPACE_BOSS_ENTRY_AHEAD + (SPACE_BOSS_AHEAD - SPACE_BOSS_ENTRY_AHEAD) * ease_app

        boss.spin += dt * (0.72 if boss.has_active_barrier else 1.25)
        weave_scale = ease_app
        weave_u = math.sin(world.elapsed * 0.65) * 4.2 * weave_scale
        weave_v = world.ring_center_v * 0.48 + math.cos(world.elapsed * 0.52) * 2.4 * weave_scale
        boss.position = (
            frame.position + frame.forward * boss.approach_ahead + frame.right * weave_u + frame.up * weave_v
        )

        # Place the 6 barrier generators on the exact rotated vertices of the octahedron
        bx, by, bz = compute_barrier_basis(frame.right, frame.up, frame.forward, boss.spin)
        for pod in boss.pods:
            if not pod.alive:
                continue
            ld = pod.local_dir if pod.local_dir is not None else Vec3(1.0, 0.0, 0.0)
            pod.position = boss.position + (bx * ld.x + by * ld.y + bz * ld.z) * boss.barrier_radius

        # Phase 1: Fire coordinated 3-shot lined-up bursts from the mothership's 4 horns (alternating pairs)
        if boss.has_active_barrier and not boss.is_approaching:
            horns = compute_beacon_carrier_horn_positions(
                boss.position,
                boss.radius,
                boss.spin,
                frame.right,
                frame.up,
                frame.forward,
            )
            if boss.horn_burst_left > 0:
                boss.horn_burst_timer -= dt
                if boss.horn_burst_timer <= 0.0:
                    for horn_idx, shot_dir in boss.horn_burst_dirs:
                        world.projectiles.append(
                            Projectile(
                                position=horns[horn_idx] + shot_dir * 0.6,
                                velocity=shot_dir * ENEMY_SHOT_SPEED,
                                friendly=False,
                                ttl=3.8,
                                radius=0.45,
                            )
                        )
                    boss.horn_burst_left -= 1
                    if boss.horn_burst_left > 0:
                        boss.horn_burst_timer = SPACE_BOSS_HORN_BURST_STEP
            else:
                boss.fire_timer -= dt
                if boss.fire_timer <= 0.0:
                    pair = (0, 2) if boss.horn_pair_idx % 2 == 0 else (1, 3)
                    boss.horn_pair_idx += 1
                    lead_target = world.player.world_pos + world.player.forward * 5.0
                    boss.horn_burst_dirs = []
                    for horn_idx in pair:
                        to_p = lead_target - horns[horn_idx]
                        dist = to_p.length()
                        if dist > 1e-4:  # noqa: PLR2004
                            shot_dir = to_p * (1.0 / dist)
                            boss.horn_burst_dirs.append((horn_idx, shot_dir))
                            world.projectiles.append(
                                Projectile(
                                    position=horns[horn_idx] + shot_dir * 0.6,
                                    velocity=shot_dir * ENEMY_SHOT_SPEED,
                                    friendly=False,
                                    ttl=3.8,
                                    radius=0.45,
                                )
                            )
                    boss.horn_burst_left = SPACE_BOSS_HORN_BURST_COUNT - 1
                    boss.horn_burst_timer = SPACE_BOSS_HORN_BURST_STEP
                    boss.fire_timer = SPACE_BOSS_HORN_INTERVAL

        # Phase 2: Once all 6 barrier generators are gone, launch stored beacons as kinetic mass weapons!
        if not boss.has_active_barrier:
            boss.horn_burst_left = 0
            boss.horn_burst_dirs.clear()
            if not boss.barrier_broken:
                boss.barrier_broken = True
                boss.beacon_launch_timer = 0.85
            boss.beacon_launch_timer -= dt
            if boss.beacon_launch_timer <= 0.0:
                self._launch_boss_beacons(boss, frame)
                enraged = boss.hp <= boss.max_hp // 2
                boss.beacon_launch_timer = 1.45 if enraged else 1.80

    def _launch_boss_beacons(self, boss: DomeBoss, frame: RailFrame) -> None:
        """Eject spinning stored beacons as kinetic mass-weapon projectiles toward the formation."""
        world = self.world
        enraged = boss.hp <= boss.max_hp // 2
        count = 3 if enraged else 2
        boss.beacon_volley_count += 1
        muzzle = boss.position - frame.forward * (boss.radius + 1.2)
        offsets = (
            (0.0, 0.0),
            (-7.5 if boss.beacon_volley_count % 2 == 0 else 7.5, -4.5),
            (7.5 if boss.beacon_volley_count % 2 == 0 else -7.5, -2.0),
        )
        for idx in range(count):
            du, dv = offsets[idx]
            # Aim near the player's future flight plane (accounting for player forward motion)
            intercept = (
                world.player.world_pos + frame.forward * (world.player.speed * 0.60) + frame.right * du + frame.up * dv
            )
            to_target = intercept - muzzle
            dist = to_target.length()
            if dist < 1e-4:  # noqa: PLR2004
                continue
            vel = to_target * (SPACE_BOSS_BEACON_SPEED / dist)
            self._next_beacon_id += 1
            world.beacons.append(
                Beacon(
                    beacon_id=self._next_beacon_id,
                    s=world.player.s + SPACE_BOSS_AHEAD,
                    u=0.0,
                    v=0.0,
                    position=muzzle + frame.right * ((idx - 0.5 * (count - 1)) * 1.4),
                    radius=2.0,
                    hp=2,
                    alive=True,
                    spin=idx * 1.1,
                    is_launched=True,
                    velocity=vel,
                    ttl=5.5,
                )
            )
        world.bursts.append(BurstEffect(position=muzzle, duration=0.32, color=(1.0, 0.70, 0.22, 1.0)))

    def destroy_generator(self, pod: BossPod, boss: DomeBoss, *, from_wingman: bool) -> None:
        """Count a destroyed barrier generator of the mothership."""
        world = self.world
        world.add_score(250 if not from_wingman else 120, pod.position, from_wingman=from_wingman)
        drift = world.player.forward * world.player.speed  # The boss keeps its distance from the squadron
        world.bursts.append(
            BurstEffect(position=pod.position, duration=0.45, color=(0.45, 0.96, 1.0, 1.0), velocity=drift)
        )
        world.add_generator_wreck(pod, boss, drift)
        if not boss.has_active_barrier and not boss.barrier_broken:
            boss.barrier_broken = True
            boss.beacon_launch_timer = 0.85
            world.bursts.append(BurstEffect(position=boss.position, duration=0.70, color=(0.55, 0.98, 1.0, 1.0)))

    def finish_mothership(self, boss: DomeBoss) -> None:
        """Clear the stage and let the mothership and its beacons come apart."""
        world = self.world
        world.space_cleared = True
        p = world.player
        world.add_wreck(
            "boss",
            boss.position,
            carrier_orientation(p.right, p.up, p.forward, boss.spin, boss.radius),
            p.forward * p.speed,  # It kept its distance from the squadron
        )
        for beacon in world.beacons:
            if beacon.is_launched and beacon.alive:
                beacon.alive = False
                world.bursts.append(BurstEffect(position=beacon.position, duration=0.40, color=(1.0, 0.72, 0.28, 1.0)))
                world.damage.add_beacon_wreck(beacon)
