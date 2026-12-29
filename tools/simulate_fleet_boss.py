# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001  (standalone script, not a package)
"""Headless player simulation of the Stage 4 boss fight, for tuning its difficulty.

fight: a crude pilot holds its aim on the boss while it is exposed and keeps the fire button pressed. It never moves,
       dodges, or aims at anything else, and hardly uses missiles, so its times are only a rough guide.
watch: nobody shoots; visible turrets are removed every few seconds to observe how hull units regrow.
"""

from __future__ import annotations

import argparse
import sys

from dswarm.input import InputState
from dswarm.placement import fleet_arrival_time
from dswarm.world import GameWorld

TIME_STEP = 1.0 / 30.0
START_AHEAD = 190.0  # Distance before the last two ships at which the simulation starts
DURATIONS = {"fight": 110.0, "watch": 62.0}
AIM_GAIN = 0.8
TURRET_CLEAR_INTERVAL = 4.0
TURRET_CLEAR_NEAR = 14.0
TURRET_CLEAR_FAR = 100.0


def _clamp(value: float) -> float:
    return max(-1.0, min(1.0, value))


class Pilot:
    """Steers the aim stick toward the exposed boss."""

    def __init__(self) -> None:
        self.aim_x = 0.0
        self.aim_y = 0.0

    def poll(self, world: GameWorld) -> InputState:
        """Return the stick and button state for the next step."""
        boss = world.active_boss
        if boss is None or not boss.alive:
            return InputState()
        if not (world.fleet_stage.fleet_boss_engaged and world.fleet_stage.is_fleet_boss_exposed()):
            self.aim_x = self.aim_y = 0.0
            return InputState()
        p = world.player
        to_boss = boss.position - p.world_pos
        ahead = to_boss.dot(p.forward)
        aim_ahead = p.aim_dir.dot(p.forward)
        error_x = to_boss.dot(p.right) / ahead - p.aim_dir.dot(p.right) / aim_ahead
        error_y = to_boss.dot(p.up) / ahead - p.aim_dir.dot(p.up) / aim_ahead
        self.aim_x = _clamp(self.aim_x + error_x * AIM_GAIN)
        self.aim_y = _clamp(self.aim_y + error_y * AIM_GAIN)
        return InputState(aim_x=self.aim_x, aim_y=self.aim_y, fire=True)


def simulate(mode: str) -> None:
    """Run one fight and write its timeline and totals to stdout."""
    world = GameWorld(stage="fleet")
    world.invincible = True  # Keep the fight going and only count the hits
    boss = world.active_boss
    if boss is None:
        return
    host = next(c for c in world.station_cylinders if c.carries_boss)
    escort = next(c for c in world.station_cylinders if c.is_boss_escort)
    turrets = [t for t in world.turrets if t.cylinder_id in (host.cylinder_id, escort.cylinder_id)]
    drones = [e for e in world.enemies if e.kind == "hatch_drone" and e.host_cylinder_id == escort.cylinder_id]
    world.player.s = host.s_start - START_AHEAD
    world.elapsed = fleet_arrival_time(world.player.s, world.station_cylinders)
    start_time = world.elapsed

    pilot = Pilot()
    exposed = killed = False
    regrown_turrets = regrown_drones = launches = max_flying = 0
    while world.elapsed - start_time < DURATIONS[mode]:
        turrets_before = [t.alive for t in turrets]
        drones_before = [(e.alive, e.hatch_launched) for e in drones]
        world.update(TIME_STEP, pilot.poll(world) if mode == "fight" else InputState())
        now = world.elapsed - start_time

        if world.fleet_stage.is_fleet_boss_exposed() != exposed:
            exposed = not exposed
            offset = world.player.s - host.s_start
            sys.stdout.write(f"t={now:5.1f} s-off={offset:6.1f} exposed={exposed} hp={boss.hp}\n")
        if world.fleet_cleared and not killed:
            killed = True
            sys.stdout.write(f"t={now:5.1f} boss killed\n")

        regrown_turrets += sum(t.alive and not was for t, was in zip(turrets, turrets_before, strict=True))
        for drone, (was_alive, was_launched) in zip(drones, drones_before, strict=True):
            regrown_drones += drone.alive and not was_alive
            launches += drone.hatch_launched and not was_launched
        max_flying = max(max_flying, sum(e.alive and e.active and e.hatch_launched for e in drones))

        if mode == "watch" and world.elapsed % TURRET_CLEAR_INTERVAL < TIME_STEP:
            for turret in turrets:
                in_range = TURRET_CLEAR_NEAR < turret.s - world.player.s < TURRET_CLEAR_FAR
                if turret.alive and in_range and world.weapons.is_turret_visible_to_player(turret):
                    turret.alive = False

    sys.stdout.write(
        f"regrown turrets {regrown_turrets}, regrown drones {regrown_drones}, drone launches {launches}, "
        f"max drones flying {max_flying}, player hits {len(world.damage_log)}\n"
    )


def main() -> None:
    """Parse the mode and run the simulation."""
    parser = argparse.ArgumentParser(description="Simulate the Stage 4 boss fight without a window.")
    parser.add_argument("mode", nargs="?", choices=tuple(DURATIONS), default="fight")
    simulate(parser.parse_args().mode)


if __name__ == "__main__":
    main()
