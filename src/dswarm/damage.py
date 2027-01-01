# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""What a hit does to enemies, guns, and bosses: HP, score, explosions, and wrecks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyglet.math import Vec3

from dswarm.entities import (
    Beacon,
    BossPod,
    BossRock,
    BurstEffect,
    DomeBoss,
    Enemy,
    StationTurret,
    WorldEvent,
)
from dswarm.poses import (
    enemy_orientation,
    turret_placement,
    worn_tint,
)
from dswarm.tuning import (
    LAUNCHED_BEACON_TINT,
    SQUAD_BONUS,
    STRONGHOLD_BOSS_SHAPES,
)
from dswarm.wreck import (
    WRECK_MAX_SPEED,
    beacon_orientation,
    wreck_shape,
)

if TYPE_CHECKING:
    from dswarm.entities import (
        Target,
    )
    from dswarm.world import GameWorld


# Pale and short, so that the blue voxels of the spiral stand out
UPGRADE_FLASH_COLOR = (1.0, 0.95, 0.88, 1.0)
UPGRADE_FLASH_TIME = 0.22


def _wreck_velocity(enemy: Enemy) -> Vec3:
    """Return the speed that the wreck of an enemy and its explosion start with."""
    speed = enemy.velocity.length()
    return enemy.velocity * (min(1.0, WRECK_MAX_SPEED / speed) if speed > 0.0 else 0.0)


class Damage:
    """Hurts and destroys the targets of the squadron. The state is in the world."""

    def __init__(self, world: GameWorld) -> None:
        self.world = world

    def damage_target(self, target: Target, *, damage: int, from_wingman: bool) -> None:
        world = self.world
        if world.stage_cleared:  # Shots that land in the same moment as the last one no longer count
            return
        was_alive = target.alive
        previous_hp = target.hp
        boss = world.active_boss if world.active_boss is not None and world.active_boss.alive else None
        if isinstance(target, Enemy):
            self.apply_damage_to_enemy(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, Beacon):
            self.apply_damage_to_beacon(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, StationTurret):
            self.apply_damage_to_turret(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, BossRock):
            world.asteroid_stage.apply_damage_to_boss_rock(target, damage=damage, from_wingman=from_wingman)
        elif isinstance(target, DomeBoss):
            self.apply_damage_to_boss(target, damage=damage, from_wingman=from_wingman)
        else:
            self.apply_damage_to_boss_pod(target, damage=damage, from_wingman=from_wingman)
        place = target.center if isinstance(target, Enemy) else target.position
        if boss is not None and not boss.alive:  # Perhaps by the loss of a part
            world.add_speed_bonus(boss, place)
            world.events.append(WorldEvent("boss_kill", pan=world.sound_pan(boss.position)))
        elif was_alive and not target.alive:
            world.events.append(WorldEvent("kill", pan=world.sound_pan(place)))
        elif was_alive and target.hp < previous_hp and world.has_air:
            world.events.append(WorldEvent("impact", pan=world.sound_pan(place)))

    def _reward_whole_squad(self, last: Enemy | StationTurret) -> None:
        """Give a bonus if the target was the last of a squadron or a group of guns that has been shot down whole."""
        key = last.squad_key
        if key is None:
            return
        members = self.world.enemies if isinstance(last, Enemy) else self.world.turrets
        squad = [e for e in members if e.squad_key == key]
        if len(squad) < 2 or any(not e.shot_down_by for e in squad):  # noqa: PLR2004
            return
        own = sum(e.shot_down_by == "player" for e in squad)
        points = SQUAD_BONUS * own + SQUAD_BONUS // 2 * (len(squad) - own)
        place = last.center if isinstance(last, Enemy) else last.position
        self.world.add_score(points, place, from_wingman=own == 0, is_bonus=True)

    def apply_damage_to_enemy(self, enemy: Enemy, *, damage: int, from_wingman: bool) -> None:
        world = self.world
        if enemy.kind in ("tank", "infantry"):
            world.moon_stage.apply_damage_to_tank(enemy, damage=damage, from_wingman=from_wingman)
            return
        enemy.hp -= damage
        if enemy.hp <= 0:
            enemy.alive = False
            world.player.kills += 1
            if enemy.kind == "spiral":
                bonus = 300
                burst_col = (1.0, 0.62, 0.25, 1.0)
            elif enemy.kind == "charger":
                bonus = 180
                burst_col = (1.0, 0.36, 0.16, 1.0)
            elif enemy.kind == "chain":
                bonus = 120
                burst_col = (1.0, 0.62, 0.25, 1.0)
            elif enemy.kind == "crab":
                bonus = 140
                burst_col = (1.0, 0.42, 0.24, 1.0)
            else:
                bonus = 150 if enemy.kind in ("ambush", "choke") else 100
                burst_col = (1.0, 0.45, 0.25, 1.0)
            world.add_score(bonus if not from_wingman else bonus // 2, enemy.center, from_wingman=from_wingman)
            enemy.shot_down_by = "wingman" if from_wingman else "player"
            self._reward_whole_squad(enemy)
            burst = BurstEffect(position=enemy.center, color=burst_col)
            world.bursts.append(burst)
            if enemy.kind == "spiral" and world.take_missile_upgrade(enemy):
                burst.color, burst.duration = UPGRADE_FLASH_COLOR, UPGRADE_FLASH_TIME
            elif (
                enemy is not world.supply_carrier or world.stage_cleared
            ):  # That one falls apart into voxels on the spot
                burst.velocity = _wreck_velocity(enemy)
                self._add_enemy_wreck(enemy)
            world.count_kill(enemy, enemy.facing)
        elif enemy.kind != "springer":  # Shots pass through a gas bag without a trace until it bursts
            world.bursts.append(BurstEffect(position=enemy.center, duration=0.18, color=(0.55, 0.95, 1.0, 1.0)))

    def apply_damage_to_beacon(self, beacon: Beacon, *, damage: int, from_wingman: bool) -> None:
        world = self.world
        beacon.hp -= damage
        if beacon.hp <= 0:
            beacon.alive = False
            world.player.beacons_destroyed += 1
            world.add_score(200 if not from_wingman else 100, beacon.position, from_wingman=from_wingman)
            # Large enough to show around the rock
            burst = BurstEffect(position=beacon.position, duration=0.6, color=(1.0, 0.80, 0.30, 1.0))
            world.bursts.append(burst)
            if beacon is not world.supply_carrier or world.stage_cleared:
                burst.velocity = beacon.velocity
                self.add_beacon_wreck(beacon)
            world.count_kill(beacon, world.player.forward * -1.0)
        else:
            world.bursts.append(BurstEffect(position=beacon.position, duration=0.20, color=(0.55, 0.95, 1.0, 1.0)))

    def apply_damage_to_turret(self, turret: StationTurret, *, damage: int, from_wingman: bool) -> None:
        world = self.world
        turret.hp -= damage
        if turret.hp <= 0:
            turret.alive = False
            world.player.turrets_destroyed += 1
            pts = 340 if turret.is_heavy else 180
            world.add_score(pts if not from_wingman else pts // 2, turret.position, from_wingman=from_wingman)
            turret.shot_down_by = "wingman" if from_wingman else "player"
            self._reward_whole_squad(turret)
            world.bursts.append(BurstEffect(position=turret.position, color=(1.0, 0.58, 0.22, 1.0)))
            # The supply carrier falls apart into voxels, and the guns of the shaft drop down it in one piece
            falls_down = world.stage == "stronghold" and world.cover_layer_idx == 2  # noqa: PLR2004
            if not falls_down and (turret is not world.supply_carrier or world.stage_cleared):
                shape, foot, orientation, tint = turret_placement(turret)
                world.add_wreck(shape, foot, orientation, Vec3(0.0, 0.0, 0.0), tint=tint)
                world.fleet_stage.mount_last_wreck_on_hull(turret.cylinder_id, turret.split_piece_id)
            world.count_kill(turret, turret.normal)
        else:
            world.bursts.append(BurstEffect(position=turret.position, duration=0.18, color=(0.55, 0.95, 1.0, 1.0)))

    def apply_damage_to_boss_pod(self, pod: BossPod, *, damage: int, from_wingman: bool) -> None:
        """Hurt a part of a boss. The rules of the stages decide what follows when it is destroyed."""
        world = self.world
        boss = world.active_boss
        kind = boss.kind if boss is not None and boss.alive else None
        if boss is not None and boss.alive and (boss.waiting or boss.is_pod_shielded(pod)):
            world.bursts.append(BurstEffect(position=pod.position, duration=0.22, color=(0.42, 0.92, 1.0, 1.0)))
            world.events.append(WorldEvent("blocked", pan=world.sound_pan(pod.position)))
            return
        if boss is not None and kind == "moon_tower":
            world.moon_stage.apply_damage_to_tower_part(pod, boss, damage=damage, from_wingman=from_wingman)
            return

        pod.hp -= damage
        if pod.hp > 0:
            if boss is not None and kind == "asteroid_mining":
                world.asteroid_stage.update_mining_boss_hp(boss)
            world.bursts.append(BurstEffect(position=pod.position, duration=0.18, color=(0.55, 0.95, 1.0, 1.0)))
            return
        pod.alive = False
        world.player.kills += 1
        if boss is not None and kind == "asteroid_mining":
            world.asteroid_stage.destroy_mining_part(pod, boss, from_wingman=from_wingman)
        elif boss is not None and kind == "siege_mortar":
            world.planet_stage.destroy_mortar(pod, boss, from_wingman=from_wingman)
        elif boss is not None and kind == "beacon_carrier":
            world.space_stage.destroy_generator(pod, boss, from_wingman=from_wingman)
        else:
            world.stronghold_stage.destroy_stronghold_pod(pod, boss, from_wingman=from_wingman)

    def apply_damage_to_boss(self, boss: DomeBoss, *, damage: int, from_wingman: bool) -> None:
        world = self.world
        if not boss.alive:
            return
        if boss.waiting:
            world.bursts.append(BurstEffect(position=boss.position, duration=0.22, color=(0.42, 0.92, 1.0, 1.0)))
            world.events.append(WorldEvent("blocked", pan=world.sound_pan(boss.position)))
            return
        if boss.has_active_barrier:
            # Octahedral barrier absorbs hits to the core until all 6 vertex generators are destroyed
            world.bursts.append(BurstEffect(position=boss.position, duration=0.22, color=(0.42, 0.92, 1.0, 1.0)))
            world.events.append(WorldEvent("blocked", pan=world.sound_pan(boss.position)))
            return
        boss.hp = max(0, boss.hp - damage)
        if boss.hp <= 0:
            boss.alive = False
            world.player.kills += 1
            is_dome = boss.kind == "dome"
            world.add_score(
                1000 * (boss.layer_index + 1) if is_dome else 1500, boss.position, from_wingman=from_wingman
            )
            for pod in boss.pods:
                if pod.alive:
                    pod.alive = False
                    world.bursts.append(BurstEffect(position=pod.position, duration=0.50, color=(1.0, 0.60, 0.20, 1.0)))
                    if boss.kind == "dome":
                        world.stronghold_stage.add_stronghold_wreck(
                            "boss_pod", pod.position, world.facing_player_orientation(pod.position), worn_tint(pod)
                        )
            world.bursts.append(BurstEffect(position=boss.position, duration=0.65, color=(1.0, 0.35, 0.22, 1.0)))
            if boss.kind == "dome":
                world.stronghold_stage.add_stronghold_wreck(
                    STRONGHOLD_BOSS_SHAPES[boss.layer_index],
                    boss.position,
                    world.stronghold_stage.stronghold_boss_orientation(boss),
                    (1.0, 1.0, 1.0),
                )
            world.tower_strikes.clear()
            world.shaft_sweep = None

            if boss.kind == "beacon_carrier":
                world.space_stage.finish_mothership(boss)
            elif boss.kind == "asteroid_mining":
                world.asteroid_cleared = True
                world.asteroid_stage.clear_boss_rocks()
            elif boss.kind == "hull_parasite":
                world.fleet_stage.finish_fleet_boss(boss)
            elif boss.kind == "siege_mortar":
                world.planet_stage.finish_siege(boss)
            else:
                world.stronghold_stage.finish_layer()
        else:
            color = (0.55, 0.95, 1.0, 1.0) if not from_wingman else (0.55, 0.95, 0.72, 1.0)
            world.bursts.append(BurstEffect(position=boss.position, duration=0.18, color=color))

    def _add_enemy_wreck(self, enemy: Enemy) -> None:
        world = self.world
        shape = wreck_shape(enemy.kind)
        world.add_wreck(shape, enemy.position, enemy_orientation(enemy), _wreck_velocity(enemy))
        is_attached = (
            enemy.kind == "repair_bot"
            or (enemy.kind == "hatch_drone" and not enemy.hatch_launched)
            or (enemy.kind == "crab" and enemy.crab_state == "perched")
        )
        if is_attached:
            world.fleet_stage.mount_last_wreck_on_hull(enemy.host_cylinder_id, enemy.split_piece_id)

    def add_beacon_wreck(self, beacon: Beacon) -> None:
        world = self.world
        world.add_wreck(
            "beacon",
            beacon.position,
            beacon_orientation(beacon.spin),
            beacon.velocity,
            tint=LAUNCHED_BEACON_TINT if beacon.is_launched else (1.0, 1.0, 1.0),
        )
