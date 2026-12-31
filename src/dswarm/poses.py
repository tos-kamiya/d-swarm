# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""How the models of enemies, guns, and boss parts are placed, for drawing them and their wrecks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyglet.math import Mat4, Vec3

from dswarm.entities import SpringTrap
from dswarm.tuning import (
    CROSSFIRE_GUN_TINT,
    FLEET_BOSS_MODEL_SCALE,
    FLEET_BOSS_MOUNT_HEIGHT,
    STATION_TURRET_HEIGHT,
    WORN_TINT,
)
from dswarm.wreck import (
    flying_orientation,
    leech_orientation,
    mounted_orientation,
    perched_orientation,
)

if TYPE_CHECKING:
    from dswarm.entities import (
        BossPod,
        DomeBoss,
        Enemy,
        StationTurret,
    )


def enemy_orientation(enemy: Enemy) -> Mat4:
    """Return how the model of an enemy is turned, alive or as a wreck."""
    if isinstance(enemy, SpringTrap):
        stretched = Mat4.from_scale(Vec3(enemy.girth, enemy.stretch, enemy.girth))
        return perched_orientation(enemy.surface_normal, enemy.facing) @ stretched
    if (
        enemy.kind in ("repair_bot", "howitzer", "tank", "infantry")
        or (enemy.kind == "crab" and enemy.crab_state == "perched")
        or (enemy.kind == "hatch_drone" and not enemy.hatch_launched)
    ):
        return perched_orientation(enemy.surface_normal, enemy.facing)
    rolls = enemy.kind in ("spiral", "charger", "chain", "hatch_drone", "crab")
    return flying_orientation(enemy.facing, enemy.spin_angle if rolls else 0.0)


def worn_tint(pod: BossPod) -> tuple[float, float, float]:
    """Return the color of a boss part, which turns redder with the damage it has taken."""
    wear = 1.0 - max(0.0, pod.hp / max(1, pod.max_hp))
    r, g, b = (1.0 + (worn - 1.0) * wear for worn in WORN_TINT)
    return (r, g, b)


def tower_part_placement(pod: BossPod) -> tuple[Vec3, Mat4]:
    """Return where the model of a removable part of the laser tower stands and how it is turned and scaled."""
    if pod.pod_kind == "laser_cannon" and pod.vertex_index == 0:  # A larger one on top of the tower
        return pod.position - Vec3(0.0, 0.8, 0.0), Mat4.from_scale(Vec3(1.08, 1.08, 1.08))
    return pod.position, Mat4()


def turret_placement(turret: StationTurret) -> tuple[str, Vec3, Mat4, tuple[float, float, float]]:
    """Return the shape of a gun, where its model stands, how it is turned and scaled, and its tint."""
    plain = (1.0, 1.0, 1.0)
    if turret.is_heavy:
        tint = CROSSFIRE_GUN_TINT if turret.is_crossfire else plain
        return "heavy_turret", turret.pillar_base, mounted_orientation(turret.normal), tint
    if turret.is_cut_turret:
        return "small_turret", turret.pillar_base, mounted_orientation(turret.normal), plain
    scale = 1.25 if turret.cylinder_id != 0 or turret.host_pillar_id != 0 else 1.65
    foot = turret.position - turret.normal * STATION_TURRET_HEIGHT
    return "turret", foot, mounted_orientation(turret.normal, scale), plain


def leech_placement(boss: DomeBoss) -> tuple[Vec3, Mat4]:
    """Return where the model of the boss of the fleet stands on the hull, and how it is turned and scaled."""
    foot = boss.position - boss.surface_normal * FLEET_BOSS_MOUNT_HEIGHT
    return foot, leech_orientation(boss.surface_normal, boss.surface_forward, FLEET_BOSS_MODEL_SCALE)
