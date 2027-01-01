# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Simple simulated player for tuning difficulty: it sees threats late, misjudges some, and aims imprecisely."""

from __future__ import annotations

import csv
import math
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, TypeAlias

from dswarm.input import InputState
from dswarm.placement import closest_point_to_split_piece
from dswarm.planet import ballistic_position
from dswarm.tuning import (
    AIM_STICK_DEFLECT_X,
    AIM_STICK_DEFLECT_Y,
    LOCKON_FRAME_DIST,
    LOCKON_RADIUS,
    PLAYER_RADIUS,
    PLAYER_STRAFE_SPEED,
    SHAFT_SWEEP_CHARGE_TIME,
    SHAFT_SWEEP_FIRE_TIME,
    SHAFT_SWEEP_RADIUS,
    STAGE_ORDER,
    STATION_SPLIT_ROAD_HALF_WIDTH,
)
from dswarm.world import GameWorld

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from typing import TextIO

    from pyglet.math import Vec3

    from dswarm.entities import Enemy, StageId, StationTurret, TargetKind
    from dswarm.squadron import SquadronState

ThreatKey: TypeAlias = int | tuple[str, int]  # Never a memory address, or the play would not be repeatable
TargetKey: TypeAlias = "tuple[TargetKind, int]"

# Columns of the records of campaigns, which docs/difficulty.md describes
CAMPAIGN_COLUMNS = (
    "skill",
    "seed",
    "stage",
    "outcome",
    "seconds",
    "hp_at_start",
    "hp_at_end",
    "wingmen_start",
    "wingmen_end",
    "respawns",
    "repairs",
    "stage_score",
    "hp_before_repair",
    "squadron_bonus",
)

TIME_STEP = 1.0 / 30.0
STAGE_TIME_LIMIT = 420.0
LOOK_AHEAD_TIMES = (0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.25)
RIDGE_CLIMB_DISTANCE = 32.0
CROSSING_HIDING_DEPTH = 5.6  # From the middle of the crossing
TRIGGER_HOLD_TIME = 0.9  # The trigger is released now and then, which launches missiles
TRIGGER_RELEASE_TIME = 0.1
# Of a pilot who saves the missiles
CROWD_SIZE = 4  # Targets locked at once that are worth a salvo even if more of their squadron are left
MIXED_CROWD_SIZE = 3  # Targets of any kind locked at once that are worth one at a boss or with missiles to spare
BOSS_SALVO = 3  # Locks on the body of a boss that are worth one once no squadron is left to earn a bonus
CROWD_WAIT = 0.5  # Longest wait for more locks on a crowd
CROWD_PAUSE = 0.2  # Time without a new lock after which the salvo on a crowd is launched
BOSS_PAUSE = 0.6  # The same for a boss, longer than the interval of the locks on a single target
# How much easier a target seems if its squadron can still be shot down whole, and how much more the last one of many
SQUAD_PREFERENCE = 0.3
LAST_OF_SQUAD_PREFERENCE = 0.5


@dataclass(frozen=True, slots=True)
class PilotSkill:
    """Human limits of a simulated player."""

    name: str
    reaction_time: float  # Delay between seeing something and moving the stick (s)
    decision_interval: float  # Time between two decisions (s)
    miss_rate: float  # Share of the threats that go unnoticed
    aim_error: float  # Standard deviation of the aim stick
    danger_margin: float  # Extra distance kept from threats
    holds_still: bool = False  # Only holds the trigger down, without ever moving, aiming, or launching missiles
    saves_missiles: bool = False  # For whole squadrons and the bosses, and keeps to the laser otherwise


SKILLS: dict[str, PilotSkill] = {
    # Not a beginner but no player at all: shows whether a stage can be cleared from a safe spot (anchi in Japanese)
    "anchi": PilotSkill("anchi", 0.0, 0.0, 1.0, 0.0, 0.0, holds_still=True),
    "novice": PilotSkill("novice", 0.60, 0.30, 0.45, 0.16, 0.2),
    "average": PilotSkill("average", 0.45, 0.18, 0.20, 0.08, 0.6),
    "expert": PilotSkill("expert", 0.30, 0.10, 0.05, 0.03, 0.9),
    "ace": PilotSkill("ace", 0.27, 0.10, 0.05, 0.03, 0.9),  # An expert with slightly quicker reflexes
    "ace2": PilotSkill("ace2", 0.27, 0.10, 0.05, 0.03, 0.9, saves_missiles=True),
}


@dataclass(frozen=True, slots=True)
class Threat:
    """Something about to pass through the player's plane, in screen-plane coordinates relative to the path."""

    key: ThreatKey
    time: float  # Seconds until it reaches the player's plane
    u: float
    v: float
    radius: float
    duration: float  # Seconds it stays in the plane
    weight: float
    is_column: bool = False  # Blocks every height
    is_level: bool = False  # Blocks its height from wall to wall


@dataclass(slots=True)
class Squad:
    """Ships or guns that earn a bonus if all of them are shot down."""

    size: int = 0
    left: set[TargetKey] = field(default_factory=set)
    is_broken: bool = False  # One got away or rammed a ship

    @property
    def preference(self) -> float:
        """Return how much easier its members seem to a pilot who is after the bonus."""
        return SQUAD_PREFERENCE + LAST_OF_SQUAD_PREFERENCE * (1.0 - (len(self.left) - 1) / self.size)


def find_whole_squads(world: GameWorld) -> list[Squad]:
    """Return the squadrons that can still earn their bonus, including those that are yet to come."""
    squads: defaultdict[tuple[str, int, float], Squad] = defaultdict(Squad)
    members: Iterator[tuple[TargetKey, Enemy | StationTurret]] = chain(
        ((("enemy", enemy.enemy_id), enemy) for enemy in world.enemies),
        ((("turret", turret.turret_id), turret) for turret in world.turrets),
    )
    for key, member in members:
        squad_key = member.squad_key
        if squad_key is None:
            continue
        squad = squads[squad_key]
        squad.size += 1
        if member.alive:
            squad.left.add(key)
        elif not member.shot_down_by:
            squad.is_broken = True
    return [squad for squad in squads.values() if squad.size > 1 and squad.left and not squad.is_broken]


def _planar(world: GameWorld, position: Vec3) -> tuple[float, float, float]:
    """Return (distance ahead, u, v) of a world position."""
    p = world.player
    rel = position - p.world_pos
    return rel.dot(p.forward), p.u + rel.dot(p.right), p.v + rel.dot(p.up)


def find_threats(world: GameWorld, enemy_motion: dict[int, tuple[float, float, float]]) -> Iterator[Threat]:
    """Yield everything a player could see coming.

    enemy_motion holds the observed velocity of each enemy relative to the player as (ahead, u, v) per second.
    """
    p = world.player
    speed = p.speed
    for proj in world.projectiles:
        if proj.friendly:
            continue
        if proj.is_ballistic and proj.impact_point is not None:
            ahead, u, v = _planar(world, proj.impact_point)
            closing = -(proj.velocity - p.forward * speed).dot(p.forward)
            time = ahead / max(1.0, speed)
            if speed < 4.0:  # Hovering: follow the shell itself  # noqa: PLR2004
                shell_ahead = _planar(world, proj.position)[0]
                time = shell_ahead / closing if closing > 1.0 else -1.0
                _, u, v = _planar(world, ballistic_position(proj.position, proj.velocity, max(0.0, time)))
            if time > 0.0:
                yield Threat(("shot", proj.shot_id), time, u, v, proj.radius, 0.12, 4.0)
            continue
        ahead, u, v = _planar(world, proj.position)
        rel_velocity = proj.velocity - p.forward * speed
        closing = -rel_velocity.dot(p.forward)
        if ahead * closing <= 0.0 or abs(closing) <= 1.0:
            continue
        time = ahead / closing  # Also for a shot that catches up from behind
        yield Threat(
            ("shot", proj.shot_id),
            time,
            u + rel_velocity.dot(p.right) * time,
            v + rel_velocity.dot(p.up) * time,
            proj.radius,
            0.06,
            4.0 if proj.damage > 0 else 0.5,
        )
    for enemy in world.enemies:
        if enemy.alive and enemy.active and enemy.kind not in ("repair_bot", "howitzer", "bomber", "tank", "infantry"):
            ahead, u, v = _planar(world, enemy.position)
            motion_ahead, motion_u, motion_v = enemy_motion.get(enemy.enemy_id, (-speed, 0.0, 0.0))
            if ahead > 0.0 and motion_ahead < -1.0:
                time = -ahead / motion_ahead
                yield Threat(enemy.enemy_id, time, u + motion_u * time, v + motion_v * time, enemy.radius, 0.12, 3.0)
    for rock in world.boss_rocks:
        if rock.alive:
            ahead, u, v = _planar(world, rock.position)
            rel_velocity = rock.velocity - p.forward * speed
            closing = -rel_velocity.dot(p.forward)
            if ahead > 0.0 and closing > 1.0:
                time = ahead / closing
                yield Threat(
                    10_000 + rock.rock_id,
                    time,
                    u + rel_velocity.dot(p.right) * time,
                    v + rel_velocity.dot(p.up) * time,
                    rock.radius,
                    0.2,
                    4.0,
                )
    yield from _find_scenery(world)
    yield from _find_beams(world)


def _find_scenery(world: GameWorld) -> Iterator[Threat]:
    p = world.player
    speed = max(1.0, p.speed)
    for idx, obs in enumerate(world.obstacles):
        ahead, u, v = _planar(world, obs.position)
        half_width = obs.radius if obs.kind == "rock" else obs.half_extents.x * 1.3
        if -half_width < ahead < 50.0:  # noqa: PLR2004
            time = max(0.0, ahead - half_width) / speed
            yield Threat(20_000 + idx, time, u, v, half_width, 2.0 * half_width / speed, 2.0, obs.kind != "rock")
    for beacon in world.beacons:
        ahead, u, v = _planar(world, beacon.position)
        if beacon.alive and 0.0 < ahead < 50.0:  # noqa: PLR2004
            closing = speed - beacon.velocity.dot(p.forward)
            if closing > 1.0:
                yield Threat(25_000 + beacon.beacon_id, ahead / closing, u, v, beacon.radius, 0.1, 3.0)
    for meteor in world.meteors:
        if not meteor.active or meteor.passed:
            continue
        gap = meteor.s - p.s
        closing = max(1.0, speed - meteor.vel_s)
        if -meteor.radius < gap < meteor.radius + 45.0:
            time = max(0.0, gap - meteor.radius * 0.6) / closing
            u, v = meteor.u + meteor.vel_u * time, meteor.v + meteor.vel_v * time
            yield Threat(30_000 + meteor.meteor_id, time, u, v, meteor.radius, 1.2 * meteor.radius / closing, 2.0)
    if world.sweep_pause is not None:
        speed = world.stronghold_layers[world.stronghold_layer_idx].flight_speed  # About to set off again
    for pillar in world.cover_pillars:
        ahead, _, _ = _planar(world, pillar.base)
        radius = pillar.outer_radius
        if -radius < ahead < 30.0:  # noqa: PLR2004
            time = max(0.0, ahead - radius) / speed
            yield Threat(
                40_000 + pillar.pillar_id,
                time,
                pillar.u,
                0.0,
                radius,
                2.0 * radius / speed,
                2.0,
                is_column=True,
            )


def _find_beams(world: GameWorld) -> Iterator[Threat]:
    for strike in world.tower_strikes:
        if strike.age >= 0.0 and not strike.hit_player:
            _, u, v = _planar(world, strike.target_pos)
            time = max(0.0, strike.charge_duration - strike.age)
            yield Threat(50_000 + strike.strike_id, time, u, v, strike.radius, strike.fire_duration, 4.0)
    sweep = world.shaft_sweep
    if sweep is not None and not sweep.hit_player:
        for level, guns in enumerate(sweep.levels):
            time = sweep.time_to_fire(level)
            if -SHAFT_SWEEP_FIRE_TIME < time <= SHAFT_SWEEP_CHARGE_TIME:
                v = world.player.v + guns[0].pillar_base.y - world.player.world_pos.y
                left = SHAFT_SWEEP_FIRE_TIME + min(0.0, time)
                yield Threat(60_000 + level, max(0.0, time), 0.0, v, SHAFT_SWEEP_RADIUS, left, 4.0, is_level=True)
    blade = world.moon_blade_laser
    if blade is not None and not world.player_in_crater_cover and blade.trail_uv:
        u, v = blade.trail_uv[-1]
        prev_u, prev_v = blade.trail_uv[-2] if len(blade.trail_uv) > 1 else (u, v)
        for lead in (0, 5, 10):
            yield Threat(
                60_000 + lead,
                lead * TIME_STEP,
                u + (u - prev_u) * lead,
                v + (v - prev_v) * lead,
                blade.radius,
                0.2,
                4.0,
            )


def has_missiles_to_spare(world: GameWorld) -> bool:
    """Return True if some would be left after a full salvo. Near the capacity, saving more only stops the reload."""
    p = world.player
    return p.missiles_ready >= p.max_lockons + CROWD_SIZE


class SimulatedPilot:
    """Chooses stick and trigger input from what is visible, within the limits of a skill level."""

    def __init__(self, skill: PilotSkill, rng: random.Random) -> None:
        self.skill = skill
        self.rng = rng
        self._noticed: dict[ThreatKey, bool] = {}
        self._moves: deque[tuple[float, float, float]] = deque()  # (time to act, move_x, move_y)
        self._move = (0.0, 0.0)
        self._next_decision = 0.0
        self._aim_noise = (0.0, 0.0)
        self._target_id: object = None
        self._lock_count = 0
        self._last_lock = 0.0  # Time of the last new lock
        self._crowd_since: float | None = None
        self._release_until = 0.0
        self._seen_enemies: dict[int, tuple[float, float, float]] = {}
        self._enemy_motion: dict[int, tuple[float, float, float]] = {}

    def _observe_enemies(self, world: GameWorld) -> None:
        """Estimate how enemies move relative to the player from their last two positions."""
        seen: dict[int, tuple[float, float, float]] = {}
        self._enemy_motion = {}
        for enemy in world.enemies:
            if not (enemy.alive and enemy.active):
                continue
            now = _planar(world, enemy.position)
            before = self._seen_enemies.get(enemy.enemy_id)
            seen[enemy.enemy_id] = now
            if before is not None:
                # Offsets are measured from the flight path, so the player's own dodging does not count
                self._enemy_motion[enemy.enemy_id] = (
                    (now[0] - before[0]) / TIME_STEP,
                    (now[1] - before[1]) / TIME_STEP,
                    (now[2] - before[2]) / TIME_STEP,
                )
        self._seen_enemies = seen

    def poll(self, world: GameWorld) -> InputState:
        """Return the input for the next step."""
        if self.skill.holds_still:
            return InputState(fire=True, device_name=self.skill.name)
        now = world.elapsed
        self._observe_enemies(world)
        if now >= self._next_decision:
            self._next_decision = now + self.skill.decision_interval
            move_x, move_y = self._choose_move(world)
            self._moves.append((now + self.skill.reaction_time, move_x, move_y))
            self._aim_noise = (self.rng.gauss(0.0, self.skill.aim_error), self.rng.gauss(0.0, self.skill.aim_error))
        while self._moves and self._moves[0][0] <= now:
            _, move_x, move_y = self._moves.popleft()
            self._move = (move_x, move_y)
        aim = self._choose_aim(world)
        if self.skill.saves_missiles:
            fire = self._holds_trigger(world)
        else:
            fire = now % (TRIGGER_HOLD_TIME + TRIGGER_RELEASE_TIME) < TRIGGER_HOLD_TIME
        return InputState(
            move_x=self._move[0],
            move_y=self._move[1],
            aim_x=aim[0],
            aim_y=aim[1],
            fire=fire,
            device_name=self.skill.name,
        )

    def _holds_trigger(self, world: GameWorld) -> bool:
        """Hold the trigger for the laser, and let go of it once the locks on a squadron or a boss are complete."""
        now = world.elapsed
        if now < self._release_until:
            return False
        locks = world.locked_targets
        if len(locks) > self._lock_count:
            self._last_lock = now
        self._lock_count = len(locks)
        is_boss = any(lock.target_kind in ("boss", "boss_pod") for lock in locks)
        is_crowd = self._is_worth_a_salvo(world, is_boss=is_boss)
        if not is_crowd:
            self._crowd_since = None
        elif self._crowd_since is None:
            self._crowd_since = now
        if not (is_crowd or is_boss) or world.player.missile_cooldown > 0.0:
            return True
        pause = now - self._last_lock
        is_complete = (
            len(locks) >= world.player.max_lockons
            or (is_boss and pause >= BOSS_PAUSE)
            or (
                len(locks) >= BOSS_SALVO
                and all(lock.target_kind == "boss" for lock in locks)
                and not find_whole_squads(world)
            )
            or (self._crowd_since is not None and (pause >= CROWD_PAUSE or now - self._crowd_since >= CROWD_WAIT))
        )
        if is_complete:
            self._release_until = now + TRIGGER_RELEASE_TIME
            self._lock_count = 0
            self._crowd_since = None
        return not is_complete

    @staticmethod
    def _is_worth_a_salvo(world: GameWorld, *, is_boss: bool) -> bool:
        """Return True if the locks finish off a squadron or hit many of it.

        At a boss or with missiles to spare, a few targets of any kind are enough.
        """
        locked = {lock.key for lock in world.locked_targets}
        # Those that a missile already flies to need no other one
        chased = {(missile.target_kind, missile.target_id) for missile in world.missiles}
        fresh = locked - chased
        if not fresh:
            return False
        if len(fresh) >= MIXED_CROWD_SIZE and (is_boss or has_missiles_to_spare(world)):
            return True
        if is_boss:
            return False
        for squad in find_whole_squads(world):
            hits = len(squad.left & fresh)
            if hits >= CROWD_SIZE or (hits > 0 and squad.left <= locked | chased):
                return True
        return False

    def _notices(self, key: ThreatKey) -> bool:
        if key not in self._noticed:
            self._noticed[key] = self.rng.random() >= self.skill.miss_rate
        return self._noticed[key]

    def _pending_shift(self, now: float, duration: float) -> tuple[float, float]:
        """Return the stick deflection summed over a time to come, from the moves that were already decided on."""
        move_x, move_y = self._move
        u = v = begin = 0.0
        for act_time, next_x, next_y in self._moves:
            end = min(duration, max(begin, act_time - now))
            u += move_x * (end - begin)
            v += move_y * (end - begin)
            begin, move_x, move_y = end, next_x, next_y
        return u + move_x * (duration - begin), v + move_y * (duration - begin)

    def _choose_move(self, world: GameWorld) -> tuple[float, float]:
        """Pick the stick direction whose predicted course comes least close to the noticed threats."""
        p = world.player
        if world.room_sweep is not None:
            return self._seek_cover(world)
        crossing = world.fleet_stage.crossing
        road = world.fleet_stage.crossfire_road
        if crossing is not None and road is not None and self._notices(("crossfire", world.fleet_stage.crossfire_turn)):
            return self._leave_road(world, road)
        threats = [
            t
            for t in find_threats(world, self._enemy_motion)
            if t.time < LOOK_AHEAD_TIMES[-1] + 0.2 and self._notices(t.key)
        ]
        frame_u, frame_v = self._corridor(world)
        # The rows of guns on the last two ships of the fleet, out of whose sight it is best to stay
        gun_rows = {
            (ship.cylinder_id, t.base_angle): ship
            for ship in world.fleet_stage.finale_ships()
            if self._notices(("gun rows", ship.cylinder_id * 1000 + int(world.elapsed / 2.5)))
            for t in world.turrets
            if t.alive and t.cylinder_id == ship.cylinder_id
        }
        home_v = 0.0
        home_weight = 0.004
        if world.stage == "moon" and not world.moon_boss_engaged:
            # Stay low in the shadow of the crater rims, and climb only to clear the next one
            wall = p.obstacle_ahead_hit
            near_wall = wall is not None and wall.distance < RIDGE_CLIMB_DISTANCE
            home_v = 4.5 if near_wall else -3.5
            home_weight = 0.03 if near_wall or world.moon_tower_active else 0.008
        # The moves already decided on keep acting until the reaction time has passed
        reaction = self.skill.reaction_time
        shifts = [(t, *self._pending_shift(world.elapsed, min(t, reaction))) for t in LOOK_AHEAD_TIMES]
        best_cost = math.inf
        best = (0.0, 0.0)
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (0.7, -0.7), (-0.7, 0.7), (-0.7, -0.7)):
            cost = 0.02 * math.hypot(dx, dy)
            for time, shift_u, shift_v in shifts:
                steer = max(0.0, time - reaction)
                u = p.u + (shift_u + dx * steer) * PLAYER_STRAFE_SPEED
                v = p.v + (shift_v + dy * steer) * PLAYER_STRAFE_SPEED
                u = max(-frame_u, min(frame_u, u))
                v = max(-frame_v, min(frame_v, v))
                cost += home_weight * math.hypot(u, v - home_v)
                if crossing is not None:
                    cost += sum(
                        closest_point_to_split_piece(piece, u, v)[0] < PLAYER_RADIUS + 0.5 * self.skill.danger_margin
                        for piece in world.station_split_pieces
                    )
                cost += 0.4 * sum(
                    world.fleet_stage.row_sees(ship, angle, u, v, time) for (_, angle), ship in gun_rows.items()
                )
                for threat in threats:
                    if not (threat.time - 0.12 <= time <= threat.time + threat.duration + 0.12):
                        continue
                    dist = math.hypot(
                        0.0 if threat.is_level else u - threat.u, 0.0 if threat.is_column else v - threat.v
                    )
                    clear = threat.radius + PLAYER_RADIUS + self.skill.danger_margin
                    if dist < clear:
                        cost += threat.weight * (1.2 - dist / clear)
            if cost < best_cost:
                best_cost = cost
                best = (dx, dy)
        return best

    @staticmethod
    def _corridor(world: GameWorld) -> tuple[float, float]:
        """Return how far the player can move from the flight path."""
        if world.stage in ("space", "asteroid", "fleet"):
            return 7.0, 7.0
        return (12.0 if world.stage == "stronghold" else 9.0), 5.2

    def _seek_cover(self, world: GameWorld) -> tuple[float, float]:
        """Move into the shadow that the nearest pillar ahead casts as seen from the boss."""
        p = world.player
        boss = world.active_boss
        if boss is None or world.sheltering_pillar_id or not self._notices(70_000 + int(world.elapsed / 4.0)):
            return (0.0, 0.0)
        boss_ahead, boss_u, _ = _planar(world, boss.position)
        best: float | None = None
        for pillar in world.cover_pillars:
            ahead, pillar_u, _ = _planar(world, pillar.base)
            if not (pillar.radius < ahead < boss_ahead - 4.0):
                continue
            shadow_u = boss_u + (pillar_u - boss_u) * boss_ahead / (boss_ahead - ahead)
            if abs(shadow_u) < 12.0 and (best is None or abs(shadow_u - p.u) < abs(best - p.u)):  # noqa: PLR2004
                best = shadow_u
        if best is None:
            return (0.0, 0.0)
        return (max(-1.0, min(1.0, (best - p.u) * 0.5)), 0.0)

    def _leave_road(self, world: GameWorld, road: int) -> tuple[float, float]:
        """Move out of the road of the crossing that is about to be swept, around the corner into the other one."""
        # Where the moves already decided on lead to
        shift_u, shift_v = self._pending_shift(world.elapsed, self.skill.reaction_time)
        frame_u, frame_v = self._corridor(world)
        u = max(-frame_u, min(frame_u, world.player.u + shift_u * PLAYER_STRAFE_SPEED))
        v = max(-frame_v, min(frame_v, world.player.v + shift_v * PLAYER_STRAFE_SPEED))
        depth, across = (v, u) if road == 0 else (u, v)
        reach = PLAYER_STRAFE_SPEED * max(TIME_STEP, self.skill.decision_interval)
        goal = math.copysign(CROSSING_HIDING_DEPTH, depth)
        # The corner is in the way until the player is back in the middle
        inside = abs(across) < STATION_SPLIT_ROAD_HALF_WIDTH - PLAYER_RADIUS
        ahead = max(-1.0, min(1.0, (goal - depth) / reach)) if inside else 0.0
        aside = max(-1.0, min(1.0, -across / reach))
        return (aside, ahead) if road == 0 else (ahead, aside)

    def _targets(self, world: GameWorld) -> Iterator[tuple[object, Vec3]]:
        for enemy in world.enemies:
            if enemy.alive and enemy.active and enemy.kind not in ("repair_bot", "tank", "infantry"):
                if enemy.kind == "springer" and (
                    not 0.0 < enemy.s - world.player.s < 120.0  # noqa: PLR2004
                    or world.moon_stage.is_behind_terrain(enemy.center)
                ):
                    continue
                yield ("enemy", enemy.enemy_id), enemy.center
        for turret in world.turrets:
            if turret.alive and world.weapons.is_turret_visible_to_player(turret):
                yield ("turret", turret.turret_id), turret.position
        for beacon in world.beacons:
            if beacon.alive:
                yield ("beacon", beacon.beacon_id), beacon.position
        for rock in world.boss_rocks:
            if rock.alive:
                yield ("rock", rock.rock_id), rock.position
        boss = world.active_boss
        if boss is not None and boss.alive and not boss.is_approaching:
            for pod in boss.pods:
                if pod.alive and not boss.is_pod_shielded(pod):
                    yield ("pod", pod.pod_id), pod.position
            if world.weapons.is_boss_core_targetable(boss):
                yield "boss", boss.position

    def _choose_aim(self, world: GameWorld) -> tuple[float, float]:
        """Point the aim stick at the easiest target, staying with the current one while possible.

        A pilot who saves missiles is after the bonus for whole squadrons, most of all when few ships are left of one.
        """
        p = world.player
        preferences: dict[object, float] = {}
        if self.skill.saves_missiles:
            preferences = {key: squad.preference for squad in find_whole_squads(world) for key in squad.left}
        best_cost = math.inf
        best = (0.0, 0.0)
        best_id: object = None
        spots: list[tuple[float, float]] = []
        squad_spots: list[tuple[float, float]] = []
        for target_id, position in self._targets(world):
            rel = position - p.world_pos
            ahead = rel.dot(p.forward)
            if not (6.0 < ahead < 120.0):  # noqa: PLR2004
                continue
            stick_x = rel.dot(p.right) / ahead / AIM_STICK_DEFLECT_X
            stick_y = rel.dot(p.up) / ahead / AIM_STICK_DEFLECT_Y
            if abs(stick_x) > 1.1 or abs(stick_y) > 1.1:  # noqa: PLR2004
                continue
            spots.append((stick_x, stick_y))
            if target_id in preferences:
                squad_spots.append((stick_x, stick_y))
            cost = ahead / 60.0 + math.hypot(stick_x, stick_y) - (0.6 if target_id == self._target_id else 0.0)
            cost -= preferences.get(target_id, 0.0)
            carrier = world.supply_carrier
            if carrier is not None and p.hp < p.max_hp and (carrier.position - position).length() < 1.0:
                cost -= 1.0  # Shoot the supply carrier first
            if cost < best_cost:
                best_cost, best, best_id = cost, (stick_x, stick_y), target_id
        self._target_id = best_id
        if best_id is None:
            return (0.0, 0.0)
        if self.skill.saves_missiles and p.missiles_ready >= CROWD_SIZE:
            crowd = self._find_crowd(world, squad_spots)
            if crowd is None and has_missiles_to_spare(world):
                crowd = self._find_crowd(world, spots)
            best = crowd or best
        return (
            max(-1.0, min(1.0, best[0] + self._aim_noise[0])),
            max(-1.0, min(1.0, best[1] + self._aim_noise[1])),
        )

    def _find_crowd(self, world: GameWorld, spots: list[tuple[float, float]]) -> tuple[float, float] | None:
        """Return the middle of the most targets that fit into the lock-on circle, or None if they are too few."""
        distance = LOCKON_FRAME_DIST + (world.camera.position - world.player.world_pos).length()
        reach = LOCKON_RADIUS / distance
        best: list[tuple[float, float]] = []
        for x, y in spots:
            group = [
                (other_x, other_y)
                for other_x, other_y in spots
                if math.hypot((other_x - x) * AIM_STICK_DEFLECT_X, (other_y - y) * AIM_STICK_DEFLECT_Y) <= reach
            ]
            if len(group) > len(best):
                best = group
        if len(best) < CROWD_SIZE:
            return None
        return sum(x for x, _ in best) / len(best), sum(y for _, y in best) / len(best)


@dataclass(frozen=True, slots=True)
class StageResult:
    """Outcome of one simulated stage."""

    stage: StageId
    skill: str
    seed: int
    cleared: bool
    time: float
    hp_at_clear: int
    wingmen_left: int
    repaired: bool
    score: int
    kills: int
    damage_by_source: dict[str, int]
    collision_damage: int
    attack_damage: int
    squadron: SquadronState  # At the end, after a repair
    is_lost: bool  # Shot down without a wingman left. Neither this nor cleared: out of time
    hp_at_start: int
    wingmen_at_start: int
    squadron_bonus: int  # Included in the score

    @property
    def respawns(self) -> int:
        """Return how many wingmen have replaced the destroyed ship."""
        return self.wingmen_at_start - self.wingmen_left - int(self.repaired)

    @property
    def total_damage(self) -> int:
        return self.collision_damage + self.attack_damage


def simulate_stage(
    stage: StageId,
    skill: PilotSkill,
    seed: int,
    *,
    squadron: SquadronState | None = None,
    invincible: bool = False,
    time_limit: float = STAGE_TIME_LIMIT,
) -> StageResult:
    """Play one stage from its start until it is cleared and debriefed, failed, or out of time."""
    world = GameWorld(stage=stage, squadron=squadron, seed=seed)
    world.invincible = invincible
    hp_at_start, wingmen_at_start = world.player.hp, world.wingmen_left
    pilot = SimulatedPilot(skill, random.Random(f"{stage}-{skill.name}-{seed}"))  # noqa: S311
    clear_time = time_limit
    while world.elapsed < time_limit and not world.mission_failed:
        world.update(TIME_STEP, pilot.poll(world))
        if world.debrief is not None:
            clear_time = min(clear_time, world.elapsed - world.debrief.age)
            if world.debrief.is_ready_for_next_stage:
                break
    damage = Counter[str]()
    by_cause = Counter[str]()
    for event in world.damage_log:
        damage[event.source] += event.amount
        by_cause[event.cause] += event.amount
    debrief = world.debrief
    return StageResult(
        stage=stage,
        skill=skill.name,
        seed=seed,
        cleared=debrief is not None,
        time=clear_time if debrief is not None else world.elapsed,
        hp_at_clear=debrief.hp_at_clear if debrief is not None else 0,
        wingmen_left=world.wingmen_left,
        repaired=debrief is not None and debrief.repaired,
        score=world.stage_score,
        kills=world.player.kills,
        damage_by_source=dict(damage),
        collision_damage=by_cause["collision"],
        attack_damage=by_cause["attack"],
        squadron=world.squadron_after_stage(),
        is_lost=world.mission_failed,
        hp_at_start=hp_at_start,
        wingmen_at_start=wingmen_at_start,
        squadron_bonus=world.squadron_bonus,
    )


def simulate_campaign(skill: PilotSkill, seed: int) -> list[StageResult]:
    """Play the stages in order with carried-over HP, wingmen, and score until one is failed."""
    results: list[StageResult] = []
    squadron: SquadronState | None = None
    for stage in STAGE_ORDER:
        result = simulate_stage(stage, skill, seed, squadron=squadron)
        results.append(result)
        if not result.cleared:
            break
        squadron = result.squadron
    return results


def write_campaigns(file: TextIO, campaigns: Iterable[list[StageResult]]) -> None:
    """Write a table with a row for each stage of the campaigns, by skill and seed."""
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(CAMPAIGN_COLUMNS)
    for campaign in sorted(campaigns, key=lambda results: (results[0].skill, results[0].seed)):
        for r in campaign:
            writer.writerow(
                (
                    r.skill,
                    r.seed,
                    r.stage,
                    "clear" if r.cleared else "lost" if r.is_lost else "timeout",
                    round(r.time, 2),
                    r.hp_at_start,
                    r.squadron.hp,
                    r.wingmen_at_start,
                    r.wingmen_left,
                    r.respawns,
                    int(r.repaired),
                    r.score,
                    r.hp_at_clear,
                    r.squadron_bonus,
                )
            )
