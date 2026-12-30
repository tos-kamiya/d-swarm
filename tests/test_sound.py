# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import io
import math
import sys
import wave
from array import array
from importlib.resources import files
from unittest.mock import patch

import pyglet
import pytest
from pyglet.math import Vec3

from dswarm import ending, opening
from dswarm.entities import RoomSweep, StageId, TowerLaserStrike, WorldEvent
from dswarm.input import InputState
from dswarm.sound import (
    SOUND_NAMES,
    SilentSpeaker,
    SoundEffects,
    _panned_source,
    open_speaker,
    pan_gains,
    widen_stereo,
)
from dswarm.world import GameWorld

FRAME = 1 / 60


class Heard(SilentSpeaker):
    """Notes the sounds instead of playing them."""

    def __init__(self) -> None:
        self.sounds: list[tuple[str, float]] = []
        self.pans: list[tuple[str, float]] = []
        self.loop = 0.0
        self.beam = 0.0
        self.beam_pan = 0.0
        self.jet = 0.0
        self.effects = SoundEffects(self)

    def play(self, name: str, volume: float, pan: float = 0.0) -> None:
        self.sounds.append((name, volume))
        self.pans.append((name, pan))

    def set_loop(self, name: str, volume: float, pan: float = 0.0) -> None:
        if name == "boss_beam":
            self.beam = volume
            self.beam_pan = pan
            return
        if name == "thruster":
            self.jet = volume
            return
        assert name == "entry"
        self.loop = volume

    def names(self, *events: WorldEvent, has_air: bool = False, frames: int = 1) -> list[str]:
        self.sounds.clear()
        self.effects.update(events, FRAME, has_air=has_air)
        for _ in range(frames - 1):
            self.effects.update((), FRAME, has_air=has_air)
        return [name for name, _ in self.sounds]


@pytest.mark.parametrize("name", SOUND_NAMES)
def test_every_sound_is_in_the_package(name: str) -> None:
    data = (files("dswarm") / "assets" / f"{name}.wav").read_bytes()
    with wave.open(io.BytesIO(data)) as sound:
        assert (sound.getnchannels(), sound.getsampwidth(), sound.getframerate()) == (1, 2, 44100)
        assert sound.getnframes() > 0


def test_enemies_explode_audibly_only_in_air() -> None:
    heard = Heard()
    assert heard.names(WorldEvent("kill"), has_air=True) == ["blast"]
    assert heard.names(frames=10) == []
    assert heard.names(WorldEvent("kill"), has_air=False) == ["kill"]
    assert heard.names(WorldEvent("loss"), has_air=False) == ["loss"]


def test_barriers_and_bosses_are_heard_only_in_air() -> None:
    heard = Heard()
    assert heard.names(WorldEvent("blocked"), WorldEvent("blocked"), has_air=True) == ["shield"]
    assert heard.names(WorldEvent("boss_kill"), has_air=True) == ["boom"]
    assert heard.names(frames=10) == []
    assert heard.names(WorldEvent("blocked")) == []
    assert heard.names(WorldEvent("boss_kill")) == ["kill"]


def test_the_end_of_a_boss_is_an_event_of_its_own() -> None:
    world = GameWorld(stage="stronghold")
    boss = world.active_boss
    assert boss is not None
    boss.waiting = True
    world.damage.damage_target(boss, damage=1, from_wingman=False)
    assert [e.kind for e in world.events] == ["blocked"]
    world.events.clear()
    boss.waiting = False
    boss.hp = 1
    for pod in boss.pods:
        pod.alive = False
    world.damage.damage_target(boss, damage=1, from_wingman=False)
    assert [e.kind for e in world.events] == ["boss_kill"]


def test_the_alarm_warns_of_each_sweep_when_it_starts_to_charge() -> None:
    world = GameWorld(stage="stronghold", seed=1)
    world.invincible = True
    alarms = 0
    while alarms < 2 and world.elapsed < 60.0:
        before = world.room_sweep
        world.update(FRAME, InputState())
        alarm = "alarm" in [e.kind for e in world.events]
        assert alarm == (world.room_sweep is not None and before is None)
        alarms += alarm
    assert alarms == 2
    assert Heard().names(WorldEvent("alarm")) == ["alarm"]


def test_kills_at_once_share_a_sound() -> None:
    assert Heard().names(WorldEvent("kill"), WorldEvent("kill"), has_air=True) == ["blast"]
    assert Heard().names(WorldEvent("kill"), WorldEvent("kill"), has_air=False) == ["kill"]


def test_locks_at_once_are_heard_one_by_one() -> None:
    heard = Heard()
    assert heard.names(WorldEvent("lock", 3)) == ["lock"]
    assert heard.names(frames=30) == ["lock", "lock"]


def test_a_salvo_has_a_snap_for_each_missile() -> None:
    heard = Heard()
    assert heard.names(WorldEvent("lock", 4)) == ["lock"]
    assert heard.names(WorldEvent("missile", 4), frames=30) == ["missile_4"]


def test_lasers_take_turns() -> None:
    names = Heard().names(*[WorldEvent("laser")] * 5)
    assert names == ["laser_1", "laser_2", "laser_3", "laser_4", "laser_1"]


def test_mute() -> None:
    heard = Heard()
    heard.effects.muted = True
    assert heard.names(WorldEvent("hit")) == []
    heard.effects.muted = False
    assert heard.names(WorldEvent("hit")) == ["hit"]


def test_the_game_goes_on_without_an_audio_device() -> None:
    with patch("dswarm.sound.Speaker", side_effect=OSError):
        open_speaker().play("hit", 1.0)


def test_air_is_only_near_the_planet_and_in_the_stronghold() -> None:
    assert not any(GameWorld(stage=stage).has_air for stage in ("space", "asteroid", "moon", "fleet"))
    assert GameWorld(stage="stronghold").has_air
    world = GameWorld(stage="planet")
    assert not world.has_air  # Still in orbit
    world.player.world_pos = world.player.world_pos * 0.0
    assert world.has_air


def test_the_entry_roars_as_strongly_as_it_shakes() -> None:
    heard = Heard()

    def loop_after(seconds: float, roar: float) -> float:
        for _ in range(round(seconds / FRAME)):
            heard.effects.update((), FRAME, has_air=True, roar=roar)
        return heard.loop

    assert loop_after(1.0, 0.0) == 0.0
    assert 0.0 < loop_after(FRAME, 1.0) < 0.1  # Without a click
    full = loop_after(1.0, 1.0)
    assert loop_after(1.0, 0.5) == pytest.approx(0.5 * full)
    heard.effects.hush()
    assert heard.loop == 0.0
    assert loop_after(1.0, 1.0) == pytest.approx(full)
    heard.effects.muted = True
    assert loop_after(FRAME, 1.0) == 0.0


def test_events_last_for_one_frame() -> None:
    world = GameWorld(stage="space")
    world.damage_player("test")
    assert [e.kind for e in world.events] == ["hit"]
    world.player.invuln_timer = 0.0
    world.player.hp = 1
    world.update(FRAME, InputState())
    assert "hit" not in [e.kind for e in world.events]
    world.damage_player("test")
    assert world.events[-1].kind == "loss"


def test_only_kills_are_reported_in_space() -> None:
    world = GameWorld(stage="space")
    enemy = world.enemies[0]
    enemy.kind, enemy.hp = "flank", 2
    world.damage.damage_target(enemy, damage=1, from_wingman=False)
    assert not world.events
    world.damage.damage_target(enemy, damage=1, from_wingman=False)
    assert [e.kind for e in world.events] == ["kill"]


def test_launch_sounds_follow_only_the_player() -> None:
    heard = Heard()
    with patch.object(heard, "movie") as movie:
        heard.effects.launch(opening.LAUNCHES[1])
        cues = movie.call_args.args[1]
        assert [(start, name) for start, name, _ in cues if name != "boost"] == [
            (3.3, "lift"),
            (opening.LAUNCHES[0], "rail"),
        ]


def test_escape_sounds_follow_the_collapse() -> None:
    heard = Heard()
    with patch.object(heard, "movie") as movie:
        heard.effects.homeward(ending.HALL_CUT, ending.orbit_time(()))
        cues = movie.call_args.args[1]
        impacts = [start for start, name, _ in cues if name == "collapse"]
        assert ending.DOME_CUT < impacts[0] < ending.HALL_CUT < impacts[1] < ending.PLAIN_CUT
        assert any(start == ending.ERUPTION and name == "eruption" for start, name, _ in cues)


def test_movie_burn_and_silence() -> None:
    heard = Heard()
    with patch.object(heard, "movie") as movie:
        heard.effects.launch(opening.DASH)
        assert (opening.DASH - 0.4, "boost", 0.8) in movie.call_args.args[1]
        for slots in ((), (1,)):
            leave = ending.orbit_time(slots)
            heard.effects.homeward(leave, leave)
            assert (leave - 0.4, "boost", 0.8) in movie.call_args.args[1]
        heard.effects.hush()
        assert movie.call_args.args[1] == ()
        heard.effects.muted = True
        heard.effects.launch(opening.DASH)
        assert movie.call_args.args[1] == ()


@pytest.mark.parametrize("has_air", [False, True])
def test_collision_and_attack_have_distinct_hull_sounds(*, has_air: bool) -> None:
    world = GameWorld(stage="space")
    world.damage_player_by_collision("wall")
    world.damage_player("laser")
    assert Heard().names(*world.events, has_air=has_air) == ["scrape", "hit"]


def test_impacts_in_air_are_grouped_and_do_not_replace_explosions() -> None:
    world = GameWorld(stage="stronghold")
    boss = world.active_boss
    assert boss is not None
    boss.waiting = False
    for pod in boss.pods:
        pod.alive = False
    boss.hp = 3
    for _ in range(3):
        world.damage.damage_target(boss, damage=1, from_wingman=False)
    assert [event.kind for event in world.events] == ["impact", "impact", "boss_kill"]
    heard = Heard()
    assert heard.names(*world.events, has_air=True) == ["impact", "boom"]
    heard.names(frames=10)
    assert heard.names(WorldEvent("impact")) == []
    assert heard.names(WorldEvent("impact"), has_air=True) == ["impact"]


@pytest.mark.parametrize(
    "control", [InputState(move_x=1), InputState(move_y=1), InputState(aim_x=1), InputState(aim_y=1)]
)
@pytest.mark.parametrize("stage", ["space", "asteroid", "moon", "fleet"])
def test_jets_follow_control_changes_and_fall_silent_when_steady(control: InputState, stage: StageId) -> None:
    world = GameWorld(stage=stage)
    heard = Heard()

    def fly(inp: InputState) -> float:
        world.update(FRAME, inp)
        heard.effects.update(world.events, FRAME, has_air=False, jet_rate=world.jet_rate)
        return heard.jet

    assert fly(InputState()) == 0.0
    assert max(fly(control) for _ in range(10)) > 0.0
    for _ in range(60):
        fly(control)
    assert heard.jet == 0.0
    assert max(fly(InputState()) for _ in range(10)) > 0.0
    heard.effects.hush()
    assert heard.jet == 0.0
    heard.effects.muted = True
    assert fly(control) == 0.0


@pytest.mark.parametrize("stage", ["planet", "stronghold"])
def test_control_jets_are_silent_over_the_planet(stage: StageId) -> None:
    world = GameWorld(stage=stage)
    world.update(FRAME, InputState(move_x=1))
    assert world.jet_rate == 0.0


@pytest.mark.parametrize("stage", ["space", "asteroid", "moon", "fleet", "planet", "stronghold"])
def test_engine_runs_only_after_entry_and_in_the_stronghold(stage: StageId) -> None:
    world = GameWorld(stage=stage)
    assert world.hover_power == (1.0 if stage == "stronghold" else 0.0)
    if stage == "planet":
        world.player.s = world.entry_end_s
        world.update(FRAME, InputState())
        assert world.hover_power == 1.0
    world.respawn_timer = 1.0
    assert world.hover_power == 0.0
    world.respawn_timer = 0.0
    world.mission_failed = True
    assert world.hover_power == 0.0


def test_engines_fade_in_as_the_roar_of_the_entry_dies_away() -> None:
    world = GameWorld(stage="planet")
    world.invincible = True
    powers = []
    while world.player.s < world.entry_end_s:
        world.update(1.0 / 30.0, InputState())
        powers.append(world.hover_power)
        if world.altitude < 3000.0:
            assert max(world.hover_power, world.turbulence) > 0.3  # Never silent
    assert powers[0] == 0.0
    assert powers == sorted(powers)
    assert sum(0.0 < power < 1.0 for power in powers) > 2 * 30
    assert powers[-1] == 1.0


def test_hover_is_steady_and_resumes_after_pause() -> None:
    heard = Heard()
    heard.effects.update([], FRAME, has_air=False, jet_rate=2.0)
    full = heard.jet
    heard.effects.hush()
    for _ in range(60):
        heard.effects.update([], FRAME, has_air=False, hover=1.0)
    assert heard.jet == pytest.approx(full)  # As loud as the jets in space at their loudest
    heard.effects.hush()
    assert heard.jet == 0.0
    heard.effects.update([], FRAME, has_air=False, hover=1.0)
    assert 0 < heard.jet < full
    heard.effects.update([], 0.5, has_air=False)
    assert heard.jet == 0.0


def test_boss_beam_follows_firing_and_stops_on_pause() -> None:
    heard = Heard()
    world = GameWorld(stage="stronghold")

    def volume(dt: float = FRAME) -> float:
        heard.effects.update([], dt, has_air=world.has_air, boss_beam=world.boss_beam_active)
        return heard.beam

    world.room_sweep = RoomSweep()
    assert volume() == 0
    world.room_sweep.beams.append((Vec3(), Vec3(1, 0, 0)))
    full = volume()
    assert full > 0
    world.room_sweep = None
    assert 0 < volume() < full
    assert volume(0.3) == 0
    strike = TowerLaserStrike(1, Vec3(), Vec3(), 0, 0, 0)
    world.tower_strikes.append(strike)
    assert volume() == 0
    strike.age = strike.charge_duration
    assert volume() == pytest.approx(full)
    heard.effects.hush()
    assert heard.beam == 0
    heard.effects.muted = True
    assert volume() == 0
    heard.effects.muted = False
    strike.source_turret_id = 1
    assert volume() == pytest.approx(full)
    strike.age = strike.charge_duration + strike.fire_duration
    assert volume(0.3) == 0


def test_planet_ballistic_launches_have_distinct_sounds_and_group_salvos() -> None:
    heard = Heard()
    # Silent without air
    heard.effects.update([WorldEvent("mortar"), WorldEvent("bomb"), WorldEvent("siege_mortar")], FRAME, has_air=False)
    assert heard.sounds == []

    # Simultaneous curtain shells collapse into one sound, and a later row plays again
    heard.effects.update([WorldEvent("siege_mortar")] * 4, FRAME, has_air=True)
    assert [name for name, _ in heard.sounds] == ["siege_mortar"]
    heard.effects.update([WorldEvent("mortar")], 0.1, has_air=True)
    heard.effects.update([WorldEvent("bomb")], 0.1, has_air=True)
    assert [name for name, _ in heard.sounds] == ["siege_mortar", "mortar", "bomb"]

    # Check the actual PlanetStage emitters produce the right event kinds
    world = GameWorld(stage="planet")
    bomber = next(e for e in world.enemies if e.kind == "bomber")
    world.player.s = bomber.s - 46.0
    world.player.world_pos = world.rail.sample(world.player.s).to_world(0.0, 0.0)
    bomber.entry_t = 1.0
    bomber.fire_timer = 0.0
    world.events.clear()
    world.planet_stage.update_bomber(bomber, FRAME)
    assert [e.kind for e in world.events] == ["bomb"]

    howitzer = next(e for e in world.enemies if e.kind == "howitzer")
    world.player.s = howitzer.s - 60.0
    world.player.world_pos = world.rail.sample(world.player.s).to_world(0.0, 0.0)
    howitzer.fire_timer = 0.0
    world.events.clear()
    world.planet_stage.update_howitzer(howitzer, FRAME)
    assert [e.kind for e in world.events] == ["mortar"]

    assert world.active_boss is not None
    world.player.s = world.siege_hold_s
    world.player.world_pos = world.rail.sample(world.player.s).to_world(0.0, 0.0)
    world.active_boss.pods[0].fire_timer = 0.0
    world.events.clear()
    world.planet_stage.update_siege_mortar(FRAME)
    assert "siege_mortar" in [e.kind for e in world.events]


def test_volume_setting_uses_squared_gain_curve() -> None:
    heard = Heard()
    heard.effects.sample()
    full_play = heard.sounds[-1][1]
    heard.effects.update([], 1.0, has_air=True, roar=1.0, jet_rate=2.0, boss_beam=True)
    full_roar, full_jet, full_beam = heard.loop, heard.jet, heard.beam

    heard.effects.volume = 0.5
    heard.effects.sample()
    assert heard.sounds[-1][1] == pytest.approx(0.25 * full_play)
    heard.effects.update([], 1.0, has_air=True, roar=1.0, jet_rate=2.0, boss_beam=True)
    assert heard.loop == pytest.approx(0.25 * full_roar)
    assert heard.jet == pytest.approx(0.25 * full_jet)
    assert heard.beam == pytest.approx(0.25 * full_beam)
    with patch.object(heard, "movie") as movie:
        heard.effects.launch(opening.DASH)
        assert movie.call_args.args[2] == pytest.approx(0.25)

    heard.effects.volume = 0.0
    heard.effects.sample()
    assert heard.sounds[-1][1] == 0.0
    heard.effects.update([], 1.0, has_air=True, roar=1.0, jet_rate=2.0, boss_beam=True)
    assert (heard.loop, heard.jet, heard.beam) == (0.0, 0.0, 0.0)


def test_equal_power_pan_and_wide_stereo_loop() -> None:
    left_c, right_c = pan_gains(0.0)
    assert left_c == pytest.approx(right_c)
    assert left_c * left_c + right_c * right_c == pytest.approx(1.0)
    left_l, right_l = pan_gains(-1.0)
    left_r, right_r = pan_gains(1.0)
    assert left_l > right_l > 0.0
    assert (left_r, right_r) == pytest.approx((right_l, left_l))
    assert left_l * left_l + right_l * right_l == pytest.approx(1.0)

    mono = array("h", [1000, 2000, -1000, -2000])
    raw = widen_stereo(mono)
    stereo = array("h")
    stereo.frombytes(raw)
    if sys.byteorder == "big":
        stereo.byteswap()
    assert len(stereo) == 2 * len(mono)
    # Right channel is offset by half a cycle relative to left
    assert list(stereo[0::2]) == [int(s * math.sqrt(0.5)) for s in mono]
    assert list(stereo[1::2]) == [int(s * math.sqrt(0.5)) for s in (mono[2:] + mono[:2])]


def test_outside_sounds_pan_to_target_side_and_cockpit_stays_centered() -> None:
    world = GameWorld(stage="planet")
    p = world.player
    right_pos = p.world_pos + p.forward * 30.0 + p.right * 18.0
    left_pos = p.world_pos + p.forward * 30.0 - p.right * 18.0
    assert world.sound_pan(right_pos) > 0.3
    assert world.sound_pan(left_pos) < -0.3
    assert world.sound_pan(p.world_pos + p.forward * 30.0) == pytest.approx(0.0)

    # An enemy on the right produces a right-panned kill event, while cockpit fire stays centered
    enemy = world.enemies[0]
    enemy.position = right_pos
    enemy.hp = 1
    world.events.clear()
    world.damage.damage_target(enemy, damage=1, from_wingman=False)
    heard = Heard()
    heard.effects.update(world.events, FRAME, has_air=True)
    assert heard.pans == [("blast", pytest.approx(world.sound_pan(right_pos)))]
    heard.pans.clear()
    heard.effects.update([WorldEvent("laser")], FRAME, has_air=True)
    assert heard.pans == [("laser_1", 0.0)]
    # In vacuum, the kill confirmation click is a cockpit instrument sound and stays centered
    vacuum = Heard()
    vacuum.effects.update(world.events, FRAME, has_air=False)
    assert vacuum.pans == [("kill", 0.0)]


def test_boss_beam_pan_tracks_firing_source_and_holds_during_release() -> None:
    world = GameWorld(stage="stronghold")
    p = world.player
    right_origin = p.world_pos + p.forward * 25.0 + p.right * 15.0
    strike = TowerLaserStrike(1, right_origin, p.world_pos, 0, 0, 0, source_turret_id=1)
    strike.age = strike.charge_duration
    world.tower_strikes.append(strike)
    expected = world.sound_pan(right_origin)
    assert expected > 0.3
    assert world.boss_beam_pan == pytest.approx(expected)

    heard = Heard()
    heard.effects.update([], FRAME, has_air=True, boss_beam=world.boss_beam_active, boss_beam_pan=world.boss_beam_pan)
    assert heard.beam > 0
    assert heard.beam_pan == pytest.approx(expected)
    # After the beam ends, its release tail keeps the last pan instead of jumping to center
    world.tower_strikes.clear()
    assert world.boss_beam_pan == 0.0
    heard.effects.update([], FRAME, has_air=True, boss_beam=world.boss_beam_active, boss_beam_pan=world.boss_beam_pan)
    assert heard.beam > 0
    assert heard.beam_pan == pytest.approx(expected)


def test_panned_source_supports_seek_after_eos() -> None:
    fmt = pyglet.media.codecs.AudioFormat(channels=2, sample_size=16, sample_rate=44100)
    source = _panned_source(array("h", [1000, -1000, 500, -500]), fmt, pan=0.8)
    first = source.get_audio_data(1024)
    assert first is not None
    assert source.get_audio_data(1024) is None
    # pyglet's Player.next_source() calls seek(0.0) on EOS before releasing the player
    source.seek(0.0)
    again = source.get_audio_data(1024)
    assert again is not None
    assert again.data == first.data
