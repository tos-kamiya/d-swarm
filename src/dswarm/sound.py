# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Sound effects: which sound follows from an event of the world, and how it reaches the speaker.

assets/sound/build_sounds.py exports the .wav files.
"""

from __future__ import annotations

import io
import logging
from importlib.resources import files
from typing import TYPE_CHECKING, Any

import pyglet

from dswarm import ending, opening
from dswarm.tuning import MAX_LOCKONS

if TYPE_CHECKING:
    from collections.abc import Iterable

    from dswarm.entities import WorldEvent

logger = logging.getLogger(__name__)

LASER_VARIANTS = 4  # The same noise over and over would rattle
VOLUMES = {
    "boss_beam": 0.13,
    "mortar": 0.28,
    "bomb": 0.24,
    "siege_mortar": 0.32,
    "laser": 0.23,  # Heard all the time
    "lock": 0.18,
    "missile": 0.29,
    "hit": 0.55,
    "scrape": 0.55,
    "impact": 0.23,
    "loss": 0.85,
    "blast": 0.49,
    "boom": 0.8,
    "shield": 0.4,
    "alarm": 0.24,
    "entry": 0.36,
    "thruster": 0.105,
}
LOCK_INTERVAL = 0.07  # Several targets locked at once are still heard one by one
KILL_INTERVAL = 0.06  # Kills closer together than this share a sound
SHIELD_INTERVAL = 0.06  # The same for shots that a barrier stops
IMPACT_INTERVAL = 0.12  # Group simultaneous strikes from the squadron
SHELL_INTERVAL = 0.08  # Group simultaneous shells from a volley or battery
# Start time on the movie clock, recording and relative gain.
Cue = tuple[float, str, float]
LAUNCH_CUES: tuple[Cue, ...] = (
    (3.3, "lift", 0.52),
    (opening.LAUNCHES[0], "rail", 0.58),
    (opening.DASH - 0.4, "boost", 0.8),
)
ESCAPE_CUES: tuple[Cue, ...] = (
    (0.0, "core_blast", 0.44),
    (0.84, "core_blast", 0.31),
    (1.96, "eruption", 0.43),
    (ending.SURGE_START, "rumble", 0.44),
    (ending.SHAFT_CUT + 0.12, "core_blast", 0.38),
    (ending.SHAFT_CUT + 1.42, "eruption", 0.46),
    (ending.DOME_CUT + ending.TOPPLE_TIME - 0.7, "collapse", 0.72),
    (ending.HALL_CUT, "crane", 0.57),
    (ending.HALL_CUT + ending.TOPPLE_TIME - 0.6, "collapse", 0.53),
    (ending.ERUPTION, "eruption", 0.72),
    (ending.ORBIT_CUT - 10.0, "rocket", 0.54),
)
SOUND_NAMES = (
    "boss_beam",
    "mortar",
    "bomb",
    "siege_mortar",
    "thruster",
    "core_blast",
    "eruption",
    "scrape",
    "impact",
    "rumble",
    "collapse",
    "crane",
    "lift",
    "rail",
    "rocket",
    "boost",
    *(f"laser_{i + 1}" for i in range(LASER_VARIANTS)),
    *(f"missile_{i + 1}" for i in range(MAX_LOCKONS)),
    *("lock", "hit", "loss", "blast", "boom", "shield", "alarm", "entry"),
)
JET_DEADBAND = 0.07  # Radians per second, ignore small stick fluctuations
JET_FULL_RATE = 1.8
JET_RELEASE = 0.13
BEAM_RELEASE = 0.18
HOVER_FADE_TIME = 0.3
ROAR_FADE_TIME = 0.25  # Of the entry, from silence to full volume and back


class SilentSpeaker:
    """Stands in for the speaker where nothing shall be heard, and says what a speaker can do."""

    def play(self, name: str, volume: float) -> None:
        """Play a sound once."""

    def movie(self, time: float, cues: tuple[Cue, ...], volume: float) -> None:
        """Follow the movie clock, stopping any clips outside their scenes."""

    def set_loop(self, name: str, volume: float) -> None:
        """Play a sound over and over from now on, or change its volume. Zero ends it."""


def _endless_source(data: bytes, audio_format: Any) -> Any:
    """Return a source that repeats its data without a gap, unlike the loops of pyglet."""

    class Endless(pyglet.media.StreamingSource):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            self.audio_format = audio_format
            self._position = 0

        def get_audio_data(self, num_bytes: float, _compensation_time: float = 0.0) -> Any:
            count = audio_format.align(int(num_bytes))
            start = self._position
            repeats = (start + count) // len(data) + 1
            self._position = (start + count) % len(data)
            piece = (data * repeats)[start : start + count]
            return pyglet.media.codecs.AudioData(piece, len(piece), 0.0, len(piece) / audio_format.bytes_per_second)

    return Endless()


class Speaker(SilentSpeaker):
    """Plays the sounds of the package through pyglet."""

    def __init__(self) -> None:
        folder = files("dswarm") / "assets"
        self._sources = {
            name: pyglet.media.StaticSource(
                pyglet.media.load(f"{name}.wav", file=io.BytesIO((folder / f"{name}.wav").read_bytes()))
            )
            for name in SOUND_NAMES
        }
        self._players: list[Any] = []
        self._loops: dict[str, Any] = {}
        self._clips: dict[Cue, Any] = {}

    def movie(self, time: float, cues: tuple[Cue, ...], volume: float) -> None:
        active = {cue for cue in cues if 0 <= time - cue[0] < self._sources[cue[1]].duration}
        for cue in self._clips.keys() - active:
            self._clips.pop(cue).delete()
        for cue in active - self._clips.keys():
            start, name, gain = cue
            player = self._clips[cue] = pyglet.media.Player()
            player.volume = gain * volume
            player.queue(self._sources[name])
            player.seek(time - start)
            player.play()

    def play(self, name: str, volume: float) -> None:
        player: Any = pyglet.media.Player()
        player.volume = volume  # Before it starts, unlike with Source.play()
        player.queue(self._sources[name])

        def release() -> None:
            self._players.remove(player)
            player.on_player_eos = None
            player.delete()

        player.on_player_eos = release
        self._players.append(player)
        player.play()

    def set_loop(self, name: str, volume: float) -> None:
        player = self._loops.get(name)
        if volume <= 0.0:
            if player is not None:
                del self._loops[name]
                player.delete()
            return
        if player is None:
            player = self._loops[name] = pyglet.media.Player()
            source: Any = self._sources[name].get_queue_source()
            data = source.get_audio_data(1 << 24)
            player.queue(_endless_source(bytes(data.data), source.audio_format))
            player.volume = volume
            player.play()
        player.volume = volume


def open_speaker() -> SilentSpeaker:
    """Return the speaker. Without a working device, the game stays silent."""
    try:
        return Speaker()
    except Exception:  # noqa: BLE001  (The drivers of pyglet raise errors of many kinds)
        logger.warning("No sound, as the audio device cannot be used", exc_info=True)
        return SilentSpeaker()


class SoundEffects:
    """Chooses the sounds for what has happened in the world."""

    def __init__(self, speaker: SilentSpeaker, volume: float = 1.0) -> None:
        self.muted = False
        self._speaker = speaker
        self.volume = volume
        self._laser_count = 0
        self._locks_waiting = 0
        self._lock_delay = 0.0
        self._kill_delay = 0.0
        self._shield_delay = 0.0
        self._impact_delay = 0.0
        self._shell_delay = 0.0
        self._roar = 0.0
        self._jet = 0.0
        self._beam = 0.0

    def update(
        self,
        events: Iterable[WorldEvent],
        dt: float,
        *,
        has_air: bool,
        roar: float = 0.0,
        jet_rate: float = 0.0,
        boss_beam: bool = False,
        hovering: bool = False,
    ) -> None:
        """Play the sounds of a frame. What happens to enemies is heard only where there is air.

        The roar is the strength of the entry into the atmosphere, from 0 to 1.
        """
        thrust = min(1.0, max(0.0, (jet_rate - JET_DEADBAND) / (JET_FULL_RATE - JET_DEADBAND)))
        if hovering:
            thrust = min(1.0, self._jet + dt / HOVER_FADE_TIME)
        self._set_jet(max(thrust, self._jet - dt / JET_RELEASE))
        beam = 1.0 if has_air and boss_beam and not self.muted else max(0.0, self._beam - dt / BEAM_RELEASE)
        self._set_beam(beam)
        step = dt / ROAR_FADE_TIME
        self._set_roar(min(self._roar + step, max(self._roar - step, roar)))
        self._shield_delay = max(0.0, self._shield_delay - dt)
        self._impact_delay = max(0.0, self._impact_delay - dt)
        self._shell_delay = max(0.0, self._shell_delay - dt)
        self._lock_delay = max(0.0, self._lock_delay - dt)
        self._kill_delay = max(0.0, self._kill_delay - dt)
        for event in events:
            if event.kind == "laser":
                self._start("laser", f"laser_{self._laser_count % LASER_VARIANTS + 1}")
                self._laser_count += 1
            elif event.kind == "lock":
                self._locks_waiting = min(MAX_LOCKONS, self._locks_waiting + event.count)
            elif event.kind == "missile":
                self._locks_waiting = 0
                self._start("missile", f"missile_{min(MAX_LOCKONS, event.count)}")
            elif event.kind in ("mortar", "bomb", "siege_mortar"):
                if has_air and self._shell_delay == 0.0:
                    self._start(event.kind, event.kind)
                    self._shell_delay = SHELL_INTERVAL
            elif event.kind == "impact":
                if has_air and self._impact_delay == 0.0:
                    self._start("impact", "impact")
                    self._impact_delay = IMPACT_INTERVAL
            elif event.kind == "blocked":
                if has_air and self._shield_delay == 0.0:
                    self._start("shield", "shield")
                    self._shield_delay = SHIELD_INTERVAL
            elif event.kind == "boss_kill":
                if has_air:
                    self._start("boom", "boom")
            elif event.kind == "kill":
                if has_air and self._kill_delay == 0.0:
                    self._start("blast", "blast")
                    self._kill_delay = KILL_INTERVAL
            else:
                self._start(event.kind, event.kind)
        if self._locks_waiting and self._lock_delay == 0.0:
            self._start("lock", "lock")
            self._locks_waiting -= 1
            self._lock_delay = LOCK_INTERVAL

    @property
    def _gain(self) -> float:
        """Return the linear amplitude for the volume setting, squared to approximate perceived loudness."""
        return 0.0 if self.muted else self.volume * self.volume

    def launch(self, time: float) -> None:
        """Follow the player off the carrier in the first wave."""
        self._speaker.movie(time, () if self.muted else LAUNCH_CUES, self._gain)

    def homeward(self, time: float, leave: float) -> None:
        """Leave a quiet interval in orbit before the burn for Phobos."""
        cues = (*ESCAPE_CUES, (leave - 0.4, "boost", 0.8))
        self._speaker.movie(time, () if self.muted else cues, self._gain)

    def sample(self) -> None:
        """Let the player hear the volume that has just been set."""
        self._start("lock", "lock")

    def hush(self) -> None:
        """End what would go on by itself, for a pause."""
        self._set_jet(0.0)
        self._set_roar(0.0)
        self._set_beam(0.0)
        self._speaker.movie(0.0, (), 0.0)

    def _set_beam(self, strength: float) -> None:
        self._beam = 0.0 if self.muted else strength
        self._speaker.set_loop("boss_beam", VOLUMES["boss_beam"] * strength * strength * self._gain)

    def _set_jet(self, strength: float) -> None:
        self._jet = strength
        self._speaker.set_loop("thruster", VOLUMES["thruster"] * strength * self._gain)

    def _set_roar(self, roar: float) -> None:
        self._roar = roar
        self._speaker.set_loop("entry", VOLUMES["entry"] * roar * self._gain)

    def _start(self, kind: str, name: str) -> None:
        if not self.muted:
            self._speaker.play(name, VOLUMES[kind] * self._gain)
