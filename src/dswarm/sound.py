# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""Sound effects: which sound follows from an event of the world, and how it reaches the speaker.

assets/sound/build_sounds.py exports the .wav files.
"""

from __future__ import annotations

import io
import logging
import math
import sys
import wave
from array import array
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
    "kill": 0.19,
    "boom": 0.8,
    "shield": 0.4,
    "alarm": 0.24,
    "entry": 0.36,
    "thruster": 0.07,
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
    *("lock", "kill", "hit", "loss", "blast", "boom", "shield", "alarm", "entry"),
)
JET_DEADBAND = 0.07  # Radians per second, ignore small stick fluctuations
JET_FULL_RATE = 1.8
JET_RELEASE = 0.13
BEAM_RELEASE = 0.18
HOVER_FADE_TIME = 0.3
ROAR_FADE_TIME = 0.25  # Of the entry, from silence to full volume and back
MAX_PAN = 0.72  # Keep stereo placement natural on headphones without isolating one ear
SQRT_HALF = math.sqrt(0.5)
WIDE_LOOPS = frozenset({"entry", "thruster"})


def pan_gains(pan: float) -> tuple[float, float]:
    """Return equal-power left and right gains for a pan in [-1, 1], capped to MAX_PAN."""
    clamped = max(-1.0, min(1.0, pan)) * MAX_PAN
    angle = (0.5 + 0.5 * clamped) * (0.5 * math.pi)
    return math.cos(angle), math.sin(angle)


def _mono_to_stereo(mono: array[int], left_gain: float, right_gain: float) -> bytes:
    """Interleave mono 16-bit PCM samples into little-endian stereo with the given channel gains."""
    out = array("h", [0] * (2 * len(mono)))
    out[0::2] = array("h", (int(sample * left_gain) for sample in mono))
    out[1::2] = array("h", (int(sample * right_gain) for sample in mono))
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


def widen_stereo(mono: array[int]) -> bytes:
    """Turn a seamless mono loop into a wide stereo loop by offsetting the right channel by half a cycle."""
    half = len(mono) // 2
    scaled = array("h", (int(sample * SQRT_HALF) for sample in mono))
    out = array("h", [0] * (2 * len(mono)))
    out[0::2] = scaled
    out[1::2] = scaled[half:] + scaled[:half]
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


def _read_mono_pcm(raw_wav: bytes) -> tuple[array[int], int]:
    """Decode a 16-bit mono WAV payload into host-endian samples and its sample rate."""
    with wave.open(io.BytesIO(raw_wav), "rb") as wav:
        samples = array("h")
        samples.frombytes(wav.readframes(wav.getnframes()))
        if sys.byteorder == "big":
            samples.byteswap()
        return samples, wav.getframerate()


class SilentSpeaker:
    """Stands in for the speaker where nothing shall be heard, and says what a speaker can do."""

    def play(self, name: str, volume: float, pan: float = 0.0) -> None:
        """Play a sound once."""

    def movie(self, time: float, cues: tuple[Cue, ...], volume: float) -> None:
        """Follow the movie clock, stopping any clips outside their scenes."""

    def set_loop(self, name: str, volume: float, pan: float = 0.0) -> None:
        """Play a sound over and over from now on, or change its volume or pan. Zero ends it."""


def _endless_source(data: bytes, audio_format: Any) -> Any:
    """Return a source that repeats its data without a gap, unlike the loops of pyglet."""

    class Endless(pyglet.media.StreamingSource):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            self.audio_format = audio_format
            self._position = 0

        def seek(self, timestamp: float) -> None:
            self._position = audio_format.align(max(0, round(timestamp * audio_format.bytes_per_second))) % len(data)

        def get_audio_data(self, num_bytes: float, _compensation_time: float = 0.0) -> Any:
            count = audio_format.align(int(num_bytes))
            start = self._position
            repeats = (start + count) // len(data) + 1
            self._position = (start + count) % len(data)
            piece = (data * repeats)[start : start + count]
            return pyglet.media.codecs.AudioData(piece, len(piece), 0.0, len(piece) / audio_format.bytes_per_second)

    return Endless()


def _panned_source(mono: array[int], audio_format: Any, pan: float) -> Any:
    """Return a one-shot stereo streaming source panned from mono 16-bit PCM."""
    left_gain, right_gain = pan_gains(pan)
    frame_bytes = audio_format.bytes_per_frame

    class Panned(pyglet.media.StreamingSource):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            self.audio_format = audio_format
            self._position = 0
            self._duration = len(mono) / audio_format.sample_rate

        def seek(self, timestamp: float) -> None:
            self._position = max(0, min(len(mono), round(timestamp * audio_format.sample_rate)))

        def get_audio_data(self, num_bytes: float, _compensation_time: float = 0.0) -> Any:
            if self._position >= len(mono):
                return None
            frames = max(1, audio_format.align(int(num_bytes)) // frame_bytes)
            chunk = mono[self._position : self._position + frames]
            timestamp = self._position / audio_format.sample_rate
            self._position += len(chunk)
            piece = _mono_to_stereo(chunk, left_gain, right_gain)
            return pyglet.media.codecs.AudioData(
                piece, len(piece), timestamp, len(piece) / audio_format.bytes_per_second
            )

    return Panned()


def _endless_panned_source(mono: array[int], audio_format: Any, pan: float) -> Any:
    """Return a gapless stereo loop whose left-right pan can be updated live."""
    frame_bytes = audio_format.bytes_per_frame
    total = len(mono)

    class EndlessPanned(pyglet.media.StreamingSource):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            self.audio_format = audio_format
            self.pan = pan
            self._position = 0

        def seek(self, timestamp: float) -> None:
            self._position = max(0, round(timestamp * audio_format.sample_rate)) % total

        def get_audio_data(self, num_bytes: float, _compensation_time: float = 0.0) -> Any:
            frames = max(1, audio_format.align(int(num_bytes)) // frame_bytes)
            chunk = array("h")
            remaining = frames
            pos = self._position
            while remaining > 0:
                take = min(remaining, total - pos)
                chunk.extend(mono[pos : pos + take])
                pos = (pos + take) % total
                remaining -= take
            self._position = pos
            left_gain, right_gain = pan_gains(self.pan)
            piece = _mono_to_stereo(chunk, left_gain, right_gain)
            return pyglet.media.codecs.AudioData(piece, len(piece), 0.0, len(piece) / audio_format.bytes_per_second)

    return EndlessPanned()


class Speaker(SilentSpeaker):
    """Plays the sounds of the package through pyglet."""

    def __init__(self) -> None:
        folder = files("dswarm") / "assets"
        self._sources: dict[str, Any] = {}
        self._mono: dict[str, array[int]] = {}
        self._stereo_formats: dict[str, Any] = {}
        self._wide_pcm: dict[str, bytes] = {}
        for name in SOUND_NAMES:
            raw = (folder / f"{name}.wav").read_bytes()
            self._sources[name] = pyglet.media.StaticSource(pyglet.media.load(f"{name}.wav", file=io.BytesIO(raw)))
            mono, rate = _read_mono_pcm(raw)
            self._mono[name] = mono
            self._stereo_formats[name] = pyglet.media.codecs.AudioFormat(channels=2, sample_size=16, sample_rate=rate)
            if name in WIDE_LOOPS:
                self._wide_pcm[name] = widen_stereo(mono)
        self._players: list[Any] = []
        self._loops: dict[str, tuple[Any, Any]] = {}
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

    def play(self, name: str, volume: float, pan: float = 0.0) -> None:
        player: Any = pyglet.media.Player()
        player.volume = volume  # Before it starts, unlike with Source.play()
        if pan == 0.0:
            player.queue(self._sources[name])
        else:
            player.queue(_panned_source(self._mono[name], self._stereo_formats[name], pan))

        def release() -> None:
            self._players.remove(player)
            player.on_player_eos = None
            player.delete()

        player.on_player_eos = release
        self._players.append(player)
        player.play()

    def set_loop(self, name: str, volume: float, pan: float = 0.0) -> None:
        entry = self._loops.get(name)
        if volume <= 0.0:
            if entry is not None:
                del self._loops[name]
                entry[0].delete()
            return
        if entry is None:
            player: Any = pyglet.media.Player()
            if name in self._wide_pcm:
                source: Any = _endless_source(self._wide_pcm[name], self._stereo_formats[name])
            else:
                source = _endless_panned_source(self._mono[name], self._stereo_formats[name], pan)
            player.queue(source)
            player.volume = volume
            player.play()
            self._loops[name] = (player, source)
            return
        player, source = entry
        if hasattr(source, "pan"):
            source.pan = pan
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
        self._beam_pan = 0.0

    def update(
        self,
        events: Iterable[WorldEvent],
        dt: float,
        *,
        has_air: bool,
        roar: float = 0.0,
        jet_rate: float = 0.0,
        boss_beam: bool = False,
        boss_beam_pan: float = 0.0,
        hover: float = 0.0,
    ) -> None:
        """Play the sounds of a frame. What happens to enemies is heard only where there is air.

        The roar is the strength of the entry into the atmosphere, and hover that of the engines over the ground, both
        from 0 to 1.
        """
        thrust = min(1.0, max(0.0, (jet_rate - JET_DEADBAND) / (JET_FULL_RATE - JET_DEADBAND)))
        if hover > 0.0:
            thrust = max(thrust, min(hover, self._jet + dt / HOVER_FADE_TIME))
        self._set_jet(max(thrust, self._jet - dt / JET_RELEASE))
        if has_air and boss_beam and not self.muted:
            self._beam_pan = boss_beam_pan
            beam = 1.0
        else:
            beam = max(0.0, self._beam - dt / BEAM_RELEASE)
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
                    self._start(event.kind, event.kind, event.pan)
                    self._shell_delay = SHELL_INTERVAL
            elif event.kind == "impact":
                if has_air and self._impact_delay == 0.0:
                    self._start("impact", "impact", event.pan)
                    self._impact_delay = IMPACT_INTERVAL
            elif event.kind == "blocked":
                if has_air and self._shield_delay == 0.0:
                    self._start("shield", "shield", event.pan)
                    self._shield_delay = SHIELD_INTERVAL
            elif event.kind == "boss_kill":
                if has_air:
                    self._start("boom", "boom", event.pan)
                else:
                    self._start("kill", "kill")
            elif event.kind == "kill":
                if self._kill_delay == 0.0:
                    if has_air:
                        self._start("blast", "blast", event.pan)
                    else:
                        self._start("kill", "kill")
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
        self._speaker.set_loop("boss_beam", VOLUMES["boss_beam"] * strength * strength * self._gain, self._beam_pan)

    def _set_jet(self, strength: float) -> None:
        self._jet = strength
        self._speaker.set_loop("thruster", VOLUMES["thruster"] * strength * self._gain)

    def _set_roar(self, roar: float) -> None:
        self._roar = roar
        self._speaker.set_loop("entry", VOLUMES["entry"] * roar * self._gain)

    def _start(self, kind: str, name: str, pan: float = 0.0) -> None:
        if not self.muted:
            self._speaker.play(name, VOLUMES[kind] * self._gain, pan)
