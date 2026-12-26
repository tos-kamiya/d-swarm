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

from dswarm.tuning import MAX_LOCKONS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from dswarm.entities import WorldEvent

logger = logging.getLogger(__name__)

LASER_VARIANTS = 4  # The same noise over and over would rattle
VOLUMES = {
    "laser": 0.35,  # Heard all the time
    "lock": 0.25,
    "missile": 0.6,
    "hit": 0.8,
    "loss": 1.0,
    "blast": 0.6,
    "kill": 0.6,
    "boom": 1.0,
    "shield": 0.4,
    "alarm": 0.4,
}
SCRAPE_VOLUME = 0.5  # Of a hit, for flying into scenery
LOCK_INTERVAL = 0.07  # Several targets locked at once are still heard one by one
KILL_INTERVAL = 0.06  # Kills closer together than this share a sound
SHIELD_INTERVAL = 0.06  # The same for shots that a barrier stops
SOUND_NAMES = (
    *(f"laser_{i + 1}" for i in range(LASER_VARIANTS)),
    *(f"missile_{i + 1}" for i in range(MAX_LOCKONS)),
    *("lock", "hit", "loss", "blast", "kill", "boom", "shield", "alarm"),
)


def _play_nothing(_name: str, _volume: float) -> None:
    pass


class Speaker:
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


def open_speaker() -> Callable[[str, float], None]:
    """Return what plays a sound of a name at a volume. Without a working device, the game stays silent."""
    try:
        return Speaker().play
    except Exception:  # noqa: BLE001  (The drivers of pyglet raise errors of many kinds)
        logger.warning("No sound, as the audio device cannot be used", exc_info=True)
        return _play_nothing


class SoundEffects:
    """Chooses the sounds for what has happened in the world."""

    def __init__(self, play: Callable[[str, float], None], volume: float = 1.0) -> None:
        self.muted = False
        self._play = play
        self._volume = volume
        self._laser_count = 0
        self._locks_waiting = 0
        self._lock_delay = 0.0
        self._kill_delay = 0.0
        self._shield_delay = 0.0

    def update(self, events: Iterable[WorldEvent], dt: float, *, has_air: bool) -> None:
        """Play the sounds of a frame. What happens to enemies is heard only where there is air."""
        self._shield_delay = max(0.0, self._shield_delay - dt)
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
            elif event.kind == "scrape":
                self._start("hit", "hit", SCRAPE_VOLUME)
            elif event.kind == "blocked":
                if has_air and self._shield_delay == 0.0:
                    self._start("shield", "shield")
                    self._shield_delay = SHIELD_INTERVAL
            elif event.kind == "boss_kill":
                name = "boom" if has_air else "kill"
                self._start(name, name)
            elif event.kind != "kill":
                self._start(event.kind, event.kind)
            elif self._kill_delay == 0.0:
                name = "blast" if has_air else "kill"  # In space, the instruments click instead
                self._start(name, name)
                self._kill_delay = KILL_INTERVAL
        if self._locks_waiting and self._lock_delay == 0.0:
            self._start("lock", "lock")
            self._locks_waiting -= 1
            self._lock_delay = LOCK_INTERVAL

    def _start(self, kind: str, name: str, share: float = 1.0) -> None:
        if not self.muted:
            self._play(name, VOLUMES[kind] * share * self._volume)
