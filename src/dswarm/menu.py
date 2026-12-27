# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""The menu over the paused game: what is chosen in it, without drawing it."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from dswarm.input import InputState

Page = Literal["pause", "settings"]

ITEMS: dict[Page, tuple[str, ...]] = {"pause": ("RESUME", "SETTINGS"), "settings": ("VOLUME", "BACK")}
MAX_VOLUME = 100
VOLUME_STEP = 5
TILT_THRESHOLD = 0.5  # Of a stick, to count as a direction
REPEAT_DELAY = 0.4  # Until a held direction changes the volume again
REPEAT_INTERVAL = 0.08


def step_volume(volume: int, direction: int) -> int:
    """Return the next louder or quieter volume in percent, always a multiple of the step."""
    steps = volume // VOLUME_STEP + 1 if direction > 0 else math.ceil(volume / VOLUME_STEP) - 1
    return min(MAX_VOLUME, max(0, steps * VOLUME_STEP))


def _direction(inp: InputState) -> tuple[int, int]:
    """Return the direction of the stick or the keys, along one axis only."""
    x, y = inp.menu_x, inp.menu_y
    if max(abs(x), abs(y)) < TILT_THRESHOLD:
        return 0, 0
    return (int(math.copysign(1, x)), 0) if abs(x) > abs(y) else (0, int(math.copysign(1, y)))


class PauseMenu:
    """Whether the game is paused, and the page and the item of the menu meanwhile.

    Only new presses count, as the player may hold anything when the game pauses by itself.
    """

    def __init__(self) -> None:
        self.paused = False
        self.page: Page = "pause"
        self.selected = 0
        self.volume_change = 0  # In this frame: 1 for louder, -1 for quieter
        self._pause_held = False
        self._fire_held: frozenset[str] = frozenset()
        self._direction_held = (0, 0)
        self._repeat_in: float | None = None  # Time until the held direction counts again
        self._used_buttons: frozenset[str] = frozenset()  # Pressed in the menu and held since

    def pause(self) -> None:
        """Open the menu, or leave it as it is."""
        if not self.paused:
            self._open("pause")

    def open_settings(self) -> None:
        """Pause the game, if it is not, and go straight to the settings."""
        if not self.paused or self.page != "settings":
            self._open("settings")

    def resume(self) -> None:
        self.paused = False

    def update(self, inp: InputState, dt: float) -> bool:
        """Take the input of this frame, and return whether the game is paused."""
        was_paused = self.paused
        pressed = inp.fire_buttons - self._fire_held
        direction = _direction(inp)
        is_new_direction = direction != self._direction_held
        toggled = inp.pause and not self._pause_held
        self._fire_held = inp.fire_buttons
        self._direction_held = direction
        self._pause_held = inp.pause
        self._used_buttons &= inp.fire_buttons
        self.volume_change = 0
        if was_paused:
            self._used_buttons |= pressed
        if toggled:
            if was_paused:
                self.resume()
            else:
                self.pause()
        elif was_paused:
            self._move(direction, dt, is_new=is_new_direction)
            if pressed:
                self._confirm()
        return self.paused

    def without_menu_buttons(self, inp: InputState) -> InputState:
        """Return the input for the game, in which the buttons still held from the menu do nothing."""
        if not self._used_buttons:
            return inp
        buttons = inp.fire_buttons - self._used_buttons
        return replace(inp, fire=bool(buttons), fire_buttons=buttons)

    def _open(self, page: Page, selected: int = 0) -> None:
        self.paused = True
        self.page = page
        self.selected = selected
        self._repeat_in = None

    def _move(self, direction: tuple[int, int], dt: float, *, is_new: bool) -> None:
        x, y = direction
        if is_new:
            self._repeat_in = REPEAT_DELAY if x else None
            if y:
                self.selected = min(len(ITEMS[self.page]) - 1, max(0, self.selected - y))
        elif self._repeat_in is None:
            return
        else:
            self._repeat_in -= dt
            if self._repeat_in > 0.0:
                return
            self._repeat_in = REPEAT_INTERVAL
        if ITEMS[self.page][self.selected] == "VOLUME":
            self.volume_change = x

    def _confirm(self) -> None:
        item = ITEMS[self.page][self.selected]
        if item == "RESUME":
            self.resume()
        elif item == "SETTINGS":
            self._open("settings")
        elif item == "BACK":
            self._open("pause", ITEMS["pause"].index("SETTINGS"))
