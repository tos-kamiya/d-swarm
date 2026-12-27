# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import Any

import pytest

from dswarm.input import InputState
from dswarm.menu import REPEAT_DELAY, PauseMenu, step_volume

FRAME = 1.0 / 60.0
PAUSE = InputState(pause=True)
FIRE = InputState(fire=True, fire_buttons=frozenset({"a"}))
UP = InputState(menu_y=1.0)
DOWN = InputState(menu_y=-1.0)
RIGHT = InputState(menu_x=1.0)
LEFT = InputState(menu_x=-1.0)


def press(menu: PauseMenu, *inputs: InputState) -> None:
    for inp in inputs:
        menu.update(inp, FRAME)
        menu.update(InputState(), FRAME)


def test_only_a_new_press_switches_the_pause() -> None:
    menu = PauseMenu()
    assert not menu.update(InputState(), FRAME)
    assert menu.update(PAUSE, FRAME)
    assert menu.update(PAUSE, FRAME)
    assert menu.update(InputState(), FRAME)
    assert not menu.update(PAUSE, FRAME)
    assert not menu.update(InputState(), FRAME)


def test_a_pause_from_outside_waits_for_the_player() -> None:
    menu = PauseMenu()
    menu.update(FIRE, FRAME)
    menu.pause()  # The window has lost the focus
    assert menu.update(FIRE, FRAME)  # Held since before, so it chooses nothing
    menu.pause()  # Once more, without resuming the game
    assert menu.update(InputState(), FRAME)
    assert not menu.update(PAUSE, FRAME)


def test_resume_by_fire_does_not_reach_the_game() -> None:
    menu = PauseMenu()
    press(menu, PAUSE)
    assert not menu.update(FIRE, FRAME)
    assert not menu.without_menu_buttons(FIRE).fire
    both: Any = InputState(fire=True, fire_buttons=frozenset({"a", "space"}))
    menu.update(both, FRAME)
    assert menu.without_menu_buttons(both).fire_buttons == {"space"}
    menu.update(InputState(), FRAME)
    menu.update(FIRE, FRAME)
    assert menu.without_menu_buttons(FIRE).fire


def test_a_button_held_since_before_the_pause_goes_on() -> None:
    menu = PauseMenu()
    menu.update(FIRE, FRAME)
    menu.update(InputState(pause=True, fire=True, fire_buttons=FIRE.fire_buttons), FRAME)
    menu.update(FIRE, FRAME)
    menu.update(InputState(pause=True, fire=True, fire_buttons=FIRE.fire_buttons), FRAME)
    assert not menu.paused
    assert menu.without_menu_buttons(FIRE).fire


def test_the_settings_lead_back_to_the_pause() -> None:
    menu = PauseMenu()
    press(menu, PAUSE, DOWN, DOWN, FIRE)
    assert (menu.page, menu.selected) == ("settings", 0)
    press(menu, FIRE)  # Nothing to choose at the volume
    assert menu.page == "settings"
    press(menu, DOWN, FIRE)
    assert menu.paused
    assert (menu.page, menu.selected) == ("pause", 1)
    press(menu, UP, FIRE)
    assert not menu.paused


def test_the_pause_button_leaves_the_settings_for_the_game() -> None:
    menu = PauseMenu()
    menu.open_settings()
    assert menu.paused
    press(menu, PAUSE)
    assert not menu.paused
    press(menu, PAUSE)
    assert menu.page == "pause"


def test_a_held_direction_repeats_only_for_the_volume() -> None:
    menu = PauseMenu()
    menu.open_settings()
    menu.update(RIGHT, FRAME)
    assert menu.volume_change == 1
    menu.update(RIGHT, FRAME)
    assert menu.volume_change == 0
    menu.update(RIGHT, REPEAT_DELAY)
    assert menu.volume_change == 1
    menu.update(LEFT, FRAME)
    assert menu.volume_change == -1
    press(menu, DOWN)
    menu.update(RIGHT, FRAME)
    assert menu.volume_change == 0


def test_flying_on_into_the_settings_changes_nothing() -> None:
    menu = PauseMenu()
    menu.update(RIGHT, FRAME)
    menu.open_settings()
    for _ in range(120):
        menu.update(RIGHT, FRAME)
        assert menu.volume_change == 0


@pytest.mark.parametrize(
    ("volume", "direction", "expected"),
    [(50, 1, 55), (50, -1, 45), (43, 1, 45), (43, -1, 40), (98, 1, 100), (100, 1, 100), (3, -1, 0), (0, -1, 0)],
)
def test_volume_steps(volume: int, direction: int, expected: int) -> None:
    assert step_volume(volume, direction) == expected
