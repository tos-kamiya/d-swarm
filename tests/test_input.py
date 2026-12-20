# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

from dswarm.input import InputManager, InputState, apply_deadzone, clamp


def test_clamp() -> None:
    assert clamp(0.5) == 0.5
    assert clamp(2.0) == 1.0
    assert clamp(-3.5) == -1.0
    assert clamp(5.0, 0.0, 10.0) == 5.0


def test_apply_deadzone_inside_threshold() -> None:
    assert apply_deadzone(0.0, deadzone=0.15) == 0.0
    assert apply_deadzone(0.10, deadzone=0.15) == 0.0
    assert apply_deadzone(-0.15, deadzone=0.15) == 0.0


def test_apply_deadzone_rescaling() -> None:
    assert math.isclose(apply_deadzone(1.0, deadzone=0.2), 1.0)
    assert math.isclose(apply_deadzone(-1.0, deadzone=0.2), -1.0)
    assert math.isclose(apply_deadzone(0.6, deadzone=0.2), 0.5)
    assert math.isclose(apply_deadzone(-0.6, deadzone=0.2), -0.5)


def test_input_state_defaults() -> None:
    state = InputState()
    assert state.move_x == 0.0
    assert state.move_y == 0.0
    assert state.aim_x == 0.0
    assert state.aim_y == 0.0
    assert state.fire is False
    assert state.missile is False
    assert state.boost is False
    assert state.brake is False
    assert state.device_name == "Keyboard"


def test_controller_stick_down_moves_down() -> None:
    mgr = InputManager(window=None)
    try:
        # In pyglet Controller, pulling stick DOWN sets lefty / righty to +1.0
        fake_ctrl: Any = SimpleNamespace(
            name="FakePad",
            leftx=0.0,
            lefty=1.0,
            rightx=0.0,
            righty=1.0,
            a=False,
            b=True,
            x=False,
            righttrigger=0.0,
            rightshoulder=False,
            leftshoulder=False,
            lefttrigger=0.0,
            close=lambda: None,
        )
        mgr._controller = fake_ctrl  # noqa: SLF001
        state = mgr.poll()
        assert state.move_y < -0.9
        assert state.aim_y < -0.9
        assert state.missile is True

        # Pushing stick UP (lefty = -1.0) moves UP (+1.0)
        fake_ctrl.lefty = -1.0
        fake_ctrl.righty = -1.0
        state_up = mgr.poll()
        assert state_up.move_y > 0.9
        assert state_up.aim_y > 0.9
    finally:
        mgr.close()
