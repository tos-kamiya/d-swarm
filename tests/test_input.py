# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

from dswarm.input import InputState, apply_deadzone, clamp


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
    assert state.move_z == 0.0
    assert state.look_x == 0.0
    assert state.look_y == 0.0
    assert state.boost is False
    assert state.action is False
    assert state.device_name == "Keyboard"
