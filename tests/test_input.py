# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from pyglet.math import Vec2
from pyglet.window import key

from dswarm.entities import LockedTarget
from dswarm.input import InputManager, InputState, apply_deadzone, clamp
from dswarm.tuning import MISSILE_CAPACITY, MISSILE_RELOAD_TIME
from dswarm.world import GameWorld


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
    assert state.switch_view is False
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
            a=True,
            leftshoulder=False,
            start=False,
            dpad=Vec2(),
            rightshoulder=False,
            righttrigger=0.0,
            close=lambda: None,
        )
        mgr._controller = fake_ctrl  # noqa: SLF001
        state = mgr.poll()
        assert state.move_y < -0.9
        assert state.aim_y < -0.9
        assert state.stick_aim
        assert state.fire is True

        # Pushing stick UP (lefty = -1.0) moves UP (+1.0)
        fake_ctrl.lefty = -1.0
        fake_ctrl.righty = -1.0
        state_up = mgr.poll()
        assert state_up.move_y > 0.9
        assert state_up.aim_y > 0.9
    finally:
        mgr.close()


def test_only_a_and_right_trigger_fire_on_controller() -> None:
    mgr = InputManager()
    try:
        pad: Any = SimpleNamespace(
            name="FakePad",
            leftx=0.0,
            lefty=0.0,
            rightx=0.0,
            righty=0.0,
            a=False,
            leftshoulder=False,
            start=False,
            dpad=Vec2(),
            rightshoulder=False,
            righttrigger=0.0,
            close=lambda: None,
        )
        mgr._close_devices()  # noqa: SLF001
        mgr._controller = pad  # noqa: SLF001
        for left, right in ((False, False), (True, False), (True, True), (False, True), (False, False)):
            pad.leftshoulder, pad.rightshoulder = left, right
            assert not mgr.poll().fire
        pad.a = True
        assert mgr.poll().fire_buttons == {"a"}
        pad.righttrigger = 1.0
        assert mgr.poll().fire_buttons == {"a", "righttrigger"}
        pad.a = False
        assert mgr.poll().fire_buttons == {"righttrigger"}
    finally:
        mgr.close()


def test_raw_joystick_ignores_shoulders() -> None:
    mgr = InputManager()
    try:
        controls = [SimpleNamespace(raw_name=name, value=False) for name in ("BTN_A", "BTN_X", "BTN_TL", "BTN_TR")]
        joy: Any = SimpleNamespace(
            device=SimpleNamespace(name="FakeStick", is_open=True),
            x=0.0,
            y=0.0,
            rx=0.0,
            ry=0.0,
            buttons=[False] * 4,
            button_controls=controls,
            close=lambda: None,
        )
        mgr._close_devices()  # noqa: SLF001
        mgr._joystick = joy  # noqa: SLF001
        fire = []
        for control in controls[1:]:
            control.value = True
            fire.append(mgr.poll().fire)
            control.value = False
        assert fire == [False, False, False]
        joy.buttons[0] = True
        assert mgr.poll().fire_buttons == {"button0"}
        joy.rx = 1.0
        assert mgr.poll().stick_aim
    finally:
        mgr.close()


def test_stick_locks_without_firing_and_hands_off_to_fire_button() -> None:
    world = GameWorld(stage="space")
    world.enemies.clear()
    target, other = world.beacons[:2]
    del world.beacons[2:]
    p = world.player
    target.hp = 100
    target.position = p.world_pos + p.forward * 40.0
    other.alive = False
    world.update(0.02, InputState(aim_x=0.2, stick_aim=True))
    assert [t.target_id for t in world.locked_targets] == [target.beacon_id]
    assert not world.lasers
    assert not world.missiles

    other.alive = True
    other.position = target.position + p.right * 2.0
    world.update(0.02, InputState())
    assert [t.target_id for t in world.locked_targets] == [target.beacon_id]
    assert not world.missiles
    world.update(0.02, InputState(fire=True))
    assert [t.target_id for t in world.locked_targets] == [target.beacon_id, other.beacon_id]
    assert not world.missiles
    world.update(0.02, InputState())
    assert world.missiles
    assert not world.locked_targets


def test_stick_aim_returns_gradually_while_firing() -> None:
    world = GameWorld(stage="space")
    world.invincible = True
    p = world.player
    world.update(0.1, InputState(aim_x=1.0, aim_y=-1.0, stick_aim=True))
    start_u, start_v = p.aim_u, p.aim_v
    for step in range(1, 61):
        world.update(0.05, InputState(fire=True))
        if step == 4:
            assert p.aim_u > start_u * 0.95
        if step == 30:
            assert math.isclose(p.aim_u, start_u / 2, abs_tol=0.02)
            assert math.isclose(p.aim_v, start_v / 2, abs_tol=0.02)
    assert math.isclose(p.aim_u, 0.0, abs_tol=0.001)
    assert math.isclose(p.aim_v, 0.0, abs_tol=0.001)


def test_new_aim_interrupts_return_and_keyboard_releases_quickly() -> None:
    world = GameWorld(stage="space")
    world.update(0.1, InputState(aim_x=1.0, stick_aim=True))
    world.update(0.1, InputState())
    assert world.player.aim_u > 0.0
    world.update(0.1, InputState(aim_x=-1.0, stick_aim=True))
    assert world.player.aim_u < 0.0
    world.update(0.1, InputState(aim_x=1.0))
    world.update(0.1, InputState())
    assert world.player.aim_u == 0.0


def test_missiles_follow_button_releases_and_laser_any_held_button() -> None:
    world = GameWorld(stage="space")
    world.invincible = True
    world.update(0.02, InputState())
    target = world.beacons[0]  # Stays where it is put
    del world.beacons[1:]
    world.enemies.clear()
    salvos = []
    lasers = []
    for buttons in (
        (),
        ("a",),
        ("a",),
        ("a", "righttrigger"),
        ("a", "righttrigger"),
        ("righttrigger",),
        ("righttrigger",),
        ("a",),
        (),
        (),
    ):
        target.alive = True
        target.hp = 100
        target.position = world.player.world_pos + world.player.forward * 40.0
        world.player.missile_cooldown = world.player.fire_cooldown = 0.0
        world.missiles.clear()
        world.lasers.clear()
        world.update(0.02, InputState(fire=bool(buttons), fire_buttons=frozenset(buttons)))
        salvos.append(bool(world.missiles))
        lasers.append(bool(world.lasers))
    assert salvos == [False, False, False, False, False, True, False, True, True, False]
    # The laser fires while anything is held, except in the very moment of a salvo
    assert lasers == [False, True, True, True, True, False, True, False, False, False]


def test_missiles_run_out_and_reload_one_at_a_time() -> None:
    world = GameWorld(stage="space")
    world.invincible = True
    world.update(0.02, InputState())
    p = world.player
    assert p.missiles_ready == MISSILE_CAPACITY
    world.locked_targets = [LockedTarget("beacon", idx, p.world_pos + p.forward * 40.0, 40.0) for idx in range(6)]
    world.weapons._fire_missile_salvo()  # noqa: SLF001
    assert p.missiles_ready == MISSILE_CAPACITY - 6
    # Only as many as are left, to the targets locked first
    p.missiles_ready = 2
    world.missiles.clear()
    world.weapons._fire_missile_salvo()  # noqa: SLF001
    assert [missile.target_id for missile in world.missiles] == [0, 1]
    assert p.missiles_ready == 0
    world.weapons.reload_missiles(MISSILE_RELOAD_TIME * 0.6)
    assert p.missiles_ready == 0
    world.weapons.reload_missiles(MISSILE_RELOAD_TIME * 0.6)
    assert p.missiles_ready == 1
    world.weapons.reload_missiles(MISSILE_RELOAD_TIME * 100.0)
    assert p.missiles_ready == MISSILE_CAPACITY


def test_locks_never_outnumber_the_missiles() -> None:
    world = GameWorld(stage="space")
    world.invincible = True
    world.update(0.02, InputState())
    p = world.player
    world.enemies.clear()
    tough = world.beacons[0]
    world.beacons = [tough]
    tough.hp = 1000

    def hold(seconds: float, *buttons: str) -> int:
        for _ in range(round(seconds / 0.02)):
            tough.position = p.world_pos + p.lock_forward * 40.0
            p.missile_reload = 0.0
            world.update(0.02, InputState(fire=bool(buttons), fire_buttons=frozenset(buttons)))
        return len(world.locked_targets)

    p.missiles_ready = 0
    assert hold(2.0, "a") == 0
    p.missiles_ready = 2
    assert hold(2.0, "a") == 2
    p.missiles_ready = 3  # One more has been reloaded
    assert hold(0.1, "a") == 3
    p.missiles_ready = MISSILE_CAPACITY
    assert hold(2.0, "a", "b") == 6
    # The button still held keeps the locks after a salvo, but only as many as there are missiles left
    p.missiles_ready = 8
    assert hold(0.02, "a") == 2
    assert len(world.missiles) == 6
    assert p.missiles_ready == 2


def test_laser_still_fires_without_missiles() -> None:
    world = GameWorld(stage="space")
    world.invincible = True
    world.update(0.02, InputState())
    target = world.beacons[0]
    target.hp = 100
    target.position = world.player.world_pos + world.player.forward * 40.0
    world.player.missiles_ready = 0
    world.update(0.02, InputState(fire=True))
    assert world.missiles == []
    assert world.lasers


def test_left_shoulder_and_v_switch_the_view() -> None:
    mgr = InputManager()
    try:
        mgr._close_devices()  # noqa: SLF001
        assert not mgr.poll().switch_view
        mgr._keys.on_key_press(key.V, 0)  # noqa: SLF001
        assert mgr.poll().switch_view
        mgr._keys.on_key_release(key.V, 0)  # noqa: SLF001
        axes = {"x": 0.0, "y": 0.0, "rx": 0.0, "ry": 0.0}
        joy: Any = SimpleNamespace(
            device=SimpleNamespace(name="FakeStick", is_open=True), **axes, buttons=[False] * 4, close=lambda: None
        )
        mgr._joystick = joy  # noqa: SLF001
        assert not mgr.poll().switch_view  # Too few buttons
        joy.buttons = [False] * 4 + [True]
        state = mgr.poll()
        assert state.switch_view
        assert not state.fire
        mgr._joystick = None  # noqa: SLF001
        sticks = {"leftx": 0.0, "lefty": 0.0, "rightx": 0.0, "righty": 0.0, "righttrigger": 0.0}
        pad: Any = SimpleNamespace(
            name="FakePad", **sticks, a=False, leftshoulder=True, start=False, dpad=Vec2(), close=lambda: None
        )
        mgr._controller = pad  # noqa: SLF001
        state = mgr.poll()
        assert state.switch_view
        assert not state.fire
    finally:
        mgr.close()


def test_start_and_p_pause() -> None:
    mgr = InputManager()
    try:
        mgr._close_devices()  # noqa: SLF001
        assert not mgr.poll().pause
        mgr._keys.on_key_press(key.P, 0)  # noqa: SLF001
        assert mgr.poll().pause
        mgr._keys.on_key_release(key.P, 0)  # noqa: SLF001
        axes = {"x": 0.0, "y": 0.0, "rx": 0.0, "ry": 0.0}
        device = SimpleNamespace(name="FakeStick", is_open=True)
        joy: Any = SimpleNamespace(device=device, **axes, buttons=[False] * 7, close=lambda: None)
        mgr._joystick = joy  # noqa: SLF001
        assert not mgr.poll().pause  # Too few buttons
        joy.buttons = [False] * 7 + [True]
        assert mgr.poll().pause
        mgr._joystick = None  # noqa: SLF001
        sticks = {"leftx": 0.0, "lefty": 0.0, "rightx": 0.0, "righty": 0.0, "righttrigger": 0.0}
        pad: Any = SimpleNamespace(
            name="FakePad", **sticks, a=False, leftshoulder=False, start=True, dpad=Vec2(), close=lambda: None
        )
        mgr._controller = pad  # noqa: SLF001
        state = mgr.poll()
        assert state.pause
        assert not state.fire
    finally:
        mgr.close()


def test_menu_directions_ignore_the_inversion() -> None:
    mgr = InputManager(invert_y=True)
    try:
        mgr._close_devices()  # noqa: SLF001
        for symbol in (key.UP, key.W):
            mgr._keys.on_key_press(symbol, 0)  # noqa: SLF001
            state = mgr.poll()
            assert (state.menu_x, state.menu_y) == (0.0, 1.0)
            mgr._keys.on_key_release(symbol, 0)  # noqa: SLF001
        sticks = {"leftx": 0.0, "lefty": 0.0, "rightx": 0.0, "righty": 0.0, "righttrigger": 0.0}
        buttons = {"a": False, "leftshoulder": False, "start": False}
        pad: Any = SimpleNamespace(name="FakePad", **sticks, **buttons, dpad=Vec2(-1, 0), close=lambda: None)
        mgr._controller = pad  # noqa: SLF001
        state = mgr.poll()
        assert (state.menu_x, state.menu_y) == (-1.0, 0.0)
        assert state.move_x == 0.0
    finally:
        mgr.close()


def test_losing_the_device_in_use_is_reported() -> None:
    lost: list[str] = []
    mgr = InputManager(on_device_lost=lambda: lost.append("lost"))
    try:
        with patch.object(mgr, "_attach_initial_device"):
            mgr._close_devices()  # noqa: SLF001
            pad: Any = SimpleNamespace(name="FakePad", close=lambda: None)
            other: Any = SimpleNamespace(name="OtherPad", close=lambda: None)
            mgr._controller = pad  # noqa: SLF001
            mgr._on_controller_disconnect(other)  # noqa: SLF001
            assert not lost
            mgr._on_controller_disconnect(pad)  # noqa: SLF001
            assert len(lost) == 1
            device = SimpleNamespace(name="FakeStick", is_open=False)
            joy: Any = SimpleNamespace(device=device, close=lambda: None)
            mgr._joystick = joy  # noqa: SLF001
            assert mgr.poll().device_name == "Keyboard"
            assert len(lost) == 2
            mgr.poll()
            assert len(lost) == 2
    finally:
        mgr.close()
