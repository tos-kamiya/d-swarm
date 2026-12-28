# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pyglet
from pyglet import input as pyglet_input
from pyglet.window import key

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyglet.input.base import Controller, Joystick
    from pyglet.window import Window

TRIGGER_FIRE_THRESHOLD = 0.25
JOYSTICK_VIEW_BUTTON = 4  # The left shoulder of common pads
JOYSTICK_PAUSE_BUTTON = 7  # Start of common pads
FIRE_KEYS = {"space": key.SPACE, "z": key.Z, "enter": key.ENTER}


def clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    """Clamp a numeric value to the inclusive range [low, high]."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def apply_deadzone(value: float, deadzone: float = 0.15) -> float:
    """Apply a rescaled deadzone to an analog axis in [-1.0, 1.0]."""
    clamped = clamp(value, -1.0, 1.0)
    magnitude = abs(clamped)
    if magnitude <= deadzone or deadzone >= 1.0:
        return 0.0
    rescaled = (magnitude - deadzone) / (1.0 - deadzone)
    return rescaled if clamped > 0.0 else -rescaled


@dataclass(slots=True)
class InputState:
    """Unified polled input state combining joystick/controller and keyboard."""

    move_x: float = 0.0  # Screen-plane right (+1) / left (-1)
    move_y: float = 0.0  # Screen-plane up (+1) / down (-1)
    aim_x: float = 0.0  # Diagonal aim right (+1) / left (-1)
    aim_y: float = 0.0  # Diagonal aim up (+1) / down (-1)
    fire: bool = False  # Any fire button is held: auto-laser on sighted targets
    fire_buttons: frozenset[str] = frozenset()  # Releasing any held button triggers a salvo
    device_name: str = "Keyboard"
    stick_aim: bool = False
    switch_view: bool = False  # Held; a new press switches between the far and the close camera
    pause: bool = False  # Held; a new press pauses the game or resumes it
    menu_x: float = 0.0  # Right (+1) / left (-1) in menus, by any stick, D-pad, or keys
    menu_y: float = 0.0  # Up (+1) / down (-1) in menus, never inverted


class InputManager:
    """Manages pyglet game controllers, raw joysticks, and keyboard fallback."""

    def __init__(
        self,
        window: Window | None = None,
        deadzone: float = 0.15,
        *,
        invert_y: bool = False,
        on_device_lost: Callable[[], None] | None = None,
    ) -> None:
        """Open the first device. When the one in use is disconnected, on_device_lost is called."""
        self._on_device_lost = on_device_lost
        self.deadzone = deadzone
        self.invert_y = invert_y
        self._window = window
        self._keys = key.KeyStateHandler()
        if window is not None:
            window.push_handlers(self._keys)

        self._controller_manager = pyglet_input.ControllerManager()
        self._controller_manager.set_handlers(
            on_connect=self._on_controller_connect,
            on_disconnect=self._on_controller_disconnect,
        )

        self._controller: Controller | None = None
        self._joystick: Joystick | None = None

        self._attach_initial_device()

    @property
    def active_device_name(self) -> str:
        if self._controller is not None:
            return f"Controller: {self._controller.name}"
        if self._joystick is not None:
            return f"Joystick: {self._joystick.device.name}"
        return "Keyboard"

    def _attach_initial_device(self) -> None:
        controllers = self._controller_manager.get_controllers()
        if controllers:
            self._open_controller(controllers[0])
            return

        joysticks = pyglet_input.get_joysticks()
        if joysticks:
            self._open_joystick(joysticks[0])

    def _open_controller(self, controller: Controller) -> None:
        self._close_devices()
        controller.open(window=self._window)
        self._controller = controller

    def _open_joystick(self, joystick: Joystick) -> None:
        self._close_devices()
        joystick.open(window=self._window)
        self._joystick = joystick

    def _on_controller_connect(self, controller: Controller) -> None:
        if self._controller is None:
            self._open_controller(controller)

    def _on_controller_disconnect(self, controller: Controller) -> None:
        if self._controller is controller:
            self._replace_lost_device()

    def _replace_lost_device(self) -> None:
        self._close_devices()
        self._attach_initial_device()
        if self._on_device_lost is not None:
            self._on_device_lost()

    def _close_devices(self) -> None:
        if self._controller is not None:
            self._controller.close()
            self._controller = None
        if self._joystick is not None:
            self._joystick.close()
            self._joystick = None

    def close(self) -> None:
        """Close any opened input devices."""
        self._close_devices()

    def poll(self) -> InputState:
        """Return the current combined input state."""
        # No event tells that a raw joystick is gone, but pyglet closes its device then
        if self._joystick is not None and not self._joystick.device.is_open:
            self._replace_lost_device()
        move_x = 0.0
        move_y = 0.0
        aim_x = 0.0
        aim_y = 0.0
        fire_buttons: set[str] = set()
        switch_view = bool(self._keys[key.V])
        pause = bool(self._keys[key.P])

        # Keyboard: WASD moves across screen plane, Arrow keys / IJKL aim diagonally into depth
        if self._keys[key.D]:
            move_x += 1.0
        if self._keys[key.A]:
            move_x -= 1.0
        if self._keys[key.W]:
            move_y += 1.0
        if self._keys[key.S]:
            move_y -= 1.0
        if self._keys[key.RIGHT] or self._keys[key.L]:
            aim_x += 1.0
        if self._keys[key.LEFT] or self._keys[key.J]:
            aim_x -= 1.0
        if self._keys[key.UP] or self._keys[key.I]:
            aim_y += 1.0
        if self._keys[key.DOWN] or self._keys[key.K]:
            aim_y -= 1.0
        fire_buttons.update(name for name, symbol in FIRE_KEYS.items() if self._keys[symbol])

        keyboard_aim = bool(aim_x or aim_y)
        pad_x = pad_y = 0.0

        # Game controller (left stick = move, right stick = diagonal aim)
        # Note: pyglet Controller.lefty / righty follow raw SDL/evdev sign (down = +1, up = -1),
        # so negate Y to map stick-up -> +1 (screen up) and stick-down -> -1 (screen down).
        if self._controller is not None:
            ctrl = self._controller
            move_x += apply_deadzone(ctrl.leftx, self.deadzone)
            move_y += apply_deadzone(-ctrl.lefty, self.deadzone)
            aim_x += apply_deadzone(ctrl.rightx, self.deadzone)
            aim_y += apply_deadzone(-ctrl.righty, self.deadzone)
            if ctrl.a:
                fire_buttons.add("a")
            if ctrl.righttrigger > TRIGGER_FIRE_THRESHOLD:
                fire_buttons.add("righttrigger")
            switch_view = switch_view or bool(ctrl.leftshoulder)
            pause = pause or bool(ctrl.start)
            pad_x, pad_y = ctrl.dpad
        # Raw joystick fallback (x/y = move, rx/ry = diagonal aim)
        elif self._joystick is not None:
            joy: Any = self._joystick
            move_x += apply_deadzone(float(joy.x), self.deadzone)
            move_y += apply_deadzone(-float(joy.y), self.deadzone)
            aim_x += apply_deadzone(float(joy.rx), self.deadzone)
            aim_y += apply_deadzone(-float(joy.ry), self.deadzone)
            buttons = getattr(joy, "buttons", [])
            if len(buttons) > 0 and buttons[0]:
                fire_buttons.add("button0")
            if len(buttons) > JOYSTICK_VIEW_BUTTON and buttons[JOYSTICK_VIEW_BUTTON]:
                switch_view = True
            if len(buttons) > JOYSTICK_PAUSE_BUTTON and buttons[JOYSTICK_PAUSE_BUTTON]:
                pause = True

        menu_x = clamp(move_x + aim_x + pad_x)
        menu_y = clamp(move_y + aim_y + pad_y)
        if self.invert_y:
            move_y = -move_y
            aim_y = -aim_y

        return InputState(
            move_x=clamp(move_x),
            move_y=clamp(move_y),
            aim_x=clamp(aim_x),
            aim_y=clamp(aim_y),
            fire=bool(fire_buttons),
            fire_buttons=frozenset(fire_buttons),
            device_name=self.active_device_name,
            stick_aim=not keyboard_aim and bool(aim_x or aim_y),
            switch_view=switch_view,
            pause=pause,
            menu_x=menu_x,
            menu_y=menu_y,
        )


def check_joysticks() -> None:
    """Print detected controllers and joysticks for troubleshooting."""
    controllers = pyglet_input.get_controllers()
    joysticks = pyglet_input.get_joysticks()

    lines = [
        f"pyglet version: {pyglet.version}",
        f"Detected Controllers ({len(controllers)}):",
        *(f"  [{idx}] {controller.name} (guid={controller.guid})" for idx, controller in enumerate(controllers)),
        f"Detected Raw Joysticks ({len(joysticks)}):",
        *(f"  [{idx}] {joystick.device.name}" for idx, joystick in enumerate(joysticks)),
    ]

    if not controllers and not joysticks:
        lines.append(
            "\nNo joystick or controller detected.\n"
            "On Linux, ensure the device is connected and readable under /dev/input/event* "
            "(e.g., your user is in the 'input' group or udev grants uaccess permissions)."
        )

    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    check_joysticks()
