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
    from pyglet.input.base import Controller, Joystick
    from pyglet.window import Window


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

    move_x: float = 0.0  # Strafe right (+1) / left (-1)
    move_y: float = 0.0  # Ascend (+1) / descend (-1)
    move_z: float = 0.0  # Forward (+1) / backward (-1)
    look_x: float = 0.0  # Yaw right (+1) / left (-1)
    look_y: float = 0.0  # Pitch up (+1) / down (-1)
    boost: bool = False
    action: bool = False
    device_name: str = "Keyboard"


class InputManager:
    """Manages pyglet game controllers, raw joysticks, and keyboard fallback."""

    def __init__(self, window: Window | None = None, deadzone: float = 0.15) -> None:
        self.deadzone = deadzone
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
            self._close_devices()
            self._attach_initial_device()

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
        move_x = 0.0
        move_y = 0.0
        move_z = 0.0
        look_x = 0.0
        look_y = 0.0
        boost = False
        action = False

        # Keyboard input
        if self._keys[key.D]:
            move_x += 1.0
        if self._keys[key.A]:
            move_x -= 1.0
        if self._keys[key.W]:
            move_z += 1.0
        if self._keys[key.S]:
            move_z -= 1.0
        if self._keys[key.SPACE] or self._keys[key.E]:
            move_y += 1.0
        if self._keys[key.LCTRL] or self._keys[key.Q]:
            move_y -= 1.0
        if self._keys[key.RIGHT]:
            look_x += 1.0
        if self._keys[key.LEFT]:
            look_x -= 1.0
        if self._keys[key.UP]:
            look_y += 1.0
        if self._keys[key.DOWN]:
            look_y -= 1.0
        if self._keys[key.LSHIFT] or self._keys[key.RSHIFT]:
            boost = True
        if self._keys[key.ENTER]:
            action = True

        # Game controller (mapped via pyglet ControllerManager)
        if self._controller is not None:
            ctrl = self._controller
            move_x += apply_deadzone(ctrl.leftx, self.deadzone)
            move_z += apply_deadzone(ctrl.lefty, self.deadzone)
            move_y += apply_deadzone(ctrl.righttrigger - ctrl.lefttrigger, self.deadzone)
            look_x += apply_deadzone(ctrl.rightx, self.deadzone)
            look_y += apply_deadzone(ctrl.righty, self.deadzone)
            boost = boost or bool(ctrl.leftshoulder or ctrl.rightshoulder)
            action = action or bool(ctrl.a)
        # Raw joystick fallback (e.g., flight sticks not in controller DB)
        elif self._joystick is not None:
            joy: Any = self._joystick
            move_x += apply_deadzone(float(joy.x), self.deadzone)
            move_z += apply_deadzone(-float(joy.y), self.deadzone)
            move_y += apply_deadzone(-float(joy.z), self.deadzone)
            look_x += apply_deadzone(float(joy.rx), self.deadzone)
            look_y += apply_deadzone(-float(joy.ry), self.deadzone)
            buttons = getattr(joy, "buttons", [])
            if len(buttons) > 0:
                action = action or bool(buttons[0])
            if len(buttons) > 1:
                boost = boost or bool(buttons[1])

        return InputState(
            move_x=clamp(move_x),
            move_y=clamp(move_y),
            move_z=clamp(move_z),
            look_x=clamp(look_x),
            look_y=clamp(look_y),
            boost=boost,
            action=action,
            device_name=self.active_device_name,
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
