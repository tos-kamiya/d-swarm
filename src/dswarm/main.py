# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

import pyglet
from pyglet import gl
from pyglet.math import Mat4, Vec3
from pyglet.window import key

from dswarm.graphics import (
    build_cube_mesh,
    build_grid_mesh,
    create_lit_program,
    create_unlit_program,
)
from dswarm.input import InputManager

TURN_THRESHOLD = 0.05


class GameWindow(pyglet.window.Window):
    """Minimal 3D pyglet game window with joystick/controller and keyboard input."""

    def __init__(self, width: int = 1280, height: int = 720, caption: str = "dswarm") -> None:
        config = gl.Config(double_buffer=True, depth_size=24, sample_buffers=1, samples=4)  # type: ignore[abstract]
        try:
            super().__init__(width=width, height=height, caption=caption, resizable=True, config=config)
        except pyglet.window.NoSuchConfigException:
            super().__init__(width=width, height=height, caption=caption, resizable=True)

        self.input_manager = InputManager(window=self)

        # Shaders & geometry
        self._lit_program = create_lit_program()
        self._unlit_program = create_unlit_program()

        cube = build_cube_mesh(size=1.0)
        self._cube_vlist = self._lit_program.vertex_list_indexed(
            cube.vertex_count,
            gl.GL_TRIANGLES,
            cube.indices,
            position=("f", cube.positions),
            normal=("f", cube.normals),
            color=("f", cube.colors),
        )

        grid = build_grid_mesh(half_extent=16, step=1.0)
        self._grid_vlist = self._unlit_program.vertex_list(
            grid.vertex_count,
            gl.GL_LINES,
            position=("f", grid.positions),
            color=("f", grid.colors),
        )

        # Player & camera state
        self._player_pos = Vec3(0.0, 1.0, 0.0)
        self._player_yaw = 0.0
        self._camera_yaw = 0.0
        self._camera_pitch = -0.35
        self._camera_distance = 6.5

        # 2D HUD
        self._hud_batch = pyglet.graphics.Batch()
        self._fps_display = pyglet.window.FPSDisplay(self)
        self._status_label = pyglet.text.Label(
            "",
            x=12,
            y=height - 24,
            color=(230, 235, 245, 255),
            batch=self._hud_batch,
        )
        self._help_label = pyglet.text.Label(
            "Move: Left Stick / WASD | Up/Down: Triggers / E,Q | Camera: Right Stick / Arrows | Esc: Quit",
            x=12,
            y=height - 46,
            font_size=10,
            color=(175, 185, 200, 255),
            batch=self._hud_batch,
        )

        gl.glClearColor(0.08, 0.10, 0.14, 1.0)
        pyglet.clock.schedule_interval(self.update, 1.0 / 60.0)

    def on_resize(self, width: int, height: int) -> None:
        super().on_resize(width, height)
        self._status_label.y = height - 24
        self._help_label.y = height - 46

    def on_key_press(self, symbol: int, _modifiers: int) -> None:
        if symbol == key.ESCAPE:
            self.close()

    def on_close(self) -> None:
        self.input_manager.close()
        super().on_close()

    def update(self, dt: float) -> None:
        state = self.input_manager.poll()

        # Rotate camera with right stick / arrow keys
        look_speed = 1.8
        self._camera_yaw -= state.look_x * look_speed * dt
        self._camera_pitch = max(
            -1.2,
            min(0.6, self._camera_pitch + state.look_y * look_speed * dt),
        )

        # Move relative to camera horizontal facing
        move_speed = 9.0 if state.boost else 4.5
        forward = Vec3(-math.sin(self._camera_yaw), 0.0, -math.cos(self._camera_yaw))
        right = Vec3(math.cos(self._camera_yaw), 0.0, -math.sin(self._camera_yaw))

        velocity = (right * state.move_x + forward * state.move_z + Vec3(0.0, state.move_y, 0.0)) * move_speed

        self._player_pos = Vec3(
            self._player_pos.x + velocity.x * dt,
            max(0.5, self._player_pos.y + velocity.y * dt),
            self._player_pos.z + velocity.z * dt,
        )

        if abs(state.move_x) > TURN_THRESHOLD or abs(state.move_z) > TURN_THRESHOLD:
            self._player_yaw = math.atan2(velocity.x, velocity.z)

        self._status_label.text = (
            f"Input: {state.device_name} | "
            f"Pos: ({self._player_pos.x:+.1f}, {self._player_pos.y:+.1f}, {self._player_pos.z:+.1f})"
        )

    def on_draw(self) -> None:
        self.clear()

        # --- 3D pass ---
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_CULL_FACE)

        aspect = self.width / max(self.height, 1)
        self.projection = Mat4.perspective_projection(aspect, z_near=0.1, z_far=200.0, fov=60.0)

        cam_offset = Vec3(
            math.sin(self._camera_yaw) * math.cos(self._camera_pitch) * self._camera_distance,
            -math.sin(self._camera_pitch) * self._camera_distance,
            math.cos(self._camera_yaw) * math.cos(self._camera_pitch) * self._camera_distance,
        )
        cam_pos = self._player_pos + cam_offset
        self.view = Mat4.look_at(cam_pos, self._player_pos, Vec3(0.0, 1.0, 0.0))

        with self._unlit_program:
            self._unlit_program["model"] = Mat4()
            self._grid_vlist.draw(gl.GL_LINES)

        with self._lit_program:
            model = Mat4.from_translation(self._player_pos) @ Mat4.from_rotation(self._player_yaw, Vec3(0.0, 1.0, 0.0))
            self._lit_program["model"] = model
            self._lit_program["light_dir"] = (0.5, 0.9, 0.4)
            self._cube_vlist.draw(gl.GL_TRIANGLES)

        # --- 2D HUD pass ---
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)

        self.projection = Mat4.orthogonal_projection(0, self.width, 0, self.height, -1, 1)
        self.view = Mat4()
        self._hud_batch.draw()
        self._fps_display.draw()


def main() -> None:
    """Launch the 3D pyglet application."""
    GameWindow()
    pyglet.app.run()


if __name__ == "__main__":
    main()
