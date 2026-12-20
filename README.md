# dswarm

Pyglet-based 3D game project managed with [Hatch](https://hatch.pypa.io/).

## Requirements & Libraries

- **Python**: `>=3.10` (managed by Hatch)
- **pyglet** (`>=2.1.0`): OpenGL 3.3+ 3D rendering, windowing, audio, and built-in controller/joystick input (`pyglet.input.ControllerManager` / `pyglet.input.get_joysticks`)
- **numpy** (`>=2.0.0`): 3D math, vertex/instance buffers, physics, and simulation
- **pillow** (`>=10.0.0`): Texture and image loading

## Usage (Hatch)

Start the 3D starter app:

```console
hatch run start
```

(Or directly via the entry point: `hatch run dswarm`)

Check detected game controllers and joysticks:

```console
hatch run joystick-check
```

Run tests, linting/formatting, and type checks:

```console
hatch test
hatch check code
hatch check fmt
hatch run types:check
```

## Controls (Starter Scene)

- **Move**: Left Stick / `W` `A` `S` `D`
- **Ascend / Descend**: Right & Left Triggers / `E` & `Q` (or `Space` & `Left Ctrl`)
- **Camera**: Right Stick / Arrow keys
- **Boost**: Shoulder buttons / `Shift`
- **Quit**: `Esc`

## Linux Joystick Note

`pyglet.input` reads Linux evdev devices (`/dev/input/event*`). If a connected joystick/controller is not detected by `hatch run joystick-check`, verify device permissions (for example, adding your user to the `input` group or ensuring udev grants `uaccess`).

## License

`dswarm` is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.
