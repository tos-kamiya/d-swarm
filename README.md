# dswarm

Pyglet-based 3D rail shooter project managed with [Hatch](https://hatch.pypa.io/).

See [docs/specification.md](docs/specification.md) for the game design and architecture specification.

## Requirements & Libraries

- **Python**: `>=3.10` (managed by Hatch)
- **pyglet** (`>=2.1.0`): OpenGL 3.3 Core 3D rendering, windowing, audio, and built-in controller/joystick input (`pyglet.input.ControllerManager` / `pyglet.input.get_joysticks`)
- **numpy** (`>=2.0.0`): 3D math, vertex/instance buffers, physics, and simulation
- **pillow** (`>=10.0.0`): Texture and image loading

## Prototype Demos (Hatch)

Launch any of the current stage prototypes:

```console
hatch run space-demo       # Stage 1: Deep Space (fixed wide ring formation & enemy beacons)
hatch run asteroid-demo    # Stage 2: Asteroid Belt (crossing meteors, edge warnings, plane-split translucency)
hatch run moon-demo        # Stage 3: Moon (crater wall cover & distant laser tower impact markers)
hatch run station-demo     # Stage 4: Space Station (3 disjoint rotating cylinders with single-barrel turrets)
hatch run planet-demo      # Stage 5: Planet Descent (V-chevron formation & crater/tower approach)
hatch run stronghold-demo  # Stage 6: Enemy Stronghold (3-layer subterranean dome boss rush)
hatch run start            # Default launch (same as `hatch run dswarm`)
```

Inspect connected controllers and joysticks:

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

## Controls

- **Move (Screen Plane)**: Left Stick / `W` `A` `S` `D`
- **Diagonal Aim**: Right Stick / Arrow keys
- **Instant Laser**: `A` / Right Trigger / `Space` / `Z` / `Enter`
- **Homing Missile (Locked Targets)**: `B` / `X` / `E` / `M` / `V`
- **Boost / Brake**: `RB` / `LB` (or Left Trigger) / `Shift` / `Ctrl`
- **Switch Demo Stage**: `Tab` (`space` → `asteroid` → `moon` → `station` → `planet` → `stronghold`)
- **Visual Toggles**: `1` (Distance Fog) / `2` (Drop Shadow) / `3` (Edge Highlights) / `I` (Invert Y)
- **Reset / Quit**: `R` / `Esc`

## Linux Joystick Note

`pyglet.input` reads Linux evdev devices (`/dev/input/event*`). If a connected joystick/controller is not detected by `hatch run joystick-check`, verify device permissions (for example, adding your user to the `input` group or ensuring udev grants `uaccess`).

## License

`dswarm` is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.
