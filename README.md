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
hatch run fleet-demo       # Stage 4: Alien Fleet (3 waves of 3 rotating cylindrical warships)
hatch run planet-demo      # Stage 5: Planet Descent (shaky atmospheric entry, air & ground forces, gravity-curved shells)
hatch run stronghold-demo  # Stage 6: Enemy Stronghold (3 basement rooms whose pillars are obstacles and shields)
hatch run start            # Default launch (same as `hatch run dswarm`)
```

Inspect connected controllers and joysticks:

```console
hatch run joystick-check
```

Let simulated players of three skill levels play without a window, for tuning the difficulty:

```console
hatch run simulate-player                                  # Damage per stage, broken down by source
hatch run simulate-player stage --stage planet --runs 10
hatch run simulate-player campaign --skill average         # All stages, carrying over HP and wingmen
```

Run tests, linting/formatting, and type checks:

```console
hatch test
hatch check code
hatch check fmt
hatch run types:check
```

## Rules

- The ship has 100 HP. Flying into scenery costs 3 HP, being hit by an enemy attack costs 12.
- If 40 HP or more are missing when a stage is cleared, one wingman is spent to repair the ship completely.
- About one in 20 enemies carries supplies and is circled by a white dashed ring. Destroy it while the ring is bright, then fly through the green voxels it leaves to regain 5 or 10 HP.
- Up to 20 missiles are ready at a time, shown by the ticks below the HP bar. One more is reloaded every second. The laser is unlimited.
- HP and wingmen carry over to the next stage. At 0 HP the stage starts over.

## Controls

- **Move (Screen Plane)**: Left Stick / `W` `A` `S` `D`
- **Diagonal Aim**: Right Stick / Arrow keys
- **Fire**: `L1` / `R1` (shoulder buttons) / `A` / Right Trigger / `Space` / `Z` / `Enter` (hold: auto-laser on sighted targets; press or release any of them, even while holding another: homing missiles at locked targets)
- **Next Stage / Retry**: press Fire after a stage is cleared or failed
- **Switch Demo Stage**: `Tab` (`space` → `asteroid` → `moon` → `fleet` → `planet` → `stronghold`)
- **Visual Toggles**: `1` (Distance Fog) / `2` (Drop Shadow) / `3` (Edge Highlights) / `I` (Invert Y)
- **Reset / Quit**: `R` / `Esc`

## Linux Joystick Note

`pyglet.input` reads Linux evdev devices (`/dev/input/event*`). If a connected joystick/controller is not detected by `hatch run joystick-check`, verify device permissions (for example, adding your user to the `input` group or ensuring udev grants `uaccess`).

## License

`dswarm` is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.
