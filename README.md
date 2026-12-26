# dswarm

Pyglet-based 3D rail shooter project managed with [Hatch](https://hatch.pypa.io/).

See [docs/specification.md](docs/specification.md) for the game design and architecture specification.

## Requirements & Libraries

- **Python**: `>=3.10` (managed by Hatch)
- **pyglet** (`>=2.1.0`): OpenGL 3.3 Core 3D rendering, windowing, audio, and built-in controller/joystick input (`pyglet.input.ControllerManager` / `pyglet.input.get_joysticks`)
- **numpy** (`>=2.0.0`): 3D math, vertex/instance buffers, physics, and simulation
- **pillow** (`>=10.0.0`): Texture and image loading

## Playing (Hatch)

Play the carrier launch opening and all six stages. Press fire to skip the opening. Release the button before firing in combat.

```console
hatch run play
```

Start directly at a stage with full HP and all wingmen, skipping the opening:

```console
hatch run space-stage      # Stage 1: Borderline (fixed wide ring formation & enemy beacons)
hatch run asteroid-stage   # Stage 2: Asteroid Belt (crossing meteors, edge warnings, plane-split translucency)
hatch run moon-stage       # Stage 3: Moon (crater wall cover & distant laser tower impact markers)
hatch run fleet-stage      # Stage 4: Alien Fleet (3 waves of 3 rotating cylindrical warships)
hatch run planet-stage     # Stage 5: Planet Descent (shaky atmospheric entry, air & ground forces, gravity-curved shells)
hatch run stronghold-stage # Stage 6: Enemy Stronghold (3 basement rooms whose pillars are obstacles and shields)
```

Add `--debug` to any of these commands to show the state of the game, the display settings, and the frame rate:

```bash
hatch run play --debug
```

The game ends with a movie, which only plays if you have come all the way from the first stage. To watch the opening or the ending alone:

```bash
hatch run opening
hatch run ending --wingmen 3  # With 0 to 5 wingmen left
```

Inspect connected controllers and joysticks:

```console
hatch run joystick-check
```

Let simulated players of four skill levels play without a window, for tuning the difficulty:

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
- About one in 20 enemies carries supplies and is circled by a white dashed ring. Shoot it down to regain 5 or 10 HP at once.
- Up to 20 missiles are ready at a time, shown by the ticks below the HP bar. One more is reloaded every second. Up to 6 targets are locked, but never more than there are missiles. The laser is unlimited.
- HP and wingmen carry over to the next stage. At 0 HP, one wingman leaves formation and you return after 2 seconds with full HP and 3 seconds of invulnerability. If no wingmen remain when you are shot down, press fire to retry with the HP, wingmen and score you had at the start of the stage.

## Controls

- **Move (Screen Plane)**: Left Stick / `W` `A` `S` `D`
- **Diagonal Aim**: Right Stick / Arrow keys (the stick locks targets without firing and keeps in-range locks as aim returns over 3 seconds)
- **Fire**: `A` / Right Trigger / `Space` / `Z` / `Enter` (hold: auto-laser on sighted targets and missile lock-on; release any of them, even while holding another: homing missiles at locked targets)
- **Next Stage / Retry**: press Fire after a stage is cleared or failed
- **Switch View**: `LB` / `V` (far: see more around you; close: a wider lock-on range)
- **Switch Stage**: `Tab` (`space` → `asteroid` → `moon` → `fleet` → `planet` → `stronghold`)
- **Visual Toggles**: `1` (Distance Fog) / `2` (Drop Shadow) / `3` (Edge Highlights) / `I` (Invert Y)
- **Reset / Quit**: `R` / `Esc`

### Keyboard aiming

Move with `WASD` using your left hand, hold `Space` with your left thumb to lock on, and aim with the arrow keys using your right hand. The arrow keys alone only move the sight. **Release `Space` while still holding the arrow keys** to launch missiles. Releasing the arrows first lets the sight move back immediately, which can break the lock.

Moving and aiming diagonally while firing requires five simultaneous keys. Some keyboards may miss a key in this combination.

## Linux Joystick Note

`pyglet.input` reads Linux evdev devices (`/dev/input/event*`). If a connected joystick/controller is not detected by `hatch run joystick-check`, verify device permissions (for example, adding your user to the `input` group or ensuring udev grants `uaccess`).

## License

`dswarm` is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.
