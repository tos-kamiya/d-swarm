# D-SWARM

English | [日本語](https://github.com/tos-kamiya/d-swarm/blob/main/README_ja-JP.md)

A 3D rail shooter for gamepad or keyboard. Launch from a carrier near Mars, and lead your five wingmen through six stages: from deep space over the moon and through an alien fleet, down to a planet and into the stronghold below its surface. Sweep the enemies with your laser, lock on to up to six of them, and let go of the button to send the missiles.

<p align="center">
  <a href="https://pypi.org/project/d-swarm/">
    <img alt="PyPI version" src="https://img.shields.io/pypi/v/d-swarm" />
  </a>
  <a href="https://pepy.tech/projects/d-swarm">
    <img alt="PyPI downloads" src="https://static.pepy.tech/personalized-badge/d-swarm?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads" />
  </a>
  <a href="https://github.com/tos-kamiya/d-swarm/blob/main/pyproject.toml">
    <img alt="Python 3.10-3.15" src="https://img.shields.io/badge/Python-3.10--3.15-3776AB?logo=python&logoColor=white" />
  </a>
</p>

![The carrier of the opening in front of Phobos and Mars](https://raw.githubusercontent.com/tos-kamiya/d-swarm/main/docs/screenshots/opening.png)

| Fleet | Planet | Stronghold |
| --- | --- | --- |
| ![Enemy fighters and gun turrets between two large ships](https://raw.githubusercontent.com/tos-kamiya/d-swarm/main/docs/screenshots/fleet.png) | ![Energy towers at dawn](https://raw.githubusercontent.com/tos-kamiya/d-swarm/main/docs/screenshots/planet.png) | ![Boss among the towers of the first room](https://raw.githubusercontent.com/tos-kamiya/d-swarm/main/docs/screenshots/stronghold.png) |

See the [release notes](https://github.com/tos-kamiya/d-swarm/blob/main/release-notes.md) for what is new.

## Requirements

- **OS**: Linux. This is the only system the game has been tested on.
- **Graphics**: a GPU and driver with OpenGL 3.3 or later
- **Python**: 3.10 or later
- **Controls**: a gamepad with two sticks, or a keyboard

The game uses sound effects without background music, including the carrier launch and the flight home.
In space you hear your own ship and cockpit alerts. In the atmosphere and inside the stronghold you can also hear shots striking enemies and explosions.

## Installation

Install the game with [pipx](https://pipx.pypa.io/):

```console
pipx install d-swarm
```

Then start it:

```console
d-swarm
```

To update or remove it:

```console
pipx upgrade d-swarm
pipx uninstall d-swarm
```

## Playing

The game starts with the launch from the carrier, and leads through all six stages. It ends with a movie and your result, which you only see if you have come all the way from the first stage.

Press fire to skip the opening or the ending. The ending ignores the button for its first second, and also if you still hold it down from the last fight. The result is always shown.

To start directly at a stage, with full HP and all wingmen:

```console
d-swarm --stage moon
```

| Name | Stage |
| --- | --- |
| `space` | 1: Borderline (fixed wide ring formation and enemy beacons) |
| `asteroid` | 2: Asteroids (crossing meteors) |
| `moon` | 3: Moon (dive over a ruined lunar city, then take cover behind crater walls from a distant laser tower) |
| `fleet` | 4: Fleet (rotating warships) |
| `planet` | 5: Dawn (shaky atmospheric entry, air and ground forces, gravity-curved shells) |
| `stronghold` | 6: Stronghold (three underground rooms whose pillars are obstacles and shields) |

The game keeps the screensaver and display sleep off while it runs, as the desktop may not notice the input of a gamepad. Add `--allow-screensaver` to let them start as usual.

Set the volume of the sound effects in the settings of the game, which are kept for the next time. To play with another volume just once, use `--volume`, from `0` to `100`.

`d-swarm --help` lists all options.

## Controls

- **Move (Screen Plane)**: Left Stick / `W` `A` `S` `D`
- **Diagonal Aim**: Right Stick / Arrow keys / `IJKL` (the stick locks targets without firing and keeps in-range locks as aim returns over 3 seconds)
- **Fire**: `A` / Right Trigger / `Space` / `Z` / `Enter` (hold: auto-laser on sighted targets and missile lock-on; release any of them, even while holding another: homing missiles at locked targets)
- **Next Stage / Retry**: press Fire after a stage is cleared or failed
- **Switch View**: `LB` / `V` (far: see more around you; close: a wider lock-on range)
- **Pause / Resume**: `Start` / `P` (the game also pauses by itself when its window loses the focus or the controller is disconnected)
- **Pause Menu**: choose with a stick, the D-pad, or the move or arrow keys, and confirm with Fire (`RESUME` returns to the game, `SETTINGS` opens the settings; there, left and right change the volume, and `BACK` returns to the pause menu)
- **Open the Settings Directly**: `O`
- **Visual Toggles**: `1` (Distance Fog) / `2` (Mark below the Ship) / `3` (Edge Highlights) / `Y` (Invert Y)
- **Mute**: `M`
- **Quit**: `Esc`

### Keyboard aiming

Move with `WASD` using your left hand, hold `Space` with your left thumb to lock on, and aim with the arrow keys or `IJKL` using your right hand. The aim keys alone only move the sight. **Release `Space` while still holding the aim keys** to launch missiles. Releasing the aim keys first lets the sight move back immediately, which can break the lock.

Moving and aiming diagonally while firing requires five simultaneous keys. Some keyboards may miss a key in this combination.

## Rules

- The ship has 100 HP. Flying into scenery costs 3 HP, being hit by an enemy attack costs 12.
- If 40 HP or more are missing when a stage is cleared, one wingman is spent to repair the ship completely.
- About one in 20 enemies carries supplies and is circled by a white dashed ring. Shoot it down to regain 5 or 10 HP at once.
- Up to 20 missiles are ready at a time, shown by the ticks below the HP bar. One more is reloaded every second. Up to 6 targets are locked, but never more than there are missiles. The laser is unlimited.
- Shoot down the blue ring that circles alone in every stage but the last to upgrade your missiles: two more locks and two more missiles each time, for up to three upgrades. It bursts into blue cubes. Ramming it gains nothing, and losing your ship loses all upgrades.
- HP and wingmen carry over to the next stage. The light gray dots to the left of the HP bar show the wingmen left, and the empty circles those lost. At 0 HP, one wingman leaves formation and you return after 2 seconds with full HP, 10 more missiles, and 3 seconds of invulnerability. If no wingmen remain when you are shot down, press fire to retry with the HP, wingmen and score you had at the start of the stage.

See the [characters](https://github.com/tos-kamiya/d-swarm/blob/main/docs/characters.md) for pictures of all ships, enemies, and bosses.

## Linux Joystick Note

The game reads Linux evdev devices (`/dev/input/event*`). If it does not react to your controller, check the permissions of the device (for example, add your user to the `input` group or make sure that udev grants `uaccess`).

## Development

The project is managed with [Hatch](https://hatch.pypa.io/). The game itself only depends on [pyglet](https://pyglet.org/) (`>=2.1.0`) for rendering, windows, and controllers, and on [wakepy](https://wakepy.readthedocs.io/) for keeping the screensaver off. Hatch also installs pillow for the tools.

See the [specification](https://github.com/tos-kamiya/d-swarm/blob/main/docs/specification.md) (Japanese) for the game design and architecture.

Run the game from a checkout of the repository. Options go at the end:

```console
hatch run play
hatch run moon-stage           # Or space-stage, asteroid-stage, fleet-stage, planet-stage, stronghold-stage
hatch run play --debug         # Show the state of the game, the display settings, and the frame rate
hatch run opening              # The opening alone
hatch run ending --wingmen 3   # The ending alone, with 0 to 5 wingmen left
hatch run joystick-check       # Inspect connected controllers and joysticks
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

## License

D-SWARM is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.

## Acknowledgments

Thanks to Claude, Gemini, and GPT for their help in developing this game. Special thanks to Claude for the 3D models, to GPT for the sound, and to Gemini for the visual and audio effects.
