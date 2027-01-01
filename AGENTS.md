# AGENTS.md

Guidelines for coding agents working on `dswarm`.

## Project Overview

- **dswarm** is a Python 3D game built on **pyglet 2.1+** (OpenGL 3.3 Core) with joystick / game controller and keyboard input support.
- Dependencies, virtual environments, testing, linting, formatting, and type checking are managed with **Hatch** (`pyproject.toml`).

## Repository Layout

- `pyproject.toml` — Project metadata, dependencies, and Hatch environments/scripts.
- `src/dswarm/__about__.py` — Package version (`__version__`).
- `src/dswarm/main.py` — `GameWindow`, main loop, 3D scene pass, and 2D HUD pass.
- `src/dswarm/graphics.py` — OpenGL 3.3 Core shaders (`WindowBlock` UBO) and CPU-side mesh builders.
- `src/dswarm/shadows.py` — What the sun sees when the shadow maps of the opening and the moon stage are drawn.
- `src/dswarm/models.py` / `src/dswarm/assets/` — Loader of the solid ship models / the exported `.model` and `.wav` files.
- `src/dswarm/opening.py` / `src/dswarm/ending.py` — Movies before the first stage and after the last one: where the ships and the camera are at any instant. `main.py` draws them.
- `src/dswarm/world.py` — `GameWorld`: headless game state, the course of a frame, formation, collisions, and camera.
- `src/dswarm/enemies.py` — `EnemyMotion` (`world.enemy_motion`): how the enemies that several stages share move and fire.
- `src/dswarm/weapons.py` — `Weapons` (`world.weapons`): aiming, lock-on, lasers, missiles, and shots.
- `src/dswarm/damage.py` — `Damage` (`world.damage`): what a hit does to enemies, guns, and bosses. What follows for a boss is in its stage.
- `src/dswarm/poses.py` — How the models of enemies, guns, and boss parts are placed, for drawing them and their wrecks.
- `src/dswarm/stages/` — Rules of the single stages, a class for each (`world.moon_stage` and so on), which work on the state in `GameWorld`.
- `src/dswarm/tuning.py` — Numbers of the game rules (speeds, sizes, HP, timings). The Blender scripts read some of them too.
- `src/dswarm/entities.py` — Data classes of the player, enemies, ships, bosses, shots, and camera, and the names of their kinds.
- `src/dswarm/placement.py` — Builders of the ships, enemies, guns, and bosses that wait in each stage.
- `src/dswarm/squadron.py` — HP, damage, wingman repair, and stage carry-over rules.
- `src/dswarm/allies.py` — The squadrons that already fight on the ground of the planet stage: where their ships and the lights of their fights are at any instant (scenery without collisions).
- `src/dswarm/far_fleet.py` — The rest of the alien fleet, far around the fleet stage: where the lights of its ships and small craft are at any instant (scenery without collisions).
- `src/dswarm/planet.py` / `src/dswarm/cover.py` — Entry turbulence and ballistics / stronghold pillars and line of sight.
- `src/dswarm/wreck.py` — How enemies come apart when shot down: the sequences of each shape and the motion of the pieces (`*_wreck.model`).
- `src/dswarm/gravity_stake.py` — The small alien device on floating rocks: its model, ring of light, and place on a rock (scenery without collisions).
- `src/dswarm/ruins.py` — What is left of the factory on the coast around the shaft of the planet stage: roads, harbor, tanks, and chimneys (scenery without collisions).
- `src/dswarm/factory.py` — Places of the cranes and transporters in the first room of the stronghold, and of the half-built weapons in the second one (scenery without collisions).
- `src/dswarm/simulation.py` — Simulated player with skill levels, used by `tools/simulate_player.py`.
- `src/dswarm/sound.py` — `SoundEffects`: chooses the sounds for `world.events`, the events of a frame / `Speaker`: plays them through pyglet.
- `src/dswarm/menu.py` — `PauseMenu`: the pause and what is chosen in its menu and in the settings. `main.py` draws them.
- `src/dswarm/settings.py` — Loads and saves what the player has set (the volume) in the settings folder of the system.
- `src/dswarm/input.py` — `InputManager` (`ControllerManager` with hot-plug, raw `Joystick` fallback, keyboard fallback), deadzone math, and CLI joystick checker.
- `assets/ship/build_ship.py` — Blender script that models the player ship and wingman. Same commands as the enemy script; export again after changing it.
- `assets/ship/build_carrier.py` — Blender script that models the carrier of the opening, and the details of its catapult that are only drawn while the camera rides along. Same commands as the enemy script.
- `assets/ship/hex_carrier.blend` — The carrier for looking at in Blender, saved by the preview of its script. Only in the repository, not in the package.
- `assets/enemy/build_enemies.py` — Blender script that models the enemies of the deep space, asteroid, and moon stages. Its docstring has the preview and export commands; export again after changing it.
- `assets/fleet/build_fleet.py` — Blender script that models the ships of the fleet stage and the units on them. Same commands as the enemy script.
- `assets/planet/build_planet.py` — Blender script that models the enemies, the boss fortress, and the energy towers of the planet stage. Same commands as the enemy script.
- `assets/stronghold/build_stronghold.py` — Blender script that models the bosses and the round columns of the stronghold stage. Same commands as the enemy script. The square towers are in the planet script.
- `assets/stronghold/build_rooms.py` — Blender script that models the rooms of the stronghold stage, and the cranes and transporters in the first one. Same commands as the enemy script.
- `assets/stronghold/build_arsenal.py` — Blender script that models the half-built weapons in the second room of the stronghold from the models of the other scripts. Export it again after changing those. Same commands as the enemy script.
- `assets/sound/build_sounds.py` — Plain Python script that synthesizes the sound effects (`.wav`), without Blender. Its docstring has the preview and export commands; export again after changing it.
- `assets/model_kit.py` — Materials, shapes, previews, and command line shared by all seven scripts.
- `assets/export_model.py` — Exporter of the `.model` files, shared by all seven scripts.
- `tests/` — Headless unit tests (`pytest`).
- `README.md` / `README_ja-JP.md` — Introduction for players, in English and Japanese. Keep both in step.
- `release-notes.md` — Release history for players. Add an entry whenever the version changes, covering everything since the last one.
- `docs/specification.md` — Game specification (Japanese). Keep it in step with every gameplay change.
- `docs/difficulty.md` / `docs/campaign-*.csv` — Difficulty measured with the simulated player, a chapter for each version (Japanese) / its records by stage. Save the records with `hatch run simulate-player campaign --runs 20 --csv FILE`. Add a chapter for a new measurement, and leave the old ones as they are.
- `docs/characters.md` / `docs/characters_ja-JP.md` / `docs/characters/` — Table of the characters with their internal names and stages, in English and Japanese / its images, saved by `hatch run capture catalog docs/characters`. Keep all in step with the models.
- `docs/screenshots/` — Images in `README.md`, which links to them by absolute URLs, as PyPI shows it too.
- `tools/simulate_player.py` — Simulated play of all stages for difficulty tuning.
- `tools/simulate_fleet_boss.py` — Headless player simulation of the Stage 4 boss fight for difficulty tuning (Stage 4 only).
- `tools/capture.py` — Saves images of the game for checking its visuals (needs a display or `xvfb-run`).

## Hatch Commands

Always run commands and manage dependencies through Hatch (edit `pyproject.toml` rather than running bare `pip install`):

```bash
hatch run play             # Play the whole game from the first stage
hatch run planet-stage     # Start from a certain stage (space | asteroid | moon | fleet | planet | stronghold)
hatch run opening          # Play the opening alone, then quit
hatch run ending           # Play the ending alone, then quit (args: --wingmen 0-5)
hatch run joystick-check   # Inspect connected controllers / joysticks
hatch run simulate-fleet-boss  # Simulate the Stage 4 boss fight (args: fight | watch)
hatch run simulate-player  # Simulate players on all stages (args: stage | campaign)
hatch run capture          # Save images of the game (args: times | ending | closest | stages | siege | catalog | sheet)
hatch test                 # Run pytest unit tests
hatch check code           # Run ruff linter (add --fix to auto-fix)
hatch check fmt            # Check ruff formatting (add --fix to format)
hatch run types:check      # Run mypy type checker
```

## Coding & Architecture Guidelines

- **Python & Typing**: Target Python `>=3.10`. Include `from __future__ import annotations`, SPDX MIT license headers on new `.py` files, and complete type annotations so `hatch run types:check` passes cleanly.
- **Modern pyglet 2.x / OpenGL 3.3+**: Use `ShaderProgram`, `WindowBlock` (`window.projection` / `window.view`), `pyglet.math`, and `VertexList` / `Batch`. Do not use legacy fixed-function OpenGL (`glBegin`, `glEnd`, `glMatrixMode`, etc.).
- **Headless Testability**: Keep pure math, game state, mesh generation, and input processing decoupled from OpenGL window creation so `hatch test` runs without a display.
- **Input Support**: Whenever adding or modifying player controls, keep both controller/joystick (`pyglet.input`) and keyboard fallback working in `src/dswarm/input.py`.
- **Lint Rules**: `hatch check code` enforces strict Ruff rules (including `T201` no `print`, `ARG` unused args, `PLR2004` magic numbers). Use `logging` for runtime logs or `sys.stdout.write` for intentional CLI output.

## Verification Checklist

Before finishing a task or committing, run:

```bash
hatch check code
hatch check fmt
hatch run types:check
hatch test
```

When modifying rendering or window initialization, also perform a brief runtime smoke check of `GameWindow` if a display is available.

## Commit Messages (Semantic / Conventional Commits)

Use **Conventional Commits** for all commit messages:

```text
<type>(<optional scope>): <short imperative summary>

[optional body explaining why]

[optional footer(s), e.g., BREAKING CHANGE: ...]
```

### Allowed Types

- `feat`: A new feature
- `fix`: A bug fix
- `refactor`: Code restructuring without changing behavior
- `perf`: Performance improvement
- `docs`: Documentation changes only
- `test`: Adding or updating tests
- `style`: Formatting / whitespace changes with no logic impact
- `build`: Build system, Hatch config, or dependency changes
- `ci`: CI/CD configuration changes
- `chore`: Maintenance tasks not affecting `src/` or `tests/`
- `revert`: Reverting a previous commit

### Rules & Examples

- Write the summary in the imperative mood, lowercase, concise (<= 72 chars), with no trailing period.
- Use `<type>!:` or a `BREAKING CHANGE:` footer for breaking changes.
- Suggested scopes: `graphics`, `input`, `camera`, `physics`, `audio`, `hud`, `deps`, `hatch`.

Examples:

- `feat(input): add configurable trigger deadzone for gamepads`
- `fix(graphics): restore depth test state before 3d render pass`
- `refactor(main): extract camera controller into dedicated module`
- `test(input): cover raw joystick fallback when no controller is mapped`
- `build(deps): pin pyglet>=2.1.0 and numpy>=2.0.0 in pyproject.toml`
- `docs: add hatch workflow and linux joystick setup instructions`
