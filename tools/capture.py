# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001, SLF001  (standalone script, not a package; it reaches into the game to set up scenes)
"""Save images of the game while a simulated player flies, for checking its visuals.

times:   one stage at the given times.
ending:  the ending at the given times, with some number of wingmen left.
closest: every kind of enemy of one stage at its closest approach, as the whole screen and enlarged.
stages:  all stages at the same time, for a quick check that nothing broke.
siege:   the phases of the boss fight of the planet stage.
catalog: every character by itself, for docs/characters.md.
sheet:   put images together into one.

All but "sheet" need a display. Without one, or to keep the window out of the way, run them under xvfb:
env -u WAYLAND_DISPLAY xvfb-run -a -s "-screen 0 1280x720x24" hatch run capture times OUT planet 4 12 24
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyglet
from PIL import Image
from pyglet import gl
from pyglet.math import Mat4, Vec3

from dswarm.entities import DomeBoss
from dswarm.graphics import build_basis_matrix
from dswarm.main import (
    BOSS_ASTEROID_BUMP_STRENGTH,
    BOSS_ASTEROID_SHADE_STRENGTH,
    BOSS_ASTEROID_TILE,
    BOSS_GLOSS,
    FLEET_SHIP_MODELS,
    POLISHED_SHAPES,
    ROCK_TEX_UNIT,
    GameWindow,
    _project_to_screen,
    _SolidDraw,
)
from dswarm.models import load_model
from dswarm.poses import tower_part_placement
from dswarm.simulation import SKILLS, SimulatedPilot
from dswarm.tuning import (
    ASTEROID_BOSS_DRIVER_OFFSET,
    ASTEROID_BOSS_ROBOT_OFFSET,
    CROSSFIRE_GUN_TINT,
    SIEGE_BOSS_CORE_HEIGHT,
    STAGE_ORDER,
)
from dswarm.world import GameWorld
from dswarm.wreck import generator_orientation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dswarm.entities import StageId

FRAME_TIME = 1.0 / 60.0
FRAMES_PER_CHECK = 6
MIN_DISTANCE = 14.0  # Closer enemies fill the screen
CLOSER_RATIO = 0.85  # An enemy is saved again when it has come this much closer
SCREEN_MARGIN = (120, 80)  # Also half of the size of the enlarged part
ZOOM = 3
CATALOG_SIZE = (400, 300)
CATALOG_BACKGROUND = (0.13, 0.16, 0.22, 1.0)
CATALOG_FOV = 24.0
CATALOG_MARGIN = 1.08
CATALOG_BACKDROP = 200.0  # The asteroid of a boss reaches this far behind it
FRONT_VIEW = Vec3(0.62, 0.42, 1.0)  # From the model to the camera. Enemies face +Z
LOW_VIEW = Vec3(0.55, -0.35, 1.0)  # Shows the belly
CATALOG_MODELS = (
    *(
        "fighter",
        "chain",
        "charger",
        "spiral",
        "crab",
        "hatch_drone",
        "repair_bot",
        "howitzer",
        "tank",
        "infantry",
        "springer",
        "beacon",
    ),
    *("turret", "small_turret", "heavy_turret"),
    *("boss", "generator", "mining_robot", "mass_driver", "leech", "siege_mortar", "siege_reserve", "siege_core"),
    *("laser_cannon", "tower_panel", "tower_pillar", "warden", "crusher", "overmind", "boss_pod"),
    *FLEET_SHIP_MODELS,
)


class Recorder:
    """Run the game step by step and save its images. The player takes no damage."""

    def __init__(self, stage: StageId, out: Path, *, skill: str = "novice", attack_from: float = 0.0) -> None:
        """Open the window. The simulated player starts to play at attack_from; until then nobody steers."""
        out.mkdir(parents=True, exist_ok=True)
        self.out = out
        self.time = 0.0
        self.window = GameWindow(stage=stage)
        self.window.world.invincible = True
        self.window.switch_to()
        pilot = SimulatedPilot(SKILLS[skill], random.Random(1))  # noqa: S311
        idle = self.window.input_manager.poll()
        self.window.input_manager.poll = (  # type: ignore[method-assign]
            lambda: pilot.poll(self.world) if self.time >= attack_from else idle
        )

    @property
    def world(self) -> GameWorld:
        return self.window.world

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / FRAME_TIME)):
            self.window.update(FRAME_TIME)
            self.time += FRAME_TIME

    def save(self, name: str) -> Path:
        self.window.on_draw()
        return self.save_drawn(name)

    def save_drawn(self, name: str) -> Path:
        """Save what has been drawn last."""
        path = self.out / f"{name}.png"
        pyglet.image.get_buffer_manager().get_color_buffer().save(str(path))
        return path


def _capture_times(out: Path, stage: StageId, times: Sequence[float], skill: str, attack_from: float) -> None:
    recorder = Recorder(stage, out, skill=skill, attack_from=attack_from)
    for time in sorted(times):
        recorder.run(time - recorder.time)
        recorder.save(f"{stage}_{time:05.1f}")


def _capture_ending(out: Path, times: Sequence[float], wingmen: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    window = GameWindow(movie="ending", movie_wingmen=wingmen)
    window.switch_to()
    for time in times:
        window.ending_time = time
        window.on_draw()
        pyglet.image.get_buffer_manager().get_color_buffer().save(str(out / f"ending_{time:05.1f}.png"))


def _capture_stages(out: Path, time: float) -> None:
    recorder = Recorder(STAGE_ORDER[0], out, attack_from=float("inf"))
    for stage in STAGE_ORDER:
        recorder.window._load_stage(stage)
        recorder.world.invincible = True
        recorder.run(time)
        recorder.save(f"stage_{stage}")


def _capture_siege(out: Path) -> None:
    recorder = Recorder("planet", out, attack_from=float("inf"))
    world = recorder.world

    def destroy_mortars() -> None:
        boss = world.active_boss
        if not isinstance(boss, DomeBoss):
            msg = "The boss of the planet stage has not appeared"
            raise TypeError(msg)
        for pod in list(boss.pods):
            if pod.alive:
                world.damage.apply_damage_to_boss_pod(pod, damage=pod.hp, from_wingman=False)

    world.player.s = world.siege_hold_s - 70.0
    recorder.run(8.0)
    recorder.save("siege_1_mortars")
    destroy_mortars()
    recorder.run(1.6)
    recorder.save("siege_2_reserves_rising")
    recorder.run(4.0)
    recorder.save("siege_3_reserves")
    destroy_mortars()
    recorder.run(0.7)
    recorder.save("siege_4_armor_sinking")
    recorder.run(2.5)
    recorder.save("siege_5_core")


def _visible_targets(world: GameWorld) -> list[tuple[str, Vec3]]:
    targets: list[tuple[str, Vec3]] = [(e.kind, e.position) for e in world.enemies if e.alive and e.active]
    targets += [("launched" if b.is_launched else "beacon", b.position) for b in world.beacons if b.alive]
    boss: Any = world.active_boss
    if boss is not None and boss.alive:
        targets.append(("boss" if getattr(boss, "has_active_barrier", False) else "boss_open", boss.position))
        shielded = getattr(boss, "is_pod_shielded", lambda _pod: True)
        targets += [
            (pod.pod_kind + ("" if shielded(pod) else "_open"), pod.position)
            for pod in getattr(boss, "pods", ())
            if pod.alive
        ]
    return targets


def _capture_closest(out: Path, stage: StageId, end: float, skill: str, attack_from: float) -> None:
    recorder = Recorder(stage, out, skill=skill, attack_from=attack_from)
    window = recorder.window
    # on_draw ends with the matrices of the HUD, so that those of the scene have to be caught in between
    matrices: list[Any] = []
    draw_solids = window._draw_solids

    def spy(*args: Any, **kwargs: Any) -> None:
        matrices[:] = window.projection, window.view
        draw_solids(*args, **kwargs)

    window._draw_solids = spy  # type: ignore[method-assign]
    width, height = window.width, window.height
    margin_x, margin_y = SCREEN_MARGIN
    closest: dict[str, float] = {}
    while recorder.time < end:
        recorder.run(FRAMES_PER_CHECK * FRAME_TIME)
        window.on_draw()
        for name, position in _visible_targets(recorder.world):
            spot = _project_to_screen(position, matrices[0], matrices[1], width, height)
            if spot is None:
                continue
            x, y = int(spot[0]), height - int(spot[1])
            if not (margin_x < x < width - margin_x and margin_y < y < height - margin_y):
                continue
            distance = (position - recorder.world.camera.position).length()
            if MIN_DISTANCE < distance < closest.get(name, float("inf")) * CLOSER_RATIO:
                closest[name] = distance
                path = recorder.save_drawn(f"{stage}_{name}")
                with Image.open(path) as image:
                    part = image.convert("RGB").crop((x - margin_x, y - margin_y, x + margin_x, y + margin_y))
                size = (part.width * ZOOM, part.height * ZOOM)
                part.resize(size, Image.Resampling.NEAREST).save(out / f"{stage}_{name}_zoom.png")


class Catalog:
    """Draw models by themselves with the light and the guide lines of the game, but without fog."""

    def __init__(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.out = out
        self.window = GameWindow(stage="space")
        self.window.fog_enabled = False
        self.window.switch_to()

    def save(
        self,
        name: str,
        parts: Sequence[tuple[str, Mat4]],
        view: Vec3 = FRONT_VIEW,
        tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
        asteroid: Mat4 | None = None,
        gloss: float = 0.0,
    ) -> None:
        """Save the image of a character that consists of placed models, as large as it fits. The asteroid may not."""
        points: list[Vec3] = []
        for model, place in parts:
            shape = load_model(model)
            points += _placed_points((*shape.positions, *shape.line_positions), place)
        window = self.window
        aspect = CATALOG_SIZE[0] / CATALOG_SIZE[1]
        eye, center, reach = _frame(points, view.normalize(), aspect)
        window.world.camera.position = eye
        window.projection = Mat4.perspective_projection(
            window.width / window.height, 0.1 * reach, 4.0 * reach + CATALOG_BACKDROP, CATALOG_FOV
        )
        window.view = Mat4.look_at(eye, center, Vec3(0.0, 1.0, 0.0))
        gl.glClearColor(*CATALOG_BACKGROUND)
        window.clear()
        gl.glEnable(gl.GL_DEPTH_TEST)
        fill = window._boss_fill if gloss > 0.0 else 1.0
        draws = [
            _SolidDraw(window._load_solid(model), place, tint=tint, gloss=gloss, fill=fill) for model, place in parts
        ]
        window._draw_solids(draws)
        if asteroid is not None:
            with window._rock_program:
                window._rock_program["light_dir"] = window._light_dir
                window._rock_program["rock_map"] = ROCK_TEX_UNIT
                window._rock_program["planar_mode"] = 0.0
                inv_tile = 1.0 / BOSS_ASTEROID_TILE
                window._rock_program["tex_scale"] = (inv_tile, inv_tile, inv_tile)
                window._rock_program["bump_strength"] = BOSS_ASTEROID_BUMP_STRENGTH
                window._rock_program["shade_strength"] = BOSS_ASTEROID_SHADE_STRENGTH
                window._configure_fog_uniforms(window._rock_program, fog_on=False)
                window._rock_program["model"] = asteroid
                window._rock_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                window._boss_asteroid_gpu.triangles.draw(gl.GL_TRIANGLES)
        with window._unlit_program:
            window._configure_fog_uniforms(window._unlit_program, fog_on=False)
            window._draw_solid_guides(draws)
        path = self.out / f"{name}.png"
        pyglet.image.get_buffer_manager().get_color_buffer().save(str(path))
        with Image.open(path) as image:
            width = round(image.height * aspect)
            left = (image.width - width) // 2
            part = image.convert("RGB").crop((left, 0, left + width, image.height))
        part.resize(CATALOG_SIZE, Image.Resampling.LANCZOS).save(path, optimize=True)


def _placed_points(positions: Sequence[float], place: Mat4) -> list[Vec3]:
    m = place
    return [
        Vec3(
            m[0] * x + m[4] * y + m[8] * z + m[12],
            m[1] * x + m[5] * y + m[9] * z + m[13],
            m[2] * x + m[6] * y + m[10] * z + m[14],
        )
        for x, y, z in zip(positions[::3], positions[1::3], positions[2::3], strict=True)
    ]


def _frame(points: Sequence[Vec3], back: Vec3, aspect: float) -> tuple[Vec3, Vec3, float]:
    """Return a camera position from which all points just fit the image, the point it looks at, and their distance."""
    right = Vec3(0.0, 1.0, 0.0).cross(back).normalize()
    up = back.cross(right)
    tan_v = math.tan(math.radians(CATALOG_FOV) / 2.0) / CATALOG_MARGIN
    center = sum(points, Vec3(0.0, 0.0, 0.0)) * (1.0 / len(points))
    distance = 0.0
    for _ in range(12):  # The perspective shifts the middle a little each time
        distance = max(
            (p - center).dot(back) + max(abs((p - center).dot(up)), abs((p - center).dot(right)) / aspect) / tan_v
            for p in points
        )
        for axis in (right, up):
            seen = [(p - center).dot(axis) / (distance - (p - center).dot(back)) for p in points]
            center += axis * ((max(seen) + min(seen)) / 2.0 * distance)
    return center + back * distance, center, distance


def _capture_catalog(out: Path) -> None:
    catalog = Catalog(out)
    # The ships of the squadron face -Z
    turned = Mat4.from_rotation(math.pi, Vec3(0.0, 1.0, 0.0))
    for name in ("player", "wingman", "hex_carrier"):
        catalog.save(name, [(name, turned)])
    for name in CATALOG_MODELS:
        if name not in POLISHED_SHAPES:
            catalog.save(name, [(name, Mat4())])
    catalog.save("bomber", [("bomber", Mat4())], view=LOW_VIEW)
    catalog.save("crossfire_turret", [("heavy_turret", Mat4())], tint=CROSSFIRE_GUN_TINT)
    catalog.save(
        "split_ship",
        [("split_wedge", Mat4.from_rotation(math.tau * (idx + 0.5) / 4.0, Vec3(0.0, 0.0, 1.0))) for idx in range(4)],
    )

    right, up, forward = Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), Vec3(0.0, 0.0, -1.0)
    spots = {"mining_robot": ASTEROID_BOSS_ROBOT_OFFSET, "mass_driver": ASTEROID_BOSS_DRIVER_OFFSET}
    catalog.save(
        "asteroid_mining",
        [(name, Mat4.from_translation(Vec3(spot.x, spot.y, -spot.z))) for name, spot in spots.items()],
        view=Vec3(0.12, 0.10, 1.0),
        asteroid=build_basis_matrix(Vec3(0.0, 0.0, 0.0), right, up, forward),
    )

    world = GameWorld(stage="moon", seed=1)
    tower: Any = world.active_boss
    parts = [("moon_tower", Mat4.from_translation(world.moon_tower_base))]
    for pod in tower.pods:
        spot, place = tower_part_placement(pod)
        if pod.pod_kind == "barrier_gen":
            parts.append(("generator", Mat4.from_translation(spot) @ generator_orientation(0.0, pod.radius)))
        elif pod.pod_kind != "tower_pillar":
            parts.append((pod.pod_kind, Mat4.from_translation(spot) @ place))
    catalog.save("moon_tower", parts)

    fortress: Any = GameWorld(stage="planet").active_boss
    core = Mat4.from_translation(fortress.position)
    ground = Mat4.from_translation(fortress.position - Vec3(0.0, SIEGE_BOSS_CORE_HEIGHT, 0.0))
    parts = [("siege_fortress", ground), ("siege_core", core), ("siege_shutters", core)]
    parts += [("siege_mortar", Mat4.from_translation(pod.position)) for pod in fortress.pods]
    catalog.save("siege_fortress", parts)

    # The bosses of the stronghold mirror the lights of their rooms. The pods are in all of them
    stronghold = GameWorld(stage="stronghold")
    catalog.window.world = stronghold
    for name, layer in zip(
        POLISHED_SHAPES, (*stronghold.stronghold_layers, stronghold.stronghold_layers[0]), strict=True
    ):
        catalog.save(
            name, [(name, Mat4.from_translation(Vec3(layer.orbit_radius, layer.orbit_y, 0.0)))], gloss=BOSS_GLOSS
        )


def _write_sheet(out: Path, files: Sequence[Path], columns: int, width: int) -> None:
    images: list[Image.Image] = []
    for file in files:
        with Image.open(file) as image:
            images.append(image.convert("RGB").resize((width, round(image.height * width / image.width))))
    height = max(image.height for image in images)
    sheet = Image.new("RGB", (columns * width, -(-len(images) // columns) * height))
    for i, part in enumerate(images):
        sheet.paste(part, (i % columns * width, i // columns * height))
    sheet.save(out)


def main() -> None:
    """Parse arguments and save the images."""
    parser = argparse.ArgumentParser(description="Save images of the game while a simulated player flies.")
    modes = parser.add_subparsers(dest="mode", required=True)

    times = modes.add_parser("times", help="one stage at the given times")
    movie = modes.add_parser("ending", help="the ending at the given times")
    closest = modes.add_parser("closest", help="every kind of enemy of one stage at its closest approach")
    stages = modes.add_parser("stages", help="all stages at the same time")
    siege = modes.add_parser("siege", help="phases of the boss fight of the planet stage")
    catalog = modes.add_parser("catalog", help="every character by itself")
    for mode in (times, movie, closest, stages, siege, catalog):
        mode.add_argument("out", type=Path, help="folder for the images")
    for mode in (times, closest):
        mode.add_argument("stage", choices=STAGE_ORDER)
        mode.add_argument("--skill", choices=tuple(SKILLS), default="novice")
        mode.add_argument("--attack-from", type=float, default=0.0, help="when the player starts to play (default: 0)")
    times.add_argument("times", type=float, nargs="+", help="seconds from the start of the stage")
    closest.add_argument("end", type=float, help="when to stop, in seconds")
    movie.add_argument("times", type=float, nargs="+", help="seconds from the start of the ending")
    movie.add_argument("--wingmen", type=int, choices=range(6), default=5, help="wingmen left (default: 5)")
    stages.add_argument("--time", type=float, default=12.0, help="seconds from the start of each stage (default: 12)")

    sheet = modes.add_parser("sheet", help="put images together into one")
    sheet.add_argument("out", type=Path, help="image to write")
    sheet.add_argument("files", type=Path, nargs="+")
    sheet.add_argument("--columns", type=int, default=2)
    sheet.add_argument("--width", type=int, default=800, help="width of each image (default: 800)")

    args = parser.parse_args()
    if args.mode == "times":
        _capture_times(args.out, args.stage, args.times, args.skill, args.attack_from)
    elif args.mode == "ending":
        _capture_ending(args.out, args.times, args.wingmen)
    elif args.mode == "closest":
        _capture_closest(args.out, args.stage, args.end, args.skill, args.attack_from)
    elif args.mode == "stages":
        _capture_stages(args.out, args.time)
    elif args.mode == "siege":
        _capture_siege(args.out)
    elif args.mode == "catalog":
        _capture_catalog(args.out)
    else:
        _write_sheet(args.out, args.files, args.columns, args.width)


if __name__ == "__main__":
    main()
