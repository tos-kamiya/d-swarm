# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001, SLF001  (standalone script, not a package; it reaches into the game to set up scenes)
"""Save images of the game while a simulated player flies, for checking its visuals.

times:   one stage at the given times.
closest: every kind of enemy of one stage at its closest approach, as the whole screen and enlarged.
stages:  all stages at the same time, for a quick check that nothing broke.
siege:   the phases of the boss fight of the planet stage.
sheet:   put images together into one.

All but "sheet" need a display. Without one, or to keep the window out of the way, run them under xvfb:
env -u WAYLAND_DISPLAY xvfb-run -a -s "-screen 0 1280x720x24" hatch run capture times OUT planet 4 12 24
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyglet
from PIL import Image

from dswarm.entities import DomeBoss
from dswarm.main import GameWindow, _project_to_screen
from dswarm.simulation import SKILLS, SimulatedPilot
from dswarm.tuning import STAGE_ORDER

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyglet.math import Vec3

    from dswarm.entities import StageId
    from dswarm.world import GameWorld

FRAME_TIME = 1.0 / 60.0
FRAMES_PER_CHECK = 6
MIN_DISTANCE = 14.0  # Closer enemies fill the screen
CLOSER_RATIO = 0.85  # An enemy is saved again when it has come this much closer
SCREEN_MARGIN = (120, 80)  # Also half of the size of the enlarged part
ZOOM = 3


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
    closest = modes.add_parser("closest", help="every kind of enemy of one stage at its closest approach")
    stages = modes.add_parser("stages", help="all stages at the same time")
    siege = modes.add_parser("siege", help="phases of the boss fight of the planet stage")
    for mode in (times, closest, stages, siege):
        mode.add_argument("out", type=Path, help="folder for the images")
    for mode in (times, closest):
        mode.add_argument("stage", choices=STAGE_ORDER)
        mode.add_argument("--skill", choices=tuple(SKILLS), default="novice")
        mode.add_argument("--attack-from", type=float, default=0.0, help="when the player starts to play (default: 0)")
    times.add_argument("times", type=float, nargs="+", help="seconds from the start of the stage")
    closest.add_argument("end", type=float, help="when to stop, in seconds")
    stages.add_argument("--time", type=float, default=12.0, help="seconds from the start of each stage (default: 12)")

    sheet = modes.add_parser("sheet", help="put images together into one")
    sheet.add_argument("out", type=Path, help="image to write")
    sheet.add_argument("files", type=Path, nargs="+")
    sheet.add_argument("--columns", type=int, default=2)
    sheet.add_argument("--width", type=int, default=800, help="width of each image (default: 800)")

    args = parser.parse_args()
    if args.mode == "times":
        _capture_times(args.out, args.stage, args.times, args.skill, args.attack_from)
    elif args.mode == "closest":
        _capture_closest(args.out, args.stage, args.end, args.skill, args.attack_from)
    elif args.mode == "stages":
        _capture_stages(args.out, args.time)
    elif args.mode == "siege":
        _capture_siege(args.out)
    else:
        _write_sheet(args.out, args.files, args.columns, args.width)


if __name__ == "__main__":
    main()
