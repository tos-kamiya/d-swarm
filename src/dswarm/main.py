# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pyglet
from pyglet import gl
from pyglet.math import Mat4, Vec3, Vec4
from pyglet.window import key

from dswarm.factory import CRANES, TRANSPORTERS, WORKSTATIONS
from dswarm.geometry import PLANET_SPHERE_CENTER, PLANET_SPHERE_RADIUS
from dswarm.graphics import (
    OCTAHEDRON_EDGES,
    OCTAHEDRON_FACES,
    OCTAHEDRON_VERTICES,
    PYRAMID_BARRIER_EDGES,
    PYRAMID_BARRIER_FACES,
    PYRAMID_BARRIER_VERTICES,
    FlatMeshData,
    build_basis_matrix,
    build_beam_cylinder_mesh,
    build_boss_asteroid_mesh,
    build_box_mesh,
    build_dashed_segment_positions,
    build_glow_disc,
    build_grass_mesh,
    build_holed_square,
    build_lockon_circle_mesh,
    build_missile_mesh,
    build_moon_floor_mesh,
    build_planet_mesh,
    build_ring_guide_mesh,
    build_rock_mesh,
    build_shadow_disc_mesh,
    build_shot_mesh,
    build_spacedust_mesh,
    build_sphere_mesh,
    build_starfield_mesh,
    build_surface_matrix,
    create_ground_program,
    create_lit_fog_program,
    create_sky_program,
    create_solid_program,
    create_unlit_fog_program,
)
from dswarm.input import InputManager
from dswarm.models import SolidModel, build_model_voxels, build_pillar_rows, load_model
from dswarm.planet import ENTRY_SPEED, ballistic_position
from dswarm.squadron import DEBRIEF_TIME, SquadronState, repair_voxel_motion, wrap_around
from dswarm.world import (
    AIM_AHEAD_DIST,
    BALLISTIC_EXTRA_TTL,
    BASE_SPEED,
    FLEET_BOSS_MODEL_SCALE,
    FLEET_BOSS_MOUNT_HEIGHT,
    FLEET_GUN_BEAM_RADIUS,
    LOCKON_RADIUS,
    MAX_LOCKONS,
    MISSILE_CAPACITY,
    OUTWARD_FLARE_RAD,
    PLANET_HOVER_FLARE_RAD,
    PLAYER_RADIUS,
    SHELL_RADIUS,
    SIEGE_BOSS_CORE_HEIGHT,
    STAGE_ORDER,
    STATION_RADIUS,
    STATION_SPLIT_SLICE_COUNT,
    STATION_TURRET_HEIGHT,
    STATION_VIS_RANGE,
    STRONGHOLD_OCULUS_RADIUS,
    STRONGHOLD_POD_TURN,
    DomeBoss,
    Enemy,
    GameWorld,
    StageId,
    StationCylinder,
    StationSplitPiece,
    StrongholdLayer,
    SupplyCarrier,
    VoxelBurst,
    Wingman,
    compute_barrier_basis,
    compute_moon_beam_geometry,
    compute_outward_ship_frame,
    compute_station_hatch_frame,
)
from dswarm.wreck import FLASH_TIME, WRECK_SEQUENCES, WreckPart, WreckSequence, build_wreck_parts, wreck_part_matrix

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dswarm.cover import CoverKind, CoverPillar
    from dswarm.geometry import Obstacle

FOG_COLOR = (0.02, 0.04, 0.08)
PLANET_ATMO_FOG_COLOR = (0.27, 0.22, 0.36)  # Haze before sunrise
PLANET_AIR_ALTITUDES = (150.0, 2800.0)  # Inside the atmosphere below the first, and in orbit above the second
PLANET_UNDERGROUND_ALTITUDE = 6.0  # The light of the dawn fades below it
STRONGHOLD_FOG_COLOR = (0.06, 0.025, 0.035)
# Tube of the pilot's display around the pillar or tower that shields the player from the sweep
SHELTER_COLOR = (0.25, 0.62, 1.0)
SHELTER_TUBE_GAP = 0.9  # Between the pillar and the tube
SHELTER_RING_STEP = 4.25  # Height between the rings of the tube
SHELTER_LINES = 12  # Upright lines of the tube
ENTRY_FOG_COLOR = (0.30, 0.11, 0.05)  # Glowing air at full atmospheric entry turbulence
PLASMA_STREAKS = 34
HP_BAR_WIDTH = 220
MISSILE_TICK_GAP = 2  # Pixels between the ticks of the missile meter, one tick per missile
MISSILE_COLOR = (120, 200, 255, 235)
MISSILE_LOW_COLOR = (255, 196, 70, 235)  # Not enough left for a full salvo
MISSILE_EMPTY_COLOR = (40, 46, 60, 190)
MISSILE_RELOAD_COLOR = (84, 112, 146, 215)  # The one being reloaded
RETRY_DELAY = 1.5  # Seconds after a failure until the fire button restarts the stage
FOG_NEAR = 28.0
FOG_FAR = 260.0
PLANET_FOG_FAR = 800.0
ROOM_FOG_FAR = 320.0
# The shaft of the stronghold is dark, but for a faint blue light from its bottom, like that of Cherenkov radiation
SHAFT_FOG_COLOR = (0.002, 0.003, 0.007)
SHAFT_DARK_HEIGHTS = (0.0, 38.0)  # The camera is all in the dark below the first one
SHAFT_WALL_SHADE = 0.045
SHAFT_LAMP = 9.0  # Makes up for part of the shade
SHAFT_GUIDE = 0.5  # Visibility of the guide lines on its wall, which would stand out in the dark
SHAFT_LIGHT = (0.03, 0.32, 0.80)
SHAFT_LIGHT_TOP = 20.0  # Height that the light just reaches
SHAFT_GLOW_COLOR = (0.04, 0.38, 0.80)
# Height, brightness, and radius relative to the shaft. The lowest one reaches behind the wall, so that its rim is lit
SHAFT_GLOW_LAYERS = ((0.0, 0.28, 1.8), (14.0, 0.07, 1.0), (30.0, 0.05, 1.0), (50.0, 0.04, 1.0), (74.0, 0.03, 1.0))
PLANET_FOG_CLIMB = (6.0, 0.002)  # The view reaches further by these times the altitude and its square
PLANET_ORBIT_ALTITUDES = (300.0, 1300.0)  # Between them, the view from orbit turns into that of the plains
PLANET_GRASS_ALTITUDE = 120.0  # Tufts stand along the route below it
PLANET_VIEW_FAR = 70000.0
ENTRY_FOV_GAIN = 13.0  # Degrees by which the view widens at full entry speed
PLANET_FOG_MAX = 1.0
PLANET_GUIDE_FAR = 480.0  # The guide lines on the ground are gone at this distance
OBJECT_FOG_MAX = 0.90
LIGHT_DIR = (0.45, 0.82, 0.35)
SUN_COLOR = (3.6, 3.35, 3.0)
# The sun of the planet rises ahead to the left. It lights the scene from higher up and from the side, as the machines
# would otherwise be black shapes
# The sun is 7 degrees below the horizon of the plains, but in sight from orbit, where the horizon lies lower
DAWN_SUN_DIR = (-0.50, -0.122, -0.86)
DAWN_SUNLIGHT_RANGE = 0.12  # The light is at its full strength when the sun is this far above the horizon
DAWN_LIGHT_DIR = (-0.76, 0.52, -0.22)
DAWN_SUN_COLOR = (4.3, 3.1, 2.1)
DAWN_TWILIGHT_COLOR = (2.5, 2.1, 2.3)  # Light of the sky before sunrise
MAX_DT = 0.05
KEY_TOGGLE_FOG = ord("1")
KEY_TOGGLE_SHADOW = ord("2")
KEY_TOGGLE_EDGES = ord("3")
MAX_WARNING_TRIANGLES = 12
MAX_DEPTH_DASHES = 120


@dataclass(frozen=True, slots=True)
class EdgeWarning:
    """Screen-space translucent warning triangle pointing toward an off-screen crossing meteor."""

    x1: float
    y1: float
    x2: float
    y2: float
    x3: float
    y3: float
    size: float
    color: tuple[int, int, int, int]


def compute_edge_warning(
    world_pos: Vec3,
    meteor_radius: float,
    projection: Mat4,
    view: Mat4,
    width: int,
    height: int,
    *,
    margin: float = 22.0,
    pulse: float = 1.0,
) -> EdgeWarning | None:
    """Compute a screen-edge warning triangle if world_pos is off-screen; None when on-screen."""
    view_pos = view @ Vec4(world_pos.x, world_pos.y, world_pos.z, 1.0)
    clip = projection @ view_pos

    if clip.w > 1e-4:  # noqa: PLR2004
        ndc_x = clip.x / clip.w
        ndc_y = clip.y / clip.w
        if abs(ndc_x) <= 0.95 and abs(ndc_y) <= 0.95:  # noqa: PLR2004
            return None
        dx = ndc_x * (width * 0.5)
        dy = ndc_y * (height * 0.5)
    else:
        dx = view_pos.x
        dy = view_pos.y

    mag = math.hypot(dx, dy)
    if mag < 1e-5:  # noqa: PLR2004
        ux, uy = 1.0, 0.0
    else:
        ux, uy = dx / mag, dy / mag

    half_w = max(1.0, width * 0.5 - margin)
    half_h = max(1.0, height * 0.5 - margin)
    tx = half_w / abs(ux) if abs(ux) > 1e-5 else 1e9  # noqa: PLR2004
    ty = half_h / abs(uy) if abs(uy) > 1e-5 else 1e9  # noqa: PLR2004
    t = min(tx, ty)

    tip_x = width * 0.5 + ux * t
    tip_y = height * 0.5 + uy * t

    # Scale triangle size directly with meteor radius (supporting colossal meteors up to r~10.5)
    size = max(18.0, min(88.0, meteor_radius * 8.2))
    half_base = size * 0.58
    base_cx = tip_x - ux * size
    base_cy = tip_y - uy * size
    px, py = -uy, ux

    # Translucent amber -> crimson-orange for larger meteors (never opaque so view stays clear)
    large_ratio = max(0.0, min(1.0, (meteor_radius - 2.5) / 7.5))
    green = round(175 - large_ratio * 115)
    alpha = round((95 + large_ratio * 48) * pulse)
    color = (255, green, 45, max(65, min(155, alpha)))

    return EdgeWarning(
        x1=tip_x,
        y1=tip_y,
        x2=base_cx + px * half_base,
        y2=base_cy + py * half_base,
        x3=base_cx - px * half_base,
        y3=base_cy - py * half_base,
        size=size,
        color=color,
    )


def compute_ring_projection_segment(
    target_pos: Vec3,
    ring_center: Vec3,
    ring_right: Vec3,
    ring_up: Vec3,
    ring_radius: float,
) -> tuple[Vec3, Vec3] | None:
    """Project target_pos onto the ring plane and return the radial segment outside ring_radius.

    Returns (rim_point, projected_point), omitting the inner segment [0, ring_radius].
    Returns None if the projected point falls inside or on the circle.
    """
    rel = target_pos - ring_center
    proj_u = rel.dot(ring_right)
    proj_v = rel.dot(ring_up)
    dist = math.hypot(proj_u, proj_v)
    if dist <= ring_radius + 1e-4:
        return None
    dir_plane = ring_right * (proj_u / dist) + ring_up * (proj_v / dist)
    rim_pt = ring_center + dir_plane * ring_radius
    proj_pt = ring_center + dir_plane * dist
    return (rim_pt, proj_pt)


def enemy_lamp_level(enemy: Enemy, elapsed: float = 0.0) -> float:
    """Return the brightness of the lamps of a solid enemy, which flicker while it is about to ram the player."""
    if enemy.kind == "charger" and enemy.charger_state in ("hold", "lunge"):
        return 2.0 + math.sin(elapsed * 16.0 + enemy.phase)
    if enemy.kind == "crab" and enemy.crab_state == "leaping":
        return 2.0 + math.sin(elapsed * 18.0 + enemy.phase)
    return 1.0


def _project_to_screen(
    world_pos: Vec3,
    projection: Mat4,
    view: Mat4,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    """Project a 3D world position to 2D window coordinates, returning None if behind camera."""
    clip = projection @ (view @ Vec4(world_pos.x, world_pos.y, world_pos.z, 1.0))
    if clip.w <= 1e-4:  # noqa: PLR2004
        return None
    ndc_x = clip.x / clip.w
    ndc_y = clip.y / clip.w
    screen_x = (ndc_x * 0.5 + 0.5) * width
    screen_y = (ndc_y * 0.5 + 0.5) * height
    return (screen_x, screen_y)


INVULNERABLE_FLASH = 0.6  # Strength of the bright blinks after a hit
REPAIR_VOXEL_SIZE = 0.24
REPAIR_CLOUD_RADIUS = 2.7  # Distance at which the voxels of the wingman wrap the player
CARRIER_VOXELS_ACROSS = 11  # Voxels along the longest side of a destroyed supply carrier
SUPPLY_MARKER_DASHES = 14
SUPPLY_MARKER_SCALE = 1.9  # Radius of the marker relative to the enemy
SUPPLY_MARKER_MIN_ANGLE = 0.045  # Smallest radius relative to the distance from the camera
CARRIER_VOXEL_SHARE = 0.25  # Part of the voxels that is left of an enemy
SUPPLY_TINT = (0.42, 1.0, 0.70)  # Marks the voxels as helpful, unlike the red and orange enemies
# Enemies with a solid model of their own, and its name
SOLID_ENEMY_MODELS = {
    **{
        kind: kind for kind in ("spiral", "charger", "chain", "crab", "hatch_drone", "repair_bot", "bomber", "howitzer")
    },
    "sentry": "hatch_drone",
}
CARRIER_MODELS = {
    "fighter": "fighter",
    **SOLID_ENEMY_MODELS,
    "beacon": "beacon",
    "tank": "tank",
    "turret": "turret",
    "pod": "boss_pod",
}
# Balls of an explosion from the outside in: share of the radius, whiteness, and opacity
BLAST_LAYERS = ((1.0, 0.0, 0.45), (0.78, 0.35, 0.55), (0.5, 0.9, 0.9))
WRECK_NEAR = (2.0, 8.0)  # Distances ahead of the player between which wrecks fade in
WRECK_FLASH_SIZE = 0.28  # Kept small, where the pieces break off
WRECK_FLASH_COLOR = (2.6, 1.5, 0.6, 0.9)
FLEET_SHIP_MODELS = ("gunship", "repair_ship", "mining_ship", "carrier", "ironclad")
REPAIR_PILLAR_ROOT = 16.5  # Distance of the foot of a pillar from the axis of the repair ship, under its plates
SPLIT_NEAR_ALPHA = 0.26  # Hull pieces between the camera and the player are see-through
SOLID_GUIDE_ALPHA = 0.75  # Opaque lines would hide the white shells of distant enemies
TOUGH_TURRET_TINT = (1.25, 0.78, 0.66)
SIEGE_ARMOR_SINK_DEPTH = 7.4  # Takes the armor of the core out of sight inside the tower of the fortress
ENERGY_TOWER_HALF_WIDTH = 2.4  # That of the model
LAUNCHED_BEACON_TINT = (1.9, 0.75, 0.38)
HALL_ROOF_THICKNESS = 2.0
HALL_ROOF_HALF = 104.0  # Covers the tops of the walls too
HALL_ROOF_TINT = (0.42, 0.36, 0.40)  # In the dark outside
HALL_ROOF_LAMP = 2.4  # Its hatch is all that can be seen from there
HALL_ENTRY_DEPTH = 8.0  # Below the roof, over which the black outside gives way to the haze of the room
SHAFT_BAND_HEIGHT = 18.0  # That of the model, which repeats down the shaft
STRONGHOLD_BOSS_MODELS = ("warden", "crusher", "overmind")  # By layer


class _GpuMesh:
    """Uploaded flat-shaded triangle list + optional edge-highlight line list."""

    def __init__(
        self,
        data: FlatMeshData,
        lit_program: pyglet.graphics.shader.ShaderProgram,
        unlit_program: pyglet.graphics.shader.ShaderProgram,
    ) -> None:
        self.triangles = lit_program.vertex_list(
            data.vertex_count,
            gl.GL_TRIANGLES,
            position=("f", data.positions),
            normal=("f", data.normals),
            color=("f", data.colors),
        )
        self.edges = (
            unlit_program.vertex_list(
                data.edge_vertex_count,
                gl.GL_LINES,
                position=("f", data.edge_positions),
                color=("f", data.edge_colors),
            )
            if data.edge_vertex_count > 0
            else None
        )


class _GpuModel:
    """Uploaded solid model for the solid shader program, with the guide lines of the pilot's display if it has any."""

    def __init__(
        self,
        model: SolidModel,
        program: pyglet.graphics.shader.ShaderProgram,
        unlit_program: pyglet.graphics.shader.ShaderProgram,
    ) -> None:
        self.triangles = program.vertex_list_indexed(
            model.vertex_count,
            gl.GL_TRIANGLES,
            model.indices,
            position=("f", model.positions),
            normal=("f", model.normals),
            color=("f", model.vertex_colors()),
            surface=("f", model.vertex_surfaces()),
        )
        rgb = model.line_colors
        self.edges = (
            unlit_program.vertex_list(
                len(model.line_positions) // 3,
                gl.GL_LINES,
                position=("f", model.line_positions),
                color=("f", [c for i in range(0, len(rgb), 3) for c in (*rgb[i : i + 3], 1.0)]),
            )
            if model.line_positions
            else None
        )


@dataclass(frozen=True, slots=True)
class _SolidDraw:
    """One solid model to draw in a frame."""

    gpu: _GpuModel
    model: Mat4
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    lamp: float = 1.0
    guide: float = 1.0  # Visibility of its guide lines


class GameWindow(pyglet.window.Window):
    """Low-poly 3D shooter prototype supporting Deep Space and Planet Descent stages."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        caption: str = "dswarm - 3D Shooter Prototype",
        *,
        stage: StageId = "planet",
    ) -> None:
        config = gl.Config(double_buffer=True, depth_size=24, sample_buffers=1, samples=4)  # type: ignore[abstract]
        try:
            super().__init__(width=width, height=height, caption=caption, resizable=True, config=config)
        except pyglet.window.NoSuchConfigException:
            super().__init__(width=width, height=height, caption=caption, resizable=True)

        self.input_manager = InputManager(window=self)

        # Visual toggles (1: Fog, 2: Shadow/Depth, 3: Edges)
        self.fog_enabled = True
        self.shadow_enabled = True
        self.edges_enabled = True

        # Shaders
        self._lit_program = create_lit_fog_program()
        self._unlit_program = create_unlit_fog_program()
        self._solid_program = create_solid_program()

        # Upload shared low-poly GPU meshes
        self._player_gpu = self._load_solid("player")
        self._wingman_gpu = self._load_solid("wingman")
        self._wingman_voxels = build_model_voxels(load_model("wingman"), REPAIR_VOXEL_SIZE)
        self._carrier_voxels = {kind: self._build_carrier_voxels(kind) for kind in CARRIER_MODELS}
        self._solid_enemy_gpus = {
            kind: self._load_solid(name) for kind, name in (("fighter", "fighter"), *SOLID_ENEMY_MODELS.items())
        }
        self._wreck_parts = {
            shape: [self._load_wreck(shape, sequence) for sequence in sequences]
            for shape, sequences in WRECK_SEQUENCES.items()
        }
        self._rock_gpu = _GpuMesh(build_rock_mesh(), self._lit_program, self._unlit_program)
        self._box_gpu = _GpuMesh(build_box_mesh(), self._lit_program, self._unlit_program)
        self._beacon_gpu = self._load_solid("beacon")
        self._turret_gpu = self._load_solid("turret")
        self._small_turret_gpu = self._load_solid("small_turret")
        self._heavy_turret_gpu = self._load_solid("heavy_turret")
        self._moon_tower_gpu = self._load_solid("moon_tower")
        self._moon_laser_cannon_gpu = self._load_solid("laser_cannon")
        self._moon_tower_panel_gpu = self._load_solid("tower_panel")
        self._moon_tower_pillar_gpu = self._load_solid("tower_pillar")
        self._moon_plant_gpus = {kind: self._load_solid(kind) for kind in ("refinery", "collector")}
        self._moon_tank_gpu = self._load_solid("tank")
        self._room_draws: list[_SolidDraw] = []
        roof_positions = build_holed_square(HALL_ROOF_HALF, STRONGHOLD_OCULUS_RADIUS)
        self._roof_cover_vlist = self._unlit_program.vertex_list(
            len(roof_positions) // 3,
            gl.GL_TRIANGLES,
            position=("f", roof_positions),
            color=("f", (0.0, 0.0, 0.0, 1.0) * (len(roof_positions) // 3)),
        )
        glow_positions, glow_colors = build_glow_disc()
        self._glow_disc_vlist = self._unlit_program.vertex_list(
            len(glow_positions) // 3,
            gl.GL_TRIANGLES,
            position=("f", glow_positions),
            color=("f", glow_colors),
        )
        self._stronghold_boss_gpus = tuple(self._load_solid(name) for name in STRONGHOLD_BOSS_MODELS)
        self._hull_parasite_gpu = self._load_solid("leech")
        self._boss_pod_gpu = self._load_solid("boss_pod")
        self._beacon_carrier_gpu = self._load_solid("boss")
        self._barrier_gen_gpu = self._load_solid("generator")
        self._boss_asteroid_gpu = _GpuMesh(build_boss_asteroid_mesh(), self._lit_program, self._unlit_program)
        self._mining_robot_gpu = self._load_solid("mining_robot")
        self._mass_driver_gpu = self._load_solid("mass_driver")
        # Bay and door by number of rows of fighters
        self._hatch_gpus = {
            1: (self._load_solid("hatch_bay_single"), self._load_solid("hatch_door_single")),
            2: (self._load_solid("hatch_bay"), self._load_solid("hatch_door")),
        }
        self._cover_gpus: dict[CoverKind, _GpuModel] = {
            "tower": self._load_solid("hall_tower"),
            "column": self._load_solid("column"),
            "gun_column": self._load_solid("gun_column"),
        }
        self._siege_gpus = {
            name: self._load_solid(f"siege_{name}") for name in ("mortar", "reserve", "fortress", "core", "shutters")
        }
        self._energy_tower_gpus = (self._load_solid("energy_tower"), self._load_solid("energy_base"))
        self._missile_gpu = _GpuMesh(build_missile_mesh(), self._lit_program, self._unlit_program)
        flame_orb = build_sphere_mesh(radius=1.0, rings=5, segments=10)
        blast = build_sphere_mesh(radius=1.0, rings=12, segments=20)
        self._blast_vlist = self._unlit_program.vertex_list(
            blast.vertex_count,
            gl.GL_TRIANGLES,
            position=("f", blast.positions),
            color=("f", (1.0,) * (blast.vertex_count * 4)),
        )
        self._flame_orb_vlist = self._unlit_program.vertex_list(
            flame_orb.vertex_count,
            gl.GL_TRIANGLES,
            position=("f", flame_orb.positions),
            color=("f", flame_orb.colors),
        )
        self._barrier_face_vlist = self._unlit_program.vertex_list(
            3,
            gl.GL_TRIANGLES,
            position=("f", (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
            color=("f", (1.0, 1.0, 1.0, 1.0) * 3),
        )

        ring_guide = build_ring_guide_mesh(segments=80, dashes=80, dash_ratio=0.55)
        self._ring_guide_vlist = self._unlit_program.vertex_list(
            ring_guide.vertex_count,
            gl.GL_LINES,
            position=("f", ring_guide.positions),
            color=("f", ring_guide.colors),
        )
        unit_circle = build_ring_guide_mesh(segments=36, color=(1.0, 1.0, 1.0, 1.0))
        self._unit_circle_vlist = self._unlit_program.vertex_list(
            unit_circle.vertex_count,
            gl.GL_LINES,
            position=("f", unit_circle.positions),
            color=("f", unit_circle.colors),
        )
        beam_cyl = build_beam_cylinder_mesh(radius=1.0, segments=12)
        self._beam_cyl_vlist = self._unlit_program.vertex_list(
            beam_cyl.vertex_count,
            gl.GL_TRIANGLES,
            position=("f", beam_cyl.positions),
            color=("f", beam_cyl.colors),
        )
        lockon_circle = build_lockon_circle_mesh()
        self._lockon_circle_vlist = self._unlit_program.vertex_list(
            lockon_circle.vertex_count,
            gl.GL_LINES,
            position=("f", lockon_circle.positions),
            color=("f", lockon_circle.colors),
        )
        self._laser_line_vlist = self._unlit_program.vertex_list(
            2,
            gl.GL_LINES,
            position=("f", (0.0, 0.0, 0.0, 0.0, 0.0, -1.0)),
            color=("f", (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)),
        )

        shot_data = build_shot_mesh()
        self._shot_vlist = self._unlit_program.vertex_list(
            shot_data.vertex_count,
            gl.GL_TRIANGLES,
            position=("f", shot_data.positions),
            color=("f", shot_data.colors),
        )

        shadow_disc, shadow_ring = build_shadow_disc_mesh()
        self._shadow_disc_vlist = self._unlit_program.vertex_list(
            shadow_disc.vertex_count,
            gl.GL_TRIANGLES,
            position=("f", shadow_disc.positions),
            color=("f", shadow_disc.colors),
        )
        self._shadow_ring_vlist = self._unlit_program.vertex_list(
            shadow_ring.vertex_count,
            gl.GL_LINES,
            position=("f", shadow_ring.positions),
            color=("f", shadow_ring.colors),
        )
        # Same white dashes as the formation ring
        marker = build_ring_guide_mesh(
            segments=SUPPLY_MARKER_DASHES * 3, color=(1.0, 1.0, 1.0, 1.0), dashes=SUPPLY_MARKER_DASHES, dash_ratio=0.55
        )
        self._supply_marker_vlist = self._unlit_program.vertex_list(
            marker.vertex_count,
            gl.GL_LINES,
            position=("f", marker.positions),
            color=("f", marker.colors),
        )
        self._depth_line_vlist = self._unlit_program.vertex_list(
            MAX_DEPTH_DASHES * 2,
            gl.GL_LINES,
            position=("f", (0.0,) * (MAX_DEPTH_DASHES * 6)),
            color=("f", (1.0, 1.0, 1.0, 0.0) * (MAX_DEPTH_DASHES * 2)),
        )

        stars = build_starfield_mesh()
        self._stars_vlist = self._unlit_program.vertex_list(
            stars.vertex_count,
            gl.GL_POINTS,
            position=("f", stars.positions),
            color=("f", stars.colors),
        )

        # Stage-dependent world & GPU buffers
        self._planet_gpu: _GpuMesh | None = None
        self._grass_gpu: _GpuMesh | None = None
        self._sky_program = create_sky_program()
        self._ground_program = create_ground_program()
        cube = build_box_mesh()
        self._sky_vlist = self._sky_program.vertex_list(
            cube.vertex_count, gl.GL_TRIANGLES, position=("f", cube.positions)
        )
        self._energy_tower_draws: list[_SolidDraw] = []
        self._fleet_ship_gpus: dict[str, _GpuModel] = {}
        self._station_split_slice_gpus: tuple[_GpuModel, ...] = ()
        self._repair_pillars_gpu: _GpuModel | None = None
        self._moon_floor_gpu: _GpuMesh | None = None
        self._dust_vlist: pyglet.graphics.vertexdomain.VertexList | None = None
        self.world = GameWorld(stage=stage)
        self._load_stage(stage)

        # 2D HUD
        self._hud_batch = pyglet.graphics.Batch()
        self._fps_display = pyglet.window.FPSDisplay(self)
        self._status_label = pyglet.text.Label(
            "",
            x=12,
            y=height - 24,
            font_size=12,
            color=(230, 238, 250, 255),
            batch=self._hud_batch,
        )
        self._visual_label = pyglet.text.Label(
            "",
            x=12,
            y=height - 46,
            font_size=10,
            color=(155, 205, 240, 255),
            batch=self._hud_batch,
        )
        self._help_label = pyglet.text.Label(
            "Move: L-Stick/WASD | Aim: R-Stick/Arrows | Fire (Hold:Laser+Lock / Release:Missile): A/RT/Space | Tab:Stage | 1:Fog 2:Shadow 3:Edges I:InvertY R:Reset Esc:Quit",
            x=12,
            y=14,
            font_size=10,
            color=(170, 182, 200, 255),
            batch=self._hud_batch,
        )
        self._hp_back = pyglet.shapes.Rectangle(12, 0, HP_BAR_WIDTH, 12, color=(40, 46, 60, 190), batch=self._hud_batch)
        self._hp_fill = pyglet.shapes.Rectangle(
            12, 0, HP_BAR_WIDTH, 12, color=(90, 225, 140, 235), batch=self._hud_batch, group=pyglet.graphics.Group(1)
        )
        tick_pitch = HP_BAR_WIDTH / MISSILE_CAPACITY
        self._missile_ticks = [
            pyglet.shapes.Rectangle(
                12 + idx * tick_pitch,
                0,
                tick_pitch - MISSILE_TICK_GAP,
                8,
                color=MISSILE_EMPTY_COLOR,
                batch=self._hud_batch,
            )
            for idx in range(MISSILE_CAPACITY)
        ]
        self._message_label = pyglet.text.Label(
            "",
            x=width // 2,
            y=height * 3 // 4,
            anchor_x="center",
            anchor_y="center",
            font_size=22,
            color=(255, 236, 190, 255),
            batch=self._hud_batch,
        )
        self._layout_hud(width, height)
        self._prev_fire_buttons: frozenset[str] = frozenset()
        self._far_reticle_lines = [
            pyglet.shapes.Line(0, 0, 0, 0, thickness=2, color=(75, 165, 255, 215), batch=self._hud_batch)
            for _ in range(4)
        ]
        self._far_reticle_circle = pyglet.shapes.Arc(
            0,
            0,
            radius=11.5,
            segments=24,
            angle=360.0,
            thickness=2,
            color=(160, 232, 255, 255),
            batch=self._hud_batch,
        )
        self._far_reticle_circle.visible = False
        self._near_reticle_lines = [
            pyglet.shapes.Line(0, 0, 0, 0, thickness=1, color=(110, 185, 255, 130), batch=self._hud_batch)
            for _ in range(4)
        ]
        # 2D HUD lock-on diamond marks over enemies/beacons inside the tilted lock-on cylinder
        self._lockon_mark_lines: list[list[pyglet.shapes.Line]] = [
            [
                pyglet.shapes.Line(0, 0, 0, 0, thickness=2, color=(255, 255, 255, 135), batch=self._hud_batch)
                for _ in range(4)
            ]
            for _ in range(MAX_LOCKONS)
        ]
        for group in self._lockon_mark_lines:
            for line in group:
                line.visible = False
        # Translucent screen-edge warning triangles for incoming off-screen meteors
        self._warning_triangles = [
            pyglet.shapes.Triangle(0, 0, 0, 0, 0, 0, color=(255, 140, 45, 120), batch=self._hud_batch)
            for _ in range(MAX_WARNING_TRIANGLES)
        ]
        for tri in self._warning_triangles:
            tri.visible = False

        gl.glClearColor(FOG_COLOR[0], FOG_COLOR[1], FOG_COLOR[2], 1.0)
        pyglet.clock.schedule_interval(self.update, 1.0 / 60.0)

    def _rebuild_moon_terrain_mesh(self) -> None:
        if self.world.stage == "moon":
            self._moon_floor_gpu = _GpuMesh(
                build_moon_floor_mesh(ridges=self.world.crater_ridges),
                self._lit_program,
                self._unlit_program,
            )
        else:
            self._moon_floor_gpu = None

    def _build_room(self, layer: StrongholdLayer) -> list[_SolidDraw]:
        """Return the walls, floor, and ceiling of a stronghold room, and the scenery in it."""
        r, g, b, _ = layer.room_tint
        tint = (r, g, b)
        floor = Mat4.from_translation(Vec3(0.0, layer.floor_y, 0.0))
        ceiling = Mat4.from_translation(Vec3(0.0, layer.ceiling_y, 0.0))
        up = Vec3(0.0, 1.0, 0.0)
        if layer.shape == "dome":
            draws = [_SolidDraw(self._load_solid(name), floor, tint=tint) for name in ("dome_wall", "dome_floor")]
            work_gpus = {name: self._load_solid(name) for name in {station.model for station in WORKSTATIONS}}
            for station in WORKSTATIONS:
                spot = Mat4.from_translation(Vec3(station.x, 0.0, station.z)) @ Mat4.from_rotation(station.yaw, up)
                draws.append(_SolidDraw(work_gpus[station.model], floor @ spot, tint=tint))
            return draws
        if layer.shape == "shaft":
            band_gpu = self._load_solid("shaft_wall")
            bands = round(layer.room_height / SHAFT_BAND_HEIGHT)
            shade = (r * SHAFT_WALL_SHADE, g * SHAFT_WALL_SHADE, b * SHAFT_WALL_SHADE)
            draws = [_SolidDraw(self._load_solid("shaft_ceiling"), ceiling, tint=shade)]
            for band in range(bands):
                model = floor @ Mat4.from_translation(up * (band * SHAFT_BAND_HEIGHT))
                draws.append(_SolidDraw(band_gpu, model, tint=shade, lamp=SHAFT_LAMP, guide=SHAFT_GUIDE))
            return draws
        wall_gpu = self._load_solid("hall_wall")
        out = Mat4.from_translation(Vec3(0.0, 0.0, layer.dome_radius))
        draws = [
            _SolidDraw(wall_gpu, floor @ Mat4.from_rotation(math.pi / 2.0 * side, up) @ out, tint=tint)
            for side in range(4)
        ]
        roof = ceiling @ Mat4.from_translation(up * HALL_ROOF_THICKNESS)
        draws += [
            _SolidDraw(self._load_solid(name), model, tint=tint)
            for name, model in (("hall_floor", floor), ("hall_ceiling", ceiling))
        ]
        draws.append(_SolidDraw(self._load_solid("hall_roof"), roof, tint=HALL_ROOF_TINT, lamp=HALL_ROOF_LAMP))
        cart_gpu = self._load_solid("transporter")
        load_gpus = {"rocket": self._load_solid("rocket_load"), "crates": self._load_solid("crate_load")}
        for cart in TRANSPORTERS:
            model = floor @ Mat4.from_translation(Vec3(cart.x, 0.0, cart.z)) @ Mat4.from_rotation(cart.yaw, up)
            draws.append(_SolidDraw(cart_gpu, model))
            if cart.load:
                draws.append(_SolidDraw(load_gpus[cart.load], model))
        crane_gpu = self._load_solid("crane")
        for crane in CRANES:
            model = floor @ Mat4.from_translation(Vec3(crane.x, 0.0, crane.z)) @ Mat4.from_rotation(crane.yaw, up)
            draws.append(_SolidDraw(crane_gpu, model))
        return draws

    def _load_stage(self, stage: StageId, squadron: SquadronState | None = None) -> None:
        self.world = GameWorld(stage=stage, squadron=squadron)
        self._planet_gpu = None
        self._grass_gpu = None
        self._energy_tower_draws = []
        self._fleet_ship_gpus = {}
        self._station_split_slice_gpus = ()
        self._repair_pillars_gpu = None
        self._moon_floor_gpu = None
        self._room_draws = []
        self._dust_vlist = None

        if self.world.planet is not None:
            planet = self.world.planet
            self._planet_gpu = _GpuMesh(build_planet_mesh(planet), self._ground_program, self._unlit_program)
            frames = self.world.rail.sample_frames
            route = [f.position for f in frames if f.position.y < PLANET_GRASS_ALTITUDE]
            self._grass_gpu = _GpuMesh(build_grass_mesh(planet, route), self._lit_program, self._unlit_program)
            self._energy_tower_draws = self._build_energy_towers()
            self.set_caption("dswarm - Planet Descent Stage")
        elif stage == "moon":
            self._rebuild_moon_terrain_mesh()
            self.set_caption("dswarm - Moon Stage (Crater Cover & Laser Tower)")
        elif stage == "stronghold":
            self._room_draws = [d for layer in self.world.stronghold_layers for d in self._build_room(layer)]
            self.set_caption("dswarm - Enemy Stronghold (Multi-Layer Subterranean Boss Rush)")
        else:
            if stage == "fleet":
                self._fleet_ship_gpus = {name: self._load_solid(name) for name in FLEET_SHIP_MODELS}
                self._repair_pillars_gpu = _GpuModel(
                    build_pillar_rows(
                        load_model("repair_pillar"),
                        [(p.s_local, p.base_angle, p.tip_radius) for p in self.world.repair_pillars],
                        REPAIR_PILLAR_ROOT,
                    ),
                    self._solid_program,
                    self._unlit_program,
                )
                self._station_split_slice_gpus = tuple(
                    self._load_solid(f"split_wedge_{slice_idx}") for slice_idx in range(STATION_SPLIT_SLICE_COUNT)
                )
            dust = build_spacedust_mesh(tuple(f.position for f in self.world.rail.sample_frames))
            self._dust_vlist = self._unlit_program.vertex_list(
                dust.vertex_count,
                gl.GL_POINTS,
                position=("f", dust.positions),
                color=("f", dust.colors),
            )
            if stage == "asteroid":
                self.set_caption("dswarm - Asteroid Belt Stage (Meteor Crossing)")
            elif stage == "fleet":
                self.set_caption("dswarm - Alien Fleet Stage")
            else:
                self.set_caption("dswarm - Deep Space Stage (Beacon Run)")

    def on_resize(self, width: int, height: int) -> None:
        super().on_resize(width, height)
        self._layout_hud(width, height)

    def _layout_hud(self, width: int, height: int) -> None:
        self._status_label.y = height - 24
        self._visual_label.y = height - 46
        self._hp_back.y = self._hp_fill.y = height - 68
        for tick in self._missile_ticks:
            tick.y = height - 82
        self._message_label.x = width // 2
        self._message_label.y = height * 3 // 4

    def on_key_press(self, symbol: int, _modifiers: int) -> None:
        if symbol == key.ESCAPE:
            self.close()
        elif symbol == KEY_TOGGLE_FOG:
            self.fog_enabled = not self.fog_enabled
        elif symbol == KEY_TOGGLE_SHADOW:
            self.shadow_enabled = not self.shadow_enabled
        elif symbol == KEY_TOGGLE_EDGES:
            self.edges_enabled = not self.edges_enabled
        elif symbol == key.TAB:
            cur_idx = STAGE_ORDER.index(self.world.stage)
            next_stage = STAGE_ORDER[(cur_idx + 1) % len(STAGE_ORDER)]
            self._load_stage(next_stage)
        elif symbol == key.I:
            self.input_manager.invert_y = not self.input_manager.invert_y
        elif symbol == key.R:
            self._restart_stage()

    def _restart_stage(self) -> None:
        self.world.reset()
        self._rebuild_moon_terrain_mesh()

    def _handle_stage_flow(self, *, fire_pressed: bool) -> None:
        """Restart after a failure, or fly on to the next stage after the debrief, on a new press of fire."""
        world = self.world
        if not fire_pressed:
            return
        if world.mission_failed:
            if world.mission_failed_age >= RETRY_DELAY:
                self._restart_stage()
        elif world.debrief is not None and world.debrief.is_ready_for_next_stage and world.next_stage is not None:
            self._load_stage(world.next_stage, world.squadron_after_stage())

    def _hud_message(self) -> str:
        """Return the large message in the upper part of the screen."""
        world = self.world
        if world.mission_failed:
            return "SHIP DESTROYED - PRESS FIRE TO RETRY"
        debrief = world.debrief
        if debrief is not None:
            if world.next_stage is None:
                return "ALL STAGES CLEARED!"
            if debrief.repairing_slot is not None and debrief.age < DEBRIEF_TIME:
                if debrief.repaired:
                    return "WINGMAN SPENT - HULL REPAIRED"
                return "ABSORBING WINGMAN..." if world.repair_wingman is not None else "WINGMAN DOCKING FOR REPAIRS..."
            if debrief.is_ready_for_next_stage:
                return "PRESS FIRE FOR NEXT STAGE"
            return "STAGE CLEARED"
        if world.room_sweep is not None:
            if world.sheltering_pillar_id:
                return "SHIELDED"
            is_square = world.stronghold_layers[world.stronghold_layer_idx].shape == "square"
            return f"TAKE COVER BEHIND A {'TOWER' if is_square else 'PILLAR'}!"
        if world.sweep_pause is not None and world.is_pillar_ahead:
            return "MOVE LEFT OR RIGHT TO CLEAR THE WAY!"
        if world.siege_reserves_rising:
            return "RESERVE MORTARS RISING!"
        if world.turbulence > 0.25:  # noqa: PLR2004
            return "ATMOSPHERIC ENTRY - CONTROLS UNSTABLE"
        return ""

    def on_close(self) -> None:
        self.input_manager.close()
        super().on_close()

    def update(self, dt: float) -> None:
        clamped_dt = min(dt, MAX_DT)
        inp = self.input_manager.poll()
        self.world.update(clamped_dt, inp)
        self._handle_stage_flow(fire_pressed=bool(inp.fire_buttons - self._prev_fire_buttons))
        self._prev_fire_buttons = inp.fire_buttons

        player = self.world.player
        if self.world.stage == "space":
            if self.world.space_cleared:
                stage_info = "STAGE 1 CLEARED! BEACON CARRIER DESTROYED (Press R to Replay)"
            elif self.world.active_boss is not None and self.world.active_boss.alive:
                boss = self.world.active_boss
                alive_gens = sum(1 for pod in boss.pods if pod.alive)
                if boss.is_approaching:
                    stage_info = f"WARNING: {boss.name} APPROACHING..."
                elif boss.has_active_barrier:
                    stage_info = f"BOSS: {boss.name} [OCTA-BARRIER {alive_gens}/6]"
                else:
                    stage_info = f"BOSS: {boss.name} HP {boss.hp}/{boss.max_hp} [BEACON BARRAGE!]"
            else:
                total_beacons = sum(1 for b in self.world.beacons if not b.is_launched)
                stage_info = (
                    f"Beacons: {player.beacons_destroyed}/{total_beacons} | Ring R={self.world.ring_radius:.1f}"
                )
        elif self.world.stage == "asteroid":
            if self.world.asteroid_cleared:
                stage_info = "STAGE 2 CLEARED! MINING ASTEROID DESTROYED (Press R to Replay)"
            elif self.world.active_boss is not None and self.world.active_boss.alive:
                boss = self.world.active_boss
                if boss.is_approaching:
                    stage_info = f"WARNING: {boss.name} APPROACHING..."
                else:
                    parts_status: list[str] = []
                    for label, p_kind, grp in (("ROBOT", "mining_robot", 0), ("DRIVER", "mass_driver", 1)):
                        unit = next((p for p in boss.pods if p.pod_kind == p_kind), None)
                        if unit is None or not unit.alive:
                            parts_status.append(f"{label}:DOWN")
                        else:
                            gens = boss.barrier_group_alive_count(grp)
                            if gens > 0:
                                parts_status.append(f"{label}:BARRIER {gens}/5")
                            else:
                                parts_status.append(f"{label}:HP {unit.hp}/{unit.max_hp}")
                    stage_info = f"BOSS: {boss.name} [{' | '.join(parts_status)}]"
            else:
                active_meteors = sum(1 for m in self.world.meteors if m.active and not m.passed)
                stage_info = f"Incoming Meteors: {active_meteors} | Ring R={self.world.ring_radius:.1f}"
        elif self.world.stage == "fleet":
            total_turrets = len(self.world.turrets)
            hull_dist = self.world.below_distance
            hull_text = f"{hull_dist:4.1f}m" if hull_dist is not None else "OPEN"
            stage_info = f"Turrets: {player.turrets_destroyed}/{total_turrets} | Hull: {hull_text}"
            if self.world.fleet_cleared:
                stage_info = "STAGE 4 CLEARED! HULL LEECH DESTROYED (Press R to Replay)"
            elif self.world.fleet_boss_engaged and self.world.active_boss is not None:
                boss = self.world.active_boss
                stage_info = f"BOSS: {boss.name} HP {boss.hp}/{boss.max_hp} | Hull: {hull_text}"
        elif self.world.stage == "moon":
            if self.world.moon_cleared:
                stage_info = "STAGE 3 CLEARED! LASER TOWER DESTROYED (Press R to Replay)"
            elif self.world.moon_boss_engaged and self.world.active_boss is not None and self.world.active_boss.alive:
                boss = self.world.active_boss
                gens = boss.barrier_group_alive_count(0)
                panels = sum(1 for p in boss.pods if p.alive and p.pod_kind == "tower_panel")
                cannons = sum(1 for p in boss.pods if p.alive and p.pod_kind == "laser_cannon")
                stage_info = (
                    f"BOSS: {boss.name} HP {boss.hp}/{boss.max_hp} "
                    f"[BARRIER {gens}/5 | PANELS {panels}/6 | CANNONS {cannons}/5]"
                )
            elif self.world.moon_tower_active:
                cover_text = "SAFE (IN CRATER)" if self.world.player_in_crater_cover else "EXPOSED!"
                stage_info = f"ALT: {self.world.altitude:4.1f}m | Tower Cover: {cover_text}"
            else:
                stage_info = f"ALT: {self.world.altitude:4.1f}m | Tower: SILENT"
        elif self.world.stage == "stronghold":
            if self.world.stronghold_cleared:
                stage_info = "ALL 3 LAYERS CLEARED! (Press R to Replay)"
            elif self.world.stronghold_phase == "descent":
                stage_info = f"DESCENDING TO LAYER {self.world.stronghold_layer_idx + 1}/3"
            elif self.world.active_boss is not None and self.world.active_boss.alive:
                boss = self.world.active_boss
                alive_pods = sum(1 for pod in boss.pods if pod.alive)
                stage_info = f"BOSS: {boss.name} HP {boss.hp}/{boss.max_hp} (Pods: {alive_pods})"
            else:
                stage_info = f"Layer {self.world.stronghold_layer_idx + 1}/3"
        elif self.world.planet_cleared:
            stage_info = "STAGE 5 CLEARED! UNDERGROUND BASE ENTERED"
        elif self.world.siege_engaged and self.world.active_boss is not None:
            boss = self.world.active_boss
            mortars = sum(1 for pod in boss.pods if pod.alive)
            wave = "MORTARS" if boss.reserve_pods else "RESERVE MORTARS"
            stage_info = f"ARMORED, {wave} LEFT: {mortars}" if mortars else f"CORE EXPOSED HP {boss.hp}/{boss.max_hp}"
        else:
            below = self.world.below_distance
            below_text = f"{below:5.1f}m" if below is not None else "  OPEN"
            stage_info = f"ALT: {self.world.altitude:5.0f}m | Below: {below_text}"

        lock_count = len(self.world.locked_targets)
        self._status_label.text = (
            f"[{self.world.stage.upper()}] HP: {player.hp}/{player.max_hp} | Wingmen: {self.world.wingmen_left} | "
            f"Score: {player.score:5d} | "
            f"Lock: {lock_count}/{MAX_LOCKONS} | Missiles: {player.missiles_ready} | {stage_info} | {player.section_name} | {inp.device_name}"
        )
        hp_ratio = player.hp / player.max_hp
        self._hp_fill.width = max(1, round(HP_BAR_WIDTH * hp_ratio))
        self._hp_fill.color = (90, 225, 140, 235) if hp_ratio > 0.6 else (255, 196, 70, 235)  # noqa: PLR2004
        if hp_ratio <= 0.3:  # noqa: PLR2004
            self._hp_fill.color = (255, 84, 64, 235)
        ready_color = MISSILE_COLOR if player.missiles_ready >= MAX_LOCKONS else MISSILE_LOW_COLOR
        for idx, tick in enumerate(self._missile_ticks):
            if idx < player.missiles_ready:
                tick.color = ready_color
            else:
                tick.color = MISSILE_RELOAD_COLOR if idx == player.missiles_ready else MISSILE_EMPTY_COLOR
        self._message_label.text = self._hud_message()
        self._visual_label.text = (
            f"[Tab] Stage: {self.world.stage.upper()}  "
            f"[1] Fog: {'ON' if self.fog_enabled else 'OFF'}  "
            f"[2] Shadow: {'ON' if self.shadow_enabled else 'OFF'}  "
            f"[3] Edges: {'ON' if self.edges_enabled else 'OFF'}  "
            f"[I] InvertY: {'ON' if self.input_manager.invert_y else 'OFF'}"
        )

    def _dust_offsets(self) -> tuple[Vec3, ...]:
        """Return where to draw the space dust; two copies stream past while the fleet keeps pace with the squadron."""
        if self.world.stage != "fleet":
            return (Vec3(0.0, 0.0, 0.0),)
        period = self.world.rail.total_length
        forward = self.world.player.forward
        shift = self.world.fleet_scroll % period
        return (forward * -shift, forward * (period - shift))

    def _player_model_matrix(self) -> Mat4:
        p = self.world.player
        ship_r, ship_u, ship_f = compute_outward_ship_frame(
            p.forward,
            p.outward_dir,
            flare_rad=math.radians(8.0) + p.pitch_angle,
        )
        basis = build_basis_matrix(p.world_pos, ship_r, ship_u, ship_f)
        evade_yaw = (
            -self.world.asteroid_evade_sign * 0.34 * self.world.asteroid_evade_turn
            if self.world.stage == "asteroid" and self.world.asteroid_cleared
            else 0.0
        )
        attitude = Mat4.from_rotation(-p.aim_u * 0.28 + evade_yaw, Vec3(0.0, 1.0, 0.0)) @ Mat4.from_rotation(
            p.bank_angle, Vec3(0.0, 0.0, 1.0)
        )
        return basis @ attitude

    def _cover_draw(self, pillar: CoverPillar) -> _SolidDraw:
        """Return the model of a stronghold tower or pillar where it stands."""
        gpu = self._cover_gpus[pillar.kind]
        if pillar.kind == "gun_column":
            back = pillar.facing * -1.0
            up = Vec3(0.0, 1.0, 0.0)
            foot = Vec3(pillar.base.x, pillar.slide_y, pillar.base.z)
            return _SolidDraw(gpu, build_basis_matrix(foot, back.cross(up), up, back))
        return _SolidDraw(gpu, Mat4.from_translation(pillar.base))

    def _facing_player_matrix(self, position: Vec3, roll: float = 0.0) -> Mat4:
        """Return the matrix of a model at some position that looks at the player and rolls about its line of sight."""
        away = position - self.world.player.world_pos
        away = away.normalize() if away.length() > 1e-4 else self.world.player.forward  # noqa: PLR2004
        ref = Vec3(0.0, 1.0, 0.0) if abs(away.y) < 0.95 else self.world.player.up  # noqa: PLR2004
        right = away.cross(ref).normalize()
        return build_basis_matrix(position, right, right.cross(away), away) @ Mat4.from_rotation(
            roll, Vec3(0.0, 0.0, 1.0)
        )

    def _stronghold_boss_draw(self, boss: DomeBoss) -> _SolidDraw:
        """Return the boss with its shells between the pods and its eye on the player. The lamps tell what it is up to."""
        lamp = 1.0
        if boss.waiting:
            lamp = 0.5
        elif self.world.room_sweep is not None:
            lamp = 1.0 + 3.0 * self.world.room_sweep.charge_progress
        else:
            charges = [s.charge_progress for s in self.world.tower_strikes if s.source_turret_id == 0]
            lamp += 2.0 * max(charges, default=0.0)
        roll = boss.spin * STRONGHOLD_POD_TURN - math.pi  # The export has turned the models half around
        return _SolidDraw(
            self._stronghold_boss_gpus[boss.layer_index], self._facing_player_matrix(boss.position, roll), lamp=lamp
        )

    def _wingman_model_matrix(
        self, position: Vec3, outward_dir: Vec3, bank_angle: float, surround_weight: float = 0.0
    ) -> Mat4:
        if self.world.stage == "moon" and self.world.moon_boss_engaged:
            aim_target = self.world.moon_tower_base + Vec3(0.0, 18.0, 0.0)
            to_boss = aim_target - position
            ship_f = to_boss.normalize() if to_boss.length() > 1e-4 else Vec3(0.0, 0.0, -1.0)  # noqa: PLR2004
            ref_up = Vec3(0.0, 1.0, 0.0) if abs(ship_f.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
            ship_r = ship_f.cross(ref_up).normalize()
            ship_u = ship_r.cross(ship_f).normalize()
            return build_basis_matrix(position, ship_r, ship_u, ship_f) @ Mat4.from_rotation(
                bank_angle, Vec3(0.0, 0.0, 1.0)
            )
        p = self.world.player
        base_flare = OUTWARD_FLARE_RAD if self.world.stage in ("space", "asteroid", "fleet") else PLANET_HOVER_FLARE_RAD
        evade_turn = (
            self.world.asteroid_evade_turn if (self.world.stage == "asteroid" and self.world.asteroid_cleared) else 0.0
        )
        ship_r, ship_u, ship_f = compute_outward_ship_frame(
            p.forward,
            outward_dir,
            flare_rad=base_flare + 0.22 * evade_turn,
        )
        if surround_weight > 0.0:
            # Turn from the flight direction toward the surrounded boss
            to_boss = (self.world.surround_center - position).normalize()
            ship_f = (ship_f * (1.0 - surround_weight) + to_boss * surround_weight).normalize()
            up = ship_u * (1.0 - surround_weight) + Vec3(0.0, 1.0, 0.0) * surround_weight
            side = ship_f.cross(up)
            ship_r = side.normalize() if side.length() > 1e-3 else ship_r  # noqa: PLR2004
            ship_u = ship_r.cross(ship_f).normalize()
        basis = build_basis_matrix(position, ship_r, ship_u, ship_f)
        evade_yaw = -self.world.asteroid_evade_sign * 0.34 * evade_turn
        return (
            basis
            @ Mat4.from_rotation(evade_yaw, Vec3(0.0, 1.0, 0.0))
            @ Mat4.from_rotation(bank_angle, Vec3(0.0, 0.0, 1.0))
        )

    def _station_model_matrix(self, cyl: StationCylinder) -> Mat4:
        ang = cyl.angle
        cos_a = math.cos(ang)
        sin_a = math.sin(ang)
        rot_r = cyl.right * cos_a + cyl.up * sin_a
        rot_u = cyl.right * (-sin_a) + cyl.up * cos_a
        return build_basis_matrix(
            cyl.axis_origin,
            rot_r,
            rot_u,
            cyl.axis_dir,
        )

    def _station_split_piece_model_matrix(self, piece: StationSplitPiece) -> Mat4:
        ang = piece.angle
        cos_a = math.cos(ang)
        sin_a = math.sin(ang)
        rot_r = piece.right * cos_a + piece.up * sin_a
        rot_u = piece.right * (-sin_a) + piece.up * cos_a
        return build_basis_matrix(
            piece.axis_origin,
            rot_r,
            rot_u,
            piece.axis_dir,
        )

    def _ring_guide_model_matrix(self) -> Mat4:
        p = self.world.player
        r = self.world.ring_radius
        return build_basis_matrix(self.world.ring_center_world, p.right, p.up, p.forward, scale=Vec3(r, r, 1.0))

    def _lockon_circle_model_matrix(self) -> Mat4:
        p = self.world.player
        return build_basis_matrix(
            self.world.lockon_circle_center,
            p.lock_right,
            p.lock_up,
            p.lock_forward,
            scale=Vec3(LOCKON_RADIUS, LOCKON_RADIUS, 1.0),
        )

    def _build_energy_towers(self) -> list[_SolidDraw]:
        """Return the towers of the planet stage, with a plinth where each of them meets the ground."""
        draws: list[_SolidDraw] = []
        tower_gpu, base_gpu = self._energy_tower_gpus
        for obs in self.world.obstacles:
            if obs.kind != "tower" or self.world.planet is None:
                continue
            size = obs.half_extents.x / ENERGY_TOWER_HALF_WIDTH
            scale = Mat4.from_scale(Vec3(size, size, size))
            top = obs.position + Vec3(0.0, obs.half_extents.y, 0.0)
            hit = self.world.planet.raycast(top, Vec3(0.0, -1.0, 0.0), max_distance=obs.half_extents.y * 2.0)
            ground_y = hit.point.y if hit is not None else self.world.planet.height_at(top.x, top.z)
            draws.append(_SolidDraw(tower_gpu, Mat4.from_translation(top) @ scale))
            draws.append(_SolidDraw(base_gpu, Mat4.from_translation(Vec3(top.x, ground_y, top.z)) @ scale))
        return draws

    @staticmethod
    def _obstacle_model_matrix(obs: Obstacle) -> Mat4:
        return (
            Mat4.from_translation(obs.position)
            @ Mat4.from_rotation(obs.yaw, Vec3(0.0, 1.0, 0.0))
            @ Mat4.from_scale(obs.scale)
        )

    def _beacon_model_matrix(self, pos: Vec3, spin: float) -> Mat4:
        return (
            Mat4.from_translation(pos)
            @ Mat4.from_rotation(spin, Vec3(0.0, 1.0, 0.0))
            @ Mat4.from_rotation(spin * 0.4, Vec3(1.0, 0.0, 0.0))
        )

    def _meteor_model_matrix(self, pos: Vec3, rot_x: float, rot_y: float, scale: Vec3) -> Mat4:
        return (
            Mat4.from_translation(pos)
            @ Mat4.from_rotation(rot_y, Vec3(0.0, 1.0, 0.0))
            @ Mat4.from_rotation(rot_x, Vec3(1.0, 0.0, 0.0))
            @ Mat4.from_scale(scale)
        )

    def _update_meteor_warnings(self, projection: Mat4, view: Mat4) -> None:
        pulse = 0.85 + 0.15 * math.sin(self.world.elapsed * 9.0)
        warnings: list[EdgeWarning] = []
        for meteor in self.world.meteors:
            if not meteor.active or meteor.passed:
                continue
            # Only warn for meteors still ahead of the player
            if meteor.s < self.world.player.s - 2.0:
                continue
            w = compute_edge_warning(
                meteor.position,
                meteor.radius,
                projection,
                view,
                self.width,
                self.height,
                pulse=pulse,
            )
            if w is not None:
                warnings.append(w)

        for idx, tri in enumerate(self._warning_triangles):
            if idx < len(warnings):
                w = warnings[idx]
                tri.visible = True
                tri.x, tri.y = w.x1, w.y1
                tri.x2, tri.y2 = w.x2, w.y2
                tri.x3, tri.y3 = w.x3, w.y3
                tri.color = w.color
            else:
                tri.visible = False

    def _update_lockon_marks(self, projection: Mat4, view: Mat4) -> None:
        pulse_r = 15.0 + 3.0 * math.sin(self.world.elapsed * 10.0)
        spin = self.world.elapsed * 1.4
        locked = self.world.locked_targets
        for idx, group in enumerate(self._lockon_mark_lines):
            if idx >= len(locked):
                for line in group:
                    line.visible = False
                continue
            screen_pt = _project_to_screen(locked[idx].position, projection, view, self.width, self.height)
            if screen_pt is None:
                for line in group:
                    line.visible = False
                continue
            cx, cy = screen_pt
            # Concentric diamonds show how many missiles will track this target.
            layer = sum(t.key == locked[idx].key for t in locked[:idx])
            radius = pulse_r + 5.0 * layer
            pts = [
                (
                    cx + math.cos(spin + i * math.pi * 0.5) * radius,
                    cy + math.sin(spin + i * math.pi * 0.5) * radius,
                )
                for i in range(4)
            ]
            for i, line in enumerate(group):
                p0 = pts[i]
                p1 = pts[(i + 1) % 4]
                line.visible = True
                line.x, line.y, line.x2, line.y2 = p0[0], p0[1], p1[0], p1[1]

    def _load_solid(self, name: str) -> _GpuModel:
        return _GpuModel(load_model(name), self._solid_program, self._unlit_program)

    def _load_wreck(self, shape: str, sequence: WreckSequence) -> list[tuple[WreckPart, _GpuModel]]:
        parts = build_wreck_parts(load_model(f"{shape}_wreck"), sequence)
        return [(part, _GpuModel(part.model, self._solid_program, self._unlit_program)) for part in parts]

    def _enemy_model_matrix(self, enemy: Enemy) -> Mat4:
        if enemy.kind in ("crab", "repair_bot", "howitzer") or (
            enemy.kind == "hatch_drone" and not enemy.hatch_launched
        ):
            if enemy.kind != "crab" or enemy.crab_state == "perched":
                up = enemy.surface_normal.normalize() if enemy.surface_normal.length() > 1e-4 else Vec3(0.0, 1.0, 0.0)  # noqa: PLR2004
                fwd = enemy.facing - up * enemy.facing.dot(up)
                if fwd.length() < 1e-4:  # noqa: PLR2004
                    ref = Vec3(0.0, 0.0, 1.0) if abs(up.z) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
                    fwd = ref - up * ref.dot(up)
                fwd = fwd.normalize()
                right = up.cross(fwd).normalize()
                return build_basis_matrix(enemy.position, right, up, fwd * -1.0)
            fwd = enemy.facing.normalize() if enemy.facing.length() > 1e-4 else Vec3(0.0, 0.0, 1.0)  # noqa: PLR2004
            ref_up = Vec3(0.0, 1.0, 0.0) if abs(fwd.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
            right = ref_up.cross(fwd).normalize()
            up = fwd.cross(right).normalize()
            basis = build_basis_matrix(enemy.position, right, up, fwd * -1.0)
            return basis @ Mat4.from_rotation(enemy.spin_angle, Vec3(0.0, 0.0, 1.0))

        rolls = enemy.kind in ("spiral", "charger", "chain", "hatch_drone")
        return self._flying_matrix(enemy.position, enemy.facing, enemy.spin_angle if rolls else 0.0)

    @staticmethod
    def _flying_matrix(position: Vec3, facing: Vec3, spin_angle: float) -> Mat4:
        """Place a model that faces +Z, rolled around the direction it faces."""
        fwd = facing.normalize() if facing.length() > 1e-4 else Vec3(0.0, 0.0, 1.0)  # noqa: PLR2004
        ref_up = Vec3(0.0, 1.0, 0.0) if abs(fwd.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
        right = ref_up.cross(fwd).normalize()
        up = fwd.cross(right).normalize()
        basis = build_basis_matrix(position, right, up, fwd * -1.0)
        return basis @ Mat4.from_rotation(spin_angle, Vec3(0.0, 0.0, 1.0))

    def _current_fog_color(self) -> tuple[float, float, float]:
        if self.world.stage == "stronghold":
            low, high = SHAFT_DARK_HEIGHTS
            t = max(0.0, min(1.0, (self.world.camera.position.y - low) / (high - low)))
            # All black above the roof, as the stage goes on from the shaft in which the last one ended
            roof = self.world.stronghold_layers[0].ceiling_y + HALL_ROOF_THICKNESS
            inside = max(0.0, min(1.0, (roof - self.world.camera.position.y) / HALL_ENTRY_DEPTH))
            r, g, b = ((a + (c - a) * t) * inside for a, c in zip(SHAFT_FOG_COLOR, STRONGHOLD_FOG_COLOR, strict=True))
            return (r, g, b)
        if self.world.stage != "planet":
            return FOG_COLOR
        heat = self.world.turbulence
        base = self._planet_fog_color(self.world.player.world_pos.y)
        return (
            base[0] + (ENTRY_FOG_COLOR[0] - base[0]) * heat,
            base[1] + (ENTRY_FOG_COLOR[1] - base[1]) * heat,
            base[2] + (ENTRY_FOG_COLOR[2] - base[2]) * heat,
        )

    def _planet_fog_color(self, alt: float) -> tuple[float, float, float]:
        def mix(a: tuple[float, ...], b: tuple[float, ...], t: float) -> tuple[float, float, float]:
            return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)

        underground = max(0.0, min(1.0, (PLANET_UNDERGROUND_ALTITUDE - alt) / 22.0))
        return mix(mix(FOG_COLOR, PLANET_ATMO_FOG_COLOR, self._planet_air), STRONGHOLD_FOG_COLOR, underground)

    @property
    def _light_dir(self) -> tuple[float, float, float]:
        return DAWN_LIGHT_DIR if self.world.stage == "planet" else LIGHT_DIR

    @property
    def _planet_air(self) -> float:
        """Return how deep the camera is inside the atmosphere of the planet, from 0 in orbit to 1 near the ground."""
        low, high = PLANET_AIR_ALTITUDES
        t = max(0.0, min(1.0, (high - self.world.camera.position.y) / (high - low)))
        return t * t * (3.0 - 2.0 * t)

    @property
    def _planet_horizon(self) -> float:
        """Return the height of the horizon in view directions, which sinks as the camera climbs."""
        away = (self.world.camera.position - PLANET_SPHERE_CENTER).length()
        return -math.sqrt(1.0 - min(1.0, PLANET_SPHERE_RADIUS / away) ** 2)

    @property
    def _planet_sunlight(self) -> float:
        """Return the strength of the direct sunlight: 1 in orbit, and 0 once the sun is behind the horizon."""
        zenith = (self.world.camera.position - PLANET_SPHERE_CENTER).normalize()
        height = Vec3(*DAWN_SUN_DIR).normalize().dot(zenith) - self._planet_horizon
        t = max(0.0, min(1.0, height / DAWN_SUNLIGHT_RANGE))
        return t * t * (3.0 - 2.0 * t)

    @property
    def _planet_fog_far(self) -> float:
        altitude = max(0.0, self.world.camera.position.y)
        return PLANET_FOG_FAR + (PLANET_FOG_CLIMB[0] + PLANET_FOG_CLIMB[1] * altitude) * altitude

    def _configure_dawn(self, program: pyglet.graphics.shader.ShaderProgram) -> None:
        """Set the uniforms that the sky and the ground of the planet share."""
        underground = (PLANET_UNDERGROUND_ALTITUDE - self.world.player.world_pos.y) / 22.0
        color = self._current_fog_color()
        flash = max(0.0, self.world.hit_flash_timer) * 1.4
        program["sun_dir"] = DAWN_SUN_DIR
        program["sunlight"] = self._planet_sunlight
        program["air"] = self._planet_air
        program["veil_color"] = (min(1.0, color[0] + flash), color[1], color[2])
        program["veil"] = max(0.0, min(1.0, max(self.world.turbulence * 0.8, underground, flash)))

    def _draw_dawn_sky(self) -> None:
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        with self._sky_program:
            self._configure_dawn(self._sky_program)
            zenith = (self.world.camera.position - PLANET_SPHERE_CENTER).normalize()
            self._sky_program["zenith_dir"] = (zenith.x, zenith.y, zenith.z)
            self._sky_program["horizon"] = self._planet_horizon
            self._sky_vlist.draw(gl.GL_TRIANGLES)

    def _configure_fog_uniforms(
        self,
        program: pyglet.graphics.shader.ShaderProgram,
        *,
        fog_on: bool,
        fog_max: float = OBJECT_FOG_MAX,
        fog_far: float = FOG_FAR,
        clip_mode: float = 0.0,
        near_alpha: float = 1.0,
    ) -> None:
        p = self.world.player
        program["fog_color"] = self._current_fog_color()
        program["fog_near"] = FOG_NEAR
        program["fog_far"] = fog_far
        program["fog_max"] = fog_max
        program["fog_enabled"] = 1.0 if fog_on else 0.0
        program["plane_origin"] = (p.world_pos.x, p.world_pos.y, p.world_pos.z)
        program["plane_normal"] = (p.forward.x, p.forward.y, p.forward.z)
        program["clip_mode"] = clip_mode
        program["near_alpha"] = near_alpha

    def _draw_dashed_segment(self, start: Vec3, end: Vec3, *, a_start: float, a_end: float) -> None:
        """Draw a 3D dashed guide segment using the pre-allocated line buffer with an alpha gradient."""
        pos_buf: list[float] = []
        col_buf: list[float] = []
        for p0, p1, t0, t1 in build_dashed_segment_positions(start, end, max_dashes=MAX_DEPTH_DASHES):
            a0 = a_start + (a_end - a_start) * t0
            a1 = a_start + (a_end - a_start) * t1
            pos_buf.extend((p0.x, p0.y, p0.z, p1.x, p1.y, p1.z))
            col_buf.extend((1.0, 1.0, 1.0, a0, 1.0, 1.0, 1.0, a1))
        pad_segs = MAX_DEPTH_DASHES - (len(pos_buf) // 6)
        if pad_segs > 0:
            pos_buf.extend((0.0,) * (pad_segs * 6))
            col_buf.extend((1.0, 1.0, 1.0, 0.0) * (pad_segs * 2))
        self._depth_line_vlist.set_attribute_data("position", pos_buf)
        self._depth_line_vlist.set_attribute_data("color", col_buf)
        self._depth_line_vlist.draw(gl.GL_LINES)

    def _draw_line(self, start: Vec3, end: Vec3, tint: tuple[float, float, float, float]) -> None:
        self._laser_line_vlist.set_attribute_data("position", (start.x, start.y, start.z, end.x, end.y, end.z))
        self._unlit_program["tint_color"] = tint
        self._laser_line_vlist.draw(gl.GL_LINES)

    def _draw_ballistic_guides(self) -> None:
        """Show the curved past and future of every gravity-bent shell, and a ring where it will meet the player."""
        shells = [proj for proj in self.world.projectiles if proj.is_ballistic and proj.impact_point is not None]
        if not shells:
            return
        p = self.world.player
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(gl.GL_FALSE)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            for shell in shells:
                if shell.impact_point is None or (shell.impact_point - p.world_pos).dot(p.forward) < -PLAYER_RADIUS:
                    continue
                self._unlit_program["model"] = Mat4()
                gl.glLineWidth(3.0)
                for step in range(7):
                    fade = 1.0 - step / 7.0
                    self._draw_line(
                        ballistic_position(shell.position, shell.velocity, -0.07 * step),
                        ballistic_position(shell.position, shell.velocity, -0.07 * (step + 1)),
                        (1.0, 0.62, 0.22, 0.85 * fade),
                    )
                time_left = shell.ttl - BALLISTIC_EXTRA_TTL
                if time_left <= 0.0:
                    continue
                gl.glLineWidth(1.4)
                for step in range(0, 16, 2):
                    self._draw_line(
                        ballistic_position(shell.position, shell.velocity, time_left * step / 16.0),
                        ballistic_position(shell.position, shell.velocity, time_left * (step + 1) / 16.0),
                        (1.0, 0.55, 0.25, 0.42),
                    )
                pulse = 0.70 + 0.30 * math.sin(self.world.elapsed * 14.0)
                for radius, alpha in ((SHELL_RADIUS + PLAYER_RADIUS, 0.95 * pulse), (0.6 + time_left * 2.2, 0.55)):
                    self._unlit_program["model"] = build_basis_matrix(
                        shell.impact_point, p.right, p.up, p.forward, Vec3(radius, radius, 1.0)
                    )
                    self._unlit_program["tint_color"] = (1.0, 0.46, 0.16, alpha)
                    self._unit_circle_vlist.draw(gl.GL_LINES)
        gl.glLineWidth(1.2)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _repair_voxel_models(self, wingman: Wingman) -> list[tuple[Mat4, tuple[float, float, float, float]]]:
        """Place the voxels of the dissolving wingman on their way around and into the player."""
        world = self.world
        if world.debrief is None:
            return []
        progress = world.debrief.absorb_progress
        ship = self._wingman_model_matrix(wingman.position, wingman.outward_dir, 0.0)
        player = world.player
        placed: list[tuple[Mat4, tuple[float, float, float, float]]] = []
        for idx, (center, color) in enumerate(self._wingman_voxels):
            noise = (idx * 0.618034) % 1.0
            loosening, wrapping, absorption = repair_voxel_motion(progress, (idx * 0.754878) % 1.0)
            if absorption >= 1.0:
                continue
            swirl = idx * 2.39996
            drift = Vec3(math.cos(swirl), math.sin(swirl * 1.7), math.sin(swirl)) * (0.32 * noise)
            local = center * (1.0 + 0.55 * loosening) + drift * loosening
            spot = ship @ Vec4(local.x, local.y, local.z, 1.0)
            start = Vec3(spot.x, spot.y, spot.z) - player.world_pos
            # Evenly spread directions on a sphere, which turns slowly
            along = 1.0 - 2.0 * (idx + 0.5) / len(self._wingman_voxels)
            across = math.sqrt(1.0 - along * along)
            turn = swirl + 1.2 * progress
            goal = (
                player.right * (across * math.cos(turn))
                + player.up * (across * math.sin(turn))
                + player.forward * along
            ) * (REPAIR_CLOUD_RADIUS * (0.88 + 0.24 * noise))
            position = player.world_pos + wrap_around(start, goal, wrapping) * (1.0 - absorption)
            size = REPAIR_VOXEL_SIZE * (1.0 - 0.18 * loosening) * (1.0 - absorption**2)
            spin = loosening * (progress * 5.0 + noise * 2.0)
            model = (
                Mat4.from_translation(position)
                @ Mat4.from_rotation(spin, Vec3(math.cos(swirl), 0.6, math.sin(swirl)).normalize())
                @ Mat4.from_scale(Vec3(size, size, size))
            )
            placed.append((model, color))
        return placed

    def _draw_repair_voxels(self, wingman: Wingman) -> None:
        """Draw the wingman falling apart into voxels that wrap the player and sink into it."""
        self._draw_voxels(self._repair_voxel_models(wingman))

    def _siege_fortress_draws(self, boss: DomeBoss) -> list[_SolidDraw]:
        """Return the mortar fortress and its core, whose armor sinks into the tower once all mortars are gone."""
        core = Mat4.from_translation(boss.position)
        exposed = not boss.has_active_barrier
        draws = [
            _SolidDraw(
                self._siege_gpus["fortress"],
                Mat4.from_translation(boss.position - Vec3(0.0, SIEGE_BOSS_CORE_HEIGHT, 0.0)),
            ),
            _SolidDraw(
                self._siege_gpus["core"], core, lamp=2.0 + math.sin(self.world.elapsed * 8.0) if exposed else 0.6
            ),
        ]
        if boss.core_exposure < 1.0:
            sunk = Vec3(0.0, -SIEGE_ARMOR_SINK_DEPTH * boss.core_exposure**2, 0.0)
            draws.append(_SolidDraw(self._siege_gpus["shutters"], core @ Mat4.from_translation(sunk)))
        return draws

    @staticmethod
    def _build_carrier_voxels(kind: str) -> tuple[float, list[tuple[Vec3, tuple[float, float, float, float]]]]:
        """Return the voxel size and the voxels of an enemy kind."""
        shape = load_model(CARRIER_MODELS[kind])
        extent = max(max(shape.positions[axis::3]) - min(shape.positions[axis::3]) for axis in range(3))
        size = extent / CARRIER_VOXELS_ACROSS
        voxels = build_model_voxels(shape, size)
        # Scattered picks, as every n-th voxel would leave stripes
        picked = sorted(range(len(voxels)), key=lambda idx: (idx * 0.618034) % 1.0)
        return size, [voxels[idx] for idx in picked[: math.ceil(len(voxels) * CARRIER_VOXEL_SHARE)]]

    def _draw_voxel_burst(self, burst: VoxelBurst) -> None:
        """Draw a destroyed supply carrier falling apart into voxels that shrink away on the spot."""
        size, voxels = self._carrier_voxels.get(burst.kind, self._carrier_voxels["fighter"])
        fwd = burst.facing.normalize()
        right = fwd.cross(Vec3(0.0, 1.0, 0.0) if abs(fwd.y) < 0.9 else Vec3(1.0, 0.0, 0.0)).normalize()  # noqa: PLR2004
        attitude = build_basis_matrix(burst.position, right, right.cross(fwd), fwd * -1.0)
        spread = 1.0 + 1.4 * (1.0 - (1.0 - burst.progress) ** 2)
        voxel_size = size * 0.8 * (1.0 - burst.progress**2)
        placed: list[tuple[Mat4, tuple[float, float, float, float]]] = []
        for idx, (center, color) in enumerate(voxels):
            swirl = idx * 2.39996
            spot = attitude @ Vec4(center.x * spread, center.y * spread, center.z * spread, 1.0)
            model = (
                Mat4.from_translation(Vec3(spot.x, spot.y, spot.z))
                @ Mat4.from_rotation(burst.age * 4.0 + swirl, Vec3(math.cos(swirl), 0.6, math.sin(swirl)).normalize())
                @ Mat4.from_scale(Vec3(voxel_size, voxel_size, voxel_size))
            )
            tint = (
                color[0] * 0.35 + SUPPLY_TINT[0] * 0.75,
                color[1] * 0.35 + SUPPLY_TINT[1] * 0.75,
                color[2] * 0.35 + SUPPLY_TINT[2] * 0.75,
                1.0,
            )
            placed.append((model, tint))
        self._draw_voxels(placed)

    def _draw_supply_marker(self, carrier: SupplyCarrier) -> None:
        """Circle the enemy that repairs the player when destroyed, in the style of the formation ring."""
        to_camera = self.world.camera.position - carrier.position
        # Far away, the ring keeps a minimum size on the screen
        radius = max(carrier.radius * SUPPLY_MARKER_SCALE, to_camera.length() * SUPPLY_MARKER_MIN_ANGLE)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._unlit_program["model"] = build_surface_matrix(
                carrier.position, to_camera, scale=radius
            ) @ Mat4.from_rotation(math.pi / 2.0, Vec3(1.0, 0.0, 0.0))
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
            self._supply_marker_vlist.draw(gl.GL_LINES)
        gl.glDisable(gl.GL_BLEND)

    def _draw_voxels(self, voxels: list[tuple[Mat4, tuple[float, float, float, float]]]) -> None:
        with self._lit_program:
            self._lit_program["light_dir"] = self._light_dir
            self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled)
            for model, color in voxels:
                self._lit_program["model"] = model
                self._lit_program["tint_color"] = (color[0] * 1.25, color[1] * 1.25, color[2] * 1.25, 1.0)
                self._box_gpu.triangles.draw(gl.GL_TRIANGLES)

    def _configure_solid_program(
        self,
        *,
        fog_max: float = OBJECT_FOG_MAX,
        fog_far: float = FOG_FAR,
        clip_mode: float = 0.0,
        near_alpha: float = 1.0,
    ) -> None:
        """Set the uniforms that all solid models of a frame share."""
        program = self._solid_program
        cam = self.world.camera.position
        program["camera_pos"] = (cam.x, cam.y, cam.z)
        program["light_dir"] = self._light_dir
        sun_color = SUN_COLOR
        if self.world.stage == "planet":
            day = self._planet_sunlight
            r, g, b = (low + (high - low) * day for low, high in zip(DAWN_TWILIGHT_COLOR, DAWN_SUN_COLOR, strict=True))
            sun_color = (r, g, b)
        program["sun_color"] = sun_color
        program["flash"] = 0.0
        program["ghost"] = 0.0
        program["opacity"] = 1.0
        program["tint"] = (1.0, 1.0, 1.0)
        program["lamp"] = 1.0
        in_stronghold = self.world.stage == "stronghold"
        program["deep_light"] = SHAFT_LIGHT if in_stronghold else (0.0, 0.0, 0.0)
        program["deep_range"] = (self.world.stronghold_layers[-1].floor_y, SHAFT_LIGHT_TOP) if in_stronghold else (0, 1)
        self._configure_fog_uniforms(
            program,
            fog_on=self.fog_enabled,
            fog_max=fog_max,
            fog_far=fog_far,
            clip_mode=clip_mode,
            near_alpha=near_alpha,
        )

    def _draw_solids(
        self,
        draws: list[_SolidDraw],
        *,
        fog_max: float = OBJECT_FOG_MAX,
        fog_far: float = FOG_FAR,
        clip_mode: float = 0.0,
        near_alpha: float = 1.0,
    ) -> None:
        """Draw the solid models of enemies."""
        if not draws:
            return
        with self._solid_program:
            self._configure_solid_program(fog_max=fog_max, fog_far=fog_far, clip_mode=clip_mode, near_alpha=near_alpha)
            for draw in draws:
                self._solid_program["model"] = draw.model
                self._solid_program["tint"] = draw.tint
                self._solid_program["lamp"] = draw.lamp
                draw.gpu.triangles.draw(gl.GL_TRIANGLES)

    def _draw_blasts(self) -> None:
        """Draw explosions as filled balls of light with a white-hot core, which swell at once and then fade."""
        blasts = [burst for burst in self.world.bursts if burst.is_blast]
        if not blasts:
            return
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glEnable(gl.GL_CULL_FACE)
        gl.glDepthMask(gl.GL_FALSE)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            for burst in blasts:
                left = 1.0 - burst.age / burst.lifetime
                radius = burst.blast_radius * (0.35 + 0.65 * (1.0 - left**3))
                r, g, b, _ = burst.color
                for share, whiteness, alpha in BLAST_LAYERS:
                    size = radius * share
                    self._unlit_program["model"] = Mat4.from_translation(burst.position) @ Mat4.from_scale(
                        Vec3(size, size, size)
                    )
                    self._unlit_program["tint_color"] = (
                        r + (1.0 - r) * whiteness,
                        g + (1.0 - g) * whiteness,
                        b + (0.85 - b) * whiteness,
                        alpha * left**1.5,
                    )
                    self._blast_vlist.draw(gl.GL_TRIANGLES)
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_wrecks(self) -> None:
        """Draw the enemies that come apart, without the guide lines, which only mark live ones."""
        if not self.world.wrecks:
            return
        p = self.world.player
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        with self._solid_program:
            self._configure_solid_program()
            for wreck in self.world.wrecks:
                # Those that the player catches up with must not cover the view
                near = ((wreck.position - p.world_pos).dot(p.forward) - WRECK_NEAR[0]) / (WRECK_NEAR[1] - WRECK_NEAR[0])
                opacity = wreck.opacity * max(0.0, min(1.0, near))
                if opacity <= 0.0:
                    continue
                self._solid_program["opacity"] = opacity
                self._solid_program["lamp"] = wreck.lamp
                place = self._flying_matrix(wreck.position, wreck.facing, wreck.spin_angle)
                for part, gpu in self._wreck_parts[wreck.shape][wreck.variant]:
                    self._solid_program["model"] = place @ wreck_part_matrix(wreck.sequence, part, wreck.clock)
                    gpu.triangles.draw(gl.GL_TRIANGLES)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._unlit_program["tint_color"] = WRECK_FLASH_COLOR
            for wreck in self.world.wrecks:
                place = self._flying_matrix(wreck.position, wreck.facing, wreck.spin_angle)
                for start, spot in wreck.sequence.flashes:
                    left = 1.0 - (wreck.clock - start) / FLASH_TIME
                    if 0.0 < left <= 1.0:
                        size = WRECK_FLASH_SIZE * left
                        self._unlit_program["model"] = (
                            place @ Mat4.from_translation(spot) @ Mat4.from_scale(Vec3(size, size, size))
                        )
                        self._flame_orb_vlist.draw(gl.GL_TRIANGLES)
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
        gl.glDisable(gl.GL_BLEND)

    def _draw_roof_cover(self) -> None:
        """Cover the roof of the first room in plain black, so that only its hatch can be seen from above."""
        height = self.world.stronghold_layers[0].ceiling_y + HALL_ROOF_THICKNESS
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
            self._unlit_program["model"] = Mat4.from_translation(Vec3(0.0, height, 0.0))
            self._roof_cover_vlist.draw(gl.GL_TRIANGLES)

    def _draw_shaft_glow(self) -> None:
        """Draw the light at the bottom of the shaft, and the air above it that it makes glow."""
        layer = self.world.stronghold_layers[-1]
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE)
        gl.glDepthMask(gl.GL_FALSE)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            for height, brightness, reach in SHAFT_GLOW_LAYERS:
                radius = layer.dome_radius * reach
                size = Mat4.from_scale(Vec3(radius, 1.0, radius))
                shimmer = 1.0 + 0.06 * math.sin(self.world.elapsed * 1.7 + height)
                self._unlit_program["model"] = Mat4.from_translation(Vec3(0.0, layer.floor_y + height, 0.0)) @ size
                self._unlit_program["tint_color"] = (*SHAFT_GLOW_COLOR, brightness * shimmer)
                self._glow_disc_vlist.draw(gl.GL_TRIANGLES)
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_solid_guides(self, draws: list[_SolidDraw]) -> None:
        """Draw the guide lines over solid models with the unlit program in use."""
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        for draw in draws:
            if draw.gpu.edges is not None:
                self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, SOLID_GUIDE_ALPHA * draw.guide)
                self._unlit_program["model"] = draw.model
                draw.gpu.edges.draw(gl.GL_LINES)
        self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
        gl.glDisable(gl.GL_BLEND)

    def _draw_squadron(self, player_model: Mat4, wingman_models: list[Mat4]) -> None:
        """Draw the player ship and the solid wingmen."""
        with self._solid_program:
            self._configure_solid_program()
            for model in wingman_models:
                self._solid_program["model"] = model
                self._wingman_gpu.triangles.draw(gl.GL_TRIANGLES)
            invuln = self.world.player.invuln_timer
            blinking = invuln > 0.0 and int(invuln * 16.0) % 2 == 1
            self._solid_program["flash"] = INVULNERABLE_FLASH if blinking else 0.0
            self._solid_program["model"] = player_model
            self._player_gpu.triangles.draw(gl.GL_TRIANGLES)

    def _draw_ghost_wingmen(self, ghosts: list[tuple[Mat4, float]]) -> None:
        """Draw wingmen between the camera and the player see-through, so that they hide nothing ahead."""
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(gl.GL_FALSE)
        with self._solid_program:
            self._configure_solid_program()
            for model, ghost in ghosts:
                self._solid_program["model"] = model
                self._solid_program["ghost"] = ghost
                self._wingman_gpu.triangles.draw(gl.GL_TRIANGLES)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_shelter_tube(self) -> None:
        """Wrap the pillar that shields the player from the sweep in a blue tube of the pilot's display."""
        world = self.world
        pillar = next((p for p in world.cover_pillars if p.pillar_id == world.sheltering_pillar_id), None)
        if world.room_sweep is None or pillar is None or pillar.current_height <= 0.0:
            return
        radius = pillar.outer_radius + SHELTER_TUBE_GAP
        height = pillar.current_height
        up, right, back = Vec3(0.0, 1.0, 0.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDepthMask(gl.GL_FALSE)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._unlit_program["tint_color"] = (*SHELTER_COLOR, 0.035)  # Must not change the color of the pillar
            self._unlit_program["model"] = build_basis_matrix(
                pillar.base, right, back, up, Vec3(radius, radius, height)
            )
            self._beam_cyl_vlist.draw(gl.GL_TRIANGLES)
            gl.glLineWidth(1.6)
            self._unlit_program["tint_color"] = (*SHELTER_COLOR, 0.85)
            rings = max(1, round(height / SHELTER_RING_STEP))
            for idx in range(rings + 1):
                center = pillar.base + up * (0.05 + (height - 0.1) * idx / rings)
                self._unlit_program["model"] = build_basis_matrix(center, right, back, up, Vec3(radius, radius, 1.0))
                self._unit_circle_vlist.draw(gl.GL_LINES)
            self._unlit_program["model"] = Mat4()
            for idx in range(SHELTER_LINES):
                angle = math.tau * idx / SHELTER_LINES
                foot = pillar.base + Vec3(math.cos(angle) * radius, 0.0, math.sin(angle) * radius)
                self._draw_line(foot, foot + up * height, (*SHELTER_COLOR, 0.45))
        gl.glLineWidth(1.2)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_room_sweep(self) -> None:
        """Draw the stronghold boss charging up, then its beams filling the room except behind the pillars."""
        sweep = self.world.room_sweep
        boss = self.world.active_boss
        if sweep is None or boss is None:
            return
        p = self.world.player
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(gl.GL_FALSE)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            glow = boss.radius * (0.4 + 1.1 * sweep.charge_progress)
            self._unlit_program["model"] = Mat4.from_translation(boss.position) @ Mat4.from_scale(
                Vec3(glow, glow, glow)
            )
            self._unlit_program["tint_color"] = (1.7, 0.8, 0.35, 0.20 + 0.35 * sweep.charge_progress)
            self._flame_orb_vlist.draw(gl.GL_TRIANGLES)
            gl.glLineWidth(2.2)
            closing = boss.radius * (4.0 - 3.0 * ((sweep.age * 1.6) % 1.0))
            self._unlit_program["model"] = build_basis_matrix(
                boss.position, p.right, p.up, p.forward, Vec3(closing, closing, 1.0)
            )
            self._unlit_program["tint_color"] = (1.0, 0.52, 0.24, 0.8)
            self._unit_circle_vlist.draw(gl.GL_LINES)
            self._unlit_program["model"] = Mat4()
            for start, end in sweep.beams:
                gl.glLineWidth(6.0)
                self._draw_line(start, end, (1.0, 0.26, 0.14, 0.45))
                gl.glLineWidth(2.0)
                self._draw_line(start, end, (1.0, 0.90, 0.72, 0.9))
        gl.glLineWidth(1.2)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_entry_plasma(self) -> None:
        """Wrap the squadron in glowing air and streaks during the atmospheric entry."""
        heat = self.world.turbulence
        if heat <= 0.02:  # noqa: PLR2004
            return
        p = self.world.player
        time = self.world.elapsed
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE)
        gl.glDepthMask(gl.GL_FALSE)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            flicker = 0.85 + 0.15 * math.sin(time * 41.0)
            for position in (p.world_pos, *(wm.position for wm in self.world.wingmen)):
                for size, alpha in ((1.9, 0.20), (1.3, 0.26)):
                    self._unlit_program["model"] = build_basis_matrix(
                        position + p.forward * 1.2, p.right, p.up, p.forward, Vec3(size, size * 0.8, size * 1.5)
                    )
                    self._unlit_program["tint_color"] = (2.6, 0.75, 0.16, alpha * heat * flicker)
                    self._flame_orb_vlist.draw(gl.GL_TRIANGLES)
            self._unlit_program["model"] = Mat4()
            gl.glLineWidth(2.0)
            for idx in range(PLASMA_STREAKS):
                angle = idx * 2.399963
                spread = 3.0 + (idx * 7 % 17) * 0.9
                along = 46.0 - ((idx * 0.381 + time * (1.5 + (idx % 5) * 0.16)) % 1.0) * 66.0
                center = p.world_pos + p.right * (math.cos(angle) * spread) + p.up * (math.sin(angle) * spread)
                head = center + p.forward * along
                self._draw_line(
                    head,
                    head + p.forward * ((5.0 + idx % 4) * (1.0 + 3.0 * p.speed / ENTRY_SPEED)),
                    (1.0, 0.55, 0.22, 0.42 * heat),
                )
        gl.glLineWidth(1.2)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_tower_strikes(self) -> None:
        """Render moon & stronghold boss lasers projected onto the player's perpendicular plane.

        Beams draw a warning/pierce circle on the plane perpendicular to travel containing the
        player, render crisp on the far side (toward the emitter), and turn translucent on the
        near side (toward the camera). On the moon stage beams also clip against walls and ground.
        """
        p_cur = self.world.player
        clip_moon_terrain = self.world.stage == "moon"
        near_beam_alpha = 0.26
        outer_beam_radius = 0.62
        core_beam_radius = 0.22
        pierce_ring_radius = 0.68

        def build_beam_basis(origin: Vec3, beam_end: Vec3) -> tuple[Vec3, Vec3, Vec3, float] | None:
            beam_delta = beam_end - origin
            beam_len = beam_delta.length()
            if beam_len <= 1e-4:  # noqa: PLR2004
                return None
            b_dir = beam_delta * (1.0 / beam_len)
            ref_up = Vec3(0.0, 1.0, 0.0) if abs(b_dir.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
            b_right = b_dir.cross(ref_up).normalize()
            b_up = b_right.cross(b_dir).normalize()
            return (b_right, b_up, b_dir, beam_len)

        def draw_beam_pass(
            *,
            origin: Vec3,
            beam_end: Vec3,
            is_firing: bool,
            charge_progress: float,
            beam_basis: tuple[Vec3, Vec3, Vec3, float] | None,
            clip_mode: float,
            near_alpha: float,
            outer_color: tuple[float, float, float, float] = (1.0, 0.16, 0.14, 0.78),
            core_color: tuple[float, float, float, float] = (1.0, 0.96, 0.90, 0.95),
            outer_r: float = outer_beam_radius,
            core_r: float = core_beam_radius,
        ) -> None:
            self._configure_fog_uniforms(
                self._unlit_program,
                fog_on=False,
                clip_mode=clip_mode,
                near_alpha=near_alpha,
            )
            self._laser_line_vlist.set_attribute_data(
                "position",
                (origin.x, origin.y, origin.z, beam_end.x, beam_end.y, beam_end.z),
            )
            if not is_firing:
                self._unlit_program["model"] = Mat4()
                self._unlit_program["tint_color"] = (1.0, 0.24, 0.20, 0.34 + 0.44 * charge_progress)
                gl.glLineWidth(1.6)
                self._laser_line_vlist.draw(gl.GL_LINES)
                return

            if beam_basis is not None:
                b_right, b_up, b_dir, b_len = beam_basis
                gl.glEnable(gl.GL_CULL_FACE)
                self._unlit_program["model"] = build_basis_matrix(
                    origin, b_right, b_up, b_dir, Vec3(outer_r, outer_r, b_len)
                )
                self._unlit_program["tint_color"] = outer_color
                self._beam_cyl_vlist.draw(gl.GL_TRIANGLES)

                self._unlit_program["model"] = build_basis_matrix(
                    origin, b_right, b_up, b_dir, Vec3(core_r, core_r, b_len)
                )
                self._unlit_program["tint_color"] = core_color
                self._beam_cyl_vlist.draw(gl.GL_TRIANGLES)
                gl.glDisable(gl.GL_CULL_FACE)

            self._unlit_program["model"] = Mat4()
            gl.glLineWidth(2.6)
            self._unlit_program["tint_color"] = core_color
            self._laser_line_vlist.draw(gl.GL_LINES)

        def draw_terrain_impact(
            hit_pos: Vec3,
            hit_normal: Vec3,
            *,
            color: tuple[float, float, float, float],
            radius: float,
        ) -> None:
            """Draw a glowing surface-aligned ring where a tower laser terminates on a lunar wall or floor."""
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            n = hit_normal.normalize() if hit_normal.length() > 1e-4 else Vec3(0.0, 1.0, 0.0)  # noqa: PLR2004
            ref = Vec3(0.0, 1.0, 0.0) if abs(n.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
            t_right = n.cross(ref).normalize()
            t_up = t_right.cross(n).normalize()
            surf_pos = hit_pos + n * 0.16
            self._unlit_program["model"] = build_basis_matrix(surf_pos, t_right, t_up, n, Vec3(radius, radius, 1.0))
            self._unlit_program["tint_color"] = color
            gl.glLineWidth(2.6)
            self._unit_circle_vlist.draw(gl.GL_LINES)

        gl.glDepthMask(gl.GL_FALSE)

        # Beam 1: Continuously firing sweeping laser blade slicing across player & wingmen
        blade = self.world.moon_blade_laser
        if blade is not None:
            blade_geom = compute_moon_beam_geometry(
                blade.origin,
                blade.target_pos,
                p_cur.world_pos,
                p_cur.forward,
                self.world.crater_ridges,
                allow_away_from_plane=blade.is_rotary,
            )
            b_hit = blade_geom.plane_hit if blade_geom is not None else blade.target_pos
            b_end = blade_geom.beam_end if blade_geom is not None else blade.target_pos
            b_reaches = blade_geom.reaches_player_plane if blade_geom is not None else True
            b_terrain = blade_geom.terrain_hit if blade_geom is not None else None
            b_basis = build_beam_basis(blade.origin, b_end)
            slash_boost = 1.15 if blade.is_slashing else 0.92
            blade_outer = (1.0, 0.16, 0.14, 0.82 if blade.is_slashing else 0.70)
            blade_core = (1.0, 0.96, 0.90, 0.96)

            # Far half (tower -> player plane, clipped at lunar wall/floor if blocked earlier)
            draw_beam_pass(
                origin=blade.origin,
                beam_end=b_end,
                is_firing=True,
                charge_progress=1.0,
                beam_basis=b_basis,
                clip_mode=1.0,
                near_alpha=1.0,
                outer_color=blade_outer,
                core_color=blade_core,
                outer_r=0.52 * slash_boost,
                core_r=0.20 * slash_boost,
            )

            if b_reaches and b_hit is not None:
                # Slash trail arc and red blade circle on the plane perpendicular to travel containing the player
                self._configure_fog_uniforms(self._unlit_program, fog_on=False)
                trail_len = len(blade.trail_uv)
                if trail_len >= 2:  # noqa: PLR2004
                    frame = self.world.rail.sample(p_cur.s)
                    self._unlit_program["model"] = Mat4()
                    gl.glLineWidth(2.2)
                    for idx in range(trail_len - 1):
                        u0, v0 = blade.trail_uv[idx]
                        u1, v1 = blade.trail_uv[idx + 1]
                        p0 = frame.to_world(u0, v0)
                        p1 = frame.to_world(u1, v1)
                        frac = (idx + 1) / (trail_len - 1)
                        self._laser_line_vlist.set_attribute_data("position", (p0.x, p0.y, p0.z, p1.x, p1.y, p1.z))
                        self._unlit_program["tint_color"] = (1.0, 0.24, 0.18, 0.62 * frac * frac)
                        self._laser_line_vlist.draw(gl.GL_LINES)

                self._unlit_program["model"] = build_basis_matrix(
                    b_hit,
                    p_cur.right,
                    p_cur.up,
                    p_cur.forward,
                    Vec3(blade.radius, blade.radius, 1.0),
                )
                self._unlit_program["tint_color"] = (1.0, 0.30, 0.20, 1.0 if blade.is_slashing else 0.90)
                gl.glLineWidth(3.0 if blade.is_slashing else 2.5)
                self._unit_circle_vlist.draw(gl.GL_LINES)

                self._unlit_program["model"] = build_basis_matrix(
                    b_hit,
                    p_cur.right,
                    p_cur.up,
                    p_cur.forward,
                    Vec3(0.56, 0.56, 1.0),
                )
                self._unlit_program["tint_color"] = (1.0, 0.92, 0.75, 0.95)
                gl.glLineWidth(2.2)
                self._unit_circle_vlist.draw(gl.GL_LINES)

                # Near half (player plane -> terrain impact or camera side: translucent)
                draw_beam_pass(
                    origin=blade.origin,
                    beam_end=b_end,
                    is_firing=True,
                    charge_progress=1.0,
                    beam_basis=b_basis,
                    clip_mode=-1.0,
                    near_alpha=near_beam_alpha,
                    outer_color=blade_outer,
                    core_color=blade_core,
                    outer_r=0.52 * slash_boost,
                    core_r=0.20 * slash_boost,
                )

            if b_terrain is not None:
                draw_terrain_impact(
                    b_terrain.point,
                    b_terrain.normal,
                    color=(1.0, 0.32, 0.20, 0.50 if b_reaches else 0.95),
                    radius=1.55,
                )

        # Beam 2: Intermittent telegraphed laser strike (moon tower, stronghold final boss and shaft wall)
        for strike in self.world.tower_strikes:
            if strike.age < 0.0:
                continue
            beam_geom = compute_moon_beam_geometry(
                strike.origin,
                strike.target_pos,
                p_cur.world_pos,
                p_cur.forward,
                self.world.crater_ridges if clip_moon_terrain else None,
                clip_terrain=clip_moon_terrain,
            )
            plane_hit = beam_geom.plane_hit if beam_geom is not None else strike.target_pos
            beam_end = beam_geom.beam_end if beam_geom is not None else strike.target_pos
            reaches_plane = beam_geom.reaches_player_plane if beam_geom is not None else True
            terrain_hit = beam_geom.terrain_hit if beam_geom is not None else None
            beam_basis = build_beam_basis(strike.origin, beam_end)

            # 1. Far half of sightline / laser beam (from tower up to player plane or blocking terrain)
            draw_beam_pass(
                origin=strike.origin,
                beam_end=beam_end,
                is_firing=strike.is_firing,
                charge_progress=strike.charge_progress,
                beam_basis=beam_basis,
                outer_r=outer_beam_radius * strike.beam_scale,
                core_r=core_beam_radius * strike.beam_scale,
                clip_mode=1.0,
                near_alpha=1.0,
            )

            if reaches_plane and plane_hit is not None:
                # 2. Red danger circle projected onto the plane perpendicular to travel containing the player
                self._configure_fog_uniforms(self._unlit_program, fog_on=False)
                pulse = 0.72 + 0.28 * math.sin(self.world.elapsed * 20.0)
                self._unlit_program["model"] = build_basis_matrix(
                    plane_hit,
                    p_cur.right,
                    p_cur.up,
                    p_cur.forward,
                    Vec3(strike.radius, strike.radius, 1.0),
                )
                if strike.is_firing:
                    self._unlit_program["tint_color"] = (1.0, 0.30, 0.20, 1.0)
                    gl.glLineWidth(3.0)
                else:
                    self._unlit_program["tint_color"] = (1.0, 0.24, 0.18, 0.95 * pulse)
                    gl.glLineWidth(2.6)
                self._unit_circle_vlist.draw(gl.GL_LINES)

                if not strike.is_firing:
                    inner_r = max(0.25, strike.radius * (1.0 - strike.charge_progress * 0.86))
                    self._unlit_program["model"] = build_basis_matrix(
                        plane_hit, p_cur.right, p_cur.up, p_cur.forward, Vec3(inner_r, inner_r, 1.0)
                    )
                    self._unlit_program["tint_color"] = (1.0, 0.78, 0.24, 0.92)
                    gl.glLineWidth(2.0)
                    self._unit_circle_vlist.draw(gl.GL_LINES)
                else:
                    self._unlit_program["model"] = build_basis_matrix(
                        plane_hit,
                        p_cur.right,
                        p_cur.up,
                        p_cur.forward,
                        Vec3(pierce_ring_radius * strike.beam_scale, pierce_ring_radius * strike.beam_scale, 1.0),
                    )
                    self._unlit_program["tint_color"] = (1.0, 0.92, 0.75, 0.95)
                    gl.glLineWidth(2.2)
                    self._unit_circle_vlist.draw(gl.GL_LINES)

                # 3. Near half of sightline / laser beam (player plane -> terrain impact or camera side: translucent)
                draw_beam_pass(
                    origin=strike.origin,
                    beam_end=beam_end,
                    is_firing=strike.is_firing,
                    charge_progress=strike.charge_progress,
                    beam_basis=beam_basis,
                    outer_r=outer_beam_radius * strike.beam_scale,
                    core_r=core_beam_radius * strike.beam_scale,
                    clip_mode=-1.0,
                    near_alpha=near_beam_alpha,
                )

            if terrain_hit is not None and strike.is_firing:
                draw_terrain_impact(
                    terrain_hit.point,
                    terrain_hit.normal,
                    color=(1.0, 0.32, 0.20, 0.50 if reaches_plane else 0.95),
                    radius=1.8,
                )

        # Beam 3: Warship anti-ship salvo racing past the squadron (translucent on the camera side)
        for gun_beam in self.world.fleet_gun_beams:
            for clip_mode in (1.0, -1.0):
                draw_beam_pass(
                    origin=gun_beam.tail,
                    beam_end=gun_beam.head,
                    is_firing=True,
                    charge_progress=1.0,
                    beam_basis=build_beam_basis(gun_beam.tail, gun_beam.head),
                    clip_mode=clip_mode,
                    near_alpha=near_beam_alpha,
                    outer_r=FLEET_GUN_BEAM_RADIUS,
                    core_r=FLEET_GUN_BEAM_RADIUS * 0.42,
                )

        gl.glDepthMask(gl.GL_TRUE)
        self._configure_fog_uniforms(self._unlit_program, fog_on=False)

    def _update_reticle(self, projection: Mat4, view: Mat4) -> None:
        p = self.world.player
        far_pt = _project_to_screen(self.world.aim_point, projection, view, self.width, self.height)
        near_world = p.world_pos + p.aim_dir * (AIM_AHEAD_DIST * 0.45)
        near_pt = _project_to_screen(near_world, projection, view, self.width, self.height)

        sight_locked = self.world.laser_sight_locked
        far_color = (160, 232, 255, 255) if sight_locked else (75, 165, 255, 215)
        near_color = (160, 232, 255, 200) if sight_locked else (110, 185, 255, 130)

        if far_pt is None:
            for line in self._far_reticle_lines:
                line.visible = False
            self._far_reticle_circle.visible = False
        else:
            cx, cy = far_pt
            gap = 7.0
            arm = 16.0
            coords = (
                (cx - arm, cy, cx - gap, cy),
                (cx + gap, cy, cx + arm, cy),
                (cx, cy - arm, cx, cy - gap),
                (cx, cy + gap, cx, cy + arm),
            )
            for line, (x1, y1, x2, y2) in zip(self._far_reticle_lines, coords, strict=True):
                line.visible = True
                line.color = far_color
                line.x, line.y, line.x2, line.y2 = x1, y1, x2, y2
            self._far_reticle_circle.visible = sight_locked
            if sight_locked:
                self._far_reticle_circle.color = far_color
                self._far_reticle_circle.x = cx
                self._far_reticle_circle.y = cy

        if near_pt is None:
            for line in self._near_reticle_lines:
                line.visible = False
        else:
            nx, ny = near_pt
            r = 8.0
            diamond = (
                (nx, ny + r, nx + r, ny),
                (nx + r, ny, nx, ny - r),
                (nx, ny - r, nx - r, ny),
                (nx - r, ny, nx, ny + r),
            )
            for line, (x1, y1, x2, y2) in zip(self._near_reticle_lines, diamond, strict=True):
                line.visible = True
                line.color = near_color
                line.x, line.y, line.x2, line.y2 = x1, y1, x2, y2

    def on_draw(self) -> None:
        base_bg = self._current_fog_color()
        if self.world.hit_flash_timer > 0.0:
            flash = self.world.hit_flash_timer * 1.4
            gl.glClearColor(min(1.0, base_bg[0] + flash), base_bg[1], base_bg[2], 1.0)
        else:
            gl.glClearColor(base_bg[0], base_bg[1], base_bg[2], 1.0)
        self.clear()

        aspect = self.width / max(self.height, 1)
        on_planet = self.world.stage == "planet"
        rush = max(0.0, self.world.player.speed - BASE_SPEED) / (ENTRY_SPEED - BASE_SPEED) if on_planet else 0.0
        projection = Mat4.perspective_projection(
            aspect,
            z_near=0.2,
            z_far=PLANET_VIEW_FAR if on_planet else 2200.0,
            fov=62.0 + ENTRY_FOV_GAIN * min(1.0, rush),
        )
        cam = self.world.camera
        view = Mat4.look_at(cam.position, cam.target, cam.up)
        self.projection = projection
        self.view = view

        if self.world.stage == "planet":
            self._draw_dawn_sky()

        # Pass 1: Infinite unfogged starfield + space parallax dust (skipped underground in Stronghold)
        if self.world.stage != "stronghold":
            gl.glDisable(gl.GL_DEPTH_TEST)
            gl.glPointSize(2.0)
            with self._unlit_program:
                self._configure_fog_uniforms(self._unlit_program, fog_on=False)
                self._unlit_program["model"] = Mat4.from_translation(cam.position)
                # The stars add their light to the sky, and fade as it brightens
                star = 1.0 - 0.45 * self._planet_air if self.world.stage == "planet" else 1.0
                self._unlit_program["tint_color"] = (star, star, star, 1.0)
                gl.glEnable(gl.GL_BLEND)
                gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
                self._stars_vlist.draw(gl.GL_POINTS)
                gl.glDisable(gl.GL_BLEND)
                self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)

                if self._dust_vlist is not None:
                    gl.glPointSize(2.5)
                    self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=0.95)
                    for dust_offset in self._dust_offsets():
                        self._unlit_program["model"] = Mat4.from_translation(dust_offset)
                        self._dust_vlist.draw(gl.GL_POINTS)

        # Pass 2: Flat-shaded + distance-fogged 3D scene
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_CULL_FACE)
        gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glPolygonOffset(1.0, 1.0)

        player_model = self._player_model_matrix()
        wingman_models = [
            self._wingman_model_matrix(wm.position, wm.outward_dir, wm.bank_angle, wm.surround_weight)
            for wm in self.world.wingmen
        ]
        wingman_ghosting = [self.world.wingman_ghosting(wm) for wm in self.world.wingmen]
        solid_wingman_models = [m for m, ghost in zip(wingman_models, wingman_ghosting, strict=True) if ghost <= 0.0]
        ghost_wingmen = [(m, ghost) for m, ghost in zip(wingman_models, wingman_ghosting, strict=True) if ghost > 0.0]
        rocks = [obs for obs in self.world.obstacles if obs.kind == "rock"]
        rock_models = [self._obstacle_model_matrix(obs) for obs in rocks]
        alive_beacons = [b for b in self.world.beacons if b.alive]
        visible_cyls = self.world.visible_station_cylinders() if self._fleet_ship_gpus else []
        # The ships and everything mounted on them fade completely into the haze
        fleet_solid_draws = [
            _SolidDraw(self._fleet_ship_gpus[c.ship_type], self._station_model_matrix(c))
            for c in (*visible_cyls, *self.world.visible_fleet_formation())
            if not c.is_splittable
        ]
        if self._repair_pillars_gpu is not None:
            fleet_solid_draws.extend(
                _SolidDraw(self._repair_pillars_gpu, self._station_model_matrix(c))
                for c in visible_cyls
                if c.is_repair_ship
            )
        split_piece_draws = [
            _SolidDraw(self._station_split_slice_gpus[p.slice_index], self._station_split_piece_model_matrix(p))
            for p in (self.world.visible_station_split_pieces() if self._station_split_slice_gpus else [])
        ]
        visible_cyl_by_id = {c.cylinder_id: c for c in visible_cyls}
        visible_cyl_ids = set(visible_cyl_by_id)
        for hatch in self.world.station_hatches:
            h_cyl = visible_cyl_by_id.get(hatch.cylinder_id)
            if h_cyl is None:
                continue
            hinge_pos, x_axis, outward, forward_dir = compute_station_hatch_frame(h_cyl, hatch)
            bay_mat = build_basis_matrix(hinge_pos, x_axis, outward, forward_dir)
            door_mat = bay_mat @ Mat4.from_rotation(hatch.open_angle, Vec3(0.0, 0.0, 1.0))
            bay_gpu, door_gpu = self._hatch_gpus[min(hatch.rows, 2)]
            fleet_solid_draws += [_SolidDraw(bay_gpu, bay_mat), _SolidDraw(door_gpu, door_mat)]
        alive_turrets = [
            t
            for t in self.world.turrets
            if t.alive
            and not t.is_heavy
            and not t.is_cut_turret
            and (t.cylinder_id == 0 or t.cylinder_id in visible_cyl_ids)
        ]
        # Guns on other ground are drawn with the enemies around them
        turret_draws = [
            _SolidDraw(
                self._turret_gpu,
                build_surface_matrix(
                    t.position - t.normal * STATION_TURRET_HEIGHT,
                    t.normal,
                    scale=1.25 if t.cylinder_id != 0 or t.host_pillar_id != 0 else 1.65,
                ),
            )
            for t in alive_turrets
        ]
        turret_draws.extend(
            _SolidDraw(
                self._turret_gpu,
                build_surface_matrix(
                    gun.position,
                    gun.normal * math.cos(gun.spin) + Vec3(0.0, 1.0, 0.0) * math.sin(gun.spin),
                    scale=1.65,
                ),
            )
            for gun in self.world.falling_guns
        )
        for t in self.world.turrets:
            if not t.alive or t.cylinder_id not in visible_cyl_by_id:
                continue
            if t.is_heavy:
                turret_draws.append(_SolidDraw(self._heavy_turret_gpu, build_surface_matrix(t.pillar_base, t.normal)))
            elif t.is_cut_turret and visible_cyl_by_id[t.cylinder_id].split_triggered:
                turret_draws.append(
                    _SolidDraw(
                        self._small_turret_gpu,
                        build_surface_matrix(t.pillar_base, t.normal),
                        tint=TOUGH_TURRET_TINT if t.max_hp > 1 else (1.0, 1.0, 1.0),
                    )
                )
        # The tower and its parts stay visible from afar, but plants and tanks fade into the haze with the ground
        moon_solid_draws: list[_SolidDraw] = []
        moon_ground_draws = [
            _SolidDraw(
                self._moon_plant_gpus[p.kind],
                Mat4.from_translation(p.position)
                @ Mat4.from_rotation(p.yaw, Vec3(0.0, 1.0, 0.0))
                @ Mat4.from_scale(Vec3(p.scale, p.scale, p.scale)),
            )
            for p in self.world.moon_plants
        ]
        for tank in self.world.moon_tanks:
            if not tank.alive:
                continue
            up_n = tank.normal.normalize() if tank.normal.length() > 1e-4 else Vec3(0.0, 1.0, 0.0)  # noqa: PLR2004
            fwd = tank.facing - up_n * tank.facing.dot(up_n)
            if fwd.length() < 1e-4:  # noqa: PLR2004
                ref = Vec3(0.0, 0.0, 1.0) if abs(up_n.z) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
                fwd = ref - up_n * ref.dot(up_n)
            fwd = fwd.normalize()
            right = up_n.cross(fwd).normalize()
            moon_ground_draws.append(
                _SolidDraw(self._moon_tank_gpu, build_basis_matrix(tank.position, right, up_n, fwd * -1.0))
            )
        solid_draws = [
            _SolidDraw(
                self._beacon_gpu,
                self._beacon_model_matrix(b.position, b.spin),
                tint=LAUNCHED_BEACON_TINT if b.is_launched else (1.0, 1.0, 1.0),
                lamp=2.5 if b.is_launched else 1.0,
            )
            for b in alive_beacons
        ]
        solid_draws += self._energy_tower_draws
        (fleet_solid_draws if self.world.stage == "fleet" else solid_draws).extend(turret_draws)
        boss_asteroid_model: Mat4 | None = None
        boss_is_carrier = False
        boss_is_mining = False
        boss_is_moon_tower = False
        tower_lamp = 0.6  # Dim behind the barrier
        boss_is_parasite = False
        boss_is_siege = False
        if (
            self.world.active_boss is not None
            and (self.world.active_boss.alive or self.world.active_boss.kind == "asteroid_mining")
            and (
                self.world.active_boss.kind != "hull_parasite"
                or (self.world.active_boss.position - cam.position).length() < STATION_VIS_RANGE
            )
        ):
            boss = self.world.active_boss
            boss_is_carrier = boss.kind == "beacon_carrier"
            boss_is_mining = boss.kind == "asteroid_mining"
            boss_is_moon_tower = boss.kind == "moon_tower"
            boss_is_parasite = boss.kind == "hull_parasite"
            boss_is_siege = boss.kind == "siege_mortar"
            p_cur = self.world.player
            if boss_is_mining:
                boss_asteroid_model = build_basis_matrix(
                    boss.asteroid_pos,
                    p_cur.right,
                    p_cur.up,
                    p_cur.forward,
                )
            if boss.alive:
                if boss_is_carrier:
                    b_scale = boss.radius * 0.65
                    carrier_model = build_basis_matrix(
                        boss.position,
                        p_cur.right,
                        p_cur.up,
                        p_cur.forward,
                        Vec3(b_scale, b_scale, b_scale),
                    ) @ Mat4.from_rotation(math.sin(boss.spin * 0.5) * 0.22, Vec3(0.0, 0.0, 1.0))
                    # The lamps pulse once the hull is open to attack
                    exposed = not boss.has_active_barrier
                    lamp = 2.0 + math.sin(self.world.elapsed * 8.0) if exposed else 1.0
                    solid_draws.append(_SolidDraw(self._beacon_carrier_gpu, carrier_model, lamp=lamp))
                elif boss_is_parasite:
                    leech_model = build_basis_matrix(
                        boss.position - boss.surface_normal * FLEET_BOSS_MOUNT_HEIGHT,
                        boss.surface_forward.cross(boss.surface_normal).normalize(),
                        boss.surface_normal,
                        boss.surface_forward,
                        Vec3(FLEET_BOSS_MODEL_SCALE, FLEET_BOSS_MODEL_SCALE, FLEET_BOSS_MODEL_SCALE),
                    )
                    # The lamps pulse while the boss is on the near side of the hull and can be attacked
                    exposed = boss.surface_normal.dot(cam.position - boss.position) > 0.0
                    lamp = 2.0 + math.sin(self.world.elapsed * 8.0) if exposed else 1.0
                    solid_draws.append(_SolidDraw(self._hull_parasite_gpu, leech_model, lamp=lamp))
                elif boss_is_siege:
                    solid_draws += self._siege_fortress_draws(boss)
                elif not boss_is_mining and not boss_is_moon_tower:
                    solid_draws.append(self._stronghold_boss_draw(boss))
                for pod in boss.pods:
                    if not pod.alive:
                        continue
                    wear = 1.0 - max(0.0, pod.hp / max(1, pod.max_hp))
                    worn_tint = (1.0 + 0.35 * wear, 1.0 - 0.30 * wear, 1.0 - 0.40 * wear)
                    if boss_is_moon_tower:
                        if pod.pod_kind == "tower_panel":
                            moon_solid_draws.append(
                                _SolidDraw(
                                    self._moon_tower_panel_gpu, Mat4.from_translation(pod.position), tint=worn_tint
                                )
                            )
                        elif pod.pod_kind == "barrier_gen":
                            p_scale = pod.radius * 0.78
                            p_mat = (
                                Mat4.from_translation(pod.position)
                                @ Mat4.from_rotation(-self.world.elapsed * 1.8, Vec3(0.0, 1.0, 0.0))
                                @ Mat4.from_scale(Vec3(p_scale, p_scale, p_scale))
                            )
                            moon_solid_draws.append(_SolidDraw(self._barrier_gen_gpu, p_mat))
                        elif pod.pod_kind == "tower_pillar" and not boss.is_pod_shielded(pod):
                            # Open weak points pulse. The lowest one is the pillar of the tower itself
                            lamp = 2.0 + math.sin(self.world.elapsed * 7.5 + pod.barrier_group)
                            if pod.barrier_group == 0:
                                tower_lamp = lamp
                            else:
                                pillar_mat = Mat4.from_translation(pod.position)
                                moon_solid_draws.append(_SolidDraw(self._moon_tower_pillar_gpu, pillar_mat, lamp=lamp))
                        elif pod.pod_kind == "laser_cannon":
                            lamp = 1.5 + 0.3 * math.sin(self.world.elapsed * 6.5 + pod.vertex_index * 1.4)
                            if pod.vertex_index == 0:
                                c_pos = pod.position - Vec3(0.0, 0.8, 0.0)
                                c_mat = Mat4.from_translation(c_pos) @ Mat4.from_scale(Vec3(1.08, 1.08, 1.08))
                            else:
                                c_mat = Mat4.from_translation(pod.position)
                            moon_solid_draws.append(
                                _SolidDraw(self._moon_laser_cannon_gpu, c_mat, tint=worn_tint, lamp=lamp)
                            )
                    elif boss_is_mining:
                        if pod.pod_kind in ("mining_robot", "mass_driver"):
                            p_mat = build_basis_matrix(pod.position, p_cur.right, p_cur.up, p_cur.forward)
                            if pod.pod_kind == "mining_robot":
                                solid_draws.append(_SolidDraw(self._mining_robot_gpu, p_mat))
                            else:
                                # The lamps light up while the next shot charges
                                lamp = 1.0 + 3.0 * boss.mass_driver_charge
                                solid_draws.append(_SolidDraw(self._mass_driver_gpu, p_mat, lamp=lamp))
                        else:
                            p_scale = pod.radius * 0.78
                            p_mat = (
                                Mat4.from_translation(pod.position)
                                @ Mat4.from_rotation(-boss.spin * 1.4, Vec3(0.0, 1.0, 0.0))
                                @ Mat4.from_scale(Vec3(p_scale, p_scale, p_scale))
                            )
                            solid_draws.append(_SolidDraw(self._barrier_gen_gpu, p_mat))
                    else:
                        p_scale = pod.radius * 0.78
                        if boss_is_siege:
                            gpu = self._siege_gpus["reserve" if pod.pod_kind == "reserve_mortar" else "mortar"]
                            solid_draws.append(_SolidDraw(gpu, Mat4.from_translation(pod.position), tint=worn_tint))
                            continue
                        if boss_is_carrier:
                            p_mat = (
                                Mat4.from_translation(pod.position)
                                @ Mat4.from_rotation(-boss.spin * 1.4, Vec3(0.0, 1.0, 0.0))
                                @ Mat4.from_scale(Vec3(p_scale, p_scale, p_scale))
                            )
                            solid_draws.append(_SolidDraw(self._barrier_gen_gpu, p_mat))
                        else:
                            p_mat = self._facing_player_matrix(pod.position)
                            solid_draws.append(_SolidDraw(self._boss_pod_gpu, p_mat, tint=worn_tint))
        if self.world.stage == "moon" and not self.world.moon_cleared:
            tower_model = Mat4.from_translation(self.world.moon_tower_base)
            moon_solid_draws.append(_SolidDraw(self._moon_tower_gpu, tower_model, lamp=tower_lamp))
        cover_draws = [self._cover_draw(p) for p in self.world.cover_pillars if p.current_height > 0.0]
        alive_boss_rocks = [r for r in self.world.boss_rocks if r.alive]
        boss_rock_models = [
            self._meteor_model_matrix(
                r.position, r.rot_x, r.rot_y, Vec3(r.radius * 1.08, r.radius * 0.94, r.radius * 1.04)
            )
            for r in alive_boss_rocks
        ]
        active_meteors = [m for m in self.world.meteors if m.active and not m.passed]
        meteor_models = [self._meteor_model_matrix(m.position, m.rot_x, m.rot_y, m.scale) for m in active_meteors]
        alive_enemies = [e for e in self.world.enemies if e.alive and e.active]
        for enemy in alive_enemies:
            gpu = self._solid_enemy_gpus.get(enemy.kind, self._solid_enemy_gpus["fighter"])
            lamp = enemy_lamp_level(enemy, self.world.elapsed)
            solid_draws.append(_SolidDraw(gpu, self._enemy_model_matrix(enemy), lamp=lamp))

        if self._planet_gpu is not None:
            with self._ground_program:
                self._configure_dawn(self._ground_program)
                self._ground_program["camera_pos"] = (cam.position.x, cam.position.y, cam.position.z)
                self._ground_program["light_dir"] = DAWN_LIGHT_DIR
                center = PLANET_SPHERE_CENTER
                self._ground_program["planet_center"] = (center.x, center.y, center.z)
                self._ground_program["fog_near"] = FOG_NEAR
                self._ground_program["fog_far"] = self._planet_fog_far
                low, high = PLANET_ORBIT_ALTITUDES
                self._ground_program["orbit"] = max(0.0, min(1.0, (cam.position.y - low) / (high - low)))
                self._ground_program["fog_max"] = PLANET_FOG_MAX
                self._ground_program["fog_enabled"] = 1.0 if self.fog_enabled else 0.0
                self._planet_gpu.triangles.draw(gl.GL_TRIANGLES)

        with self._lit_program:
            self._lit_program["light_dir"] = self._light_dir

            if self._grass_gpu is not None:
                self._configure_fog_uniforms(
                    self._lit_program, fog_on=self.fog_enabled, fog_max=PLANET_FOG_MAX, fog_far=self._planet_fog_far
                )
                self._lit_program["model"] = Mat4()
                self._lit_program["tint_color"] = (0.46, 0.47, 0.56, 1.0)  # The sun is always down here
                gl.glDisable(gl.GL_CULL_FACE)
                self._grass_gpu.triangles.draw(gl.GL_TRIANGLES)
                gl.glEnable(gl.GL_CULL_FACE)

            if self._moon_floor_gpu is not None:
                self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=0.72, fog_far=440.0)
                self._lit_program["model"] = Mat4()
                self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                self._moon_floor_gpu.triangles.draw(gl.GL_TRIANGLES)

            if boss_asteroid_model is not None:
                self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=0.68, fog_far=440.0)
                self._lit_program["model"] = boss_asteroid_model
                self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                self._boss_asteroid_gpu.triangles.draw(gl.GL_TRIANGLES)

            if alive_boss_rocks:
                self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                for rock, r_model in zip(alive_boss_rocks, boss_rock_models, strict=True):
                    self._lit_program["model"] = r_model
                    self._lit_program["tint_color"] = (1.18, 0.72, 0.36, 1.0) if rock.fast else (0.64, 0.50, 0.38, 1.0)
                    self._rock_gpu.triangles.draw(gl.GL_TRIANGLES)

            self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)

            for obs, model in zip(rocks, rock_models, strict=True):
                self._lit_program["model"] = model
                self._lit_program["tint_color"] = obs.color
                self._rock_gpu.triangles.draw(gl.GL_TRIANGLES)

            # Meteors (far half only: parts ahead of the player's plane stay solid opaque)
            if active_meteors:
                self._configure_fog_uniforms(
                    self._lit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX, clip_mode=1.0
                )
                for meteor, model in zip(active_meteors, meteor_models, strict=True):
                    self._lit_program["model"] = model
                    self._lit_program["tint_color"] = meteor.color
                    self._rock_gpu.triangles.draw(gl.GL_TRIANGLES)
                self._configure_fog_uniforms(
                    self._lit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX, clip_mode=0.0
                )

            self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)

        self._draw_solids(self._room_draws, fog_max=0.78, fog_far=ROOM_FOG_FAR)
        if self.world.stage == "stronghold":
            self._draw_roof_cover()
            self._draw_shaft_glow()
        self._draw_solids(solid_draws)
        self._draw_solids(fleet_solid_draws, fog_max=1.0, fog_far=STATION_VIS_RANGE)
        self._draw_solids(split_piece_draws, fog_max=1.0, fog_far=STATION_VIS_RANGE, clip_mode=1.0)
        self._draw_solids(cover_draws, fog_max=0.78, fog_far=200.0, clip_mode=1.0)
        self._draw_solids(moon_ground_draws, fog_max=0.72, fog_far=440.0)
        self._draw_solids(moon_solid_draws, fog_max=0.56, fog_far=1800.0)
        gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)
        # The ships have no edge lines, so that they need no offset
        self._draw_squadron(player_model, solid_wingman_models)
        self._draw_wrecks()

        # Pass 3: Distance-fogged edge highlights
        if self.edges_enabled:
            gl.glLineWidth(1.2)
            with self._unlit_program:
                self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)

                if self._planet_gpu is not None and self._planet_gpu.edges is not None:
                    # Fade the lines out, as they would crowd in front of the bright sky at the horizon
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=1.0, fog_far=PLANET_GUIDE_FAR
                    )
                    self._unlit_program["fog_fade"] = 1.0
                    self._unlit_program["model"] = Mat4()
                    gl.glEnable(gl.GL_BLEND)
                    gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
                    self._planet_gpu.edges.draw(gl.GL_LINES)
                    gl.glDisable(gl.GL_BLEND)
                    self._unlit_program["fog_fade"] = 0.0

                if self._moon_floor_gpu is not None:
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=0.72, fog_far=440.0
                    )
                    if self._moon_floor_gpu.edges is not None:
                        self._unlit_program["model"] = Mat4()
                        self._moon_floor_gpu.edges.draw(gl.GL_LINES)
                    self._draw_solid_guides(moon_ground_draws)
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=0.54, fog_far=1800.0
                    )
                    self._draw_solid_guides(moon_solid_draws)

                if cover_draws:
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=0.78, fog_far=200.0, clip_mode=1.0
                    )
                    self._draw_solid_guides(cover_draws)

                if self._room_draws:
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=0.78, fog_far=ROOM_FOG_FAR
                    )
                    self._draw_solid_guides(self._room_draws)

                if boss_asteroid_model is not None and self._boss_asteroid_gpu.edges is not None:
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=0.68, fog_far=440.0
                    )
                    self._unlit_program["model"] = boss_asteroid_model
                    self._boss_asteroid_gpu.edges.draw(gl.GL_LINES)

                if alive_boss_rocks and self._rock_gpu.edges is not None:
                    self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                    for r_model in boss_rock_models:
                        self._unlit_program["model"] = r_model
                        self._rock_gpu.edges.draw(gl.GL_LINES)

                if fleet_solid_draws:
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=1.0, fog_far=STATION_VIS_RANGE
                    )
                    self._draw_solid_guides(fleet_solid_draws)
                if split_piece_draws:
                    self._configure_fog_uniforms(
                        self._unlit_program,
                        fog_on=self.fog_enabled,
                        fog_max=1.0,
                        fog_far=STATION_VIS_RANGE,
                        clip_mode=1.0,
                    )
                    self._draw_solid_guides(split_piece_draws)

                self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)

                if self._rock_gpu.edges is not None:
                    for model in rock_models:
                        self._unlit_program["model"] = model
                        self._rock_gpu.edges.draw(gl.GL_LINES)

                if self._rock_gpu.edges is not None and active_meteors:
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX, clip_mode=1.0
                    )
                    for model in meteor_models:
                        self._unlit_program["model"] = model
                        self._rock_gpu.edges.draw(gl.GL_LINES)
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX, clip_mode=0.0
                    )

                self._draw_solid_guides(solid_draws)

        # Pass 4: Formation ring guide, destruction bursts, and hover shadows
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDisable(gl.GL_CULL_FACE)

        with self._unlit_program:
            # Tilted 3D lock-on circle floating slightly ahead of the player craft
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._unlit_program["model"] = self._lockon_circle_model_matrix()
            has_lock = len(self.world.locked_targets) > 0
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0) if has_lock else (1.0, 1.0, 1.0, 0.72)
            gl.glLineWidth(2.0 * self.scale)
            self._lockon_circle_vlist.draw(gl.GL_LINES)
            gl.glLineWidth(1.2)

            if self.world.stage in ("space", "asteroid", "fleet"):
                self._configure_fog_uniforms(self._unlit_program, fog_on=False)
                self._unlit_program["model"] = self._ring_guide_model_matrix()
                self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                self._ring_guide_vlist.draw(gl.GL_LINES)

                # Piloting guide lines on the circle plane tinted to match each asteroid's rocky brown hue
                if active_meteors:
                    ring_center = self.world.ring_center_world
                    p_cur = self.world.player
                    marker_r = 0.90
                    gl.glLineWidth(1.5)
                    for meteor in active_meteors:
                        if meteor.s < p_cur.s - meteor.radius - 4.0:
                            continue
                        seg = compute_ring_projection_segment(
                            meteor.position,
                            ring_center,
                            p_cur.right,
                            p_cur.up,
                            self.world.ring_radius,
                        )
                        if seg is None:
                            continue
                        rim_pt, proj_pt = seg
                        mc = meteor.color
                        line_col = (min(1.0, mc[0] * 1.55), min(1.0, mc[1] * 1.55), min(1.0, mc[2] * 1.55), 1.0)
                        ring_col = (min(1.0, mc[0] * 1.75), min(1.0, mc[1] * 1.75), min(1.0, mc[2] * 1.75), 0.95)
                        delta = proj_pt - rim_pt
                        seg_len = delta.length()
                        if seg_len > marker_r:
                            line_end = proj_pt - delta * (marker_r / seg_len)
                            self._unlit_program["model"] = Mat4()
                            self._unlit_program["tint_color"] = line_col
                            self._draw_dashed_segment(rim_pt, line_end, a_start=0.50, a_end=0.88)

                        # Asteroid-tinted single-circle marker at the meteor-side projected endpoint
                        self._unlit_program["tint_color"] = ring_col
                        self._unlit_program["model"] = build_basis_matrix(
                            proj_pt, p_cur.right, p_cur.up, p_cur.forward, scale=Vec3(marker_r, marker_r, 1.0)
                        )
                        self._unit_circle_vlist.draw(gl.GL_LINES)
                    self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    gl.glLineWidth(1.2)

            # Expanding burst rings where shots hit
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            p = self.world.player
            for burst in self.world.bursts:
                if burst.is_blast:
                    continue
                progress = burst.age / burst.duration
                radius = 1.2 + progress * 5.2
                alpha = max(0.0, 1.0 - progress)
                self._unlit_program["model"] = build_basis_matrix(
                    burst.position, p.right, p.up, p.forward, scale=Vec3(radius, radius, 1.0)
                )
                self._unlit_program["tint_color"] = (burst.color[0], burst.color[1], burst.color[2], alpha * 0.65)
                self._unit_circle_vlist.draw(gl.GL_LINES)

            # Boss energy barriers: Stage 1 Octahedral Barrier & Stage 2 Pyramid Barrier
            if (
                self.world.active_boss is not None
                and self.world.active_boss.alive
                and self.world.active_boss.has_active_barrier
            ):
                boss = self.world.active_boss
                flicker = 0.78 + 0.22 * math.sin(self.world.elapsed * 18.0)
                gl.glDepthMask(gl.GL_FALSE)
                self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                self._unlit_program["model"] = Mat4()

                if boss.kind == "moon_tower":
                    # Square-pyramid energy barrier enclosing the unfinished lower opening & exposed pillar
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=0.54, fog_far=1800.0
                    )
                    gens_by_idx = {
                        g.vertex_index: g for g in boss.pods if g.pod_kind == "barrier_gen" and g.barrier_group == 0
                    }
                    if len(gens_by_idx) == 5:  # noqa: PLR2004
                        p_verts = [gens_by_idx[i].position for i in range(5)]
                        gl.glDisable(gl.GL_CULL_FACE)
                        for i0, i1, i2 in PYRAMID_BARRIER_FACES:
                            alive_corners = sum(1 for i in (i0, i1, i2) if gens_by_idx[i].alive)
                            if alive_corners == 0:
                                continue
                            v0, v1, v2 = p_verts[i0], p_verts[i1], p_verts[i2]
                            self._barrier_face_vlist.set_attribute_data(
                                "position",
                                (v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z),
                            )
                            if alive_corners == 3:  # noqa: PLR2004
                                self._unlit_program["tint_color"] = (0.30, 0.90, 1.0, 0.34)
                            elif alive_corners == 2:  # noqa: PLR2004
                                self._unlit_program["tint_color"] = (0.48, 0.90, 1.0, 0.24 * flicker)
                            else:
                                self._unlit_program["tint_color"] = (0.72, 0.94, 1.0, 0.12 * flicker)
                            self._barrier_face_vlist.draw(gl.GL_TRIANGLES)
                        for a_idx, b_idx in PYRAMID_BARRIER_EDGES:
                            a_alive = gens_by_idx[a_idx].alive
                            b_alive = gens_by_idx[b_idx].alive
                            if not a_alive and not b_alive:
                                continue
                            va, vb = p_verts[a_idx], p_verts[b_idx]
                            self._laser_line_vlist.set_attribute_data("position", (va.x, va.y, va.z, vb.x, vb.y, vb.z))
                            if a_alive and b_alive:
                                gl.glLineWidth(2.8)
                                self._unlit_program["tint_color"] = (0.58, 0.98, 1.0, 0.98)
                            else:
                                gl.glLineWidth(1.5)
                                self._unlit_program["tint_color"] = (0.58, 0.96, 1.0, 0.40 * flicker)
                            self._laser_line_vlist.draw(gl.GL_LINES)
                        gl.glEnable(gl.GL_CULL_FACE)
                elif boss.kind == "asteroid_mining":
                    # 2 independent 5-vertex square-pyramid barriers shielding the Mining Robot & Mass Driver
                    for unit in boss.pods:
                        if unit.pod_kind not in ("mining_robot", "mass_driver") or not unit.alive:
                            continue
                        grp_gens = {
                            g.vertex_index: g
                            for g in boss.pods
                            if g.pod_kind == "barrier_gen" and g.barrier_group == unit.barrier_group
                        }
                        if not any(g.alive for g in grp_gens.values()):
                            continue
                        p_verts = [
                            unit.position
                            + p.right * (v.x * unit.barrier_xy)
                            + p.up * (v.y * unit.barrier_xy)
                            - p.forward * (v.z * unit.barrier_z)
                            for v in PYRAMID_BARRIER_VERTICES
                        ]
                        for i0, i1, i2 in PYRAMID_BARRIER_FACES:
                            alive_corners = sum(1 for i in (i0, i1, i2) if i in grp_gens and grp_gens[i].alive)
                            if alive_corners == 0:
                                continue
                            v0, v1, v2 = p_verts[i0], p_verts[i1], p_verts[i2]
                            self._barrier_face_vlist.set_attribute_data(
                                "position",
                                (v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z),
                            )
                            if alive_corners == 3:  # noqa: PLR2004
                                self._unlit_program["tint_color"] = (0.30, 0.90, 1.0, 0.34)
                            elif alive_corners == 2:  # noqa: PLR2004
                                self._unlit_program["tint_color"] = (0.48, 0.88, 1.0, 0.19 * flicker)
                            else:
                                self._unlit_program["tint_color"] = (0.72, 0.94, 1.0, 0.09 * flicker)
                            self._barrier_face_vlist.draw(gl.GL_TRIANGLES)
                        for a_idx, b_idx in PYRAMID_BARRIER_EDGES:
                            a_alive = a_idx in grp_gens and grp_gens[a_idx].alive
                            b_alive = b_idx in grp_gens and grp_gens[b_idx].alive
                            if not a_alive and not b_alive:
                                continue
                            va, vb = p_verts[a_idx], p_verts[b_idx]
                            self._laser_line_vlist.set_attribute_data("position", (va.x, va.y, va.z, vb.x, vb.y, vb.z))
                            if a_alive and b_alive:
                                gl.glLineWidth(2.4)
                                self._unlit_program["tint_color"] = (0.58, 0.98, 1.0, 0.95)
                            else:
                                gl.glLineWidth(1.2)
                                self._unlit_program["tint_color"] = (0.58, 0.96, 1.0, 0.24 * flicker)
                            self._laser_line_vlist.draw(gl.GL_LINES)
                else:
                    bx, by, bz = compute_barrier_basis(p.right, p.up, p.forward, boss.spin)
                    verts = [
                        boss.position + (bx * v.x + by * v.y + bz * v.z) * boss.barrier_radius
                        for v in OCTAHEDRON_VERTICES
                    ]
                    for i0, i1, i2 in OCTAHEDRON_FACES:
                        alive_corners = sum(1 for i in (i0, i1, i2) if i < len(boss.pods) and boss.pods[i].alive)
                        if alive_corners == 0:
                            continue
                        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
                        self._barrier_face_vlist.set_attribute_data(
                            "position",
                            (v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z),
                        )
                        if alive_corners == 3:  # noqa: PLR2004
                            self._unlit_program["tint_color"] = (0.30, 0.90, 1.0, 0.34)
                        elif alive_corners == 2:  # noqa: PLR2004
                            self._unlit_program["tint_color"] = (0.48, 0.88, 1.0, 0.19 * flicker)
                        else:
                            self._unlit_program["tint_color"] = (0.72, 0.94, 1.0, 0.09 * flicker)
                        self._barrier_face_vlist.draw(gl.GL_TRIANGLES)

                    for a_idx, b_idx in OCTAHEDRON_EDGES:
                        a_alive = a_idx < len(boss.pods) and boss.pods[a_idx].alive
                        b_alive = b_idx < len(boss.pods) and boss.pods[b_idx].alive
                        if not a_alive and not b_alive:
                            continue
                        va, vb = verts[a_idx], verts[b_idx]
                        self._laser_line_vlist.set_attribute_data("position", (va.x, va.y, va.z, vb.x, vb.y, vb.z))
                        if a_alive and b_alive:
                            gl.glLineWidth(2.4)
                            self._unlit_program["tint_color"] = (0.58, 0.98, 1.0, 0.95)
                        else:
                            gl.glLineWidth(1.2)
                            self._unlit_program["tint_color"] = (0.58, 0.96, 1.0, 0.24 * flicker)
                        self._laser_line_vlist.draw(gl.GL_LINES)
                gl.glLineWidth(1.2)
                gl.glDepthMask(gl.GL_TRUE)

            # Moon & Stronghold Final Boss: plane-projected laser circles and translucent near beams
            if self.world.tower_strikes or self.world.moon_blade_laser is not None or self.world.fleet_gun_beams:
                self._configure_fog_uniforms(self._unlit_program, fog_on=False)
                p_cur = self.world.player
                if self.world.stage == "moon":
                    # Charge/fire flash halos on every actively firing laser cannon (top emitter & NSEW ground cannons)
                    halo_origins: list[tuple[Vec3, float]] = []
                    if self.world.moon_blade_laser is not None:
                        halo_r = 2.6 + 0.5 * math.sin(self.world.elapsed * 12.0)
                        halo_origins.append((self.world.moon_blade_laser.origin, halo_r))
                    for strike in self.world.tower_strikes:
                        if strike.age < 0.0:
                            continue
                        s_r = (
                            2.8 + 0.5 * math.sin(self.world.elapsed * 16.0)
                            if strike.is_firing
                            else 1.2 + 1.4 * strike.charge_progress
                        )
                        halo_origins.append((strike.origin, s_r))
                    gl.glLineWidth(2.0)
                    for h_origin, h_r in halo_origins:
                        self._unlit_program["model"] = build_basis_matrix(
                            h_origin, p_cur.right, p_cur.up, p_cur.forward, Vec3(h_r, h_r, 1.0)
                        )
                        self._unlit_program["tint_color"] = (1.0, 0.28, 0.22, 0.78)
                        self._unit_circle_vlist.draw(gl.GL_LINES)

                self._draw_tower_strikes()
                gl.glLineWidth(1.2)

            if self.shadow_enabled and self.world.stage in ("planet", "fleet", "moon", "stronghold"):
                shadow_hit = self.world.player.shadow_hit
                ahead_hit = self.world.player.obstacle_ahead_hit
                self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=0.45)
                p_pos = self.world.player.world_pos
                for hit, ring_tint, dashed_line, draw_ring in (
                    (shadow_hit, (1.0, 1.0, 1.0, 0.72), True, False),
                    (ahead_hit, (1.0, 0.45, 0.18, 0.95), False, True),
                ):
                    if hit is None:
                        continue
                    marker_scale = max(1.1, min(3.2, 1.2 + hit.distance * 0.014))
                    in_split_drum = self.world.stage == "fleet" and bool(split_piece_draws)
                    surface_offset = (
                        STATION_RADIUS * 0.055 + 0.08 if (self.world.stage == "fleet" and not in_split_drum) else 0.12
                    )
                    marker_pos = hit.point + hit.normal * surface_offset
                    marker_model = build_surface_matrix(marker_pos, hit.normal, scale=marker_scale)
                    self._unlit_program["model"] = marker_model
                    self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    self._shadow_disc_vlist.draw(gl.GL_TRIANGLES)

                    if draw_ring:
                        self._unlit_program["tint_color"] = ring_tint
                        self._shadow_ring_vlist.draw(gl.GL_LINES)

                    self._unlit_program["model"] = Mat4()
                    self._unlit_program["tint_color"] = ring_tint
                    if dashed_line:
                        self._draw_dashed_segment(p_pos, marker_pos, a_start=0.65, a_end=0.20)
                    else:
                        pos_buf = [p_pos.x, p_pos.y, p_pos.z, marker_pos.x, marker_pos.y, marker_pos.z]
                        col_buf = [1.0, 1.0, 1.0, 0.65, 1.0, 1.0, 1.0, 0.20]
                        pad_segs = MAX_DEPTH_DASHES - 1
                        pos_buf.extend((0.0,) * (pad_segs * 6))
                        col_buf.extend((1.0, 1.0, 1.0, 0.0) * (pad_segs * 2))
                        self._depth_line_vlist.set_attribute_data("position", pos_buf)
                        self._depth_line_vlist.set_attribute_data("color", col_buf)
                        self._depth_line_vlist.draw(gl.GL_LINES)

        gl.glDisable(gl.GL_BLEND)
        gl.glEnable(gl.GL_CULL_FACE)

        # Pass 4b: Translucent near-half of meteors & 4-way split station slabs (camera side of player plane)
        if active_meteors or split_piece_draws or cover_draws:
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glDepthMask(gl.GL_FALSE)
            gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
            gl.glPolygonOffset(1.0, 1.0)

            with self._lit_program:
                self._lit_program["light_dir"] = self._light_dir
                if active_meteors:
                    self._configure_fog_uniforms(
                        self._lit_program,
                        fog_on=self.fog_enabled,
                        fog_max=OBJECT_FOG_MAX,
                        clip_mode=-1.0,
                        near_alpha=0.26,
                    )
                    for meteor, model in zip(active_meteors, meteor_models, strict=True):
                        self._lit_program["model"] = model
                        self._lit_program["tint_color"] = meteor.color
                        self._rock_gpu.triangles.draw(gl.GL_TRIANGLES)
            self._draw_solids(
                split_piece_draws, fog_max=1.0, fog_far=STATION_VIS_RANGE, clip_mode=-1.0, near_alpha=SPLIT_NEAR_ALPHA
            )
            self._draw_solids(cover_draws, fog_max=0.78, clip_mode=-1.0, near_alpha=0.20)

            gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)

            if self.edges_enabled:
                with self._unlit_program:
                    self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    if self._rock_gpu.edges is not None and active_meteors:
                        self._configure_fog_uniforms(
                            self._unlit_program,
                            fog_on=self.fog_enabled,
                            fog_max=OBJECT_FOG_MAX,
                            clip_mode=-1.0,
                            near_alpha=0.38,
                        )
                        for model in meteor_models:
                            self._unlit_program["model"] = model
                            self._rock_gpu.edges.draw(gl.GL_LINES)
                    if split_piece_draws:
                        self._configure_fog_uniforms(
                            self._unlit_program,
                            fog_on=self.fog_enabled,
                            fog_max=1.0,
                            fog_far=STATION_VIS_RANGE,
                            clip_mode=-1.0,
                            near_alpha=0.38,
                        )
                        self._draw_solid_guides(split_piece_draws)

            gl.glDepthMask(gl.GL_TRUE)
            gl.glDisable(gl.GL_BLEND)

        self._draw_blasts()

        for voxel_burst in self.world.voxel_bursts:
            self._draw_voxel_burst(voxel_burst)

        if self.world.supply_carrier is not None:
            self._draw_supply_marker(self.world.supply_carrier)

        if self.world.repair_wingman is not None:
            self._draw_repair_voxels(self.world.repair_wingman)

        if ghost_wingmen:
            self._draw_ghost_wingmen(ghost_wingmen)

        # Pass 5: Instant laser beams, homing missiles, and enemy/wingman projectiles
        if self.world.lasers:
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            with self._unlit_program:
                self._configure_fog_uniforms(self._unlit_program, fog_on=False)
                self._unlit_program["model"] = Mat4()
                for beam in self.world.lasers:
                    fade = max(0.0, 1.0 - beam.age / beam.duration)
                    self._laser_line_vlist.set_attribute_data(
                        "position",
                        (beam.start.x, beam.start.y, beam.start.z, beam.end.x, beam.end.y, beam.end.z),
                    )
                    # Outer blue glow
                    gl.glLineWidth(4.0)
                    self._unlit_program["tint_color"] = (0.26, 0.72, 1.0, 0.65 * fade)
                    self._laser_line_vlist.draw(gl.GL_LINES)
                    # Bright blue-white core
                    gl.glLineWidth(1.6)
                    self._unlit_program["tint_color"] = (0.88, 0.96, 1.0, fade)
                    self._laser_line_vlist.draw(gl.GL_LINES)
                gl.glLineWidth(1.2)
            gl.glDisable(gl.GL_BLEND)

        if self.world.missiles:
            missile_draws: list[tuple[Mat4, Vec3, float]] = []
            for idx, missile in enumerate(self.world.missiles):
                speed = missile.velocity.length()
                fwd = missile.velocity * (1.0 / speed) if speed > 1e-4 else self.world.player.forward  # noqa: PLR2004
                ref_up = Vec3(0.0, 1.0, 0.0) if abs(fwd.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
                right = fwd.cross(ref_up).normalize()
                up = right.cross(fwd).normalize()
                model = build_basis_matrix(missile.position, right, up, fwd, Vec3(1.0, 1.0, 1.0))
                tail_pos = missile.position - fwd * 0.72
                flicker = (0.17 + 0.03 * math.sin(self.world.elapsed * 32.0 + idx * 1.7)) * 1.2
                missile_draws.append((model, tail_pos, flicker))

            with self._lit_program:
                self._lit_program["light_dir"] = self._light_dir
                self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                for model, _, _ in missile_draws:
                    self._lit_program["model"] = model
                    self._missile_gpu.triangles.draw(gl.GL_TRIANGLES)

            # Translucent blue spherical rocket flame attached at the tail of each missile
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glDepthMask(gl.GL_FALSE)
            with self._unlit_program:
                self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                self._unlit_program["tint_color"] = (0.72, 0.90, 1.0, 0.42)
                for _, tail_pos, flame_r in missile_draws:
                    self._unlit_program["model"] = Mat4.from_translation(tail_pos) @ Mat4.from_scale(
                        Vec3(flame_r, flame_r, flame_r)
                    )
                    self._flame_orb_vlist.draw(gl.GL_TRIANGLES)
            gl.glDepthMask(gl.GL_TRUE)
            gl.glDisable(gl.GL_BLEND)

        self._draw_ballistic_guides()
        self._draw_shelter_tube()
        self._draw_room_sweep()
        self._draw_entry_plasma()

        if self.world.projectiles:
            with self._unlit_program:
                self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                for proj in self.world.projectiles:
                    speed = proj.velocity.length()
                    fwd = proj.velocity * (1.0 / speed) if speed > 1e-4 else self.world.player.forward  # noqa: PLR2004
                    ref_up = Vec3(0.0, 1.0, 0.0) if abs(fwd.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
                    right = fwd.cross(ref_up).normalize()
                    up = right.cross(fwd).normalize()
                    if proj.friendly:
                        scale = Vec3(0.55, 0.55, 1.6)
                    elif proj.damage == 0:
                        scale = Vec3(0.18, 0.18, 0.50)
                    elif proj.is_ballistic:
                        scale = Vec3(2.6, 2.6, 1.3)
                    else:
                        scale = Vec3(0.85, 0.85, 0.85)
                    self._unlit_program["model"] = build_basis_matrix(proj.position, right, up, fwd, scale)
                    if not proj.friendly:
                        tint = (0.94, 0.88, 0.62, 1.0) if proj.damage == 0 else (1.0, 0.42, 0.18, 1.0)
                    elif proj.from_wingman:
                        tint = (0.45, 0.95, 0.72, 1.0)
                    else:
                        tint = (0.30, 0.76, 1.0, 1.0)
                    self._unlit_program["tint_color"] = tint
                    self._shot_vlist.draw(gl.GL_TRIANGLES)

        # Pass 6: 2D HUD, aim reticle, lock-on marks, and translucent edge meteor warnings
        self._update_reticle(projection, view)
        self._update_lockon_marks(projection, view)
        self._update_meteor_warnings(projection, view)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        self.projection = Mat4.orthogonal_projection(0, self.width, 0, self.height, -1, 1)
        self.view = Mat4()
        self._hud_batch.draw()
        self._fps_display.draw()


def main(argv: Sequence[str] | None = None) -> None:
    """Launch the 3D shooter prototype (planet descent or deep space stage)."""
    parser = argparse.ArgumentParser(description="dswarm 3D shooter prototype")
    parser.add_argument(
        "--stage",
        choices=STAGE_ORDER,
        default="planet",
        help="Initial demo stage to launch (default: planet; press Tab in-game to cycle stages).",
    )
    args = parser.parse_args(argv)
    stage: StageId = args.stage
    GameWindow(stage=stage)
    pyglet.app.run()


if __name__ == "__main__":
    main()
