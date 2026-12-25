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

from dswarm.cover import GUN_COLUMN_NOTCH, GUN_COLUMN_RADIUS
from dswarm.geometry import WARSHIP_FACETS
from dswarm.graphics import (
    OCTAHEDRON_EDGES,
    OCTAHEDRON_FACES,
    OCTAHEDRON_VERTICES,
    PYRAMID_BARRIER_EDGES,
    PYRAMID_BARRIER_FACES,
    PYRAMID_BARRIER_VERTICES,
    FlatMeshData,
    WarshipGunPorts,
    build_basis_matrix,
    build_beam_cylinder_mesh,
    build_bomber_mesh,
    build_boss_asteroid_mesh,
    build_boss_core_mesh,
    build_boss_pod_mesh,
    build_boss_pyramid_mesh,
    build_box_mesh,
    build_column_mesh,
    build_crab_mesh,
    build_dashed_segment_positions,
    build_dome_mesh,
    build_gun_column_mesh,
    build_hatch_drone_mesh,
    build_heavy_turret_mesh,
    build_howitzer_mesh,
    build_hull_parasite_mesh,
    build_lockon_rect_mesh,
    build_mass_driver_mesh,
    build_mesh_voxels,
    build_mining_robot_mesh,
    build_missile_mesh,
    build_moon_collector_mesh,
    build_moon_floor_mesh,
    build_moon_laser_cannon_mesh,
    build_moon_refinery_mesh,
    build_moon_tank_mesh,
    build_moon_tower_mesh,
    build_moon_tower_panel_mesh,
    build_moon_tower_pillar_mesh,
    build_planet_mesh,
    build_repair_bot_mesh,
    build_repair_pillars_mesh,
    build_ring_guide_mesh,
    build_rock_mesh,
    build_shadow_disc_mesh,
    build_shaft_mesh,
    build_shot_mesh,
    build_siege_fortress_mesh,
    build_siege_mortar_mesh,
    build_small_turret_mesh,
    build_spacedust_mesh,
    build_sphere_mesh,
    build_square_room_mesh,
    build_starfield_mesh,
    build_station_hatch_bay_mesh,
    build_station_hatch_door_mesh,
    build_surface_matrix,
    build_turret_mesh,
    build_warship_hull_mesh,
    build_warship_split_slice_mesh,
    create_lit_fog_program,
    create_solid_program,
    create_unlit_fog_program,
)
from dswarm.input import InputManager
from dswarm.models import SolidModel, build_model_voxels, load_model
from dswarm.planet import ballistic_position
from dswarm.squadron import DEBRIEF_TIME, SquadronState, repair_voxel_motion
from dswarm.world import (
    AIM_AHEAD_DIST,
    BALLISTIC_EXTRA_TTL,
    FLEET_BOSS_MODEL_SCALE,
    FLEET_BOSS_MOUNT_HEIGHT,
    FLEET_GUN_BEAM_RADIUS,
    FLEET_GUN_COUNT,
    FLEET_GUN_MOUNT_RADIUS,
    FLEET_GUN_PORT_DEPTH,
    FLEET_GUN_PORT_RADIUS,
    LOCKON_HALF_H,
    LOCKON_HALF_W,
    MAX_LOCKONS,
    MISSILE_CAPACITY,
    OUTWARD_FLARE_RAD,
    PLANET_HOVER_FLARE_RAD,
    PLAYER_RADIUS,
    SHAFT_LASER_ROWS,
    SHAFT_RAIL_DEPTH,
    SHELL_RADIUS,
    SIEGE_BOSS_CORE_HEIGHT,
    SIEGE_MORTAR_OFFSETS,
    SIEGE_RESERVE_DEPTH,
    STAGE_ORDER,
    STATION_HATCH_ARC_SPAN,
    STATION_HATCH_AXIAL_LEN,
    STATION_HATCH_MOUNT_RADIUS,
    STATION_HATCH_SINGLE_AXIAL_LEN,
    STATION_RADIUS,
    STATION_SEGMENT_LENGTH,
    STATION_SPLIT_FIRST_FACET,
    STATION_SPLIT_SLICE_COUNT,
    STATION_TURRET_HEIGHT,
    STATION_VIS_RANGE,
    STRONGHOLD_OCULUS_RADIUS,
    STRONGHOLD_VAULT_HEIGHT,
    STRONGHOLD_WALL_HEIGHT,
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

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from dswarm.cover import CoverPillar

FOG_COLOR = (0.02, 0.04, 0.08)
PLANET_ATMO_FOG_COLOR = (0.05, 0.10, 0.18)
STRONGHOLD_FOG_COLOR = (0.06, 0.025, 0.035)
SHELTER_TINT = (0.62, 1.15, 1.25, 1.0)  # Pillar or tower that shields the player from the sweep
TOWER_TINT = (0.62, 0.50, 0.58, 1.0)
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
PLANET_FOG_FAR = 560.0
PLANET_FOG_MAX = 0.68
OBJECT_FOG_MAX = 0.90
LIGHT_DIR = (0.45, 0.82, 0.35)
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


def enemy_tint_color(enemy: Enemy, elapsed: float = 0.0) -> tuple[float, float, float, float]:
    """Return the render tint of an enemy: crabs pulse while they leap."""
    if enemy.kind == "crab" and enemy.crab_state == "leaping":
        pulse = 0.90 + 0.14 * math.sin(elapsed * 18.0 + enemy.phase)
        return (min(1.15, pulse + 0.12), pulse, 0.88, 1.0)
    return (1.0, 1.0, 1.0, 1.0)


def enemy_lamp_level(enemy: Enemy, elapsed: float = 0.0) -> float:
    """Return the brightness of the lamps of a solid enemy: chargers flicker before and during their lunge."""
    if enemy.kind == "charger" and enemy.charger_state in ("hold", "lunge"):
        return 2.0 + math.sin(elapsed * 16.0 + enemy.phase)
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
CARRIER_VOXELS_ACROSS = 11  # Voxels along the longest side of a destroyed supply carrier
SUPPLY_MARKER_DASHES = 14
SUPPLY_MARKER_SCALE = 1.9  # Radius of the marker relative to the enemy
SUPPLY_MARKER_MIN_ANGLE = 0.045  # Smallest radius relative to the distance from the camera
CARRIER_VOXEL_SHARE = 0.25  # Part of the voxels that is left of an enemy
SUPPLY_TINT = (0.42, 1.0, 0.70)  # Marks the voxels as helpful, unlike the red and orange enemies
SOLID_ENEMY_KINDS = ("spiral", "charger", "chain")  # Enemies with a solid model of their own
CARRIER_MODELS = ("fighter", *SOLID_ENEMY_KINDS, "beacon")
SOLID_GUIDE_ALPHA = 0.75  # Opaque lines would hide the white shells of distant enemies
LAUNCHED_BEACON_TINT = (1.9, 0.75, 0.38)
CARRIER_MESH_BUILDERS: dict[str, Callable[[], FlatMeshData]] = {
    "crab": build_crab_mesh,
    "repair_bot": build_repair_bot_mesh,
    "hatch_drone": build_hatch_drone_mesh,
    "sentry": build_hatch_drone_mesh,
    "bomber": build_bomber_mesh,
    "howitzer": build_howitzer_mesh,
    "turret": build_turret_mesh,
    "tank": build_moon_tank_mesh,
    "pod": build_boss_pod_mesh,
}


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
        self._carrier_voxels = {
            kind: self._build_carrier_voxels(kind) for kind in (*CARRIER_MODELS, *CARRIER_MESH_BUILDERS)
        }
        self._solid_enemy_gpus = {kind: self._load_solid(kind) for kind in ("fighter", *SOLID_ENEMY_KINDS)}
        self._rock_gpu = _GpuMesh(build_rock_mesh(), self._lit_program, self._unlit_program)
        self._box_gpu = _GpuMesh(build_box_mesh(), self._lit_program, self._unlit_program)
        self._beacon_gpu = self._load_solid("beacon")
        self._turret_gpu = _GpuMesh(build_turret_mesh(), self._lit_program, self._unlit_program)
        self._small_turret_gpu = _GpuMesh(build_small_turret_mesh(), self._lit_program, self._unlit_program)
        self._heavy_turret_gpu = _GpuMesh(build_heavy_turret_mesh(), self._lit_program, self._unlit_program)
        self._moon_tower_gpu = _GpuMesh(build_moon_tower_mesh(), self._lit_program, self._unlit_program)
        self._moon_laser_cannon_gpu = _GpuMesh(build_moon_laser_cannon_mesh(), self._lit_program, self._unlit_program)
        self._moon_tower_panel_gpu = _GpuMesh(build_moon_tower_panel_mesh(), self._lit_program, self._unlit_program)
        self._moon_tower_pillar_gpu = _GpuMesh(build_moon_tower_pillar_mesh(), self._lit_program, self._unlit_program)
        self._moon_refinery_gpu = _GpuMesh(build_moon_refinery_mesh(), self._lit_program, self._unlit_program)
        self._moon_collector_gpu = _GpuMesh(build_moon_collector_mesh(), self._lit_program, self._unlit_program)
        self._moon_tank_gpu = _GpuMesh(build_moon_tank_mesh(), self._lit_program, self._unlit_program)
        self._dome_gpus: list[_GpuMesh] = []
        self._boss_core_gpu = _GpuMesh(build_boss_core_mesh(), self._lit_program, self._unlit_program)
        self._hull_parasite_gpu = _GpuMesh(build_hull_parasite_mesh(), self._lit_program, self._unlit_program)
        self._boss_pod_gpu = _GpuMesh(build_boss_pod_mesh(), self._lit_program, self._unlit_program)
        self._beacon_carrier_gpu = self._load_solid("boss")
        self._barrier_gen_gpu = self._load_solid("generator")
        self._boss_asteroid_gpu = _GpuMesh(build_boss_asteroid_mesh(), self._lit_program, self._unlit_program)
        self._boss_pyramid_gpu = _GpuMesh(build_boss_pyramid_mesh(), self._lit_program, self._unlit_program)
        self._mining_robot_gpu = _GpuMesh(build_mining_robot_mesh(), self._lit_program, self._unlit_program)
        self._mass_driver_gpu = _GpuMesh(build_mass_driver_mesh(), self._lit_program, self._unlit_program)
        self._crab_gpu = _GpuMesh(build_crab_mesh(), self._lit_program, self._unlit_program)
        self._repair_bot_gpu = _GpuMesh(build_repair_bot_mesh(), self._lit_program, self._unlit_program)
        self._hatch_drone_gpu = _GpuMesh(build_hatch_drone_mesh(), self._lit_program, self._unlit_program)
        self._hatch_bay_single_gpu = _GpuMesh(
            build_station_hatch_bay_mesh(
                radius=STATION_HATCH_MOUNT_RADIUS,
                arc_span=STATION_HATCH_ARC_SPAN,
                axial_len=STATION_HATCH_SINGLE_AXIAL_LEN,
                rows=1,
            ),
            self._lit_program,
            self._unlit_program,
        )
        self._hatch_door_single_gpu = _GpuMesh(
            build_station_hatch_door_mesh(
                radius=STATION_HATCH_MOUNT_RADIUS,
                arc_span=STATION_HATCH_ARC_SPAN,
                axial_len=STATION_HATCH_SINGLE_AXIAL_LEN,
                rows=1,
            ),
            self._lit_program,
            self._unlit_program,
        )
        self._hatch_bay_gpu = _GpuMesh(
            build_station_hatch_bay_mesh(
                radius=STATION_HATCH_MOUNT_RADIUS,
                arc_span=STATION_HATCH_ARC_SPAN,
                axial_len=STATION_HATCH_AXIAL_LEN,
                rows=2,
            ),
            self._lit_program,
            self._unlit_program,
        )
        self._hatch_door_gpu = _GpuMesh(
            build_station_hatch_door_mesh(
                radius=STATION_HATCH_MOUNT_RADIUS,
                arc_span=STATION_HATCH_ARC_SPAN,
                axial_len=STATION_HATCH_AXIAL_LEN,
                rows=2,
            ),
            self._lit_program,
            self._unlit_program,
        )
        self._column_gpu = _GpuMesh(build_column_mesh(), self._lit_program, self._unlit_program)
        self._gun_column_gpu = _GpuMesh(
            build_gun_column_mesh(
                GUN_COLUMN_RADIUS, STRONGHOLD_WALL_HEIGHT + STRONGHOLD_VAULT_HEIGHT, GUN_COLUMN_NOTCH
            ),
            self._lit_program,
            self._unlit_program,
        )
        self._bomber_gpu = _GpuMesh(build_bomber_mesh(), self._lit_program, self._unlit_program)
        self._howitzer_gpu = _GpuMesh(build_howitzer_mesh(), self._lit_program, self._unlit_program)
        self._siege_mortar_gpu = _GpuMesh(build_siege_mortar_mesh(), self._lit_program, self._unlit_program)
        self._siege_reserve_gpu = _GpuMesh(
            build_siege_mortar_mesh(SIEGE_RESERVE_DEPTH), self._lit_program, self._unlit_program
        )
        self._siege_fortress_gpu = _GpuMesh(
            build_siege_fortress_mesh(SIEGE_BOSS_CORE_HEIGHT, SIEGE_MORTAR_OFFSETS),
            self._lit_program,
            self._unlit_program,
        )
        self._missile_gpu = _GpuMesh(build_missile_mesh(), self._lit_program, self._unlit_program)
        flame_orb = build_sphere_mesh(radius=1.0, rings=5, segments=10)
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
        lockon_rect = build_lockon_rect_mesh()
        self._lockon_rect_vlist = self._unlit_program.vertex_list(
            lockon_rect.vertex_count,
            gl.GL_LINES,
            position=("f", lockon_rect.positions),
            color=("f", lockon_rect.colors),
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
        self._station_gpu: _GpuMesh | None = None
        self._station_split_slice_gpus: tuple[_GpuMesh, ...] = ()
        self._gun_ship_gpu: _GpuMesh | None = None
        self._repair_pillars_gpu: _GpuMesh | None = None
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
            "Move: L-Stick/WASD | Aim: R-Stick/Arrows | Fire (Hold:Auto-Laser / Press&Release:Missile): L1/R1/A/Space | Tab:Stage | 1:Fog 2:Shadow 3:Edges I:InvertY R:Reset Esc:Quit",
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
        # 2D HUD lock-on diamond marks over enemies/beacons inside the tilted lock-on prism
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

    @staticmethod
    def _build_room_mesh(layer: StrongholdLayer) -> FlatMeshData:
        if layer.shape == "square":
            return build_square_room_mesh(
                half_width=layer.dome_radius,
                height=layer.room_height,
                opening_radius=STRONGHOLD_OCULUS_RADIUS,
            )
        if layer.shape == "shaft":
            return build_shaft_mesh(
                radius=layer.dome_radius,
                height=layer.room_height,
                opening_radius=STRONGHOLD_OCULUS_RADIUS,
                rows=SHAFT_LASER_ROWS,
                rail_depth=SHAFT_RAIL_DEPTH,
            )
        return build_dome_mesh(
            radius=layer.dome_radius,
            wall_height=STRONGHOLD_WALL_HEIGHT,
            dome_height=STRONGHOLD_VAULT_HEIGHT,
            oculus_radius=STRONGHOLD_OCULUS_RADIUS,
        )

    def _load_stage(self, stage: StageId, squadron: SquadronState | None = None) -> None:
        self.world = GameWorld(stage=stage, squadron=squadron)
        self._planet_gpu = None
        self._station_gpu = None
        self._station_split_slice_gpus = ()
        self._gun_ship_gpu = None
        self._repair_pillars_gpu = None
        self._moon_floor_gpu = None
        self._dome_gpus = []
        self._dust_vlist = None

        if self.world.planet is not None:
            self._planet_gpu = _GpuMesh(build_planet_mesh(self.world.planet), self._lit_program, self._unlit_program)
            self.set_caption("dswarm - Planet Descent Stage")
        elif stage == "moon":
            self._rebuild_moon_terrain_mesh()
            self.set_caption("dswarm - Moon Stage (Crater Cover & Laser Tower)")
        elif stage == "stronghold":
            self._dome_gpus = [
                _GpuMesh(self._build_room_mesh(layer), self._lit_program, self._unlit_program)
                for layer in self.world.stronghold_layers
            ]
            self.set_caption("dswarm - Enemy Stronghold (Multi-Layer Subterranean Boss Rush)")
        else:
            if stage == "fleet":
                self._station_gpu = _GpuMesh(
                    build_warship_hull_mesh(
                        radius=STATION_RADIUS,
                        length=STATION_SEGMENT_LENGTH,
                    ),
                    self._lit_program,
                    self._unlit_program,
                )
                self._repair_pillars_gpu = _GpuMesh(
                    build_repair_pillars_mesh(
                        [(p.s_local, p.base_angle, p.tip_radius) for p in self.world.repair_pillars]
                    ),
                    self._lit_program,
                    self._unlit_program,
                )
                self._gun_ship_gpu = _GpuMesh(
                    build_warship_hull_mesh(
                        radius=STATION_RADIUS,
                        length=STATION_SEGMENT_LENGTH,
                        gun_ports=WarshipGunPorts(
                            count=FLEET_GUN_COUNT,
                            mount_radius=FLEET_GUN_MOUNT_RADIUS,
                            port_radius=FLEET_GUN_PORT_RADIUS,
                            depth=FLEET_GUN_PORT_DEPTH,
                        ),
                    ),
                    self._lit_program,
                    self._unlit_program,
                )
                facets_per_slice = WARSHIP_FACETS // STATION_SPLIT_SLICE_COUNT
                self._station_split_slice_gpus = tuple(
                    _GpuMesh(
                        build_warship_split_slice_mesh(
                            radius=STATION_RADIUS,
                            length=STATION_SEGMENT_LENGTH,
                            first_facet=STATION_SPLIT_FIRST_FACET + slice_idx * facets_per_slice,
                            facet_count=facets_per_slice,
                        ),
                        self._lit_program,
                        self._unlit_program,
                    )
                    for slice_idx in range(STATION_SPLIT_SLICE_COUNT)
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

    def _cover_draw(
        self, pillar: CoverPillar, *, is_shelter: bool
    ) -> tuple[Mat4, tuple[float, float, float, float], _GpuMesh]:
        """Return the model matrix, tint and mesh of a stronghold tower or pillar."""
        tint = SHELTER_TINT if is_shelter else (1.0, 1.0, 1.0, 1.0)
        height = pillar.current_height
        if pillar.kind == "tower":
            center = pillar.base + Vec3(0.0, height * 0.5, 0.0)
            size = Vec3(pillar.radius * 2.0, height, pillar.radius * 2.0)
            return (
                Mat4.from_translation(center) @ Mat4.from_scale(size),
                SHELTER_TINT if is_shelter else TOWER_TINT,
                self._box_gpu,
            )
        if pillar.kind == "gun_column":
            back = pillar.facing * -1.0
            up = Vec3(0.0, 1.0, 0.0)
            foot = Vec3(pillar.base.x, pillar.slide_y, pillar.base.z)
            return build_basis_matrix(foot, back.cross(up), up, back), tint, self._gun_column_gpu
        scale = Vec3(pillar.radius, height, pillar.radius)
        return Mat4.from_translation(pillar.base) @ Mat4.from_scale(scale), tint, self._column_gpu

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

    def _lockon_rect_model_matrix(self) -> Mat4:
        p = self.world.player
        return build_basis_matrix(
            self.world.lockon_rect_center,
            p.lock_right,
            p.lock_up,
            p.lock_forward,
            scale=Vec3(LOCKON_HALF_W, LOCKON_HALF_H, 1.0),
        )

    def _obstacle_model_matrix(self, obs_index: int) -> Mat4:
        obs = self.world.obstacles[obs_index]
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
            # Rotating lock-on diamond around the locked target
            pts = [
                (
                    cx + math.cos(spin + i * math.pi * 0.5) * pulse_r,
                    cy + math.sin(spin + i * math.pi * 0.5) * pulse_r,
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

    def _enemy_gpu_mesh(self, kind: str) -> _GpuMesh | None:
        """Return the mesh of an enemy that has no solid model yet."""
        return {
            "crab": self._crab_gpu,
            "hatch_drone": self._hatch_drone_gpu,
            "sentry": self._hatch_drone_gpu,
            "repair_bot": self._repair_bot_gpu,
            "bomber": self._bomber_gpu,
            "howitzer": self._howitzer_gpu,
        }.get(kind)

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

        fwd = enemy.facing.normalize() if enemy.facing.length() > 1e-4 else Vec3(0.0, 0.0, 1.0)  # noqa: PLR2004
        ref_up = Vec3(0.0, 1.0, 0.0) if abs(fwd.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
        # The enemies face +Z
        right = ref_up.cross(fwd).normalize()
        up = fwd.cross(right).normalize()
        basis = build_basis_matrix(enemy.position, right, up, fwd * -1.0)
        if enemy.kind in ("spiral", "charger", "chain", "hatch_drone"):
            return basis @ Mat4.from_rotation(enemy.spin_angle, Vec3(0.0, 0.0, 1.0))
        return basis

    def _current_fog_color(self) -> tuple[float, float, float]:
        if self.world.stage == "stronghold":
            return STRONGHOLD_FOG_COLOR
        if self.world.stage != "planet":
            return FOG_COLOR
        heat = self.world.turbulence
        base = self._planet_fog_color(self.world.player.world_pos.y)
        return (
            base[0] + (ENTRY_FOG_COLOR[0] - base[0]) * heat,
            base[1] + (ENTRY_FOG_COLOR[1] - base[1]) * heat,
            base[2] + (ENTRY_FOG_COLOR[2] - base[2]) * heat,
        )

    @staticmethod
    def _planet_fog_color(alt: float) -> tuple[float, float, float]:
        if alt >= 145.0:  # noqa: PLR2004
            return FOG_COLOR
        if alt >= 70.0:  # noqa: PLR2004
            t = (145.0 - alt) / 75.0
            return (
                FOG_COLOR[0] + (PLANET_ATMO_FOG_COLOR[0] - FOG_COLOR[0]) * t,
                FOG_COLOR[1] + (PLANET_ATMO_FOG_COLOR[1] - FOG_COLOR[1]) * t,
                FOG_COLOR[2] + (PLANET_ATMO_FOG_COLOR[2] - FOG_COLOR[2]) * t,
            )
        if alt >= 12.0:  # noqa: PLR2004
            return PLANET_ATMO_FOG_COLOR
        t = max(0.0, min(1.0, (12.0 - alt) / 22.0))
        return (
            PLANET_ATMO_FOG_COLOR[0] + (STRONGHOLD_FOG_COLOR[0] - PLANET_ATMO_FOG_COLOR[0]) * t,
            PLANET_ATMO_FOG_COLOR[1] + (STRONGHOLD_FOG_COLOR[1] - PLANET_ATMO_FOG_COLOR[1]) * t,
            PLANET_ATMO_FOG_COLOR[2] + (STRONGHOLD_FOG_COLOR[2] - PLANET_ATMO_FOG_COLOR[2]) * t,
        )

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
        """Place the voxels of the dissolving wingman between their spot in its hull and the player."""
        world = self.world
        if world.debrief is None:
            return []
        progress = world.debrief.absorb_progress
        ship = self._wingman_model_matrix(wingman.position, wingman.outward_dir, 0.0)
        goal = world.player.world_pos
        # Voxels on the player's side leave first
        side = -world.debrief.dock_side
        placed: list[tuple[Mat4, tuple[float, float, float, float]]] = []
        for idx, (center, color) in enumerate(self._wingman_voxels):
            noise = (idx * 0.618034) % 1.0
            order = max(0.0, min(1.0, 0.5 - 0.27 * side * center.x + 0.3 * (noise - 0.5)))
            loosening, travel, scale = repair_voxel_motion(progress, order)
            if travel >= 1.0:
                continue
            swirl = idx * 2.39996
            drift = Vec3(math.cos(swirl), math.sin(swirl * 1.7), math.sin(swirl)) * (0.32 * noise)
            local = center * (1.0 + 0.55 * loosening) + drift * loosening
            start = ship @ Vec4(local.x, local.y, local.z, 1.0)
            position = Vec3(start.x, start.y, start.z)
            position = position + (goal - position) * travel
            position = position + world.player.up * (math.sin(math.pi * travel) * (0.4 + 0.9 * noise))
            size = REPAIR_VOXEL_SIZE * scale * (1.0 - 0.18 * loosening)
            spin = loosening * (progress * 5.0 + noise * 2.0)
            model = (
                Mat4.from_translation(position)
                @ Mat4.from_rotation(spin, Vec3(math.cos(swirl), 0.6, math.sin(swirl)).normalize())
                @ Mat4.from_scale(Vec3(size, size, size))
            )
            placed.append((model, color))
        return placed

    def _draw_repair_voxels(self, wingman: Wingman) -> None:
        """Draw the wingman falling apart into voxels that stream into the player."""
        self._draw_voxels(self._repair_voxel_models(wingman))

    @staticmethod
    def _build_carrier_voxels(kind: str) -> tuple[float, list[tuple[Vec3, tuple[float, float, float, float]]]]:
        """Return the voxel size and the voxels of an enemy kind."""
        shape = load_model(kind) if kind in CARRIER_MODELS else CARRIER_MESH_BUILDERS[kind]()
        extent = max(max(shape.positions[axis::3]) - min(shape.positions[axis::3]) for axis in range(3))
        size = extent / CARRIER_VOXELS_ACROSS
        voxels = build_model_voxels(shape, size) if isinstance(shape, SolidModel) else build_mesh_voxels(shape, size)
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
            self._lit_program["light_dir"] = LIGHT_DIR
            self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled)
            for model, color in voxels:
                self._lit_program["model"] = model
                self._lit_program["tint_color"] = (color[0] * 1.25, color[1] * 1.25, color[2] * 1.25, 1.0)
                self._box_gpu.triangles.draw(gl.GL_TRIANGLES)

    def _configure_solid_program(self, *, fog_max: float = OBJECT_FOG_MAX, fog_far: float = FOG_FAR) -> None:
        """Set the uniforms that all solid models of a frame share."""
        program = self._solid_program
        cam = self.world.camera.position
        program["camera_pos"] = (cam.x, cam.y, cam.z)
        program["light_dir"] = LIGHT_DIR
        program["flash"] = 0.0
        program["ghost"] = 0.0
        program["tint"] = (1.0, 1.0, 1.0)
        program["lamp"] = 1.0
        program["fog_color"] = self._current_fog_color()
        program["fog_near"] = FOG_NEAR
        program["fog_far"] = fog_far
        program["fog_max"] = fog_max
        program["fog_enabled"] = 1.0 if self.fog_enabled else 0.0

    def _draw_solids(
        self, draws: list[_SolidDraw], *, fog_max: float = OBJECT_FOG_MAX, fog_far: float = FOG_FAR
    ) -> None:
        """Draw the solid models of enemies."""
        with self._solid_program:
            self._configure_solid_program(fog_max=fog_max, fog_far=fog_far)
            for draw in draws:
                self._solid_program["model"] = draw.model
                self._solid_program["tint"] = draw.tint
                self._solid_program["lamp"] = draw.lamp
                draw.gpu.triangles.draw(gl.GL_TRIANGLES)

    def _draw_solid_guides(self, draws: list[_SolidDraw]) -> None:
        """Draw the guide lines over solid models with the unlit program in use."""
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, SOLID_GUIDE_ALPHA)
        for draw in draws:
            if draw.gpu.edges is not None:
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
                self._draw_line(head, head + p.forward * (5.0 + idx % 4), (1.0, 0.55, 0.22, 0.42 * heat))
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
        projection = Mat4.perspective_projection(aspect, z_near=0.2, z_far=2200.0, fov=62.0)
        cam = self.world.camera
        view = Mat4.look_at(cam.position, cam.target, cam.up)
        self.projection = projection
        self.view = view

        # Pass 1: Infinite unfogged starfield + space parallax dust (skipped underground in Stronghold)
        if self.world.stage != "stronghold":
            gl.glDisable(gl.GL_DEPTH_TEST)
            gl.glPointSize(2.0)
            with self._unlit_program:
                self._configure_fog_uniforms(self._unlit_program, fog_on=False)
                self._unlit_program["model"] = Mat4.from_translation(cam.position)
                self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                self._stars_vlist.draw(gl.GL_POINTS)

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
        obs_models = [self._obstacle_model_matrix(i) for i in range(len(self.world.obstacles))]
        alive_beacons = [b for b in self.world.beacons if b.alive]
        visible_cyls = self.world.visible_station_cylinders() if self._station_gpu is not None else []
        station_models = [
            self._station_model_matrix(c) for c in visible_cyls if not c.is_splittable and not c.has_main_guns
        ]
        repair_ship_models = [self._station_model_matrix(c) for c in visible_cyls if c.is_repair_ship]
        gun_ship_models = [
            self._station_model_matrix(c)
            for c in (*visible_cyls, *self.world.visible_fleet_formation())
            if c.has_main_guns
        ]
        visible_split_pieces = self.world.visible_station_split_pieces() if self._station_split_slice_gpus else []
        split_piece_draws = [
            (self._station_split_piece_model_matrix(p), self._station_split_slice_gpus[p.slice_index])
            for p in visible_split_pieces
        ]
        visible_cyl_by_id = {c.cylinder_id: c for c in visible_cyls}
        visible_cyl_ids = set(visible_cyl_by_id)
        hatch_draws: list[tuple[Mat4, Mat4, _GpuMesh, _GpuMesh]] = []
        for hatch in self.world.station_hatches:
            h_cyl = visible_cyl_by_id.get(hatch.cylinder_id)
            if h_cyl is None:
                continue
            hinge_pos, x_axis, outward, forward_dir = compute_station_hatch_frame(h_cyl, hatch)
            bay_mat = build_basis_matrix(hinge_pos, x_axis, outward, forward_dir)
            door_mat = bay_mat @ Mat4.from_rotation(hatch.open_angle, Vec3(0.0, 0.0, 1.0))
            bay_gpu = self._hatch_bay_single_gpu if hatch.rows <= 1 else self._hatch_bay_gpu
            door_gpu = self._hatch_door_single_gpu if hatch.rows <= 1 else self._hatch_door_gpu
            hatch_draws.append((bay_mat, door_mat, bay_gpu, door_gpu))
        alive_turrets = [
            t
            for t in self.world.turrets
            if t.alive
            and not t.is_heavy
            and not t.is_cut_turret
            and (t.cylinder_id == 0 or t.cylinder_id in visible_cyl_ids)
        ]
        turret_models = [
            build_surface_matrix(
                t.position - t.normal * STATION_TURRET_HEIGHT,
                t.normal,
                scale=1.25 if t.cylinder_id != 0 or t.host_pillar_id != 0 else 1.65,
            )
            for t in alive_turrets
        ]
        turret_models.extend(
            build_surface_matrix(
                gun.position,
                gun.normal * math.cos(gun.spin) + Vec3(0.0, 1.0, 0.0) * math.sin(gun.spin),
                scale=1.65,
            )
            for gun in self.world.falling_guns
        )
        small_cut_turret_draws: list[tuple[Mat4, tuple[float, float, float, float]]] = [
            (
                build_surface_matrix(t.pillar_base, t.normal, scale=1.0),
                (1.18, 0.72, 0.96, 1.0) if t.max_hp >= 2 else (1.0, 1.0, 1.0, 1.0),  # noqa: PLR2004
            )
            for t in self.world.turrets
            if t.alive
            and t.is_cut_turret
            and t.cylinder_id in visible_cyl_by_id
            and visible_cyl_by_id[t.cylinder_id].split_triggered
        ]
        heavy_turret_models = [
            build_surface_matrix(t.pillar_base, t.normal, scale=1.0)
            for t in self.world.turrets
            if t.alive and t.is_heavy and t.cylinder_id in visible_cyl_ids
        ]
        moon_tower_model = (
            Mat4.from_translation(self.world.moon_tower_base)
            if self.world.stage == "moon" and not self.world.moon_cleared
            else None
        )
        moon_solid_draws: list[_SolidDraw] = []
        moon_tower_pod_draws: list[tuple[Mat4, _GpuMesh, tuple[float, float, float, float]]] = []
        moon_plant_draws = [
            (
                Mat4.from_translation(p.position)
                @ Mat4.from_rotation(p.yaw, Vec3(0.0, 1.0, 0.0))
                @ Mat4.from_scale(Vec3(p.scale, p.scale, p.scale)),
                self._moon_refinery_gpu if p.kind == "refinery" else self._moon_collector_gpu,
            )
            for p in self.world.moon_plants
        ]
        moon_tank_models: list[Mat4] = []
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
            moon_tank_models.append(build_basis_matrix(tank.position, right, up_n, fwd * -1.0))
        dome_models = [
            (gpu, Mat4.from_translation(Vec3(0.0, layer.floor_y, 0.0)), layer.dome_tint)
            for gpu, layer in zip(self._dome_gpus, self.world.stronghold_layers, strict=True)
        ]
        boss_core_model: Mat4 | None = None
        solid_draws = [
            _SolidDraw(
                self._beacon_gpu,
                self._beacon_model_matrix(b.position, b.spin),
                tint=LAUNCHED_BEACON_TINT if b.is_launched else (1.0, 1.0, 1.0),
                lamp=2.5 if b.is_launched else 1.0,
            )
            for b in alive_beacons
        ]
        boss_asteroid_model: Mat4 | None = None
        boss_pod_draws: list[tuple[Mat4, _GpuMesh, tuple[float, float, float, float]]] = []
        boss_is_carrier = False
        boss_is_mining = False
        boss_is_moon_tower = False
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
                    boss_core_model = build_basis_matrix(
                        boss.position - boss.surface_normal * FLEET_BOSS_MOUNT_HEIGHT,
                        boss.surface_forward.cross(boss.surface_normal).normalize(),
                        boss.surface_normal,
                        boss.surface_forward,
                        Vec3(FLEET_BOSS_MODEL_SCALE, FLEET_BOSS_MODEL_SCALE, FLEET_BOSS_MODEL_SCALE),
                    )
                elif boss_is_siege:
                    boss_core_model = Mat4.from_translation(boss.position - Vec3(0.0, SIEGE_BOSS_CORE_HEIGHT, 0.0))
                elif not boss_is_mining and not boss_is_moon_tower:
                    b_scale = boss.radius * 0.72
                    boss_core_model = (
                        Mat4.from_translation(boss.position)
                        @ Mat4.from_rotation(boss.spin, Vec3(0.0, 1.0, 0.0))
                        @ Mat4.from_rotation(boss.spin * 0.45, Vec3(1.0, 0.0, 0.0))
                        @ Mat4.from_scale(Vec3(b_scale, b_scale, b_scale))
                    )
                for pod in boss.pods:
                    if not pod.alive:
                        continue
                    if boss_is_moon_tower:
                        if pod.pod_kind == "tower_panel":
                            dmg_frac = 1.0 - max(0.0, pod.hp / max(1, pod.max_hp))
                            p_tint = (1.0 + 0.35 * dmg_frac, 1.0 - 0.18 * dmg_frac, 1.0 - 0.24 * dmg_frac, 1.0)
                            moon_tower_pod_draws.append(
                                (Mat4.from_translation(pod.position), self._moon_tower_panel_gpu, p_tint)
                            )
                        elif pod.pod_kind == "barrier_gen":
                            p_scale = pod.radius * 0.78
                            p_mat = (
                                Mat4.from_translation(pod.position)
                                @ Mat4.from_rotation(-self.world.elapsed * 1.8, Vec3(0.0, 1.0, 0.0))
                                @ Mat4.from_scale(Vec3(p_scale, p_scale, p_scale))
                            )
                            moon_solid_draws.append(_SolidDraw(self._barrier_gen_gpu, p_mat))
                        elif pod.pod_kind == "tower_pillar" and (
                            pod.barrier_group == 0 or not boss.is_pod_shielded(pod)
                        ):
                            pulse = 0.92 + 0.16 * math.sin(self.world.elapsed * 7.5 + pod.barrier_group)
                            p_tint = (
                                (min(1.25, pulse + 0.12), pulse, 0.84, 1.0)
                                if not boss.is_pod_shielded(pod)
                                else (0.72, 0.62, 0.56, 1.0)
                            )
                            moon_tower_pod_draws.append(
                                (Mat4.from_translation(pod.position), self._moon_tower_pillar_gpu, p_tint)
                            )
                        elif pod.pod_kind == "laser_cannon":
                            dmg_frac = 1.0 - max(0.0, pod.hp / max(1, pod.max_hp))
                            c_pulse = 0.96 + 0.08 * math.sin(self.world.elapsed * 6.5 + pod.vertex_index * 1.4)
                            c_tint = (
                                min(1.35, c_pulse + 0.30 * dmg_frac),
                                max(0.55, c_pulse - 0.20 * dmg_frac),
                                max(0.50, c_pulse - 0.24 * dmg_frac),
                                1.0,
                            )
                            if pod.vertex_index == 0:
                                c_pos = pod.position - Vec3(0.0, 0.8, 0.0)
                                c_mat = Mat4.from_translation(c_pos) @ Mat4.from_scale(Vec3(1.08, 1.08, 1.08))
                            else:
                                c_mat = Mat4.from_translation(pod.position)
                            moon_tower_pod_draws.append((c_mat, self._moon_laser_cannon_gpu, c_tint))
                    elif boss_is_mining:
                        if pod.pod_kind == "mining_robot":
                            pod_gpu = self._mining_robot_gpu
                            p_tint = (1.0, 1.0, 1.0, 1.0)
                            p_mat = build_basis_matrix(pod.position, p_cur.right, p_cur.up, p_cur.forward)
                        elif pod.pod_kind == "mass_driver":
                            pod_gpu = self._mass_driver_gpu
                            chg = boss.mass_driver_charge
                            p_tint = (1.0 + 0.35 * chg, 1.0 + 0.25 * chg, 1.0 + 0.40 * chg, 1.0)
                            p_mat = build_basis_matrix(pod.position, p_cur.right, p_cur.up, p_cur.forward)
                        else:
                            p_scale = pod.radius * 0.78
                            p_mat = (
                                Mat4.from_translation(pod.position)
                                @ Mat4.from_rotation(-boss.spin * 1.4, Vec3(0.0, 1.0, 0.0))
                                @ Mat4.from_scale(Vec3(p_scale, p_scale, p_scale))
                            )
                            solid_draws.append(_SolidDraw(self._barrier_gen_gpu, p_mat))
                            continue
                        boss_pod_draws.append((p_mat, pod_gpu, p_tint))
                    else:
                        p_scale = pod.radius * 0.78
                        if boss_is_siege:
                            wear = pod.hp / max(1, pod.max_hp)
                            boss_pod_draws.append(
                                (
                                    Mat4.from_translation(pod.position),
                                    self._siege_reserve_gpu
                                    if pod.pod_kind == "reserve_mortar"
                                    else self._siege_mortar_gpu,
                                    (1.0, 0.55 + 0.45 * wear, 0.45 + 0.55 * wear, 1.0),
                                )
                            )
                            continue
                        p_mat = (
                            Mat4.from_translation(pod.position)
                            @ Mat4.from_rotation(-boss.spin * 1.4, Vec3(0.0, 1.0, 0.0))
                            @ Mat4.from_scale(Vec3(p_scale, p_scale, p_scale))
                        )
                        if boss_is_carrier:
                            solid_draws.append(_SolidDraw(self._barrier_gen_gpu, p_mat))
                        else:
                            boss_pod_draws.append((p_mat, self._boss_pod_gpu, (1.0, 1.0, 1.0, 1.0)))
        shelter_id = self.world.sheltering_pillar_id if self.world.room_sweep is not None else 0
        pillar_draws = [
            self._cover_draw(p, is_shelter=p.pillar_id == shelter_id)
            for p in self.world.cover_pillars
            if p.current_height > 0.0
        ]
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
        enemy_draws: list[tuple[Mat4, _GpuMesh, tuple[float, float, float, float]]] = []
        for enemy in alive_enemies:
            model, mesh = self._enemy_model_matrix(enemy), self._enemy_gpu_mesh(enemy.kind)
            if mesh is not None:
                enemy_draws.append((model, mesh, enemy_tint_color(enemy, self.world.elapsed)))
            else:
                gpu = self._solid_enemy_gpus.get(enemy.kind, self._solid_enemy_gpus["fighter"])
                solid_draws.append(_SolidDraw(gpu, model, lamp=enemy_lamp_level(enemy, self.world.elapsed)))

        with self._lit_program:
            self._lit_program["light_dir"] = LIGHT_DIR

            if self._planet_gpu is not None:
                self._configure_fog_uniforms(
                    self._lit_program,
                    fog_on=self.fog_enabled,
                    fog_max=PLANET_FOG_MAX,
                    fog_far=PLANET_FOG_FAR,
                )
                self._lit_program["model"] = Mat4()
                self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                self._planet_gpu.triangles.draw(gl.GL_TRIANGLES)

            if self._moon_floor_gpu is not None:
                self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=0.72, fog_far=440.0)
                self._lit_program["model"] = Mat4()
                self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                self._moon_floor_gpu.triangles.draw(gl.GL_TRIANGLES)

                for plant_model, plant_gpu in moon_plant_draws:
                    self._lit_program["model"] = plant_model
                    self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    plant_gpu.triangles.draw(gl.GL_TRIANGLES)

                for tank_model in moon_tank_models:
                    self._lit_program["model"] = tank_model
                    self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    self._moon_tank_gpu.triangles.draw(gl.GL_TRIANGLES)

                if moon_tower_model is not None:
                    self._configure_fog_uniforms(
                        self._lit_program, fog_on=self.fog_enabled, fog_max=0.56, fog_far=1800.0
                    )
                    self._lit_program["model"] = moon_tower_model
                    self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    self._moon_tower_gpu.triangles.draw(gl.GL_TRIANGLES)
                    for tp_model, tp_gpu, tp_tint in moon_tower_pod_draws:
                        self._lit_program["model"] = tp_model
                        self._lit_program["tint_color"] = tp_tint
                        tp_gpu.triangles.draw(gl.GL_TRIANGLES)

            if dome_models:
                self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=0.78, fog_far=320.0)
                for dome_gpu, model, tint in dome_models:
                    self._lit_program["model"] = model
                    self._lit_program["tint_color"] = tint
                    dome_gpu.triangles.draw(gl.GL_TRIANGLES)

            if boss_asteroid_model is not None:
                self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=0.68, fog_far=440.0)
                self._lit_program["model"] = boss_asteroid_model
                self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                self._boss_asteroid_gpu.triangles.draw(gl.GL_TRIANGLES)

            if boss_core_model is not None or boss_pod_draws:
                self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                if boss_core_model is not None:
                    if boss_is_mining:
                        core_gpu = self._boss_pyramid_gpu
                    elif boss_is_parasite:
                        core_gpu = self._hull_parasite_gpu
                    elif boss_is_siege:
                        core_gpu = self._siege_fortress_gpu
                    else:
                        core_gpu = self._boss_core_gpu
                    self._lit_program["model"] = boss_core_model
                    if (
                        boss_is_siege
                        and self.world.active_boss is not None
                        and not self.world.active_boss.has_active_barrier
                    ):
                        pulse = 0.92 + 0.14 * math.sin(self.world.elapsed * 8.0)
                        self._lit_program["tint_color"] = (min(1.2, pulse + 0.12), pulse, 0.88, 1.0)
                    else:
                        self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    core_gpu.triangles.draw(gl.GL_TRIANGLES)
                for p_model, pod_gpu, p_tint in boss_pod_draws:
                    self._lit_program["model"] = p_model
                    self._lit_program["tint_color"] = p_tint
                    pod_gpu.triangles.draw(gl.GL_TRIANGLES)

            if alive_boss_rocks:
                self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                for rock, r_model in zip(alive_boss_rocks, boss_rock_models, strict=True):
                    self._lit_program["model"] = r_model
                    self._lit_program["tint_color"] = (1.18, 0.72, 0.36, 1.0) if rock.fast else (0.64, 0.50, 0.38, 1.0)
                    self._rock_gpu.triangles.draw(gl.GL_TRIANGLES)

            if self._station_gpu is not None and (station_models or gun_ship_models):
                self._configure_fog_uniforms(
                    self._lit_program,
                    fog_on=self.fog_enabled,
                    fog_max=1.0,
                    fog_far=STATION_VIS_RANGE,
                )
                for model in station_models:
                    self._lit_program["model"] = model
                    self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    self._station_gpu.triangles.draw(gl.GL_TRIANGLES)
                if self._repair_pillars_gpu is not None:
                    for model in repair_ship_models:
                        self._lit_program["model"] = model
                        self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                        self._repair_pillars_gpu.triangles.draw(gl.GL_TRIANGLES)
                if self._gun_ship_gpu is not None:
                    for model in gun_ship_models:
                        self._lit_program["model"] = model
                        self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                        self._gun_ship_gpu.triangles.draw(gl.GL_TRIANGLES)
                for bay_mat, door_mat, bay_gpu, door_gpu in hatch_draws:
                    self._lit_program["model"] = bay_mat
                    self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    bay_gpu.triangles.draw(gl.GL_TRIANGLES)
                    self._lit_program["model"] = door_mat
                    self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    door_gpu.triangles.draw(gl.GL_TRIANGLES)

            # 4-way axially split station slabs (far half opaque + cross-section seam highlight at player plane)
            if split_piece_draws:
                self._configure_fog_uniforms(
                    self._lit_program,
                    fog_on=self.fog_enabled,
                    fog_max=1.0,
                    fog_far=STATION_VIS_RANGE,
                    clip_mode=1.0,
                )
                for model, slice_gpu in split_piece_draws:
                    self._lit_program["model"] = model
                    self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    slice_gpu.triangles.draw(gl.GL_TRIANGLES)
                self._configure_fog_uniforms(
                    self._lit_program,
                    fog_on=self.fog_enabled,
                    fog_max=1.0,
                    fog_far=STATION_VIS_RANGE,
                    clip_mode=0.0,
                )

            if turret_models or small_cut_turret_draws or heavy_turret_models:
                if self.world.stage == "fleet":
                    self._configure_fog_uniforms(
                        self._lit_program,
                        fog_on=self.fog_enabled,
                        fog_max=1.0,
                        fog_far=STATION_VIS_RANGE,
                    )
                else:
                    self._configure_fog_uniforms(
                        self._lit_program,
                        fog_on=self.fog_enabled,
                        fog_max=OBJECT_FOG_MAX,
                    )
                for model in turret_models:
                    self._lit_program["model"] = model
                    self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    self._turret_gpu.triangles.draw(gl.GL_TRIANGLES)
                for model, tint in small_cut_turret_draws:
                    self._lit_program["model"] = model
                    self._lit_program["tint_color"] = tint
                    self._small_turret_gpu.triangles.draw(gl.GL_TRIANGLES)
                for model in heavy_turret_models:
                    self._lit_program["model"] = model
                    self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                    self._heavy_turret_gpu.triangles.draw(gl.GL_TRIANGLES)

            self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)

            for obs, model in zip(self.world.obstacles, obs_models, strict=True):
                self._lit_program["model"] = model
                self._lit_program["tint_color"] = obs.color
                gpu_mesh = self._rock_gpu if obs.kind == "rock" else self._box_gpu
                gpu_mesh.triangles.draw(gl.GL_TRIANGLES)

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

            if pillar_draws:
                self._configure_fog_uniforms(
                    self._lit_program, fog_on=self.fog_enabled, fog_max=0.78, fog_far=200.0, clip_mode=1.0
                )
                for model, tint, pillar_gpu in pillar_draws:
                    self._lit_program["model"] = model
                    self._lit_program["tint_color"] = tint
                    pillar_gpu.triangles.draw(gl.GL_TRIANGLES)
                self._configure_fog_uniforms(self._lit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)

            for model, mesh, tint in enemy_draws:
                self._lit_program["model"] = model
                self._lit_program["tint_color"] = tint
                mesh.triangles.draw(gl.GL_TRIANGLES)

        self._draw_solids(solid_draws)
        self._draw_solids(moon_solid_draws, fog_max=0.56, fog_far=1800.0)
        gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)
        # The ships have no edge lines, so that they need no offset
        self._draw_squadron(player_model, solid_wingman_models)

        # Pass 3: Distance-fogged edge highlights
        if self.edges_enabled:
            gl.glLineWidth(1.2)
            with self._unlit_program:
                self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)

                if self._planet_gpu is not None and self._planet_gpu.edges is not None:
                    self._configure_fog_uniforms(
                        self._unlit_program,
                        fog_on=self.fog_enabled,
                        fog_max=PLANET_FOG_MAX,
                        fog_far=PLANET_FOG_FAR,
                    )
                    self._unlit_program["model"] = Mat4()
                    self._planet_gpu.edges.draw(gl.GL_LINES)

                if self._moon_floor_gpu is not None:
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=0.72, fog_far=440.0
                    )
                    if self._moon_floor_gpu.edges is not None:
                        self._unlit_program["model"] = Mat4()
                        self._moon_floor_gpu.edges.draw(gl.GL_LINES)
                    for plant_model, plant_gpu in moon_plant_draws:
                        if plant_gpu.edges is not None:
                            self._unlit_program["model"] = plant_model
                            plant_gpu.edges.draw(gl.GL_LINES)
                    if self._moon_tank_gpu.edges is not None:
                        for tank_model in moon_tank_models:
                            self._unlit_program["model"] = tank_model
                            self._moon_tank_gpu.edges.draw(gl.GL_LINES)
                    if moon_tower_model is not None and self._moon_tower_gpu.edges is not None:
                        self._configure_fog_uniforms(
                            self._unlit_program, fog_on=self.fog_enabled, fog_max=0.54, fog_far=1800.0
                        )
                        self._unlit_program["model"] = moon_tower_model
                        self._moon_tower_gpu.edges.draw(gl.GL_LINES)
                        for tp_model, tp_gpu, _tp_tint in moon_tower_pod_draws:
                            if tp_gpu.edges is not None:
                                self._unlit_program["model"] = tp_model
                                tp_gpu.edges.draw(gl.GL_LINES)
                        self._draw_solid_guides(moon_solid_draws)

                if pillar_draws:
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=0.78, fog_far=200.0, clip_mode=1.0
                    )
                    for model, tint, pillar_gpu in pillar_draws:
                        if pillar_gpu.edges is None:
                            continue
                        self._unlit_program["model"] = model
                        self._unlit_program["tint_color"] = tint
                        pillar_gpu.edges.draw(gl.GL_LINES)
                    self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)

                if dome_models:
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=0.78, fog_far=320.0
                    )
                    for dome_gpu, model, tint in dome_models:
                        if dome_gpu.edges is None:
                            continue
                        self._unlit_program["model"] = model
                        self._unlit_program["tint_color"] = tint
                        dome_gpu.edges.draw(gl.GL_LINES)
                    self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)

                if boss_asteroid_model is not None and self._boss_asteroid_gpu.edges is not None:
                    self._configure_fog_uniforms(
                        self._unlit_program, fog_on=self.fog_enabled, fog_max=0.68, fog_far=440.0
                    )
                    self._unlit_program["model"] = boss_asteroid_model
                    self._boss_asteroid_gpu.edges.draw(gl.GL_LINES)

                if boss_core_model is not None or boss_pod_draws:
                    self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                    if boss_core_model is not None:
                        if boss_is_mining:
                            core_gpu = self._boss_pyramid_gpu
                        elif boss_is_parasite:
                            core_gpu = self._hull_parasite_gpu
                        elif boss_is_siege:
                            core_gpu = self._siege_fortress_gpu
                        else:
                            core_gpu = self._boss_core_gpu
                        if core_gpu.edges is not None:
                            self._unlit_program["model"] = boss_core_model
                            core_gpu.edges.draw(gl.GL_LINES)
                    for p_model, pod_gpu, _ in boss_pod_draws:
                        if pod_gpu.edges is not None:
                            self._unlit_program["model"] = p_model
                            pod_gpu.edges.draw(gl.GL_LINES)

                if alive_boss_rocks and self._rock_gpu.edges is not None:
                    self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                    for r_model in boss_rock_models:
                        self._unlit_program["model"] = r_model
                        self._rock_gpu.edges.draw(gl.GL_LINES)

                if (
                    self._station_gpu is not None
                    and self._station_gpu.edges is not None
                    and (station_models or gun_ship_models)
                ):
                    self._configure_fog_uniforms(
                        self._unlit_program,
                        fog_on=self.fog_enabled,
                        fog_max=1.0,
                        fog_far=STATION_VIS_RANGE,
                    )
                    for model in station_models:
                        self._unlit_program["model"] = model
                        self._station_gpu.edges.draw(gl.GL_LINES)
                    if self._repair_pillars_gpu is not None and self._repair_pillars_gpu.edges is not None:
                        for model in repair_ship_models:
                            self._unlit_program["model"] = model
                            self._repair_pillars_gpu.edges.draw(gl.GL_LINES)
                    if self._gun_ship_gpu is not None and self._gun_ship_gpu.edges is not None:
                        for model in gun_ship_models:
                            self._unlit_program["model"] = model
                            self._gun_ship_gpu.edges.draw(gl.GL_LINES)
                    for bay_mat, door_mat, bay_gpu, door_gpu in hatch_draws:
                        if bay_gpu.edges is not None:
                            self._unlit_program["model"] = bay_mat
                            bay_gpu.edges.draw(gl.GL_LINES)
                        if door_gpu.edges is not None:
                            self._unlit_program["model"] = door_mat
                            door_gpu.edges.draw(gl.GL_LINES)

                if split_piece_draws:
                    self._configure_fog_uniforms(
                        self._unlit_program,
                        fog_on=self.fog_enabled,
                        fog_max=1.0,
                        fog_far=STATION_VIS_RANGE,
                        clip_mode=1.0,
                    )
                    for model, slice_gpu in split_piece_draws:
                        self._unlit_program["model"] = model
                        if slice_gpu.edges is not None:
                            slice_gpu.edges.draw(gl.GL_LINES)
                    self._configure_fog_uniforms(
                        self._unlit_program,
                        fog_on=self.fog_enabled,
                        fog_max=1.0,
                        fog_far=STATION_VIS_RANGE,
                        clip_mode=0.0,
                    )

                if self._turret_gpu.edges is not None and (
                    turret_models or small_cut_turret_draws or heavy_turret_models
                ):
                    if self.world.stage == "fleet":
                        self._configure_fog_uniforms(
                            self._unlit_program,
                            fog_on=self.fog_enabled,
                            fog_max=1.0,
                            fog_far=STATION_VIS_RANGE,
                        )
                    else:
                        self._configure_fog_uniforms(
                            self._unlit_program,
                            fog_on=self.fog_enabled,
                            fog_max=OBJECT_FOG_MAX,
                        )
                    for model in turret_models:
                        self._unlit_program["model"] = model
                        self._turret_gpu.edges.draw(gl.GL_LINES)
                    if self._small_turret_gpu.edges is not None:
                        for model, _tint in small_cut_turret_draws:
                            self._unlit_program["model"] = model
                            self._small_turret_gpu.edges.draw(gl.GL_LINES)
                    if self._heavy_turret_gpu.edges is not None:
                        for model in heavy_turret_models:
                            self._unlit_program["model"] = model
                            self._heavy_turret_gpu.edges.draw(gl.GL_LINES)

                self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)

                for obs, model in zip(self.world.obstacles, obs_models, strict=True):
                    self._unlit_program["model"] = model
                    gpu_mesh = self._rock_gpu if obs.kind == "rock" else self._box_gpu
                    if gpu_mesh.edges is not None:
                        gpu_mesh.edges.draw(gl.GL_LINES)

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

                for model, mesh, _tint in enemy_draws:
                    if mesh.edges is not None:
                        self._unlit_program["model"] = model
                        mesh.edges.draw(gl.GL_LINES)
                self._draw_solid_guides(solid_draws)

        # Pass 4: Formation ring guide, destruction bursts, and hover shadows
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDisable(gl.GL_CULL_FACE)

        with self._unlit_program:
            # Tilted 3D lock-on rectangle floating slightly ahead of the player craft
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._unlit_program["model"] = self._lockon_rect_model_matrix()
            has_lock = len(self.world.locked_targets) > 0
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0) if has_lock else (1.0, 1.0, 1.0, 0.72)
            gl.glLineWidth(2.0 * self.scale)
            self._lockon_rect_vlist.draw(gl.GL_LINES)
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

            # Expanding burst rings on destroyed beacons / enemies
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            p = self.world.player
            for burst in self.world.bursts:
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
        if active_meteors or split_piece_draws or pillar_draws:
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glDepthMask(gl.GL_FALSE)
            gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
            gl.glPolygonOffset(1.0, 1.0)

            with self._lit_program:
                self._lit_program["light_dir"] = LIGHT_DIR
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
                if pillar_draws:
                    self._configure_fog_uniforms(
                        self._lit_program,
                        fog_on=self.fog_enabled,
                        fog_max=0.78,
                        clip_mode=-1.0,
                        near_alpha=0.20,
                    )
                    for model, tint, pillar_gpu in pillar_draws:
                        self._lit_program["model"] = model
                        self._lit_program["tint_color"] = tint
                        pillar_gpu.triangles.draw(gl.GL_TRIANGLES)
                if split_piece_draws:
                    self._configure_fog_uniforms(
                        self._lit_program,
                        fog_on=self.fog_enabled,
                        fog_max=1.0,
                        fog_far=STATION_VIS_RANGE,
                        clip_mode=-1.0,
                        near_alpha=0.26,
                    )
                    for model, slice_gpu in split_piece_draws:
                        self._lit_program["model"] = model
                        self._lit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                        slice_gpu.triangles.draw(gl.GL_TRIANGLES)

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
                        for model, slice_gpu in split_piece_draws:
                            self._unlit_program["model"] = model
                            if slice_gpu.edges is not None:
                                slice_gpu.edges.draw(gl.GL_LINES)

            gl.glDepthMask(gl.GL_TRUE)
            gl.glDisable(gl.GL_BLEND)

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
                self._lit_program["light_dir"] = LIGHT_DIR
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
